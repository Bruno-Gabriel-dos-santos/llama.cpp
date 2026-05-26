/**
 * LLMaCPP2 Plugin - Integração com ggml-cpu
 *
 * Implementa o sistema de plugin do ggml-cpu (extra_buffer_type + tensor_traits)
 * para interceptar operações MUL_MAT e cachear resultados.
 *
 * Arquitetura:
 *   ggml_compute_forward()
 *     → ggml_cpu_extra_compute_forward()
 *       → llmacpp2::cache_extra_buffer_type::get_tensor_traits(op)
 *         → retorna cache_tensor_traits se op for Q8_0 MUL_MAT
 *       → cache_tensor_traits::compute_forward(params, op)
 *         → Thread 0 faz lookup no cache
 *         → ggml_barrier() - sincroniza todos os threads
 *         → Se hit: copia resultado, retorna true (pula computação padrão)
 *         → Se miss: chama ggml_compute_forward_mul_mat() original
 *         → ggml_barrier() - sincroniza após computação
 *         → Thread 0 armazena resultado no cache
 */

#include "llmacpp2_plugin.h"
#include "precompute_cache.h"
#include "dedup_block_map.h"

// ggml internals
#include "ggml-backend-impl.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-cpu-impl.h"
#include "traits.h"
#include "ops.h"

#include <atomic>
#include <cstring>
#include <cstdio>
#include <memory>
#include <mutex>
#include <chrono>
#include <vector>
#include <string>
#include <utility>

// ============================================================================
// Estado Global do Plugin
// ============================================================================

namespace {

struct PluginState {
    std::unique_ptr<llmacpp2::PreComputeCache> cache;
    std::unique_ptr<llmacpp2::DedupBlockMap>   dedup;

    bool   initialized          = false;
    bool   cache_enabled        = true;
    bool   dedup_analysis       = true;
    bool   verbose              = false;
    size_t cache_max_memory_mb  = 64;   // Reduzido de 256 para 64 MB (seguro para 16GB)
    size_t cache_max_entries    = 100000; // Reduzido de 500k para 100k

    // Flag atômica para comunicação entre threads durante compute_forward
    // 0 = desconhecido, 1 = cache hit, 2 = cache miss
    std::atomic<int> cache_hit_flag{0};

    // Contadores para o relatório
    std::atomic<uint64_t> total_mul_mat_ops{0};
    std::atomic<uint64_t> intercepted_ops{0};
    std::atomic<uint64_t> cache_hit_ops{0};
    std::atomic<uint64_t> cache_miss_ops{0};
    std::atomic<uint64_t> skipped_ops{0};  // ops não-Q8_0

    // Mutex para operações de dedup (análise durante load)
    std::mutex dedup_mutex;

    // Fingerprint multi-resolução
    bool fingerprint_analysis       = false;
    int  fingerprint_max_tensors    = 5;
    int  fingerprint_tensors_done   = 0;
    std::vector<std::pair<std::string,
        std::vector<llmacpp2::DedupBlockMap::FingerprintResult>>> fingerprint_results;

    // Timing (nanossegundos acumulados, thread 0 apenas)
    std::atomic<int64_t> overhead_lookup_ns{0};  // tempo em cache lookup
    std::atomic<int64_t> overhead_store_ns{0};   // tempo em cache store
};

static PluginState & get_state() {
    static PluginState state;
    return state;
}

} // namespace

// ============================================================================
// tensor_traits - Intercepta operações MUL_MAT
// ============================================================================

namespace ggml::cpu::llmacpp2_cache {

class tensor_traits : public ggml::cpu::tensor_traits {
public:
    bool work_size(int /* n_threads */, const struct ggml_tensor * op, size_t & size) override {
        // Precisamos do mesmo work_size que o mul_mat original usa
        // Retornamos false para usar o tamanho padrão calculado pelo framework
        (void)op;
        (void)size;
        return false;
    }

    bool compute_forward(struct ggml_compute_params * params, struct ggml_tensor * op) override {
        auto & state = get_state();

        if (op->op != GGML_OP_MUL_MAT) {
            return false;
        }

        // Só interceptamos Q8_0 por enquanto
        if (op->src[0]->type != GGML_TYPE_Q8_0) {
            if (params->ith == 0) {
                state.skipped_ops.fetch_add(1, std::memory_order_relaxed);
            }
            return false;
        }

        if (!state.cache || !state.cache_enabled) {
            return false;
        }

        if (params->ith == 0) {
            state.total_mul_mat_ops.fetch_add(1, std::memory_order_relaxed);
            state.intercepted_ops.fetch_add(1, std::memory_order_relaxed);
        }

        // ====================================================================
        // FASE 1: Thread 0 faz o lookup no cache
        // ====================================================================
        if (params->ith == 0) {
            auto t_lookup_start = std::chrono::high_resolution_clock::now();

            auto key = llmacpp2::PreComputeCache::make_key(
                op->src[0]->data,
                op->src[1]->data,
                ggml_nbytes(op->src[1]),
                llmacpp2::OP_MAT_MUL
            );

            const void * cached_data = nullptr;
            size_t cached_size = 0;
            size_t dst_size = ggml_nbytes(op);

            if (state.cache->lookup(key, &cached_data, &cached_size) &&
                cached_size == dst_size) {
                // CACHE HIT! Copia resultado para o tensor de destino
                memcpy(op->data, cached_data, dst_size);
                state.cache_hit_flag.store(1, std::memory_order_release);
                state.cache_hit_ops.fetch_add(1, std::memory_order_relaxed);

                if (state.verbose) {
                    fprintf(stderr, "[LLMACPP2] Cache HIT: %s (%zu bytes)\n",
                            ggml_get_name(op), dst_size);
                }
            } else {
                state.cache_hit_flag.store(2, std::memory_order_release);
                state.cache_miss_ops.fetch_add(1, std::memory_order_relaxed);

                if (state.verbose) {
                    fprintf(stderr, "[LLMACPP2] Cache MISS: %s (%zu bytes)\n",
                            ggml_get_name(op), dst_size);
                }
            }

            auto t_lookup_end = std::chrono::high_resolution_clock::now();
            state.overhead_lookup_ns.fetch_add(
                std::chrono::duration_cast<std::chrono::nanoseconds>(
                    t_lookup_end - t_lookup_start).count(),
                std::memory_order_relaxed);
        }

        // ====================================================================
        // FASE 2: Barreira - todos os threads esperam o resultado do lookup
        // ====================================================================
        ggml_barrier(params->threadpool);

        int flag = state.cache_hit_flag.load(std::memory_order_acquire);

        if (flag == 1) {
            // Cache hit - todos os threads pulam a computação
            return true;
        }

        // ====================================================================
        // FASE 3: Cache miss - todos os threads computam normalmente
        // ====================================================================
        ggml_compute_forward_mul_mat(params, op);

        // ====================================================================
        // FASE 4: Barreira - espera todos os threads terminarem
        // ====================================================================
        ggml_barrier(params->threadpool);

        // ====================================================================
        // FASE 5: Thread 0 armazena o resultado no cache
        // ====================================================================
        if (params->ith == 0) {
            auto t_store_start = std::chrono::high_resolution_clock::now();

            auto key = llmacpp2::PreComputeCache::make_key(
                op->src[0]->data,
                op->src[1]->data,
                ggml_nbytes(op->src[1]),
                llmacpp2::OP_MAT_MUL
            );

            size_t result_size = ggml_nbytes(op);
            state.cache->store(key, op->data, result_size, op->type);

            // Reset flag para próximo op
            state.cache_hit_flag.store(0, std::memory_order_release);

            auto t_store_end = std::chrono::high_resolution_clock::now();
            state.overhead_store_ns.fetch_add(
                std::chrono::duration_cast<std::chrono::nanoseconds>(
                    t_store_end - t_store_start).count(),
                std::memory_order_relaxed);
        }

        return true;  // Nós tratamos a operação
    }
};

// ============================================================================
// extra_buffer_type - Registra o plugin no sistema ggml-cpu
// ============================================================================

class extra_buffer_type : public ggml::cpu::extra_buffer_type {
public:
    bool supports_op(ggml_backend_dev_t /* dev */, const struct ggml_tensor * /* op */) override {
        // Retorna false SEMPRE — não queremos que o allocator use nosso buffer type
        // para alocar tensores. Nosso plugin só intercepta computação via
        // get_tensor_traits() que é chamado por ggml_cpu_extra_compute_forward()
        // independentemente de supports_op().
        return false;
    }

    ggml::cpu::tensor_traits * get_tensor_traits(const struct ggml_tensor * op) override {
        auto & state = get_state();
        if (!state.initialized || !state.cache_enabled) {
            return nullptr;
        }

        // Intercepta qualquer MUL_MAT com pesos Q8_0
        if (op->op == GGML_OP_MUL_MAT &&
            op->src[0] && op->src[0]->type == GGML_TYPE_Q8_0 &&
            op->src[1] && ggml_is_contiguous(op->src[1])) {
            static tensor_traits traits;
            return &traits;
        }

        return nullptr;
    }
};

} // namespace ggml::cpu::llmacpp2_cache

// ============================================================================
// Buffer Type Interface (minimal - nunca alocamos buffers reais)
// ============================================================================

static const char * llmacpp2_buffer_type_get_name(ggml_backend_buffer_type_t /* buft */) {
    return "LLMACPP2_Cache";
}

static ggml_backend_buffer_t llmacpp2_buffer_type_alloc_buffer(
        ggml_backend_buffer_type_t /* buft */, size_t /* size */) {
    // Nunca alocamos buffers - retorna nullptr
    return nullptr;
}

static size_t llmacpp2_buffer_type_get_alignment(ggml_backend_buffer_type_t /* buft */) {
    return 64; // cache line alignment
}

// ============================================================================
// API Pública - Funções C
// ============================================================================

ggml_backend_buffer_type_t ggml_backend_llmacpp2_buffer_type(void) {
    auto & state = get_state();
    if (!state.initialized) {
        return nullptr;
    }

    static struct ggml_backend_buffer_type llmacpp2_buft = {
        /* .iface = */ {
            /* .get_name       = */ llmacpp2_buffer_type_get_name,
            /* .alloc_buffer   = */ llmacpp2_buffer_type_alloc_buffer,
            /* .get_alignment  = */ llmacpp2_buffer_type_get_alignment,
            /* .get_max_size   = */ nullptr,
            /* .get_alloc_size = */ nullptr,
            /* .is_host        = */ nullptr,
        },
        /* .device  = */ nullptr,
        /* .context = */ new ggml::cpu::llmacpp2_cache::extra_buffer_type(),
    };

    return &llmacpp2_buft;
}

void llmacpp2_plugin_init(
    size_t cache_max_memory_mb,
    size_t cache_max_entries,
    bool   enable_dedup_analysis,
    bool   verbose
) {
    auto & state = get_state();

    if (state.initialized) {
        fprintf(stderr, "[LLMACPP2] Plugin já inicializado, reinicializando...\n");
    }

    state.cache_max_memory_mb = cache_max_memory_mb;
    state.cache_max_entries   = cache_max_entries;
    state.dedup_analysis      = enable_dedup_analysis;
    state.verbose             = verbose;

    // Cria o cache
    if (cache_max_memory_mb > 0) {
        size_t max_bytes = cache_max_memory_mb * 1024ULL * 1024ULL;
        state.cache = std::make_unique<llmacpp2::PreComputeCache>(
            max_bytes, cache_max_entries, 16);
        state.cache_enabled = true;
        fprintf(stderr, "[LLMACPP2] Cache inicializado: %zu MB, %zu entradas max\n",
                cache_max_memory_mb, cache_max_entries);
    } else {
        state.cache_enabled = false;
        fprintf(stderr, "[LLMACPP2] Cache desabilitado\n");
    }

    // Cria o analisador de deduplicação
    if (enable_dedup_analysis) {
        state.dedup = std::make_unique<llmacpp2::DedupBlockMap>(256);
        fprintf(stderr, "[LLMACPP2] Análise de deduplicação habilitada (block_size=256)\n");
    }

    state.initialized = true;
    fprintf(stderr, "[LLMACPP2] Plugin v2.0.0 inicializado com sucesso\n");
}

void llmacpp2_plugin_print_report(void) {
    auto & state = get_state();
    if (!state.initialized) {
        fprintf(stderr, "[LLMACPP2] Plugin não inicializado\n");
        return;
    }

    fprintf(stderr, "\n");
    fprintf(stderr, "╔══════════════════════════════════════════════════════════╗\n");
    fprintf(stderr, "║           LLMaCPP2 - Relatório de Integração           ║\n");
    fprintf(stderr, "╠══════════════════════════════════════════════════════════╣\n");

    // Estatísticas de interceptação
    uint64_t total   = state.total_mul_mat_ops.load();
    uint64_t hits    = state.cache_hit_ops.load();
    uint64_t misses  = state.cache_miss_ops.load();
    uint64_t skipped = state.skipped_ops.load();

    fprintf(stderr, "║  Operações MUL_MAT interceptadas:                      ║\n");
    fprintf(stderr, "║    Total Q8_0:     %10lu                           ║\n", (unsigned long)total);
    fprintf(stderr, "║    Cache Hits:     %10lu                           ║\n", (unsigned long)hits);
    fprintf(stderr, "║    Cache Misses:   %10lu                           ║\n", (unsigned long)misses);
    fprintf(stderr, "║    Não-Q8_0 skip:  %10lu                           ║\n", (unsigned long)skipped);

    if (total > 0) {
        double hit_rate = 100.0 * hits / total;
        fprintf(stderr, "║    Hit Rate:       %9.1f%%                           ║\n", hit_rate);
    }

    // Cache stats
    if (state.cache) {
        fprintf(stderr, "║                                                        ║\n");
        auto stats = state.cache->get_stats();
        fprintf(stderr, "║  Cache PreCompute:                                     ║\n");
        fprintf(stderr, "║    Entradas:       %10lu                           ║\n",
                (unsigned long)stats.current_entries);
        fprintf(stderr, "║    Memória usada:  %10.1f MB                       ║\n",
                stats.current_memory / (1024.0 * 1024.0));
        fprintf(stderr, "║    Evictions:      %10lu                           ║\n",
                (unsigned long)stats.evictions);
    }

    // Dedup stats
    if (state.dedup) {
        fprintf(stderr, "║                                                        ║\n");
        auto stats = state.dedup->get_stats();
        fprintf(stderr, "║  Análise DedupBlockMap:                                ║\n");
        fprintf(stderr, "║    Blocos totais:  %10lu                           ║\n",
                (unsigned long)stats.total_blocks);
        fprintf(stderr, "║    Blocos únicos:  %10lu                           ║\n",
                (unsigned long)stats.unique_blocks);
        fprintf(stderr, "║    Dedup ratio:    %9.1f%%                           ║\n",
                stats.dedup_ratio() * 100.0);
        fprintf(stderr, "║    Economia:       %10.1f MB                       ║\n",
                stats.memory_saved / (1024.0 * 1024.0));
    }

    // Timing
    {
        fprintf(stderr, "║                                                        ║\n");
        double lookup_ms = state.overhead_lookup_ns.load() / 1e6;
        double store_ms  = state.overhead_store_ns.load() / 1e6;
        fprintf(stderr, "║  Overhead do Plugin:                                   ║\n");
        fprintf(stderr, "║    Cache lookup:   %9.1f ms                        ║\n", lookup_ms);
        fprintf(stderr, "║    Cache store:    %9.1f ms                        ║\n", store_ms);
        fprintf(stderr, "║    Total overhead: %9.1f ms                        ║\n", lookup_ms + store_ms);
    }

    fprintf(stderr, "╚══════════════════════════════════════════════════════════╝\n");
    fprintf(stderr, "\n");
}

void llmacpp2_plugin_reset_stats(void) {
    auto & state = get_state();
    state.total_mul_mat_ops = 0;
    state.intercepted_ops = 0;
    state.cache_hit_ops = 0;
    state.cache_miss_ops = 0;
    state.skipped_ops = 0;
    state.overhead_lookup_ns = 0;
    state.overhead_store_ns = 0;
    if (state.cache) {
        state.cache->clear();
    }
}

void llmacpp2_plugin_set_cache_enabled(bool enabled) {
    auto & state = get_state();
    state.cache_enabled = enabled;
    if (state.cache) {
        state.cache->set_enabled(enabled);
    }
}

void llmacpp2_plugin_analyze_tensor(
    const char * name,
    const void * data,
    size_t data_size,
    int ggml_type
) {
    auto & state = get_state();
    if (!state.initialized || !state.dedup || !state.dedup_analysis) {
        return;
    }

    // Modo análise-somente: calcula hashes SEM copiar blocos para memória
    // Uso de memória: ~48 bytes/bloco único vs ~256 bytes/bloco no modo completo
    // Para modelo 7GB: ~200MB vs ~7GB de overhead
    state.dedup->analyze_tensor(name ? name : "unknown", data, data_size, ggml_type);

    // Análise de fingerprint multi-resolução nos primeiros N tensores Q8_0 grandes
    if (state.fingerprint_analysis &&
        state.fingerprint_tensors_done < state.fingerprint_max_tensors &&
        ggml_type == 8 /* GGML_TYPE_Q8_0 */ &&
        data_size > 1024 * 1024) { // > 1MB para ser representativo

        auto results = state.dedup->analyze_tensor_multiresolution(
            name ? name : "unknown", data, data_size, ggml_type);

        if (!results.empty()) {
            std::lock_guard<std::mutex> lock(state.dedup_mutex);
            state.fingerprint_results.emplace_back(
                name ? name : "unknown", std::move(results));
            state.fingerprint_tensors_done++;
        }
    }

    if (state.verbose) {
        fprintf(stderr, "[LLMACPP2] Analisado tensor: %s (%zu bytes, tipo %d)\n",
                name ? name : "unknown", data_size, ggml_type);
    }
}

void llmacpp2_plugin_print_dedup_report(void) {
    auto & state = get_state();
    if (!state.dedup) {
        fprintf(stderr, "[LLMACPP2] Análise de deduplicação não habilitada\n");
        return;
    }
    state.dedup->print_report();
}

bool llmacpp2_plugin_is_initialized(void) {
    return get_state().initialized;
}

void llmacpp2_plugin_enable_fingerprint_analysis(bool enabled, int max_tensors) {
    auto & state = get_state();
    state.fingerprint_analysis    = enabled;
    state.fingerprint_max_tensors = max_tensors > 0 ? max_tensors : 999;
    state.fingerprint_tensors_done = 0;
    state.fingerprint_results.clear();

    if (enabled) {
        fprintf(stderr, "[LLMACPP2] Análise de fingerprint multi-resolução habilitada "
                "(max %d tensores)\n", state.fingerprint_max_tensors);
    }
}

void llmacpp2_plugin_print_fingerprint_report(void) {
    auto & state = get_state();

    if (state.fingerprint_results.empty()) {
        fprintf(stderr, "[LLMACPP2] Nenhum resultado de fingerprint disponível.\n");
        fprintf(stderr, "           Chame llmacpp2_plugin_enable_fingerprint_analysis() "
                "antes de carregar o modelo.\n");
        return;
    }

    fprintf(stderr, "\n");
    fprintf(stderr, "╔══════════════════════════════════════════════════════════════════════════╗\n");
    fprintf(stderr, "║         Análise de Fingerprint Multi-Resolução Q8_0                     ║\n");
    fprintf(stderr, "║                                                                         ║\n");
    fprintf(stderr, "║  Fingerprint menor = mais blocos 'similares' = mais dedup               ║\n");
    fprintf(stderr, "║  34B = exato (0%% dedup) | 3B = muito aproximado (alto dedup)            ║\n");
    fprintf(stderr, "╠══════════════════════════════════════════════════════════════════════════╣\n");

    // Tabela agregada de todos os tensores
    // Acumula totais por resolução
    struct AggResult {
        size_t total_blocks = 0;
        size_t unique = 0;
        size_t duplicates = 0;
    };
    AggResult agg[8]; // 8 resoluções

    for (const auto & [tensor_name, results] : state.fingerprint_results) {
        // Mostra nome do tensor (truncado a 60 chars)
        std::string name_short = tensor_name;
        if (name_short.size() > 58) {
            name_short = "..." + name_short.substr(name_short.size() - 55);
        }
        fprintf(stderr, "║  %-68s ║\n", name_short.c_str());

        for (size_t i = 0; i < results.size() && i < 8; i++) {
            const auto & r = results[i];
            fprintf(stderr, "║    %2zuB: %8zu únicos / %8zu total → dedup %5.1f%% (%.1f MB)     ║\n",
                    r.fingerprint_bytes,
                    r.unique_fingerprints,
                    r.total_blocks,
                    r.dedup_ratio * 100.0,
                    r.estimated_savings_mb);

            agg[i].total_blocks += r.total_blocks;
            agg[i].unique       += r.unique_fingerprints;
            agg[i].duplicates   += r.duplicate_blocks;
        }
        fprintf(stderr, "║                                                                         ║\n");
    }

    // Resumo agregado
    if (state.fingerprint_results.size() > 1) {
        fprintf(stderr, "╠══════════════════════════════════════════════════════════════════════════╣\n");
        fprintf(stderr, "║  AGREGADO (%zu tensores):                                               ║\n",
                state.fingerprint_results.size());

        size_t n_res = 0;
        if (!state.fingerprint_results.empty()) {
            n_res = state.fingerprint_results[0].second.size();
        }

        static constexpr size_t resolutions[] = {2, 3, 4, 6, 8, 12, 16, 34};
        for (size_t i = 0; i < n_res && i < 8; i++) {
            double ratio = agg[i].total_blocks > 0
                ? (double)agg[i].duplicates / agg[i].total_blocks * 100.0
                : 0.0;
            double savings = (agg[i].duplicates * 34.0) / (1024.0 * 1024.0);
            fprintf(stderr, "║    %2zuB: %8zu únicos / %8zu total → dedup %5.1f%% (%.1f MB)     ║\n",
                    resolutions[i], agg[i].unique, agg[i].total_blocks, ratio, savings);
        }
    }

    fprintf(stderr, "╚══════════════════════════════════════════════════════════════════════════╝\n\n");
}

double llmacpp2_plugin_get_overhead_ms(void) {
    auto & state = get_state();
    double lookup = state.overhead_lookup_ns.load() / 1e6;
    double store  = state.overhead_store_ns.load() / 1e6;
    return lookup + store;
}

/**
 * LLMaCPP2 - Ponto de Entrada / Demo
 *
 * Demonstra os dois sistemas:
 * 1. Deduplicação de blocos de pesos
 * 2. Cache de resultados pré-processados
 *
 * Uso: ./llmacpp2_demo [--layers N] [--dim N] [--block-size N]
 */

// Inclui a implementação do ModelLoaderV2 (definição inline)
#include "llmacpp2.h"

// Incluir model_loader_v2.cpp inline pois contém a classe ModelLoaderV2
// Em produção, seria separado em .h e .cpp
namespace llmacpp2 { class ModelLoaderV2; }

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <chrono>
#include <vector>
#include <string>
#include <memory>

// Re-declaração simplificada do ModelLoaderV2 para o demo
// (a implementação completa está em model_loader_v2.cpp)
namespace llmacpp2_demo {

using namespace llmacpp2;

struct TensorInfo {
    std::string name;
    void *      data;
    size_t      size;
    int         type;
    int64_t     ne[4];
};

void run_demo(int n_layers, int hidden_dim, size_t block_size) {
    printf("╔══════════════════════════════════════════════════╗\n");
    printf("║       LLMaCPP2 v%s - Demo Interativo           ║\n", VERSION_STRING);
    printf("╠══════════════════════════════════════════════════╣\n");
    printf("║  Sistema de Otimização para LLMs                ║\n");
    printf("║  1. Deduplicação de Blocos de Pesos             ║\n");
    printf("║  2. Cache de Resultados Pré-Processados         ║\n");
    printf("╚══════════════════════════════════════════════════╝\n\n");

    Config config;
    config.dedup_block_size = block_size;
    config.cache_max_memory = 256ULL * 1024 * 1024; // 256 MB para demo
    config.verbose = true;

    Context ctx(config);

    printf("Configuração:\n");
    printf("  Camadas:     %d\n", n_layers);
    printf("  Hidden dim:  %d\n", hidden_dim);
    printf("  Block size:  %zu bytes\n\n", block_size);

    // =========================================
    // PARTE 1: Deduplicação
    // =========================================
    printf("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n");
    printf("  PARTE 1: Deduplicação de Blocos\n");
    printf("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n\n");

    // Gera dados sintéticos simulando modelo LLM
    std::vector<TensorInfo> tensors;
    std::vector<std::vector<uint8_t>> data_storage;

    size_t tensor_size = (size_t)hidden_dim * hidden_dim / 2;

    // Padrões base compartilhados
    size_t n_patterns = hidden_dim / 4;
    std::vector<std::vector<uint8_t>> patterns(n_patterns);
    srand(42);
    for (auto & p : patterns) {
        p.resize(block_size);
        for (auto & b : p) b = rand() % 256;
    }

    auto t_gen_start = std::chrono::high_resolution_clock::now();

    for (int layer = 0; layer < n_layers; layer++) {
        // Tensores de atenção: wq, wk, wv, wo
        const char * attn_names[] = {"attn_q", "attn_k", "attn_v", "attn_output"};
        for (int t = 0; t < 4; t++) {
            std::vector<uint8_t> data(tensor_size);
            size_t n_blocks = tensor_size / block_size;

            for (size_t b = 0; b < n_blocks; b++) {
                size_t pidx;
                int r = rand() % 100;
                if (r < 35) {
                    pidx = b % n_patterns; // Padrão global
                } else if (r < 55 && layer > 0) {
                    pidx = ((layer - 1) * 7 + b) % n_patterns; // Similar à camada anterior
                } else {
                    pidx = (layer * 31 + t * 17 + b * 13) % n_patterns;
                }

                size_t copy_size = std::min(block_size, tensor_size - b * block_size);
                std::memcpy(data.data() + b * block_size, patterns[pidx].data(), copy_size);
            }

            TensorInfo info;
            char name[64];
            snprintf(name, sizeof(name), "blk.%d.%s.weight", layer, attn_names[t]);
            info.name = name;
            info.size = tensor_size;
            info.type = 2;
            info.ne[0] = hidden_dim; info.ne[1] = hidden_dim; info.ne[2] = 1; info.ne[3] = 1;

            data_storage.push_back(std::move(data));
            info.data = data_storage.back().data();
            tensors.push_back(info);
        }

        // Tensores FFN
        const char * ffn_names[] = {"ffn_gate", "ffn_up", "ffn_down"};
        for (int t = 0; t < 3; t++) {
            std::vector<uint8_t> data(tensor_size);
            size_t n_blocks = tensor_size / block_size;

            for (size_t b = 0; b < n_blocks; b++) {
                size_t pidx = (layer * 13 + t * 23 + b * 7) % n_patterns;
                size_t copy_size = std::min(block_size, tensor_size - b * block_size);
                std::memcpy(data.data() + b * block_size, patterns[pidx].data(), copy_size);
            }

            TensorInfo info;
            char name[64];
            snprintf(name, sizeof(name), "blk.%d.%s.weight", layer, ffn_names[t]);
            info.name = name;
            info.size = tensor_size;
            info.type = 2;
            info.ne[0] = hidden_dim; info.ne[1] = hidden_dim; info.ne[2] = 1; info.ne[3] = 1;

            data_storage.push_back(std::move(data));
            info.data = data_storage.back().data();
            tensors.push_back(info);
        }
    }

    auto t_gen_end = std::chrono::high_resolution_clock::now();
    double gen_ms = std::chrono::duration<double, std::milli>(t_gen_end - t_gen_start).count();

    printf("Gerados %zu tensores sintéticos em %.1f ms\n", tensors.size(), gen_ms);
    printf("Tamanho total original: %.2f MB\n\n",
           tensors.size() * tensor_size / (1024.0 * 1024.0));

    // Aplica deduplicação
    auto t_dedup_start = std::chrono::high_resolution_clock::now();

    for (const auto & t : tensors) {
        ctx.dedup_map().process_tensor(t.name, t.data, t.size, t.type);
    }

    auto t_dedup_end = std::chrono::high_resolution_clock::now();
    double dedup_ms = std::chrono::duration<double, std::milli>(t_dedup_end - t_dedup_start).count();

    printf("Deduplicação completa em %.1f ms\n\n", dedup_ms);
    ctx.dedup_map().print_report();

    // =========================================
    // PARTE 2: Cache de Resultados
    // =========================================
    printf("\n━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n");
    printf("  PARTE 2: Cache de Resultados Pré-Processados\n");
    printf("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n\n");

    auto & cache = ctx.cache();

    // Cria inputs únicos
    int n_unique_inputs = 10;
    std::vector<std::vector<float>> inputs;
    for (int i = 0; i < n_unique_inputs; i++) {
        std::vector<float> inp(hidden_dim);
        for (auto & v : inp) v = (float)(rand() % 1000) / 1000.0f;
        inputs.push_back(std::move(inp));
    }

    std::vector<float> result(hidden_dim, 0.0f);

    int n_ops = 500;
    int n_tensor_use = std::min((int)tensors.size(), 20);

    printf("Simulando %d operações mat_mul...\n", n_ops);
    printf("  Tensores usados: %d\n", n_tensor_use);
    printf("  Inputs únicos:   %d\n", n_unique_inputs);
    printf("  Combinações possíveis: %d\n\n", n_tensor_use * n_unique_inputs);

    auto t_cache_start = std::chrono::high_resolution_clock::now();

    for (int op = 0; op < n_ops; op++) {
        int tidx = op % n_tensor_use;
        int iidx = op % n_unique_inputs;

        auto key = PreComputeCache::make_key(
            tensors[tidx].data,
            inputs[iidx].data(),
            inputs[iidx].size() * sizeof(float),
            OP_MAT_MUL
        );

        const void * cached = nullptr;
        size_t cached_size = 0;

        if (!cache.lookup(key, &cached, &cached_size)) {
            // Simula computação
            for (size_t i = 0; i < result.size(); i++) {
                result[i] = inputs[iidx][i % inputs[iidx].size()] * 0.42f;
            }

            cache.store(key, result.data(), result.size() * sizeof(float),
                       0, {(int64_t)result.size()});
        }
    }

    auto t_cache_end = std::chrono::high_resolution_clock::now();
    double cache_ms = std::chrono::duration<double, std::milli>(t_cache_end - t_cache_start).count();

    printf("Cache benchmark completo em %.1f ms\n\n", cache_ms);
    cache.print_report();

    // =========================================
    // RELATÓRIO FINAL
    // =========================================
    printf("\n");
    ctx.print_full_report();
}

} // namespace llmacpp2_demo

int main(int argc, char ** argv) {
    int n_layers   = 32;
    int hidden_dim = 256;
    size_t block_size = llmacpp2::DEFAULT_BLOCK_SIZE;

    // Parse argumentos
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--layers") == 0 && i + 1 < argc) {
            n_layers = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--dim") == 0 && i + 1 < argc) {
            hidden_dim = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--block-size") == 0 && i + 1 < argc) {
            block_size = (size_t)atoi(argv[++i]);
        } else if (strcmp(argv[i], "--help") == 0 || strcmp(argv[i], "-h") == 0) {
            printf("Uso: %s [opções]\n\n", argv[0]);
            printf("Opções:\n");
            printf("  --layers N       Número de camadas (default: 32)\n");
            printf("  --dim N          Dimensão hidden (default: 256)\n");
            printf("  --block-size N   Tamanho do bloco de dedup em bytes (default: 256)\n");
            printf("  --help, -h       Mostra esta ajuda\n");
            return 0;
        }
    }

    llmacpp2_demo::run_demo(n_layers, hidden_dim, block_size);

    return 0;
}

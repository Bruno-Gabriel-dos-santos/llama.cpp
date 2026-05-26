/**
 * LLMaCPP2 - Benchmark Comparativo
 *
 * Compara desempenho do llama.cpp original vs com plugin LLMaCPP2:
 *
 * 1. Análise de fingerprint multi-resolução (potencial de dedup Q8_0)
 * 2. Benchmark baseline (plugin desabilitado - original llama.cpp)
 * 3. Benchmark com plugin (cache habilitado)
 * 4. Relatório comparativo com timing
 *
 * Compilação:
 *   cd /home/bruno/llama.cpp/build
 *   cmake .. -DGGML_LLMACPP2=ON
 *   cmake --build . -j$(nproc) --target test_llmacpp2_benchmark
 *
 * Uso:
 *   ./bin/test_llmacpp2_benchmark <model.gguf> [prompt] [n_tokens] [n_repeat]
 */

#include "llama.h"
#include "common.h"
#include "llmacpp2_plugin.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <chrono>
#include <numeric>

// ============================================================================
// Helpers
// ============================================================================

struct BenchResult {
    double total_ms;       // Tempo total em ms
    double prompt_ms;      // Tempo de prompt processing
    double gen_ms;         // Tempo de geração
    int    n_prompt;       // Tokens no prompt
    int    n_gen;          // Tokens gerados
    double prompt_tps;     // Tokens/segundo no prompt
    double gen_tps;        // Tokens/segundo na geração
    double overhead_ms;    // Overhead do plugin
};

using hrclock = std::chrono::high_resolution_clock;

static double ms_since(hrclock::time_point t0) {
    return std::chrono::duration<double, std::milli>(hrclock::now() - t0).count();
}

static BenchResult run_inference(
    llama_context * ctx,
    const llama_vocab * vocab,
    const std::vector<llama_token> & tokens,
    int n_gen_tokens)
{
    BenchResult result = {};
    result.n_prompt = (int)tokens.size();
    result.n_gen    = 0;

    // --- Prompt processing ---
    llama_batch batch = llama_batch_init(tokens.size(), 0, 1);
    for (int i = 0; i < (int)tokens.size(); i++) {
        common_batch_add(batch, tokens[i], i, { 0 }, i == (int)tokens.size() - 1);
    }

    auto t_prompt = hrclock::now();
    int ret = llama_decode(ctx, batch);
    result.prompt_ms = ms_since(t_prompt);

    if (ret != 0) {
        fprintf(stderr, "  ERRO: llama_decode falhou (%d)\n", ret);
        llama_batch_free(batch);
        return result;
    }

    // --- Geração de tokens ---
    auto t_gen = hrclock::now();
    int n_cur = (int)tokens.size();

    for (int i = 0; i < n_gen_tokens; i++) {
        float * logits = llama_get_logits_ith(ctx, -1);
        if (!logits) break;

        // Greedy sampling
        int n_vocab = llama_vocab_n_tokens(vocab);
        llama_token best = 0;
        float best_logit = logits[0];
        for (int t = 1; t < n_vocab; t++) {
            if (logits[t] > best_logit) {
                best_logit = logits[t];
                best = t;
            }
        }

        if (llama_vocab_is_eog(vocab, best)) break;

        common_batch_clear(batch);
        common_batch_add(batch, best, n_cur, { 0 }, true);
        n_cur++;

        ret = llama_decode(ctx, batch);
        if (ret != 0) break;

        result.n_gen++;
    }

    result.gen_ms    = ms_since(t_gen);
    result.total_ms  = result.prompt_ms + result.gen_ms;
    result.prompt_tps = result.n_prompt > 0 ? (result.n_prompt * 1000.0 / result.prompt_ms) : 0;
    result.gen_tps    = result.n_gen > 0    ? (result.n_gen * 1000.0 / result.gen_ms)       : 0;
    result.overhead_ms = llmacpp2_plugin_get_overhead_ms();

    llama_batch_free(batch);
    return result;
}

static void print_usage(const char * prog) {
    fprintf(stderr, "Uso: %s <model.gguf> [prompt] [n_tokens] [n_repeat]\n\n", prog);
    fprintf(stderr, "  model.gguf   Modelo Q8_0 GGUF\n");
    fprintf(stderr, "  prompt       Prompt de teste (default: 'Hello, how are you?')\n");
    fprintf(stderr, "  n_tokens     Tokens a gerar (default: 32)\n");
    fprintf(stderr, "  n_repeat     Repetições para benchmark (default: 3)\n");
}

// ============================================================================
// Main
// ============================================================================

int main(int argc, char ** argv) {
    if (argc < 2) { print_usage(argv[0]); return 1; }

    const char * model_path = argv[1];
    const char * prompt     = argc > 2 ? argv[2] : "Hello, how are you?";
    int n_gen               = argc > 3 ? atoi(argv[3]) : 32;
    int n_repeat            = argc > 4 ? atoi(argv[4]) : 3;

    if (n_gen < 1)    n_gen = 32;
    if (n_repeat < 1) n_repeat = 1;

    fprintf(stderr, "\n");
    fprintf(stderr, "╔══════════════════════════════════════════════════════════════╗\n");
    fprintf(stderr, "║         LLMaCPP2 Benchmark Comparativo v1.0                 ║\n");
    fprintf(stderr, "╠══════════════════════════════════════════════════════════════╣\n");
    fprintf(stderr, "║  Modelo:    %-48s║\n", model_path);
    fprintf(stderr, "║  Prompt:    %-48s║\n", prompt);
    fprintf(stderr, "║  Tokens:    %-48d║\n", n_gen);
    fprintf(stderr, "║  Repetições: %-47d║\n", n_repeat);
    fprintf(stderr, "╚══════════════════════════════════════════════════════════════╝\n\n");

    // ========================================================================
    // FASE 1: Inicializar plugin com fingerprint analysis
    // ========================================================================
    fprintf(stderr, "━━━ FASE 1: Inicialização e Carregamento ━━━\n\n");

    // Init com cache habilitado + fingerprint analysis
    llmacpp2_plugin_init(
        /*cache_max_memory_mb=*/    64,
        /*cache_max_entries=*/      100000,
        /*enable_dedup_analysis=*/  true,
        /*verbose=*/                false
    );

    // Habilita fingerprint multi-resolução para os primeiros 5 tensores Q8_0
    llmacpp2_plugin_enable_fingerprint_analysis(true, 5);

    // ========================================================================
    // FASE 2: Carregar modelo (dedup + fingerprint analysis automáticos)
    // ========================================================================
    llama_backend_init();

    llama_model_params model_params = llama_model_default_params();
    model_params.n_gpu_layers = 0; // CPU only

    fprintf(stderr, "  Carregando modelo...\n");
    auto t_load = hrclock::now();
    llama_model * model = llama_model_load_from_file(model_path, model_params);
    double load_ms = ms_since(t_load);

    if (!model) {
        fprintf(stderr, "ERRO: Falha ao carregar modelo\n");
        llama_backend_free();
        return 1;
    }
    fprintf(stderr, "  Modelo carregado em %.1f ms\n\n", load_ms);

    // ========================================================================
    // FASE 2b: Relatório de Fingerprint
    // ========================================================================
    fprintf(stderr, "━━━ FASE 2: Análise de Fingerprint Multi-Resolução ━━━\n");
    llmacpp2_plugin_print_fingerprint_report();

    // Tokeniza prompt
    const llama_vocab * vocab = llama_model_get_vocab(model);
    std::vector<llama_token> tokens(strlen(prompt) + 16);
    int n_tokens = llama_tokenize(vocab, prompt, strlen(prompt),
                                   tokens.data(), tokens.size(), true, true);
    if (n_tokens < 0) {
        fprintf(stderr, "ERRO: Falha ao tokenizar\n");
        llama_model_free(model);
        llama_backend_free();
        return 1;
    }
    tokens.resize(n_tokens);
    fprintf(stderr, "  Prompt: %d tokens\n\n", n_tokens);

    // ========================================================================
    // FASE 3: Benchmark BASELINE (cache desabilitado)
    // ========================================================================
    fprintf(stderr, "━━━ FASE 3: Benchmark BASELINE (sem cache) ━━━\n\n");

    llmacpp2_plugin_set_cache_enabled(false);

    std::vector<BenchResult> baseline_results;

    for (int r = 0; r < n_repeat; r++) {
        // Cria contexto novo para cada repetição
        llama_context_params ctx_params = llama_context_default_params();
        ctx_params.n_ctx     = 512;
        ctx_params.n_batch   = 512;
        ctx_params.n_threads = 4;
        ctx_params.n_threads_batch = 4;

        llama_context * ctx = llama_init_from_model(model, ctx_params);
        if (!ctx) {
            fprintf(stderr, "  ERRO: Falha ao criar contexto\n");
            break;
        }

        fprintf(stderr, "  Run %d/%d (baseline): ", r+1, n_repeat);

        llmacpp2_plugin_reset_stats();
        auto result = run_inference(ctx, vocab, tokens, n_gen);
        baseline_results.push_back(result);

        fprintf(stderr, "prompt %.0fms (%.1f t/s) | gen %d tok %.0fms (%.1f t/s)\n",
                result.prompt_ms, result.prompt_tps,
                result.n_gen, result.gen_ms, result.gen_tps);

        llama_free(ctx);
    }

    fprintf(stderr, "\n");

    // ========================================================================
    // FASE 4: Benchmark PLUGIN (cache habilitado)
    // ========================================================================
    fprintf(stderr, "━━━ FASE 4: Benchmark PLUGIN (com cache) ━━━\n\n");

    llmacpp2_plugin_set_cache_enabled(true);

    std::vector<BenchResult> plugin_results;

    for (int r = 0; r < n_repeat; r++) {
        llama_context_params ctx_params = llama_context_default_params();
        ctx_params.n_ctx     = 512;
        ctx_params.n_batch   = 512;
        ctx_params.n_threads = 4;
        ctx_params.n_threads_batch = 4;

        llama_context * ctx = llama_init_from_model(model, ctx_params);
        if (!ctx) {
            fprintf(stderr, "  ERRO: Falha ao criar contexto\n");
            break;
        }

        fprintf(stderr, "  Run %d/%d (plugin):   ", r+1, n_repeat);

        llmacpp2_plugin_reset_stats();
        auto result = run_inference(ctx, vocab, tokens, n_gen);
        plugin_results.push_back(result);

        fprintf(stderr, "prompt %.0fms (%.1f t/s) | gen %d tok %.0fms (%.1f t/s) | overhead %.1fms\n",
                result.prompt_ms, result.prompt_tps,
                result.n_gen, result.gen_ms, result.gen_tps,
                result.overhead_ms);

        llama_free(ctx);
    }

    // ========================================================================
    // FASE 5: Relatório Plugin (última execução)
    // ========================================================================
    fprintf(stderr, "\n━━━ FASE 5: Relatório do Plugin (última execução) ━━━\n");
    llmacpp2_plugin_print_report();

    // ========================================================================
    // FASE 6: Comparação Final
    // ========================================================================
    fprintf(stderr, "━━━ FASE 6: Comparação Final ━━━\n\n");

    auto avg = [](const std::vector<BenchResult> & v,
                  double BenchResult::*field) -> double {
        if (v.empty()) return 0;
        double sum = 0;
        for (const auto & r : v) sum += r.*field;
        return sum / v.size();
    };

    double bl_prompt = avg(baseline_results, &BenchResult::prompt_ms);
    double bl_gen    = avg(baseline_results, &BenchResult::gen_ms);
    double bl_total  = avg(baseline_results, &BenchResult::total_ms);
    double bl_ptps   = avg(baseline_results, &BenchResult::prompt_tps);
    double bl_gtps   = avg(baseline_results, &BenchResult::gen_tps);

    double pl_prompt = avg(plugin_results, &BenchResult::prompt_ms);
    double pl_gen    = avg(plugin_results, &BenchResult::gen_ms);
    double pl_total  = avg(plugin_results, &BenchResult::total_ms);
    double pl_ptps   = avg(plugin_results, &BenchResult::prompt_tps);
    double pl_gtps   = avg(plugin_results, &BenchResult::gen_tps);
    double pl_overhead = avg(plugin_results, &BenchResult::overhead_ms);

    double diff_prompt = bl_prompt > 0 ? ((pl_prompt - bl_prompt) / bl_prompt * 100.0) : 0;
    double diff_gen    = bl_gen    > 0 ? ((pl_gen    - bl_gen)    / bl_gen    * 100.0) : 0;
    double diff_total  = bl_total  > 0 ? ((pl_total  - bl_total)  / bl_total  * 100.0) : 0;

    fprintf(stderr, "╔══════════════════════════════════════════════════════════════╗\n");
    fprintf(stderr, "║              Resultado Comparativo (%d runs)                ║\n", n_repeat);
    fprintf(stderr, "╠══════════════════════════════════════════════════════════════╣\n");
    fprintf(stderr, "║                     BASELINE        PLUGIN       DIFF       ║\n");
    fprintf(stderr, "║  Prompt (ms):   %10.1f     %10.1f     %+6.1f%%     ║\n",
            bl_prompt, pl_prompt, diff_prompt);
    fprintf(stderr, "║  Geração (ms):  %10.1f     %10.1f     %+6.1f%%     ║\n",
            bl_gen, pl_gen, diff_gen);
    fprintf(stderr, "║  Total (ms):    %10.1f     %10.1f     %+6.1f%%     ║\n",
            bl_total, pl_total, diff_total);
    fprintf(stderr, "║                                                             ║\n");
    fprintf(stderr, "║  Prompt t/s:    %10.1f     %10.1f                    ║\n",
            bl_ptps, pl_ptps);
    fprintf(stderr, "║  Gen t/s:       %10.1f     %10.1f                    ║\n",
            bl_gtps, pl_gtps);
    fprintf(stderr, "║                                                             ║\n");
    fprintf(stderr, "║  Plugin overhead (cache lookup+store): %8.1f ms            ║\n",
            pl_overhead);
    fprintf(stderr, "║  Overhead / Total: %6.2f%%                                   ║\n",
            pl_total > 0 ? (pl_overhead / pl_total * 100.0) : 0.0);
    fprintf(stderr, "╚══════════════════════════════════════════════════════════════╝\n\n");

    // Interpretação
    if (diff_total > 5.0) {
        fprintf(stderr, "  → Plugin MAIS LENTO que baseline (%.1f%% overhead)\n", diff_total);
        fprintf(stderr, "    O overhead do cache não compensou. Considerar:\n");
        fprintf(stderr, "    - Cache maior para reduzir evictions\n");
        fprintf(stderr, "    - Hash mais rápido para lookup\n");
        fprintf(stderr, "    - Só cachear operações grandes\n");
    } else if (diff_total < -5.0) {
        fprintf(stderr, "  → Plugin MAIS RÁPIDO que baseline (%.1f%% ganho)\n", -diff_total);
        fprintf(stderr, "    O cache está funcionando e compensando!\n");
    } else {
        fprintf(stderr, "  → Diferença dentro da margem de erro (%.1f%%)\n", diff_total);
        fprintf(stderr, "    O overhead do plugin é mínimo — boa base para otimização.\n");
    }

    fprintf(stderr, "\n");

    // Cleanup
    llama_model_free(model);
    llama_backend_free();

    fprintf(stderr, "═══════════════════════════════════════════════════════\n");
    fprintf(stderr, "  Benchmark Concluído!\n");
    fprintf(stderr, "═══════════════════════════════════════════════════════\n");

    return 0;
}

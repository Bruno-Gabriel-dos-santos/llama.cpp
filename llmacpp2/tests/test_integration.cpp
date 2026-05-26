/**
 * LLMaCPP2 - Teste de Integração
 *
 * Testa a integração do plugin llmacpp2 com llama.cpp:
 * 1. Inicializa o plugin (cache + dedup)
 * 2. Carrega um modelo Q8_0 (análise de dedup automática)
 * 3. Roda inferência (cache intercepta MUL_MAT)
 * 4. Imprime relatórios de cache hits e dedup
 *
 * Compilação:
 *   cd /home/bruno/llama.cpp/build
 *   cmake .. -DGGML_LLMACPP2=ON
 *   cmake --build . -j$(nproc)
 *
 * Uso:
 *   ./bin/test_llmacpp2_integration <model.gguf> [prompt]
 */

#include "llama.h"
#include "common.h"
#include "llmacpp2_plugin.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static void print_usage(const char * prog) {
    fprintf(stderr, "Uso: %s <model.gguf> [prompt]\n", prog);
    fprintf(stderr, "\n");
    fprintf(stderr, "Testa a integração do LLMaCPP2 com llama.cpp.\n");
    fprintf(stderr, "\n");
    fprintf(stderr, "Opções:\n");
    fprintf(stderr, "  model.gguf  Caminho para o modelo Q8_0\n");
    fprintf(stderr, "  prompt      Prompt de teste (default: 'Hello')\n");
}

int main(int argc, char ** argv) {
    if (argc < 2) {
        print_usage(argv[0]);
        return 1;
    }

    const char * model_path = argv[1];
    const char * prompt = argc > 2 ? argv[2] : "Hello, how are you?";

    fprintf(stderr, "═══════════════════════════════════════════════════════\n");
    fprintf(stderr, "  LLMaCPP2 Integration Test v2.0.0\n");
    fprintf(stderr, "═══════════════════════════════════════════════════════\n");
    fprintf(stderr, "  Modelo: %s\n", model_path);
    fprintf(stderr, "  Prompt: %s\n", prompt);
    fprintf(stderr, "═══════════════════════════════════════════════════════\n\n");

    // ========================================================================
    // FASE 1: Inicializar o plugin ANTES de carregar o modelo
    // ========================================================================
    fprintf(stderr, "[FASE 1] Inicializando plugin LLMaCPP2...\n");

    llmacpp2_plugin_init(
        /*cache_max_memory_mb=*/    64,    // 64MB para ser seguro em 16GB RAM
        /*cache_max_entries=*/      100000,
        /*enable_dedup_analysis=*/  true,
        /*verbose=*/                false
    );

    fprintf(stderr, "[FASE 1] Plugin inicializado.\n\n");

    // ========================================================================
    // FASE 2: Carregar o modelo (dedup analysis acontece automaticamente)
    // ========================================================================
    fprintf(stderr, "[FASE 2] Carregando modelo...\n");

    llama_backend_init();

    llama_model_params model_params = llama_model_default_params();
    model_params.n_gpu_layers = 0;  // CPU only para teste

    llama_model * model = llama_model_load_from_file(model_path, model_params);
    if (!model) {
        fprintf(stderr, "ERRO: Falha ao carregar modelo: %s\n", model_path);
        llama_backend_free();
        return 1;
    }

    fprintf(stderr, "[FASE 2] Modelo carregado com sucesso!\n\n");

    // ========================================================================
    // FASE 3: Criar contexto e tokenizar
    // ========================================================================
    fprintf(stderr, "[FASE 3] Criando contexto de inferência...\n");

    llama_context_params ctx_params = llama_context_default_params();
    ctx_params.n_ctx    = 512;
    ctx_params.n_batch  = 512;
    ctx_params.n_threads = 4;
    ctx_params.n_threads_batch = 4;

    llama_context * ctx = llama_init_from_model(model, ctx_params);
    if (!ctx) {
        fprintf(stderr, "ERRO: Falha ao criar contexto\n");
        llama_model_free(model);
        llama_backend_free();
        return 1;
    }

    // Tokeniza o prompt
    const llama_vocab * vocab = llama_model_get_vocab(model);
    std::vector<llama_token> tokens(strlen(prompt) + 16);
    int n_tokens = llama_tokenize(vocab, prompt, strlen(prompt),
                                   tokens.data(), tokens.size(), true, true);
    if (n_tokens < 0) {
        fprintf(stderr, "ERRO: Falha ao tokenizar prompt\n");
        llama_free(ctx);
        llama_model_free(model);
        llama_backend_free();
        return 1;
    }
    tokens.resize(n_tokens);

    fprintf(stderr, "[FASE 3] Prompt tokenizado: %d tokens\n\n", n_tokens);

    // ========================================================================
    // FASE 4: Rodar inferência (prompt processing)
    // ========================================================================
    fprintf(stderr, "[FASE 4] Executando inferência (prompt processing)...\n");
    fprintf(stderr, "  O plugin interceptará operações MUL_MAT Q8_0...\n\n");

    // Reset stats para medir apenas a inferência
    llmacpp2_plugin_reset_stats();

    // Cria batch com os tokens do prompt
    llama_batch batch = llama_batch_init(tokens.size(), 0, 1);
    for (int i = 0; i < n_tokens; i++) {
        common_batch_add(batch, tokens[i], i, { 0 }, i == n_tokens - 1);
    }

    // Decode (prompt processing)
    int ret = llama_decode(ctx, batch);
    if (ret != 0) {
        fprintf(stderr, "ERRO: llama_decode falhou com código %d\n", ret);
        llama_batch_free(batch);
        llama_free(ctx);
        llama_model_free(model);
        llama_backend_free();
        return 1;
    }

    fprintf(stderr, "[FASE 4] Prompt processing concluído!\n\n");

    // ========================================================================
    // FASE 5: Gerar alguns tokens (para testar cache hits)
    // ========================================================================
    fprintf(stderr, "[FASE 5] Gerando tokens (testando cache hits)...\n");

    const int n_gen = 16;  // Gerar 16 tokens
    fprintf(stderr, "  Gerando %d tokens...\n", n_gen);
    fprintf(stderr, "  Output: ");

    int n_cur = n_tokens;

    for (int i = 0; i < n_gen; i++) {
        float * logits = llama_get_logits_ith(ctx, -1);
        if (!logits) {
            fprintf(stderr, "\n  ERRO: falha ao obter logits\n");
            break;
        }

        // Simple greedy sampling
        int n_vocab = llama_vocab_n_tokens(vocab);
        llama_token best_token = 0;
        float best_logit = logits[0];
        for (int t = 1; t < n_vocab; t++) {
            if (logits[t] > best_logit) {
                best_logit = logits[t];
                best_token = t;
            }
        }

        // Print token
        char buf[256];
        int len = llama_token_to_piece(vocab, best_token, buf, sizeof(buf), 0, true);
        if (len > 0) {
            buf[len] = '\0';
            fprintf(stderr, "%s", buf);
        }

        // Check end of sequence
        if (llama_vocab_is_eog(vocab, best_token)) {
            fprintf(stderr, " [EOS]");
            break;
        }

        // Prepare next batch
        common_batch_clear(batch);
        common_batch_add(batch, best_token, n_cur, { 0 }, true);
        n_cur++;

        ret = llama_decode(ctx, batch);
        if (ret != 0) {
            fprintf(stderr, "\n  ERRO: llama_decode falhou no token %d\n", i);
            break;
        }
    }

    fprintf(stderr, "\n\n");
    fprintf(stderr, "[FASE 5] Geração concluída!\n\n");

    // ========================================================================
    // FASE 6: Relatório Final
    // ========================================================================
    fprintf(stderr, "[FASE 6] Relatório de Integração:\n");
    llmacpp2_plugin_print_report();

    // ========================================================================
    // FASE 7: Rodar inferência NOVAMENTE para testar cache hits
    // ========================================================================
    fprintf(stderr, "[FASE 7] Re-executando prompt processing (testando cache reutilização)...\n");

    // Reseta o contexto (limpa KV cache)
    llama_memory_clear(llama_get_memory(ctx), true);
    llmacpp2_plugin_reset_stats();

    // Re-processa o mesmo prompt
    common_batch_clear(batch);
    for (int i = 0; i < n_tokens; i++) {
        common_batch_add(batch, tokens[i], i, { 0 }, i == n_tokens - 1);
    }

    ret = llama_decode(ctx, batch);
    if (ret != 0) {
        fprintf(stderr, "  ERRO: segundo llama_decode falhou\n");
    } else {
        fprintf(stderr, "[FASE 7] Segundo prompt processing concluído!\n\n");
        fprintf(stderr, "[FASE 7] Relatório (deve mostrar mais cache hits):\n");
        llmacpp2_plugin_print_report();
    }

    // Cleanup
    llama_batch_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();

    fprintf(stderr, "═══════════════════════════════════════════════════════\n");
    fprintf(stderr, "  Teste de Integração Concluído!\n");
    fprintf(stderr, "═══════════════════════════════════════════════════════\n");

    return 0;
}

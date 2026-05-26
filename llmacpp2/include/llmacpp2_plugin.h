#pragma once

/**
 * LLMaCPP2 - Plugin de Integração com ggml-cpu
 *
 * Registra-se como extra_buffer_type no backend CPU do ggml,
 * interceptando operações MUL_MAT para implementar:
 *
 * 1. Cache de resultados (PreComputeCache) - evita recomputação
 * 2. Análise de deduplicação (DedupBlockMap) - analisa tensores carregados
 *
 * Usa o mecanismo de plugin nativo do ggml (extra_buffer_type + tensor_traits)
 * para "enganar" o llama.cpp - o programa pensa que executou a função dele,
 * mas na verdade recebeu o resultado do cache.
 */

#include "ggml-backend.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * Retorna o buffer type do plugin llmacpp2.
 * Usado para registrar o plugin no sistema de extras do ggml-cpu.
 */
ggml_backend_buffer_type_t ggml_backend_llmacpp2_buffer_type(void);

/**
 * Inicializa o plugin com configurações.
 * Deve ser chamado ANTES de carregar o modelo.
 *
 * @param cache_max_memory_mb  Memória máxima para cache em MB (0 = desabilitado)
 * @param cache_max_entries    Número máximo de entradas no cache
 * @param enable_dedup_analysis  Se true, analisa deduplicação dos tensores
 * @param verbose              Se true, imprime logs detalhados
 */
void llmacpp2_plugin_init(
    size_t cache_max_memory_mb,
    size_t cache_max_entries,
    bool   enable_dedup_analysis,
    bool   verbose
);

/**
 * Imprime relatório do plugin (cache stats + dedup analysis).
 */
void llmacpp2_plugin_print_report(void);

/**
 * Reseta estatísticas do cache.
 */
void llmacpp2_plugin_reset_stats(void);

/**
 * Desabilita/habilita o cache em runtime.
 */
void llmacpp2_plugin_set_cache_enabled(bool enabled);

/**
 * Processa um tensor para análise de deduplicação.
 * Chamado automaticamente durante load_all_data se enable_dedup_analysis=true.
 *
 * @param name       Nome do tensor
 * @param data       Dados do tensor
 * @param data_size  Tamanho em bytes
 * @param ggml_type  Tipo ggml do tensor
 */
void llmacpp2_plugin_analyze_tensor(
    const char * name,
    const void * data,
    size_t data_size,
    int ggml_type
);

/**
 * Imprime relatório de deduplicação após análise.
 */
void llmacpp2_plugin_print_dedup_report(void);

/**
 * Habilita análise de fingerprint multi-resolução durante loading.
 * Quando habilitada, os primeiros max_tensors tensores Q8_0 grandes
 * são analisados em 8 resoluções diferentes (2 a 34 bytes).
 *
 * @param enabled       Se true, habilita a análise
 * @param max_tensors   Número máximo de tensores a analisar (0 = todos)
 */
void llmacpp2_plugin_enable_fingerprint_analysis(bool enabled, int max_tensors);

/**
 * Imprime relatório da análise de fingerprint multi-resolução.
 * Mostra dedup ratio em cada resolução para cada tensor analisado.
 */
void llmacpp2_plugin_print_fingerprint_report(void);

/**
 * Retorna overhead total do plugin em milissegundos.
 * Mede o tempo gasto em cache lookup + store (thread 0 apenas).
 */
double llmacpp2_plugin_get_overhead_ms(void);

/**
 * Verifica se o plugin está inicializado.
 */
bool llmacpp2_plugin_is_initialized(void);

#ifdef __cplusplus
}
#endif

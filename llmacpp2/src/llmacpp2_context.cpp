/**
 * LLMaCPP2 - Implementação do Context
 */

#include "llmacpp2.h"

#include <cstdio>

namespace llmacpp2 {

Context::Context(const Config & config)
    : config_(config)
    , dedup_map_(config.dedup_block_size)
    , cache_(config.cache_max_memory, config.cache_max_entries, config.cache_n_shards)
{
    cache_.set_enabled(config.cache_enabled);
}

Context::~Context() = default;

void Context::print_full_report() const {
    printf("\n╔══════════════════════════════════════════╗\n");
    printf("║   LLMaCPP2 v%s - Relatório Completo    ║\n", VERSION_STRING);
    printf("╚══════════════════════════════════════════╝\n\n");

    printf("Configuração:\n");
    printf("  Dedup:    %s (block_size=%zu)\n",
           config_.dedup_enabled ? "ON" : "OFF", config_.dedup_block_size);
    printf("  Cache:    %s (max_mem=%.0f MB, max_entries=%zu)\n",
           config_.cache_enabled ? "ON" : "OFF",
           config_.cache_max_memory / (1024.0 * 1024.0),
           config_.cache_max_entries);
    printf("\n");

    dedup_map_.print_report();
    printf("\n");
    cache_.print_report();
    printf("\n");
}

} // namespace llmacpp2

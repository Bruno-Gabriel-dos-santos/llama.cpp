#pragma once

/**
 * LLMaCPP2 - Header Principal Unificado
 *
 * Inclui todos os componentes do sistema de otimização:
 * - DedupBlockMap: deduplicação de blocos de pesos
 * - PreComputeCache: cache de resultados pré-processados
 */

#include "dedup_block_map.h"
#include "precompute_cache.h"

namespace llmacpp2 {

// Versão do sistema
static constexpr int VERSION_MAJOR = 2;
static constexpr int VERSION_MINOR = 0;
static constexpr int VERSION_PATCH = 0;
static constexpr const char * VERSION_STRING = "2.0.0";

/**
 * Configuração global do LLMaCPP2
 */
struct Config {
    // Deduplicação
    bool   dedup_enabled    = true;
    size_t dedup_block_size = DEFAULT_BLOCK_SIZE;

    // Cache
    bool   cache_enabled     = true;
    size_t cache_max_memory  = 512ULL * 1024 * 1024;  // 512 MB
    size_t cache_max_entries = 1000000;
    size_t cache_n_shards    = 16;

    // Logging
    bool   verbose = false;
};

/**
 * Contexto principal do LLMaCPP2
 * Mantém a deduplicação e cache para um modelo carregado.
 */
class Context {
public:
    explicit Context(const Config & config = Config{});
    ~Context();

    // Acesso aos componentes
    DedupBlockMap & dedup_map()       { return dedup_map_; }
    PreComputeCache & cache()         { return cache_; }

    const DedupBlockMap & dedup_map() const { return dedup_map_; }
    const PreComputeCache & cache()   const { return cache_; }

    const Config & config() const     { return config_; }

    // Imprime relatório completo
    void print_full_report() const;

private:
    Config          config_;
    DedupBlockMap   dedup_map_;
    PreComputeCache cache_;
};

} // namespace llmacpp2

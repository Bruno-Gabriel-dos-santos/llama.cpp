#pragma once

/**
 * LLMaCPP2 - PreCompute Cache
 *
 * Sistema de cache de resultados pré-processados para acelerar inferência.
 * Funciona como tabela chave→resultado onde:
 *   - Chave = (endereço_bloco_peso, hash_input)
 *   - Valor = resultado da computação
 *
 * Implementa LRU eviction para limitar uso de memória.
 */

#include <cstddef>
#include <cstdint>
#include <unordered_map>
#include <list>
#include <vector>
#include <memory>
#include <mutex>
#include <string>
#include <atomic>

namespace llmacpp2 {

// Estatísticas do cache (versão retornável, sem atomics)
struct CacheStats {
    uint64_t hits{0};
    uint64_t misses{0};
    uint64_t evictions{0};
    uint64_t insertions{0};
    size_t current_entries{0};
    size_t current_memory{0};
    size_t max_entries{0};
    size_t max_memory{0};

    double hit_rate() const {
        uint64_t total = hits + misses;
        return total > 0 ? (double)hits / total : 0.0;
    }

    std::string summary() const;
};

// Contadores internos thread-safe
struct CacheCounters {
    std::atomic<uint64_t> hits{0};
    std::atomic<uint64_t> misses{0};
    std::atomic<uint64_t> evictions{0};
    std::atomic<uint64_t> insertions{0};
};

// Chave de cache composta
struct CacheKey {
    uintptr_t weight_addr;    // Endereço do bloco de pesos (ou ponteiro)
    uint64_t  input_hash;     // Hash do input (tokens / ativações)
    uint32_t  op_type;        // Tipo de operação (mat_mul, attention, etc.)

    bool operator==(const CacheKey & other) const {
        return weight_addr == other.weight_addr &&
               input_hash  == other.input_hash  &&
               op_type     == other.op_type;
    }
};

// Hash para CacheKey
struct CacheKeyHash {
    size_t operator()(const CacheKey & key) const {
        // Combina os 3 campos com mixing
        size_t h = std::hash<uintptr_t>{}(key.weight_addr);
        h ^= std::hash<uint64_t>{}(key.input_hash) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        h ^= std::hash<uint32_t>{}(key.op_type)    + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        return h;
    }
};

// Entrada no cache — armazena o resultado computado
struct CacheEntry {
    std::unique_ptr<uint8_t[]> data;    // Dados do resultado
    size_t size;                         // Tamanho em bytes
    int    ggml_type;                    // Tipo do resultado
    std::vector<int64_t> shape;          // Shape do resultado [ne0, ne1, ne2, ne3]
};

// Tipos de operação que podem ser cachadas
enum CacheOpType : uint32_t {
    OP_MAT_MUL          = 0,
    OP_MAT_MUL_TRANSPOSED = 1,
    OP_ATTENTION         = 2,
    OP_FFN_GATE          = 3,
    OP_FFN_UP            = 4,
    OP_FFN_DOWN          = 5,
    OP_NORM              = 6,
    OP_ROPE              = 7,
    OP_CUSTOM            = 255,
};

/**
 * Cache LRU de resultados pré-computados.
 *
 * Thread-safe com granularidade por shard (sharded hash map).
 */
class PreComputeCache {
public:
    /**
     * @param max_memory_bytes  Limite de memória para o cache (default: 512MB)
     * @param max_entries       Limite de entradas (default: 1M)
     * @param n_shards          Número de shards para concorrência (default: 16)
     */
    explicit PreComputeCache(
        size_t max_memory_bytes = 512ULL * 1024 * 1024,
        size_t max_entries = 1000000,
        size_t n_shards = 16
    );

    ~PreComputeCache();

    // Não copiável
    PreComputeCache(const PreComputeCache &) = delete;
    PreComputeCache & operator=(const PreComputeCache &) = delete;

    /**
     * Busca um resultado no cache.
     *
     * @param key          Chave de busca
     * @param out_data     Se hit, ponteiro para os dados (válido até próximo eviction)
     * @param out_size     Se hit, tamanho dos dados
     * @return true se encontrou (cache hit)
     */
    bool lookup(const CacheKey & key, const void ** out_data, size_t * out_size);

    /**
     * Armazena um resultado no cache.
     *
     * @param key    Chave
     * @param data   Dados do resultado
     * @param size   Tamanho em bytes
     * @param type   Tipo ggml do resultado
     * @param shape  Shape do resultado
     */
    void store(const CacheKey & key,
               const void * data,
               size_t size,
               int ggml_type = 0,
               const std::vector<int64_t> & shape = {});

    /**
     * Cria uma chave de cache a partir de ponteiro de peso e dados de input.
     *
     * @param weight_data  Ponteiro para dados do peso
     * @param input_data   Ponteiro para dados de input
     * @param input_size   Tamanho do input em bytes
     * @param op_type      Tipo de operação
     * @return CacheKey pronta para lookup/store
     */
    static CacheKey make_key(const void * weight_data,
                              const void * input_data,
                              size_t input_size,
                              CacheOpType op_type);

    // Limpa todo o cache
    void clear();

    // Obtém estatísticas
    CacheStats get_stats() const;

    // Imprime relatório
    void print_report() const;

    // Configura limites
    void set_max_memory(size_t bytes);
    void set_max_entries(size_t n);

    // Habilita/desabilita
    void set_enabled(bool enabled) { enabled_ = enabled; }
    bool is_enabled() const { return enabled_; }

private:
    // Shard individual com seu próprio mutex e LRU
    struct Shard {
        using LRUList = std::list<CacheKey>;
        using MapType = std::unordered_map<CacheKey, std::pair<CacheEntry, LRUList::iterator>, CacheKeyHash>;

        std::mutex mutex;
        MapType    map;
        LRUList    lru_list;
        size_t     memory_used = 0;
    };

    std::vector<std::unique_ptr<Shard>> shards_;
    size_t n_shards_;
    size_t max_memory_;
    size_t max_entries_;
    bool   enabled_ = true;

    CacheCounters counters_;

    // Determina o shard para uma chave
    size_t get_shard_idx(const CacheKey & key) const {
        return CacheKeyHash{}(key) % n_shards_;
    }

    // Evicta entradas LRU de um shard
    void evict_lru(Shard & shard, size_t needed_bytes);

    // Hash de input usando XXH3
    static uint64_t hash_input(const void * data, size_t size);
};

} // namespace llmacpp2

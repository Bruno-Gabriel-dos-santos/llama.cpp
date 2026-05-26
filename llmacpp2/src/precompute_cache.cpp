/**
 * LLMaCPP2 - Implementação do PreCompute Cache
 *
 * Cache LRU sharded de resultados pré-computados.
 * Chave = (endereço_peso, hash_input, tipo_operação)
 * Valor = resultado computado (buffer de bytes)
 */

#include "precompute_cache.h"

#include <cstring>
#include <cstdio>
#include <cassert>
#include <algorithm>
#include <numeric>

namespace {

// FNV-1a 64-bit hash (mesma do dedup_block_map)
static uint64_t fnv1a_64(const void * data, size_t size) {
    const uint8_t * ptr = static_cast<const uint8_t *>(data);
    uint64_t hash = 0xcbf29ce484222325ULL;
    for (size_t i = 0; i < size; i++) {
        hash ^= ptr[i];
        hash *= 0x100000001b3ULL;
    }
    return hash;
}

static uint64_t mix_hash(uint64_t h) {
    h ^= h >> 33;
    h *= 0xff51afd7ed558ccdULL;
    h ^= h >> 33;
    h *= 0xc4ceb9fe1a85ec53ULL;
    h ^= h >> 33;
    return h;
}

} // namespace anônimo

namespace llmacpp2 {

// --- CacheStats ---

std::string CacheStats::summary() const {
    char buf[512];
    snprintf(buf, sizeof(buf),
        "=== Cache Stats ===\n"
        "Hits:       %llu\n"
        "Misses:     %llu\n"
        "Hit rate:   %.1f%%\n"
        "Evictions:  %llu\n"
        "Insertions: %llu\n"
        "Entries:    %zu / %zu\n"
        "Memory:     %.2f MB / %.2f MB\n",
        (unsigned long long)hits,
        (unsigned long long)misses,
        hit_rate() * 100.0,
        (unsigned long long)evictions,
        (unsigned long long)insertions,
        current_entries, max_entries,
        current_memory / (1024.0 * 1024.0),
        max_memory / (1024.0 * 1024.0)
    );
    return std::string(buf);
}

// --- PreComputeCache ---

PreComputeCache::PreComputeCache(
    size_t max_memory_bytes,
    size_t max_entries,
    size_t n_shards)
    : n_shards_(n_shards)
    , max_memory_(max_memory_bytes)
    , max_entries_(max_entries)
{
    assert(n_shards > 0);
    shards_.resize(n_shards);
    for (size_t i = 0; i < n_shards; i++) {
        shards_[i] = std::make_unique<Shard>();
    }
    // counters_ são inicializados com zero por padrão
}

PreComputeCache::~PreComputeCache() {
    clear();
}

uint64_t PreComputeCache::hash_input(const void * data, size_t size) {
    return mix_hash(fnv1a_64(data, size));
}

CacheKey PreComputeCache::make_key(
    const void * weight_data,
    const void * input_data,
    size_t input_size,
    CacheOpType op_type)
{
    CacheKey key;
    key.weight_addr = reinterpret_cast<uintptr_t>(weight_data);
    key.input_hash  = hash_input(input_data, input_size);
    key.op_type     = static_cast<uint32_t>(op_type);
    return key;
}

bool PreComputeCache::lookup(
    const CacheKey & key,
    const void ** out_data,
    size_t * out_size)
{
    if (!enabled_) {
        counters_.misses++;
        return false;
    }

    size_t shard_idx = get_shard_idx(key);
    auto & shard = *shards_[shard_idx];

    std::lock_guard<std::mutex> lock(shard.mutex);

    auto it = shard.map.find(key);
    if (it == shard.map.end()) {
        counters_.misses++;
        return false;
    }

    // Cache hit — move para o início da LRU list (mais recente)
    shard.lru_list.splice(shard.lru_list.begin(), shard.lru_list, it->second.second);

    *out_data = it->second.first.data.get();
    *out_size = it->second.first.size;

    counters_.hits++;
    return true;
}

void PreComputeCache::store(
    const CacheKey & key,
    const void * data,
    size_t size,
    int ggml_type,
    const std::vector<int64_t> & shape)
{
    if (!enabled_) return;

    size_t shard_idx = get_shard_idx(key);
    auto & shard = *shards_[shard_idx];

    std::lock_guard<std::mutex> lock(shard.mutex);

    // Se já existe, atualiza
    auto it = shard.map.find(key);
    if (it != shard.map.end()) {
        shard.memory_used -= it->second.first.size;
        shard.lru_list.erase(it->second.second);
        shard.map.erase(it);
    }

    // Verifica se precisa evictar
    size_t per_shard_max_memory  = max_memory_ / n_shards_;
    size_t per_shard_max_entries = max_entries_ / n_shards_;

    if (shard.memory_used + size > per_shard_max_memory ||
        shard.map.size() >= per_shard_max_entries) {
        evict_lru(shard, size);
    }

    // Cria entrada
    CacheEntry entry;
    entry.data = std::make_unique<uint8_t[]>(size);
    std::memcpy(entry.data.get(), data, size);
    entry.size      = size;
    entry.ggml_type = ggml_type;
    entry.shape     = shape;

    // Insere na LRU list (frente = mais recente)
    shard.lru_list.push_front(key);
    auto lru_it = shard.lru_list.begin();

    shard.map[key] = {std::move(entry), lru_it};
    shard.memory_used += size;

    counters_.insertions++;
}

void PreComputeCache::evict_lru(Shard & shard, size_t needed_bytes) {
    size_t per_shard_max_memory  = max_memory_ / n_shards_;
    size_t per_shard_max_entries = max_entries_ / n_shards_;

    while (!shard.lru_list.empty() &&
           (shard.memory_used + needed_bytes > per_shard_max_memory ||
            shard.map.size() >= per_shard_max_entries)) {

        // Remove o último (menos recente)
        auto last_key = shard.lru_list.back();
        shard.lru_list.pop_back();

        auto it = shard.map.find(last_key);
        if (it != shard.map.end()) {
            shard.memory_used -= it->second.first.size;
            shard.map.erase(it);
            counters_.evictions++;
        }
    }
}

void PreComputeCache::clear() {
    for (auto & shard : shards_) {
        std::lock_guard<std::mutex> lock(shard->mutex);
        shard->map.clear();
        shard->lru_list.clear();
        shard->memory_used = 0;
    }
    // counters are not reset on clear, only entries
}

CacheStats PreComputeCache::get_stats() const {
    CacheStats result;
    result.hits       = counters_.hits.load();
    result.misses     = counters_.misses.load();
    result.evictions  = counters_.evictions.load();
    result.insertions = counters_.insertions.load();
    result.max_memory  = max_memory_;
    result.max_entries = max_entries_;

    for (const auto & shard : shards_) {
        result.current_entries += shard->map.size();
        result.current_memory  += shard->memory_used;
    }

    return result;
}

void PreComputeCache::print_report() const {
    auto s = get_stats();
    printf("%s", s.summary().c_str());
}

void PreComputeCache::set_max_memory(size_t bytes) {
    max_memory_ = bytes;
}

void PreComputeCache::set_max_entries(size_t n) {
    max_entries_ = n;
}

} // namespace llmacpp2

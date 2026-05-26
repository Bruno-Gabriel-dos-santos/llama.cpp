/**
 * LLMaCPP2 - Implementação do DedupBlockMap
 *
 * Deduplicação de blocos de dados de tensores usando hashing XXH3.
 */

#include "dedup_block_map.h"

#include <cstring>
#include <cstdio>
#include <algorithm>
#include <cassert>

// Usamos uma implementação simples de hash se XXH3 não estiver disponível
// Em produção, linkaria com a lib xxhash que já está no llama.cpp
// Para agora, usamos FNV-1a de 64 bits como fallback rápido
namespace {

// FNV-1a 64-bit hash (rápido, boa distribuição, inline)
static uint64_t fnv1a_64(const void * data, size_t size) {
    const uint8_t * ptr = static_cast<const uint8_t *>(data);
    uint64_t hash = 0xcbf29ce484222325ULL; // FNV offset basis
    for (size_t i = 0; i < size; i++) {
        hash ^= ptr[i];
        hash *= 0x100000001b3ULL; // FNV prime
    }
    return hash;
}

// Hash mais robusto: combina FNV-1a com mixing adicional
// para reduzir colisões em dados de pesos quantizados
static uint64_t robust_hash(const void * data, size_t size) {
    uint64_t h = fnv1a_64(data, size);

    // Finalization mix (similar ao murmur3)
    h ^= h >> 33;
    h *= 0xff51afd7ed558ccdULL;
    h ^= h >> 33;
    h *= 0xc4ceb9fe1a85ec53ULL;
    h ^= h >> 33;

    return h;
}

} // namespace anônimo

namespace llmacpp2 {

// --- DedupStats ---

std::string DedupStats::summary() const {
    char buf[512];
    snprintf(buf, sizeof(buf),
        "=== Dedup Stats ===\n"
        "Total blocos:     %zu\n"
        "Blocos únicos:    %zu\n"
        "Blocos duplicados: %zu\n"
        "Tamanho original: %.2f MB\n"
        "Tamanho dedup:    %.2f MB\n"
        "Memória salva:    %.2f MB (%.1f%%)\n",
        total_blocks,
        unique_blocks,
        duplicated_blocks,
        original_size / (1024.0 * 1024.0),
        deduped_size / (1024.0 * 1024.0),
        memory_saved / (1024.0 * 1024.0),
        dedup_ratio() * 100.0
    );
    return std::string(buf);
}

// --- DedupTensor ---

void DedupTensor::copy_to(void * dst) const {
    uint8_t * out = static_cast<uint8_t *>(dst);
    size_t remaining = total_size;

    for (size_t i = 0; i < blocks.size(); i++) {
        size_t copy_size = blocks[i]->size;

        // Último bloco pode ser menor
        if (i == blocks.size() - 1 && last_block_actual_size > 0) {
            copy_size = last_block_actual_size;
        }

        copy_size = std::min(copy_size, remaining);
        std::memcpy(out, blocks[i]->data, copy_size);
        out += copy_size;
        remaining -= copy_size;
    }
}

void DedupTensor::read_range(void * dst, size_t offset, size_t length) const {
    uint8_t * out = static_cast<uint8_t *>(dst);
    size_t remaining = length;

    // Encontra o bloco inicial
    size_t block_idx = 0;
    size_t block_offset = 0;

    if (blocks.empty()) return;

    size_t block_size = blocks[0]->size;
    block_idx = offset / block_size;
    block_offset = offset % block_size;

    while (remaining > 0 && block_idx < blocks.size()) {
        size_t available = blocks[block_idx]->size - block_offset;

        // Último bloco pode ser menor
        if (block_idx == blocks.size() - 1 && last_block_actual_size > 0) {
            available = last_block_actual_size - block_offset;
        }

        size_t to_copy = std::min(available, remaining);
        std::memcpy(out, static_cast<uint8_t *>(blocks[block_idx]->data) + block_offset, to_copy);

        out += to_copy;
        remaining -= to_copy;
        block_idx++;
        block_offset = 0; // Depois do primeiro bloco, sempre começa do início
    }
}

// --- DedupBlockMap ---

DedupBlockMap::DedupBlockMap(size_t block_size)
    : block_size_(block_size)
    , stats_{}
{
    assert(block_size > 0);
}

DedupBlockMap::~DedupBlockMap() {
    clear();
}

DedupBlockMap::DedupBlockMap(DedupBlockMap && other) noexcept
    : block_size_(other.block_size_)
    , block_store_(std::move(other.block_store_))
    , block_refs_(std::move(other.block_refs_))
    , stats_(other.stats_)
{
}

DedupBlockMap & DedupBlockMap::operator=(DedupBlockMap && other) noexcept {
    if (this != &other) {
        clear();
        block_size_  = other.block_size_;
        block_store_ = std::move(other.block_store_);
        block_refs_  = std::move(other.block_refs_);
        stats_       = other.stats_;
    }
    return *this;
}

uint64_t DedupBlockMap::hash_block(const void * data, size_t size) {
    return robust_hash(data, size);
}

BlockRef * DedupBlockMap::register_block(const void * data, size_t size) {
    uint64_t h = hash_block(data, size);

    auto it = block_refs_.find(h);
    if (it != block_refs_.end()) {
        // Bloco já existe — verificação de colisão (comparação completa)
        if (std::memcmp(it->second.data, data, size) == 0) {
            // Realmente duplicado!
            it->second.ref_count++;
            stats_.duplicated_blocks++;
            return &it->second;
        }
        // Colisão de hash — dados diferentes, mesmo hash
        // Resolve com rehash: adiciona salt incremental
        for (uint32_t salt = 1; salt < 1000; salt++) {
            uint64_t h2 = h ^ (uint64_t(salt) * 0x9e3779b97f4a7c15ULL);
            auto it2 = block_refs_.find(h2);
            if (it2 == block_refs_.end()) {
                // Slot livre — usa este
                h = h2;
                break;
            }
            if (std::memcmp(it2->second.data, data, size) == 0) {
                it2->second.ref_count++;
                stats_.duplicated_blocks++;
                return &it2->second;
            }
        }
    }

    // Bloco novo — aloca memória
    auto block_data = std::make_unique<uint8_t[]>(size);
    std::memcpy(block_data.get(), data, size);

    BlockRef ref;
    ref.hash      = h;
    ref.data      = block_data.get();
    ref.size      = size;
    ref.ref_count = 1;

    block_store_[h] = std::move(block_data);
    block_refs_[h]  = ref;

    stats_.unique_blocks++;

    return &block_refs_[h];
}

DedupTensor DedupBlockMap::process_tensor(
    const std::string & name,
    const void * data,
    size_t data_size,
    int ggml_type)
{
    std::lock_guard<std::mutex> lock(mutex_);

    DedupTensor result;
    result.name       = name;
    result.total_size = data_size;
    result.ggml_type  = ggml_type;

    const uint8_t * ptr = static_cast<const uint8_t *>(data);
    size_t remaining = data_size;
    size_t offset = 0;

    while (remaining > 0) {
        size_t chunk_size = std::min(block_size_, remaining);

        BlockRef * ref = register_block(ptr + offset, chunk_size);
        result.blocks.push_back(ref);

        stats_.total_blocks++;
        stats_.original_size += chunk_size;

        offset    += chunk_size;
        remaining -= chunk_size;
    }

    // O último bloco pode ser menor que block_size_
    if (data_size % block_size_ != 0) {
        result.last_block_actual_size = data_size % block_size_;
    } else {
        result.last_block_actual_size = block_size_;
    }

    // Atualiza estatísticas de tamanho deduplicado
    stats_.deduped_size = stats_.unique_blocks * block_size_; // Aproximação
    stats_.memory_saved = stats_.original_size > stats_.deduped_size
                        ? stats_.original_size - stats_.deduped_size
                        : 0;

    return result;
}

std::vector<DedupTensor> DedupBlockMap::process_all_tensors(
    const std::vector<std::pair<std::string, std::pair<const void *, size_t>>> & tensors)
{
    std::vector<DedupTensor> results;
    results.reserve(tensors.size());

    for (const auto & t : tensors) {
        results.push_back(process_tensor(t.first, t.second.first, t.second.second, 0));
    }

    return results;
}

void DedupBlockMap::analyze_tensor(
    const std::string & name,
    const void * data,
    size_t data_size,
    int /* ggml_type */)
{
    std::lock_guard<std::mutex> lock(mutex_);

    const uint8_t * ptr = static_cast<const uint8_t *>(data);
    size_t remaining = data_size;
    size_t offset = 0;

    while (remaining > 0) {
        size_t chunk_size = std::min(block_size_, remaining);

        // Calcula hash SEM copiar dados
        uint64_t h = hash_block(ptr + offset, chunk_size);

        auto it = hash_counts_.find(h);
        if (it != hash_counts_.end()) {
            it->second++;
            stats_.duplicated_blocks++;
        } else {
            hash_counts_[h] = 1;
            stats_.unique_blocks++;
        }

        stats_.total_blocks++;
        stats_.original_size += chunk_size;

        offset    += chunk_size;
        remaining -= chunk_size;
    }

    // Atualiza estatísticas
    stats_.deduped_size = stats_.unique_blocks * block_size_;
    stats_.memory_saved = stats_.original_size > stats_.deduped_size
                        ? stats_.original_size - stats_.deduped_size
                        : 0;

    (void)name; // usado para logging futuro
}

// ========================================================================
// Fingerprint Multi-Resolução — Análise de Dedup Aproximado
// ========================================================================

void DedupBlockMap::generate_q8_0_fingerprint(
    const uint8_t * block, uint8_t * fp, size_t fp_size)
{
    // Q8_0: d (fp16, 2 bytes) em offset 0, qs[32] (int8) em offset 2
    const int8_t * qs = reinterpret_cast<const int8_t *>(block + 2);

    switch (fp_size) {
        case 2:
            // Só escala d — agrupa blocos com magnitude similar
            fp[0] = block[0]; fp[1] = block[1];
            break;

        case 3: {
            // d_high(1) + média das duas metades de qs
            fp[0] = block[1]; // byte alto de d (bits mais significativos)
            int s1 = 0, s2 = 0;
            for (int i = 0; i < 16; i++) { s1 += qs[i]; s2 += qs[16+i]; }
            fp[1] = static_cast<uint8_t>(static_cast<int8_t>(s1 / 16));
            fp[2] = static_cast<uint8_t>(static_cast<int8_t>(s2 / 16));
            break;
        }

        case 4: {
            // d(2) + média das duas metades
            fp[0] = block[0]; fp[1] = block[1];
            int s1 = 0, s2 = 0;
            for (int i = 0; i < 16; i++) { s1 += qs[i]; s2 += qs[16+i]; }
            fp[2] = static_cast<uint8_t>(static_cast<int8_t>(s1 / 16));
            fp[3] = static_cast<uint8_t>(static_cast<int8_t>(s2 / 16));
            break;
        }

        case 6: {
            // d(2) + média de 4 grupos de 8 qs
            fp[0] = block[0]; fp[1] = block[1];
            for (int g = 0; g < 4; g++) {
                int sum = 0;
                for (int i = 0; i < 8; i++) sum += qs[g*8 + i];
                fp[2+g] = static_cast<uint8_t>(static_cast<int8_t>(sum / 8));
            }
            break;
        }

        case 8: {
            // d(2) + 6 valores subsampled (a cada ~5 posições)
            fp[0] = block[0]; fp[1] = block[1];
            static constexpr int idx[] = {0, 5, 10, 16, 21, 26};
            for (int i = 0; i < 6; i++)
                fp[2+i] = static_cast<uint8_t>(qs[idx[i]]);
            break;
        }

        case 12: {
            // d(2) + 10 valores subsampled (a cada ~3 posições)
            fp[0] = block[0]; fp[1] = block[1];
            static constexpr int idx[] = {0, 3, 6, 9, 12, 16, 19, 22, 25, 28};
            for (int i = 0; i < 10; i++)
                fp[2+i] = static_cast<uint8_t>(qs[idx[i]]);
            break;
        }

        case 16: {
            // d(2) + 14 valores subsampled (a cada 2 posições)
            fp[0] = block[0]; fp[1] = block[1];
            for (int i = 0; i < 14; i++)
                fp[2+i] = static_cast<uint8_t>(qs[i * 2]);
            break;
        }

        default:
            // 34 = cópia exata
            std::memcpy(fp, block, std::min(fp_size, size_t(34)));
            break;
    }
}

std::vector<DedupBlockMap::FingerprintResult> DedupBlockMap::analyze_tensor_multiresolution(
    const std::string & name,
    const void * data,
    size_t data_size,
    int ggml_type)
{
    std::vector<FingerprintResult> results;
    if (ggml_type != 8) return results; // Apenas Q8_0

    static constexpr size_t Q8_0_BLOCK = 34;
    const size_t n_blocks = data_size / Q8_0_BLOCK;
    const uint8_t * ptr = static_cast<const uint8_t *>(data);

    if (n_blocks == 0) return results;

    static constexpr size_t resolutions[] = {2, 3, 4, 6, 8, 12, 16, 34};
    static constexpr size_t n_res = sizeof(resolutions) / sizeof(resolutions[0]);

    for (size_t r = 0; r < n_res; r++) {
        const size_t fp_size = resolutions[r];

        // Mapa fingerprint_hash → contagem
        // Processado um por vez para limitar memória
        std::unordered_map<uint64_t, uint32_t> fp_map;
        fp_map.reserve(std::min(n_blocks, size_t(2000000)));

        size_t duplicates = 0;

        for (size_t i = 0; i < n_blocks; i++) {
            uint8_t fp[34];
            generate_q8_0_fingerprint(ptr + i * Q8_0_BLOCK, fp, fp_size);

            uint64_t h = robust_hash(fp, fp_size);

            auto it = fp_map.find(h);
            if (it != fp_map.end()) {
                it->second++;
                duplicates++;
            } else {
                fp_map[h] = 1;
            }
        }

        FingerprintResult fr;
        fr.fingerprint_bytes    = fp_size;
        fr.total_blocks         = n_blocks;
        fr.unique_fingerprints  = fp_map.size();
        fr.duplicate_blocks     = duplicates;
        fr.dedup_ratio          = (double)duplicates / n_blocks;
        fr.estimated_savings_mb = (duplicates * Q8_0_BLOCK) / (1024.0 * 1024.0);
        results.push_back(fr);
    }

    (void)name;
    return results;
}

DedupStats DedupBlockMap::get_stats() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return stats_;
}

void DedupBlockMap::print_report() const {
    auto s = get_stats();
    printf("%s", s.summary().c_str());
}

void DedupBlockMap::clear() {
    std::lock_guard<std::mutex> lock(mutex_);
    block_refs_.clear();
    block_store_.clear();
    stats_ = DedupStats{};
}

size_t DedupBlockMap::total_memory_used() const {
    std::lock_guard<std::mutex> lock(mutex_);
    size_t total = 0;
    for (const auto & kv : block_store_) {
        auto it = block_refs_.find(kv.first);
        if (it != block_refs_.end()) {
            total += it->second.size;
        }
    }
    // Adiciona overhead das estruturas de dados
    total += block_store_.size() * (sizeof(uint64_t) + sizeof(std::unique_ptr<uint8_t[]>) + 64);
    total += block_refs_.size()  * (sizeof(uint64_t) + sizeof(BlockRef) + 64);
    return total;
}

} // namespace llmacpp2

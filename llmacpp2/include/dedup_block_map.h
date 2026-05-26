#pragma once

/**
 * LLMaCPP2 - Block Deduplication Map
 *
 * Sistema de deduplicação por blocos para economizar memória
 * ao carregar modelos LLM. Blocos idênticos de pesos compartilham
 * o mesmo endereço de memória.
 *
 * Baseado em hashing XXH3 (64-bit) para identificação rápida de blocos.
 */

#include <cstddef>
#include <cstdint>
#include <unordered_map>
#include <vector>
#include <memory>
#include <mutex>
#include <string>
#include <functional>

namespace llmacpp2 {

// Tamanho padrão de bloco para deduplicação (em bytes)
// Alinhado com blocos de quantização típicos (256 pesos * tipo)
// Q4_0 bloco = 18 bytes (32 pesos/bloco), super-bloco de 256 = 144 bytes
// Usamos 256 bytes como default para cobrir a maioria dos tipos
static constexpr size_t DEFAULT_BLOCK_SIZE = 256;

// Estatísticas de deduplicação
struct DedupStats {
    size_t total_blocks;        // Total de blocos processados
    size_t unique_blocks;       // Blocos únicos armazenados
    size_t duplicated_blocks;   // Blocos que foram deduplicados
    size_t original_size;       // Tamanho original total em bytes
    size_t deduped_size;        // Tamanho após deduplicação em bytes
    size_t memory_saved;        // Bytes economizados

    double dedup_ratio() const {
        return original_size > 0 ? (double)memory_saved / original_size : 0.0;
    }

    std::string summary() const;
};

// Referência a um bloco deduplicado
struct BlockRef {
    uint64_t hash;          // Hash XXH3 do bloco
    void *   data;          // Ponteiro para os dados reais (pode ser compartilhado)
    size_t   size;          // Tamanho do bloco em bytes
    uint32_t ref_count;     // Contador de referências
};

// Tensor virtual reconstruído com blocos deduplicados
struct DedupTensor {
    std::string name;                       // Nome do tensor original
    std::vector<BlockRef *> blocks;         // Blocos que compõem o tensor
    size_t total_size;                      // Tamanho total do tensor
    size_t last_block_actual_size;          // Tamanho real do último bloco (pode ser menor)
    int    ggml_type;                       // Tipo ggml original

    // Copia os dados do tensor para um buffer contíguo (para computação)
    void copy_to(void * dst) const;

    // Lê um pedaço do tensor
    void read_range(void * dst, size_t offset, size_t length) const;
};

// Mapa de Deduplicação Principal
class DedupBlockMap {
public:
    explicit DedupBlockMap(size_t block_size = DEFAULT_BLOCK_SIZE);
    ~DedupBlockMap();

    // Não copiável
    DedupBlockMap(const DedupBlockMap &) = delete;
    DedupBlockMap & operator=(const DedupBlockMap &) = delete;

    // Move ok
    DedupBlockMap(DedupBlockMap &&) noexcept;
    DedupBlockMap & operator=(DedupBlockMap &&) noexcept;

    /**
     * Processa dados brutos de um tensor e retorna um DedupTensor
     * com blocos deduplicados.
     *
     * @param name       Nome do tensor
     * @param data       Ponteiro para os dados originais
     * @param data_size  Tamanho total dos dados em bytes
     * @param ggml_type  Tipo ggml do tensor
     * @return DedupTensor com referências aos blocos deduplicados
     */
    DedupTensor process_tensor(const std::string & name,
                                const void * data,
                                size_t data_size,
                                int ggml_type);

    /**
     * Modo análise-somente: calcula hashes e conta blocos duplicados
     * SEM copiar dados para memória. Uso de memória: ~48 bytes por bloco único
     * (apenas hash + contagem), em vez de 256+ bytes por bloco.
     *
     * Para um modelo de 7GB: ~26M blocos → ~1.3GB com cópia vs ~200MB sem cópia.
     *
     * @param name       Nome do tensor
     * @param data       Ponteiro para os dados originais (só leitura, não copia)
     * @param data_size  Tamanho total dos dados em bytes
     * @param ggml_type  Tipo ggml do tensor
     */
    void analyze_tensor(const std::string & name,
                        const void * data,
                        size_t data_size,
                        int ggml_type);

    // ========================================================================
    // Análise de Fingerprint Multi-Resolução
    // ========================================================================

    // Resultado para cada resolução de fingerprint testada
    struct FingerprintResult {
        size_t fingerprint_bytes;     // Tamanho do fingerprint (2,3,4,6,8,12,16,34)
        size_t total_blocks;          // Total de blocos Q8_0 analisados
        size_t unique_fingerprints;   // Fingerprints únicos nesta resolução
        size_t duplicate_blocks;      // Blocos com fingerprints duplicados
        double dedup_ratio;           // duplicate_blocks / total_blocks
        double estimated_savings_mb;  // Economia de memória estimada em MB
    };

    /**
     * Análise multi-resolução de fingerprints para blocos Q8_0.
     *
     * Testa deduplicação aproximada em vários tamanhos de fingerprint:
     * 2, 3, 4, 6, 8, 12, 16, 34 bytes.
     *
     * Q8_0 block = {d: fp16 (2B), qs[32]: int8 (32B)} = 34 bytes.
     * Fingerprints menores usam subsampling dos valores qs + escala d,
     * criando "colisões" intencionais entre blocos similares.
     *
     * Quanto menor o fingerprint → mais blocos "similares" → mais dedup
     * → mais economia → mas mais erro de aproximação.
     *
     * @param name       Nome do tensor (para logging)
     * @param data       Dados brutos do tensor (blocos Q8_0)
     * @param data_size  Tamanho em bytes
     * @param ggml_type  Deve ser GGML_TYPE_Q8_0 (8)
     * @return Vetor de resultados, um por resolução (ordem crescente)
     */
    std::vector<FingerprintResult> analyze_tensor_multiresolution(
        const std::string & name,
        const void * data,
        size_t data_size,
        int ggml_type);

    /**
     * Gera fingerprint reduzido de um bloco Q8_0 (34 bytes).
     *
     * Métodos por tamanho:
     *   34B: cópia exata (bloco inteiro)
     *   16B: d(2) + 14 qs subsampled (a cada 2 valores)
     *   12B: d(2) + 10 qs subsampled (a cada ~3 valores)
     *    8B: d(2) + 6 qs subsampled (a cada 5 valores)
     *    6B: d(2) + 4 médias de grupos de 8 qs
     *    4B: d(2) + 2 médias das metades
     *    3B: d_high(1) + 2 médias das metades
     *    2B: d(2) somente (fator de escala)
     */
    static void generate_q8_0_fingerprint(
        const uint8_t * block_34bytes,
        uint8_t * fingerprint,
        size_t fp_size);

    /**
     * Processa todos os tensores de um modelo carregado via mmap.
     * Retorna um vetor de DedupTensors.
     */
    std::vector<DedupTensor> process_all_tensors(
        const std::vector<std::pair<std::string, std::pair<const void *, size_t>>> & tensors);

    // Obtém estatísticas
    DedupStats get_stats() const;

    // Imprime relatório de deduplicação
    void print_report() const;

    // Limpa todos os blocos (libera memória)
    void clear();

    // Getters
    size_t block_size() const { return block_size_; }
    size_t num_unique_blocks() const { return block_store_.size(); }
    size_t total_memory_used() const;

private:
    size_t block_size_;

    // Hash → dados do bloco alocado (modo completo)
    std::unordered_map<uint64_t, std::unique_ptr<uint8_t[]>> block_store_;

    // Hash → BlockRef (metadados, modo completo)
    std::unordered_map<uint64_t, BlockRef> block_refs_;

    // Hash → ref_count (modo análise-somente, sem cópia de dados)
    std::unordered_map<uint64_t, uint32_t> hash_counts_;

    // Estatísticas
    DedupStats stats_;

    // Thread safety
    mutable std::mutex mutex_;

    // Calcula hash XXH3 de um bloco
    static uint64_t hash_block(const void * data, size_t size);

    // Registra ou reutiliza um bloco
    BlockRef * register_block(const void * data, size_t size);
};

} // namespace llmacpp2

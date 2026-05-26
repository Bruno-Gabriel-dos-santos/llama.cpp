/**
 * LLMaCPP2 - Teste de Deduplicação
 */

#include "dedup_block_map.h"

#include <cstdio>
#include <cstring>
#include <cassert>
#include <vector>

using namespace llmacpp2;

void test_basic_dedup() {
    printf("=== test_basic_dedup ===\n");

    DedupBlockMap map(64); // blocos de 64 bytes

    // Cria dois tensores com dados idênticos
    std::vector<uint8_t> data1(256, 0xAA);
    std::vector<uint8_t> data2(256, 0xAA); // Idêntico!

    auto t1 = map.process_tensor("tensor1", data1.data(), data1.size(), 0);
    auto t2 = map.process_tensor("tensor2", data2.data(), data2.size(), 0);

    auto stats = map.get_stats();

    printf("  Total blocos:  %zu\n", stats.total_blocks);
    printf("  Únicos:        %zu\n", stats.unique_blocks);
    printf("  Duplicados:    %zu\n", stats.duplicated_blocks);

    // 256 / 64 = 4 blocos por tensor
    assert(t1.blocks.size() == 4);
    assert(t2.blocks.size() == 4);

    // Os blocos devem apontar para os mesmos endereços
    for (size_t i = 0; i < 4; i++) {
        assert(t1.blocks[i]->data == t2.blocks[i]->data);
        printf("  Bloco %zu: t1=%p == t2=%p ✓\n", i, t1.blocks[i]->data, t2.blocks[i]->data);
    }

    // Como todos os blocos são iguais (0xAA), deve haver apenas 1 bloco único
    assert(stats.unique_blocks == 1);
    assert(stats.duplicated_blocks == 7); // 8 total - 1 único = 7 dedup

    printf("  PASSED ✓\n\n");
}

void test_partial_dedup() {
    printf("=== test_partial_dedup ===\n");

    DedupBlockMap map(32);

    // 128 bytes = 4 blocos de 32
    std::vector<uint8_t> data1(128);
    std::vector<uint8_t> data2(128);

    // Primeiros 2 blocos iguais, últimos 2 diferentes
    memset(data1.data(),      0xBB, 64);
    memset(data1.data() + 64, 0xCC, 64);

    memset(data2.data(),      0xBB, 64); // Igual aos primeiros 2 blocos
    memset(data2.data() + 64, 0xDD, 64); // Diferente!

    auto t1 = map.process_tensor("t1", data1.data(), data1.size(), 0);
    auto t2 = map.process_tensor("t2", data2.data(), data2.size(), 0);

    auto stats = map.get_stats();

    // Blocos 0,1 de t1 == Blocos 0,1 de t2 (0xBB)
    // Bloco 0,1 de t1: 0xBB (1 único, pois são iguais entre si)
    // Bloco 2,3 de t1: 0xCC (1 único, pois são iguais entre si)
    // Bloco 0,1 de t2: 0xBB (duplicados do t1)
    // Bloco 2,3 de t2: 0xDD (1 único novo)
    // Total únicos: 3 (0xBB, 0xCC, 0xDD)

    printf("  Únicos: %zu, Duplicados: %zu\n", stats.unique_blocks, stats.duplicated_blocks);
    assert(stats.unique_blocks == 3);

    // Verifica que os primeiros blocos compartilham endereço
    assert(t1.blocks[0]->data == t2.blocks[0]->data);
    assert(t1.blocks[1]->data == t2.blocks[1]->data);

    // E os últimos são diferentes
    assert(t1.blocks[2]->data != t2.blocks[2]->data);

    printf("  PASSED ✓\n\n");
}

void test_copy_to() {
    printf("=== test_copy_to ===\n");

    DedupBlockMap map(16);

    // Dados com padrão reconhecível
    std::vector<uint8_t> original(64);
    for (size_t i = 0; i < 64; i++) {
        original[i] = (uint8_t)(i & 0xFF);
    }

    auto t = map.process_tensor("test", original.data(), original.size(), 0);

    // Reconstrói a partir dos blocos
    std::vector<uint8_t> reconstructed(64, 0);
    t.copy_to(reconstructed.data());

    // Deve ser idêntico ao original
    assert(memcmp(original.data(), reconstructed.data(), 64) == 0);

    printf("  Dados reconstruídos corretamente ✓\n");
    printf("  PASSED ✓\n\n");
}

void test_read_range() {
    printf("=== test_read_range ===\n");

    DedupBlockMap map(16);

    std::vector<uint8_t> original(64);
    for (size_t i = 0; i < 64; i++) {
        original[i] = (uint8_t)(i & 0xFF);
    }

    auto t = map.process_tensor("test", original.data(), original.size(), 0);

    // Lê range do meio (offset 20, length 10)
    std::vector<uint8_t> partial(10);
    t.read_range(partial.data(), 20, 10);

    assert(memcmp(partial.data(), original.data() + 20, 10) == 0);

    printf("  Range lido corretamente ✓\n");
    printf("  PASSED ✓\n\n");
}

void test_large_model_simulation() {
    printf("=== test_large_model_simulation ===\n");

    DedupBlockMap map(256);

    // Simula 32 camadas, cada uma com tensor de 32KB
    size_t tensor_size = 32 * 1024;
    size_t n_patterns = 16;

    // Cria padrões base
    std::vector<std::vector<uint8_t>> patterns(n_patterns);
    srand(123);
    for (auto & p : patterns) {
        p.resize(256);
        for (auto & b : p) b = rand() % 256;
    }

    std::vector<std::vector<uint8_t>> tensor_data_storage;

    for (int layer = 0; layer < 32; layer++) {
        std::vector<uint8_t> data(tensor_size);
        size_t n_blocks = tensor_size / 256;

        for (size_t b = 0; b < n_blocks; b++) {
            // 50% padrão global, 50% específico da camada
            size_t pidx;
            if (rand() % 2 == 0) {
                pidx = b % n_patterns;
            } else {
                pidx = (layer * 7 + b) % n_patterns;
            }
            memcpy(data.data() + b * 256, patterns[pidx].data(), 256);
        }

        tensor_data_storage.push_back(std::move(data));

        char name[32];
        snprintf(name, sizeof(name), "blk.%d.weight", layer);
        map.process_tensor(name, tensor_data_storage.back().data(), tensor_size, 0);
    }

    auto stats = map.get_stats();
    printf("  Total blocos:   %zu\n", stats.total_blocks);
    printf("  Únicos:         %zu\n", stats.unique_blocks);
    printf("  Duplicados:     %zu\n", stats.duplicated_blocks);
    printf("  Ratio dedup:    %.1f%%\n", stats.dedup_ratio() * 100.0);
    printf("  Original:       %.2f MB\n", stats.original_size / (1024.0 * 1024.0));
    printf("  Dedup:          %.2f MB\n", stats.deduped_size / (1024.0 * 1024.0));
    printf("  Economizado:    %.2f MB\n", stats.memory_saved / (1024.0 * 1024.0));

    // Deve ter deduplicação significativa
    assert(stats.dedup_ratio() > 0.3); // Pelo menos 30% de economia

    printf("  PASSED ✓\n\n");
}

int main() {
    printf("╔══════════════════════════════════════╗\n");
    printf("║  LLMaCPP2 - Testes de Deduplicação   ║\n");
    printf("╚══════════════════════════════════════╝\n\n");

    test_basic_dedup();
    test_partial_dedup();
    test_copy_to();
    test_read_range();
    test_large_model_simulation();

    printf("═══════════════════════════════════════\n");
    printf("  Todos os testes passaram! ✓\n");
    printf("═══════════════════════════════════════\n");

    return 0;
}

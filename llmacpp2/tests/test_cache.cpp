/**
 * LLMaCPP2 - Teste de Cache
 */

#include "precompute_cache.h"

#include <cstdio>
#include <cstring>
#include <cassert>
#include <vector>

using namespace llmacpp2;

void test_basic_cache() {
    printf("=== test_basic_cache ===\n");

    PreComputeCache cache(1024 * 1024, 100, 4); // 1MB, 100 entries, 4 shards

    // Dados de teste
    float weight_data[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    float input_data[4]  = {0.1f, 0.2f, 0.3f, 0.4f};
    float result[4]      = {0.5f, 0.6f, 0.7f, 0.8f};

    auto key = PreComputeCache::make_key(
        weight_data, input_data, sizeof(input_data), OP_MAT_MUL
    );

    // Miss inicial
    const void * out = nullptr;
    size_t out_size = 0;
    assert(!cache.lookup(key, &out, &out_size));

    // Store
    cache.store(key, result, sizeof(result), 0, {4});

    // Hit
    assert(cache.lookup(key, &out, &out_size));
    assert(out_size == sizeof(result));
    assert(memcmp(out, result, sizeof(result)) == 0);

    auto stats = cache.get_stats();
    assert(stats.hits == 1);
    assert(stats.misses == 1);

    printf("  Hit rate: %.0f%%\n", stats.hit_rate() * 100.0);
    printf("  PASSED ✓\n\n");
}

void test_cache_eviction() {
    printf("=== test_cache_eviction ===\n");

    // Cache pequeno: 256 bytes, 5 entries
    PreComputeCache cache(256, 5, 1);

    float weights[10];
    float input[4] = {1, 2, 3, 4};

    // Insere 10 entradas (deve evictar as primeiras)
    for (int i = 0; i < 10; i++) {
        weights[0] = (float)i;
        float result = (float)(i * 100);

        auto key = PreComputeCache::make_key(
            &weights[0], &i, sizeof(i), OP_MAT_MUL
        );
        cache.store(key, &result, sizeof(result));
    }

    auto stats = cache.get_stats();
    printf("  Entries: %zu\n", stats.current_entries);
    printf("  Evictions: %llu\n", (unsigned long long)stats.evictions);

    // Deve ter evictado entradas
    assert(stats.evictions > 0);
    assert(stats.current_entries <= 5);

    printf("  PASSED ✓\n\n");
}

void test_different_ops() {
    printf("=== test_different_ops ===\n");

    PreComputeCache cache;

    float weight[4] = {1, 2, 3, 4};
    float input[4]  = {5, 6, 7, 8};
    float result1[4] = {10, 20, 30, 40};
    float result2[4] = {100, 200, 300, 400};

    // Mesmos dados, operações diferentes → chaves diferentes
    auto key1 = PreComputeCache::make_key(weight, input, sizeof(input), OP_MAT_MUL);
    auto key2 = PreComputeCache::make_key(weight, input, sizeof(input), OP_ATTENTION);

    cache.store(key1, result1, sizeof(result1));
    cache.store(key2, result2, sizeof(result2));

    const void * out1 = nullptr;
    const void * out2 = nullptr;
    size_t s1, s2;

    assert(cache.lookup(key1, &out1, &s1));
    assert(cache.lookup(key2, &out2, &s2));

    // Resultados devem ser diferentes
    assert(memcmp(out1, result1, sizeof(result1)) == 0);
    assert(memcmp(out2, result2, sizeof(result2)) == 0);

    printf("  Operações diferentes corretamente separadas ✓\n");
    printf("  PASSED ✓\n\n");
}

void test_enable_disable() {
    printf("=== test_enable_disable ===\n");

    PreComputeCache cache;

    float w[1] = {1};
    float i[1] = {2};
    float r[1] = {3};

    auto key = PreComputeCache::make_key(w, i, sizeof(i), OP_MAT_MUL);

    // Desabilita
    cache.set_enabled(false);
    cache.store(key, r, sizeof(r));

    const void * out = nullptr;
    size_t s = 0;
    assert(!cache.lookup(key, &out, &s));

    // Habilita
    cache.set_enabled(true);
    cache.store(key, r, sizeof(r));
    assert(cache.lookup(key, &out, &s));

    printf("  Enable/disable funcionando ✓\n");
    printf("  PASSED ✓\n\n");
}

void test_cache_benchmark() {
    printf("=== test_cache_benchmark ===\n");

    PreComputeCache cache(64 * 1024 * 1024, 100000, 16);

    int n_unique = 50;
    int n_ops = 10000;

    // Pré-gera chaves
    std::vector<CacheKey> keys;
    std::vector<std::vector<float>> results;

    for (int i = 0; i < n_unique; i++) {
        float w = (float)i;
        float inp = (float)(i * 7);
        keys.push_back(PreComputeCache::make_key(&w, &inp, sizeof(inp), OP_MAT_MUL));

        std::vector<float> res(32, (float)i);
        results.push_back(std::move(res));
    }

    // Pre-popula
    for (int i = 0; i < n_unique; i++) {
        cache.store(keys[i], results[i].data(), results[i].size() * sizeof(float));
    }

    // Benchmark lookups
    auto t_start = std::chrono::high_resolution_clock::now();

    int hits = 0;
    for (int op = 0; op < n_ops; op++) {
        int idx = op % n_unique;
        const void * out;
        size_t s;
        if (cache.lookup(keys[idx], &out, &s)) {
            hits++;
        }
    }

    auto t_end = std::chrono::high_resolution_clock::now();
    double elapsed_us = std::chrono::duration<double, std::micro>(t_end - t_start).count();

    printf("  %d lookups em %.0f µs (%.0f ns/op)\n", n_ops, elapsed_us, elapsed_us * 1000.0 / n_ops);
    printf("  Hit rate: %.0f%%\n", 100.0 * hits / n_ops);

    assert(hits == n_ops); // Todos devem ser hits

    printf("  PASSED ✓\n\n");
}

int main() {
    printf("╔══════════════════════════════════════╗\n");
    printf("║  LLMaCPP2 - Testes de Cache          ║\n");
    printf("╚══════════════════════════════════════╝\n\n");

    test_basic_cache();
    test_cache_eviction();
    test_different_ops();
    test_enable_disable();
    test_cache_benchmark();

    printf("═══════════════════════════════════════\n");
    printf("  Todos os testes passaram! ✓\n");
    printf("═══════════════════════════════════════\n");

    return 0;
}

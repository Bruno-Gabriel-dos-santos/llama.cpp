/**
 * LLMaCPP2 - Análise de Dicionário de Sub-Blocos Q8_0
 *
 * Cada bloco Q8_0 = d(2B) + qs[32](32B) = 34 bytes
 * Dividimos qs em N sub-blocos de S bytes cada (configurável).
 *
 * Analisamos:
 *   1. Quantos padrões únicos de SB existem em cada posição
 *   2. Quanto de memória seria comprimida com dicionário + seletores
 *   3. Análise por COLUNA (sharing entre output neurons) — o que realmente
 *      importa para pré-computação de partial dot products
 *
 * Usa mmap para evitar cópia e processa uma posição de sub-bloco por vez.
 *
 * Build: cmake --build . --target test_llmacpp2_dictanalysis
 * Usage: ./bin/test_llmacpp2_dictanalysis <model.gguf> [max_tensors] [sub_size]
 *   sub_size: 1,2,3,4 bytes per sub-block (default=3)
 */

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <string>
#include <vector>
#include <unordered_map>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>

// ============================================================================
// Constants & Globals
// ============================================================================

static constexpr size_t Q8_0_BLOCK  = 34;
static constexpr size_t QS_OFFSET   = 2;
static constexpr size_t QS_SIZE     = 32;
static constexpr int    MAX_SUBS    = 32;  // max sub-blocks (sub_size=1)
static constexpr int    GGML_Q8_0   = 8;

// Runtime-configured
static int    g_sub_size = 3;   // bytes per sub-block (default 3)
static int    g_n_subs   = 10;  // 32/3 = 10 (covering 30 of 32 bytes)
static int    g_leftover = 2;   // uncovered bytes

// ============================================================================
// GGUF minimal parser with mmap
// ============================================================================

struct GGUFTensor {
    std::string name;
    uint32_t    type;
    uint64_t    offset;
    uint64_t    ne[4];
    size_t      data_size;
};

struct GGUFFile {
    int         fd = -1;
    uint8_t *   map = nullptr;
    size_t      file_size = 0;
    size_t      data_start = 0;
    std::vector<GGUFTensor> tensors;

    bool open(const char * path) {
        fd = ::open(path, O_RDONLY);
        if (fd < 0) { perror("open"); return false; }

        struct stat st;
        fstat(fd, &st);
        file_size = st.st_size;

        map = (uint8_t *)mmap(nullptr, file_size, PROT_READ, MAP_PRIVATE, fd, 0);
        if (map == MAP_FAILED) { perror("mmap"); ::close(fd); fd = -1; return false; }

        madvise(map, file_size, MADV_SEQUENTIAL);
        return parse();
    }

    void cleanup() {
        if (map && map != MAP_FAILED) munmap(map, file_size);
        if (fd >= 0) ::close(fd);
        map = nullptr; fd = -1;
    }

    const uint8_t * tensor_data(const GGUFTensor & t) const {
        return map + data_start + t.offset;
    }

private:
    size_t pos = 0;

    template<typename T> T rd() {
        T v; memcpy(&v, map + pos, sizeof(T)); pos += sizeof(T); return v;
    }

    std::string rd_str() {
        uint64_t len = rd<uint64_t>();
        std::string s((const char *)(map + pos), len);
        pos += len;
        return s;
    }

    void skip_val(uint32_t vt) {
        switch (vt) {
            case 0: case 1: case 7: pos += 1; break;
            case 2: case 3:         pos += 2; break;
            case 4: case 5: case 6: pos += 4; break;
            case 10: case 11: case 12: pos += 8; break;
            case 8: { uint64_t l = rd<uint64_t>(); pos += l; } break;
            case 9: {
                uint32_t at = rd<uint32_t>();
                uint64_t al = rd<uint64_t>();
                for (uint64_t i = 0; i < al; i++) skip_val(at);
            } break;
            default: break;
        }
    }

    bool parse() {
        pos = 0;
        rd<uint32_t>(); // magic
        rd<uint32_t>(); // version
        uint64_t nt = rd<uint64_t>();
        uint64_t nk = rd<uint64_t>();

        for (uint64_t i = 0; i < nk; i++) {
            rd_str();
            skip_val(rd<uint32_t>());
        }

        tensors.resize(nt);
        for (uint64_t i = 0; i < nt; i++) {
            tensors[i].name = rd_str();
            uint32_t nd = rd<uint32_t>();
            tensors[i].ne[0] = tensors[i].ne[1] = tensors[i].ne[2] = tensors[i].ne[3] = 1;
            for (uint32_t d = 0; d < nd; d++) tensors[i].ne[d] = rd<uint64_t>();
            tensors[i].type = rd<uint32_t>();
            tensors[i].offset = rd<uint64_t>();

            if (tensors[i].type == GGML_Q8_0) {
                size_t nblk = (tensors[i].ne[0] * tensors[i].ne[1] * tensors[i].ne[2] * tensors[i].ne[3]) / 32;
                tensors[i].data_size = nblk * Q8_0_BLOCK;
            } else {
                tensors[i].data_size = 0;
            }
        }

        data_start = ((pos + 31) / 32) * 32;
        return true;
    }
};

// ============================================================================
// Per-tensor analysis — one sub-position at a time to save memory
// ============================================================================

struct TensorResult {
    std::string name;
    size_t n_blocks;
    size_t tensor_bytes;
    size_t unique_scales;
    size_t unique_per_pos[MAX_SUBS];
    int    n_subs;
    size_t max_unique;
    int    selector_bytes;
    size_t compressed_bytes;
    double compression_ratio;
    double avg_reuse;
};

static inline uint32_t extract_key(const uint8_t * src, int sz) {
    uint32_t key = 0;
    memcpy(&key, src, sz);  // top bytes stay 0 for sz < 4
    return key;
}

static TensorResult analyze_tensor(const char * name, const uint8_t * data, size_t n_blocks) {
    TensorResult r = {};
    r.name = name;
    r.n_blocks = n_blocks;
    r.n_subs = g_n_subs;
    r.tensor_bytes = n_blocks * Q8_0_BLOCK;

    // Scales
    {
        std::unordered_map<uint16_t, uint32_t> sd;
        sd.reserve(std::min(n_blocks, size_t(65536)));
        for (size_t i = 0; i < n_blocks; i++) {
            uint16_t d; memcpy(&d, data + i * Q8_0_BLOCK, 2);
            sd[d]++;
        }
        r.unique_scales = sd.size();
    }

    // Sub-blocks — one position at a time
    r.max_unique = 0;
    std::unordered_map<uint32_t, uint32_t> dict;
    size_t cap = std::min(n_blocks, size_t(4000000));

    for (int g = 0; g < g_n_subs; g++) {
        dict.clear();
        dict.reserve(cap);

        for (size_t i = 0; i < n_blocks; i++) {
            uint32_t key = extract_key(
                data + i * Q8_0_BLOCK + QS_OFFSET + g * g_sub_size, g_sub_size);
            dict[key]++;
        }

        r.unique_per_pos[g] = dict.size();
        if (dict.size() > r.max_unique) r.max_unique = dict.size();
    }

    r.selector_bytes = r.max_unique <= 256 ? 1 : (r.max_unique <= 65536 ? 2 : 4);

    int d_sel = r.unique_scales <= 256 ? 1 : 2;
    size_t per_block = d_sel + g_n_subs * r.selector_bytes;

    size_t dict_oh = r.unique_scales * 2;
    for (int g = 0; g < g_n_subs; g++) dict_oh += r.unique_per_pos[g] * g_sub_size;

    r.compressed_bytes = n_blocks * per_block + dict_oh;
    r.compression_ratio = r.tensor_bytes > 0 ? 1.0 - (double)r.compressed_bytes / r.tensor_bytes : 0;

    double rsum = 0;
    for (int g = 0; g < g_n_subs; g++) rsum += (double)n_blocks / r.unique_per_pos[g];
    r.avg_reuse = rsum / g_n_subs;

    return r;
}

// ============================================================================
// Column-wise analysis: within a weight matrix [ne0, ne1], check each column
// of blocks. A "column" = same block position across all rows (output neurons).
// If many rows share the same 4B sub-pattern, we can compute partial dot once.
// ============================================================================

struct ColumnResult {
    std::string name;
    size_t n_rows, n_cols;
    double avg_unique;
    double avg_reuse;
    size_t min_unique, max_unique;
    size_t cols_under_256, cols_under_1024, cols_under_4096;
    size_t total_checked;
};

static ColumnResult analyze_columns(const char * name, const uint8_t * data,
                                     size_t n_blocks, size_t n_rows) {
    ColumnResult cr = {};
    cr.name = name;
    cr.n_rows = n_rows;
    cr.n_cols = n_blocks / n_rows;
    cr.min_unique = SIZE_MAX;
    cr.max_unique = 0;

    if (cr.n_cols == 0) return cr;

    // Sample: check 32 evenly spaced columns (all sub-positions each)
    size_t step = cr.n_cols > 32 ? cr.n_cols / 32 : 1;

    std::unordered_map<uint32_t, uint32_t> cdict;
    cdict.reserve(std::min(n_rows, size_t(500000)));

    double usum = 0;
    size_t checked = 0;

    for (size_t c = 0; c < cr.n_cols; c += step) {
        for (int g = 0; g < g_n_subs; g++) {
            cdict.clear();

            for (size_t row = 0; row < n_rows; row++) {
                size_t bidx = row * cr.n_cols + c;
                uint32_t key = extract_key(
                    data + bidx * Q8_0_BLOCK + QS_OFFSET + g * g_sub_size, g_sub_size);
                cdict[key]++;
            }

            size_t u = cdict.size();
            usum += u;
            checked++;
            if (u < cr.min_unique) cr.min_unique = u;
            if (u > cr.max_unique) cr.max_unique = u;
            if (u < 256)  cr.cols_under_256++;
            if (u < 1024) cr.cols_under_1024++;
            if (u < 4096) cr.cols_under_4096++;
        }
    }

    cr.total_checked = checked;
    cr.avg_unique = checked > 0 ? usum / checked : n_rows;
    cr.avg_reuse  = cr.avg_unique > 0 ? (double)n_rows / cr.avg_unique : 1.0;

    return cr;
}

// ============================================================================
// Main
// ============================================================================

int main(int argc, char ** argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage: %s <model.gguf> [max_tensors]\n", argv[0]);
        return 1;
    }

    const char * path = argv[1];
    int max_t = argc > 2 ? atoi(argv[2]) : 999;
    g_sub_size = argc > 3 ? atoi(argv[3]) : 3;

    if (g_sub_size < 1 || g_sub_size > 4) {
        fprintf(stderr, "sub_size deve ser 1, 2, 3 ou 4\n");
        return 1;
    }
    g_n_subs   = (int)(QS_SIZE / g_sub_size);
    g_leftover = (int)(QS_SIZE % g_sub_size);

    fprintf(stderr, "\n");
    fprintf(stderr, "╔══════════════════════════════════════════════════════════════════╗\n");
    fprintf(stderr, "║     LLMaCPP2 — Análise de Dicionário Q8_0 (Sub-Blocos %dB)      ║\n", g_sub_size);
    fprintf(stderr, "╚══════════════════════════════════════════════════════════════════╝\n\n");
    fprintf(stderr, "  Config: sub_size=%dB, n_subs=%d, leftover=%dB\n",
            g_sub_size, g_n_subs, g_leftover);
    fprintf(stderr, "  Espaço de chaves: 2^%d = %.0f combinações possíveis\n\n",
            g_sub_size * 8, pow(2.0, g_sub_size * 8));

    GGUFFile gguf;
    if (!gguf.open(path)) return 1;

    fprintf(stderr, "  Arquivo: %.1f GB, %zu tensores, data @ %zu\n\n",
            gguf.file_size / (1024.0*1024.0*1024.0), gguf.tensors.size(), gguf.data_start);

    size_t q8n = 0;
    for (auto & t : gguf.tensors) if (t.type == GGML_Q8_0 && t.data_size > 0) q8n++;
    fprintf(stderr, "  Q8_0: %zu tensores\n\n", q8n);

    // ========================================================================
    // Phase 1: Flat analysis
    // ========================================================================
    fprintf(stderr, "━━━ FASE 1: Padrões únicos por posição (tensor inteiro, sub=%dB) ━━━\n\n", g_sub_size);

    std::vector<TensorResult> results;
    size_t tot_orig = 0, tot_comp = 0;
    int cnt = 0;

    auto t0 = std::chrono::high_resolution_clock::now();

    for (auto & t : gguf.tensors) {
        if (t.type != GGML_Q8_0 || t.data_size == 0) continue;
        if (cnt >= max_t) break;

        size_t nb = t.data_size / Q8_0_BLOCK;
        auto r = analyze_tensor(t.name.c_str(), gguf.tensor_data(t), nb);
        results.push_back(r);
        tot_orig += r.tensor_bytes;
        tot_comp += r.compressed_bytes;

        if (cnt < 12) {
            std::string sn = t.name;
            if (sn.size() > 28) sn = sn.substr(0, 13) + ".." + sn.substr(sn.size() - 13);

            fprintf(stderr, "  %-28s %9zu blk |", sn.c_str(), nb);
            int show_n = std::min(g_n_subs, 10);  // show at most 10 positions
            for (int g = 0; g < show_n; g++) {
                if (r.unique_per_pos[g] < 100000)
                    fprintf(stderr, " %5zu", r.unique_per_pos[g]);
                else
                    fprintf(stderr, " %4.0fk", r.unique_per_pos[g] / 1000.0);
            }
            if (g_n_subs > 10) fprintf(stderr, " ..");
            fprintf(stderr, " | sel=%dB compr=%3.0f%%\n", r.selector_bytes, r.compression_ratio * 100);
        }

        cnt++;
        if (cnt % 50 == 0) fprintf(stderr, "  ... %d/%zu\n", cnt, q8n);
    }

    auto t1 = std::chrono::high_resolution_clock::now();
    double phase1_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    if (cnt > 12) fprintf(stderr, "  ... (%d tensores analisados no total)\n", cnt);
    fprintf(stderr, "  FASE 1 concluída em %.1f s\n\n", phase1_ms / 1000.0);

    // ========================================================================
    // Phase 2: Column analysis
    // ========================================================================
    fprintf(stderr, "━━━ FASE 2: Análise por Coluna (sharing entre output neurons) ━━━\n\n");
    fprintf(stderr, "  Para pré-computação: numa coluna fixa de blocos (mesma posição,\n");
    fprintf(stderr, "  todas as linhas), quantos %dB únicos? Menos = mais sharing.\n\n", g_sub_size);

    auto t2 = std::chrono::high_resolution_clock::now();

    std::vector<ColumnResult> col_results;
    int ccnt = 0;

    for (auto & t : gguf.tensors) {
        if (t.type != GGML_Q8_0 || t.data_size == 0) continue;
        if (ccnt >= 15) break;

        size_t nb = t.data_size / Q8_0_BLOCK;
        // ne[0] = inner dim (dot product length), ne[1] = rows (output neurons)
        // blocks_per_row = ne[0] / 32
        size_t bpr = t.ne[0] / 32;
        size_t nrows = t.ne[1];

        if (bpr == 0 || nrows < 32) continue;
        // Verify: bpr * nrows should equal nb (for 2D tensors)
        if (bpr * nrows != nb) continue;

        auto cr = analyze_columns(t.name.c_str(), gguf.tensor_data(t), nb, nrows);
        col_results.push_back(cr);

        if (ccnt < 10) {
            std::string sn = t.name;
            if (sn.size() > 28) sn = sn.substr(0, 13) + ".." + sn.substr(sn.size() - 13);

            fprintf(stderr, "  %-28s [%5zu×%3zu] avg_uniq=%6.0f reuso=%5.1fx  <256:%3zu%% <1k:%3zu%% <4k:%3zu%%\n",
                    sn.c_str(), nrows, bpr,
                    cr.avg_unique, cr.avg_reuse,
                    cr.total_checked > 0 ? cr.cols_under_256 * 100 / cr.total_checked : 0,
                    cr.total_checked > 0 ? cr.cols_under_1024 * 100 / cr.total_checked : 0,
                    cr.total_checked > 0 ? cr.cols_under_4096 * 100 / cr.total_checked : 0);
        }

        ccnt++;
    }

    auto t3 = std::chrono::high_resolution_clock::now();
    double phase2_ms = std::chrono::duration<double, std::milli>(t3 - t2).count();

    if (ccnt > 10) fprintf(stderr, "  ... (%d tensores)\n", ccnt);
    fprintf(stderr, "  FASE 2 concluída em %.1f s\n\n", phase2_ms / 1000.0);

    // ========================================================================
    // Phase 3: Summary
    // ========================================================================
    fprintf(stderr, "━━━ RELATÓRIO FINAL ━━━\n\n");

    double avg_comp = 0, avg_reuse_flat = 0;
    size_t max_uniq = 0;
    for (auto & r : results) {
        avg_comp += r.compression_ratio;
        avg_reuse_flat += r.avg_reuse;
        if (r.max_unique > max_uniq) max_uniq = r.max_unique;
    }
    if (!results.empty()) { avg_comp /= results.size(); avg_reuse_flat /= results.size(); }

    double avg_col_reuse = 0;
    double avg_col_unique = 0;
    for (auto & cr : col_results) { avg_col_reuse += cr.avg_reuse; avg_col_unique += cr.avg_unique; }
    if (!col_results.empty()) { avg_col_reuse /= col_results.size(); avg_col_unique /= col_results.size(); }

    fprintf(stderr, "╔══════════════════════════════════════════════════════════════════════════╗\n");
    fprintf(stderr, "║           Dicionário + Seletores Q8_0 — Viabilidade                     ║\n");
    fprintf(stderr, "╠══════════════════════════════════════════════════════════════════════════╣\n");
    fprintf(stderr, "║                                                                         ║\n");
    fprintf(stderr, "║  COMPRESSÃO DE MEMÓRIA:                                                 ║\n");
    fprintf(stderr, "║    Original:    %8.1f MB                                               ║\n",
            tot_orig / (1024.0*1024.0));
    fprintf(stderr, "║    Comprimido:  %8.1f MB  (dict + seletores)                           ║\n",
            tot_comp / (1024.0*1024.0));
    fprintf(stderr, "║    Economia:    %8.1f MB  (%4.1f%%)                                     ║\n",
            (tot_orig > tot_comp ? tot_orig - tot_comp : 0) / (1024.0*1024.0), avg_comp * 100.0);
    int best_sel = max_uniq <= 256 ? 1 : (max_uniq <= 65536 ? 2 : 4);
    int best_per_blk = 2 + g_n_subs * best_sel;  // d(2B) + n_subs * selector
    fprintf(stderr, "║    Bloco: 34B → %dB (d=2B + %d×sel%dB) = %2.0f%% compressão               ║\n",
            best_per_blk, g_n_subs, best_sel,
            (1.0 - (double)best_per_blk / 34.0) * 100.0);
    fprintf(stderr, "║    Max unique sub-pattern/pos: %zu                                       ║\n", max_uniq);
    fprintf(stderr, "║                                                                         ║\n");
    fprintf(stderr, "║  PRÉ-COMPUTAÇÃO (per-column sharing):                                   ║\n");
    fprintf(stderr, "║    Avg unique patterns per column-position: %.0f                         ║\n", avg_col_unique);
    fprintf(stderr, "║    Avg reuso entre output neurons:          %.1fx                        ║\n", avg_col_reuse);

    if (avg_col_reuse > 1.5) {
    fprintf(stderr, "║    → Pré-computação VIÁVEL (speedup ~%.1fx no MUL_MAT)                  ║\n", avg_col_reuse);
    } else {
    fprintf(stderr, "║    → Pré-computação com reuso limitado (%.1fx)                           ║\n", avg_col_reuse);
    }

    fprintf(stderr, "║                                                                         ║\n");

    // Concrete example: biggest tensor
    if (!col_results.empty()) {
        auto & best = *std::max_element(col_results.begin(), col_results.end(),
            [](const ColumnResult & a, const ColumnResult & b) { return a.avg_reuse < b.avg_reuse; });

        size_t orig_ops = best.n_rows * best.n_cols * g_n_subs;
        size_t grouped_ops = (size_t)(best.avg_unique * best.n_cols * g_n_subs);
        double speedup = (double)orig_ops / grouped_ops;

        fprintf(stderr, "║  Exemplo concreto (%s):                                              ║\n",
                best.name.substr(0, 30).c_str());
        fprintf(stderr, "║    Shape: [%zu rows × %zu cols]                                          ║\n",
                best.n_rows, best.n_cols);
        fprintf(stderr, "║    Sub-dot products original:  %10zu                                 ║\n", orig_ops);
        fprintf(stderr, "║    Sub-dot products agrupado:  %10zu                                 ║\n", grouped_ops);
        fprintf(stderr, "║    Speedup:                    %9.1fx                                ║\n", speedup);
    }

    fprintf(stderr, "║                                                                         ║\n");
    fprintf(stderr, "╚══════════════════════════════════════════════════════════════════════════╝\n\n");

    gguf.cleanup();
    return 0;
}

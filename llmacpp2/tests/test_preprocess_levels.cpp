/**
 * LLMaCPP2 — Análise de Níveis de Pré-Processamento
 *
 * Modelo DedupBlockMap: hash(bloco) → endereço_único
 * Foco: o que pode ser pré-computado no vec_dot Q8_0?
 *
 * Y[i] = Σ_c ( W[i][c].d × X[c].d × int_dot(W[i][c].qs, X[c].qs) )
 *
 * Níveis analisados:
 *   L1: Dedup qs[32] (ignorando scale d) — flat e por coluna
 *   L2: Dedup bloco completo 34B — flat e por coluna
 *   L3: Histograma de frequência int_dot results (range real)
 *   L4: Cross-tensor dedup de qs[32]
 *
 * Usage: ./bin/test_llmacpp2_preprocess <model.gguf>
 */

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <cmath>
#include <string>
#include <vector>
#include <unordered_map>
#include <unordered_set>
#include <algorithm>
#include <chrono>
#include <numeric>
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>

// ============================================================================
// Constants
// ============================================================================

static constexpr size_t Q8_0_BLOCK  = 34;
static constexpr size_t QS_OFFSET   = 2;
static constexpr size_t QS_SIZE     = 32;
static constexpr int    GGML_Q8_0   = 8;

// ============================================================================
// Hash for qs[32] — use FNV-1a on 32 bytes
// ============================================================================

static inline uint64_t hash_qs32(const uint8_t * qs) {
    uint64_t h = 14695981039346656037ULL;
    for (int i = 0; i < 32; i++) {
        h ^= qs[i];
        h *= 1099511628211ULL;
    }
    return h;
}

// ============================================================================
// GGUF minimal parser with mmap (same as dict_analysis)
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
    template<typename T> T rd() { T v; memcpy(&v, map + pos, sizeof(T)); pos += sizeof(T); return v; }
    std::string rd_str() { uint64_t l = rd<uint64_t>(); std::string s((const char*)(map+pos), l); pos += l; return s; }
    void skip_val(uint32_t vt) {
        switch (vt) {
            case 0: case 1: case 7: pos += 1; break;
            case 2: case 3:         pos += 2; break;
            case 4: case 5: case 6: pos += 4; break;
            case 10: case 11: case 12: pos += 8; break;
            case 8: { uint64_t l = rd<uint64_t>(); pos += l; } break;
            case 9: { uint32_t at = rd<uint32_t>(); uint64_t al = rd<uint64_t>();
                      for (uint64_t i = 0; i < al; i++) skip_val(at); } break;
            default: break;
        }
    }
    bool parse() {
        pos = 0;
        rd<uint32_t>(); rd<uint32_t>();
        uint64_t nt = rd<uint64_t>(), nk = rd<uint64_t>();
        for (uint64_t i = 0; i < nk; i++) { rd_str(); skip_val(rd<uint32_t>()); }
        tensors.resize(nt);
        for (uint64_t i = 0; i < nt; i++) {
            tensors[i].name = rd_str();
            uint32_t nd = rd<uint32_t>();
            tensors[i].ne[0]=tensors[i].ne[1]=tensors[i].ne[2]=tensors[i].ne[3]=1;
            for (uint32_t d = 0; d < nd; d++) tensors[i].ne[d] = rd<uint64_t>();
            tensors[i].type = rd<uint32_t>();
            tensors[i].offset = rd<uint64_t>();
            if (tensors[i].type == GGML_Q8_0) {
                size_t nblk = (tensors[i].ne[0]*tensors[i].ne[1]*tensors[i].ne[2]*tensors[i].ne[3]) / 32;
                tensors[i].data_size = nblk * Q8_0_BLOCK;
            } else tensors[i].data_size = 0;
        }
        data_start = ((pos + 31) / 32) * 32;
        return true;
    }
};

// ============================================================================
// Helper: short name
// ============================================================================

static std::string short_name(const std::string & name) {
    std::string s = name;
    if (s.size() > 30) s = s.substr(0, 14) + ".." + s.substr(s.size() - 14);
    return s;
}

// ============================================================================
// L1: qs[32] dedup — per tensor FLAT + per COLUMN
// ============================================================================

struct L1Result {
    std::string name;
    size_t n_blocks;
    size_t n_rows, n_cols;  // n_cols = blocks_per_row

    // Flat: unique qs[32] across entire tensor
    size_t flat_unique_qs32;
    size_t flat_unique_full34;
    double flat_qs32_dedup;  // 1.0 - unique/total

    // Column: unique qs[32] per column (averaged over sampled columns)
    double col_avg_unique_qs32;
    double col_avg_reuse_qs32;
    double col_avg_unique_full34;
    double col_avg_reuse_full34;
    size_t col_qs32_under_256;
    size_t col_qs32_under_1024;
    size_t col_checked;

    // Unique scales
    size_t unique_scales;
    // Blocks with same qs but different d (scale-separated gain)
    size_t same_qs_diff_d;
};

static L1Result analyze_l1(const GGUFTensor & t, const uint8_t * data) {
    L1Result r = {};
    r.name = t.name;
    r.n_blocks = t.data_size / Q8_0_BLOCK;
    r.n_rows = t.ne[1];
    r.n_cols = t.ne[0] / 32;  // blocks per row

    // --- FLAT analysis: unique qs[32] and full 34B blocks ---
    {
        // qs[32] dedup: hash the 32 quantized bytes (ignoring scale)
        std::unordered_map<uint64_t, uint32_t> qs_map;
        qs_map.reserve(std::min(r.n_blocks, size_t(4000000)));

        // full 34B dedup
        struct Hash34 {
            size_t operator()(uint64_t h) const { return h; }
        };
        std::unordered_map<uint64_t, uint32_t, Hash34> full_map;
        full_map.reserve(std::min(r.n_blocks, size_t(4000000)));

        // Scale diversity
        std::unordered_map<uint16_t, uint32_t> scale_map;
        scale_map.reserve(65536);

        // Track: how many blocks have same qs[32] but different scale?
        // We use a map: qs_hash → set of scales seen
        std::unordered_map<uint64_t, uint16_t> qs_first_scale;
        size_t same_qs_diff_d = 0;

        for (size_t i = 0; i < r.n_blocks; i++) {
            const uint8_t * blk = data + i * Q8_0_BLOCK;

            // Scale
            uint16_t d;
            memcpy(&d, blk, 2);
            scale_map[d]++;

            // qs[32] hash
            uint64_t qh = hash_qs32(blk + QS_OFFSET);
            qs_map[qh]++;

            // Check if same qs but different scale
            auto it = qs_first_scale.find(qh);
            if (it == qs_first_scale.end()) {
                qs_first_scale[qh] = d;
            } else if (it->second != d) {
                same_qs_diff_d++;
            }

            // Full 34B hash
            uint64_t fh = hash_qs32(blk);  // first 32B
            fh ^= (uint64_t(d) << 48) | (uint64_t(d) << 32) | (fh >> 17);
            fh *= 1099511628211ULL;
            full_map[fh]++;
        }

        r.flat_unique_qs32 = qs_map.size();
        r.flat_unique_full34 = full_map.size();
        r.flat_qs32_dedup = 1.0 - (double)r.flat_unique_qs32 / r.n_blocks;
        r.unique_scales = scale_map.size();
        r.same_qs_diff_d = same_qs_diff_d;
    }

    // --- COLUMN analysis: unique qs[32] per column ---
    if (r.n_cols > 0 && r.n_rows >= 32) {
        size_t step = r.n_cols > 64 ? r.n_cols / 64 : 1;

        std::unordered_map<uint64_t, uint32_t> col_qs_map;
        std::unordered_map<uint64_t, uint32_t> col_full_map;
        col_qs_map.reserve(r.n_rows);
        col_full_map.reserve(r.n_rows);

        double qs_usum = 0, full_usum = 0;
        size_t checked = 0;
        size_t under_256 = 0, under_1024 = 0;

        for (size_t c = 0; c < r.n_cols; c += step) {
            col_qs_map.clear();
            col_full_map.clear();

            for (size_t row = 0; row < r.n_rows; row++) {
                size_t bidx = row * r.n_cols + c;
                const uint8_t * blk = data + bidx * Q8_0_BLOCK;

                uint64_t qh = hash_qs32(blk + QS_OFFSET);
                col_qs_map[qh]++;

                uint16_t d;
                memcpy(&d, blk, 2);
                uint64_t fh = qh ^ (uint64_t(d) << 48) | (uint64_t(d) << 32) | (qh >> 17);
                fh *= 1099511628211ULL;
                col_full_map[fh]++;
            }

            qs_usum += col_qs_map.size();
            full_usum += col_full_map.size();
            if (col_qs_map.size() < 256) under_256++;
            if (col_qs_map.size() < 1024) under_1024++;
            checked++;
        }

        r.col_avg_unique_qs32 = checked > 0 ? qs_usum / checked : r.n_rows;
        r.col_avg_reuse_qs32  = r.col_avg_unique_qs32 > 0 ? (double)r.n_rows / r.col_avg_unique_qs32 : 1.0;
        r.col_avg_unique_full34 = checked > 0 ? full_usum / checked : r.n_rows;
        r.col_avg_reuse_full34  = r.col_avg_unique_full34 > 0 ? (double)r.n_rows / r.col_avg_unique_full34 : 1.0;
        r.col_qs32_under_256 = under_256;
        r.col_qs32_under_1024 = under_1024;
        r.col_checked = checked;
    }

    return r;
}

// ============================================================================
// L2: Simulated int_dot distribution analysis
//     For a sample of columns, compute the range/distribution of partial
//     int_dot results to understand cacheability
// ============================================================================

struct L2Result {
    std::string name;
    size_t n_rows, n_cols;

    // int_dot statistics across sampled columns
    int32_t min_dot, max_dot;
    double  avg_abs_dot;
    size_t  unique_dot_values;  // how many unique int_dot results?

    // If we simulated X as random: how many unique int_dot results per column?
    double  col_avg_unique_dots;
    double  col_avg_dot_reuse;
};

static L2Result analyze_l2(const GGUFTensor & t, const uint8_t * data) {
    L2Result r = {};
    r.name = t.name;
    r.n_rows = t.ne[1];
    r.n_cols = t.ne[0] / 32;

    if (r.n_cols == 0 || r.n_rows < 32) return r;

    // Generate a fixed pseudo-random "input block" to simulate X
    // We use a simple PRNG to create realistic int8 values
    int8_t sim_x[32];
    uint32_t seed = 12345;
    for (int i = 0; i < 32; i++) {
        seed = seed * 1103515245 + 12345;
        // Q8_0 input values typically cluster around 0, use narrow distribution
        sim_x[i] = (int8_t)((seed >> 16) % 41 - 20);  // range [-20, 20]
    }

    // Sample columns
    size_t step = r.n_cols > 32 ? r.n_cols / 32 : 1;

    r.min_dot = INT32_MAX;
    r.max_dot = INT32_MIN;
    double abs_sum = 0;
    size_t total_dots = 0;

    std::unordered_map<int32_t, uint32_t> dot_values;
    dot_values.reserve(r.n_rows);

    double col_usum = 0;
    size_t col_cnt = 0;

    for (size_t c = 0; c < r.n_cols; c += step) {
        dot_values.clear();

        for (size_t row = 0; row < r.n_rows; row++) {
            size_t bidx = row * r.n_cols + c;
            const int8_t * qs = (const int8_t *)(data + bidx * Q8_0_BLOCK + QS_OFFSET);

            int32_t dot = 0;
            for (int k = 0; k < 32; k++) {
                dot += (int32_t)qs[k] * (int32_t)sim_x[k];
            }

            dot_values[dot]++;
            if (dot < r.min_dot) r.min_dot = dot;
            if (dot > r.max_dot) r.max_dot = dot;
            abs_sum += std::abs(dot);
            total_dots++;
        }

        col_usum += dot_values.size();
        col_cnt++;
    }

    r.avg_abs_dot = total_dots > 0 ? abs_sum / total_dots : 0;
    r.unique_dot_values = dot_values.size();  // from last column (rough estimate)
    r.col_avg_unique_dots = col_cnt > 0 ? col_usum / col_cnt : r.n_rows;
    r.col_avg_dot_reuse   = r.col_avg_unique_dots > 0 ? (double)r.n_rows / r.col_avg_unique_dots : 1.0;

    return r;
}

// ============================================================================
// L3: Cross-tensor qs[32] dedup
// ============================================================================

struct CrossTensorResult {
    size_t total_blocks;
    size_t total_unique_qs32;
    size_t total_unique_full34;
    double qs32_dedup_ratio;
    double full34_dedup_ratio;

    // Per-type breakdown
    struct TypeStats {
        std::string type_name;
        size_t blocks;
        size_t unique_qs32;
        double dedup;
    };
    std::vector<TypeStats> by_type;
};

// ============================================================================
// Main
// ============================================================================

int main(int argc, char ** argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage: %s <model.gguf>\n", argv[0]);
        return 1;
    }

    fprintf(stderr, "\n");
    fprintf(stderr, "╔══════════════════════════════════════════════════════════════════════╗\n");
    fprintf(stderr, "║   LLMaCPP2 — Análise de Níveis de Pré-Processamento Q8_0           ║\n");
    fprintf(stderr, "╚══════════════════════════════════════════════════════════════════════╝\n\n");

    GGUFFile gguf;
    if (!gguf.open(argv[1])) return 1;

    fprintf(stderr, "  Arquivo: %.1f GB, %zu tensores\n",
            gguf.file_size / (1024.0*1024.0*1024.0), gguf.tensors.size());

    size_t q8n = 0;
    for (auto & t : gguf.tensors) if (t.type == GGML_Q8_0 && t.data_size > 0) q8n++;
    fprintf(stderr, "  Q8_0: %zu tensores\n\n", q8n);

    // ========================================================================
    // LEVEL 1: qs[32] dedup (scale-separated) — FLAT + COLUMN
    // ========================================================================
    fprintf(stderr, "━━━ NÍVEL 1: Dedup qs[32] (scale separado) ━━━\n\n");
    fprintf(stderr, "  Pergunta: Se ignorarmos scale d e focarmos só nos 32 bytes\n");
    fprintf(stderr, "  quantizados (qs[32]), quantos são únicos?\n\n");

    auto t0 = std::chrono::high_resolution_clock::now();

    std::vector<L1Result> l1_results;

    // Cross-tensor tracking
    std::unordered_map<uint64_t, uint32_t> global_qs_map;
    std::unordered_map<uint64_t, uint32_t> global_full_map;
    global_qs_map.reserve(8000000);
    global_full_map.reserve(8000000);

    size_t total_blocks = 0;
    int cnt = 0;

    fprintf(stderr, "  %-30s %9s | %8s %6s %6s | %7s %6s | %8s %6s | same_qs\n",
            "Tensor", "blocks", "qs32_unq", "dedup", "scales", "col_unq", "reuse",
            "ful_unq", "reuse", "diff_d");
    fprintf(stderr, "  %-30s %9s | %8s %6s %6s | %7s %6s | %8s %6s | -------\n",
            "------------------------------", "---------", "--------", "------", "------",
            "-------", "------", "--------", "------");

    for (auto & t : gguf.tensors) {
        if (t.type != GGML_Q8_0 || t.data_size == 0) continue;

        const uint8_t * tdata = gguf.tensor_data(t);
        size_t nb = t.data_size / Q8_0_BLOCK;

        auto r = analyze_l1(t, tdata);
        l1_results.push_back(r);
        total_blocks += nb;

        // Add to global maps
        for (size_t i = 0; i < nb; i++) {
            const uint8_t * blk = tdata + i * Q8_0_BLOCK;
            uint64_t qh = hash_qs32(blk + QS_OFFSET);
            global_qs_map[qh]++;

            uint16_t d; memcpy(&d, blk, 2);
            uint64_t fh = qh ^ (uint64_t(d) << 48) | (uint64_t(d) << 32) | (qh >> 17);
            fh *= 1099511628211ULL;
            global_full_map[fh]++;
        }

        if (cnt < 20) {
            fprintf(stderr, "  %-30s %9zu | %7zuk %5.1f%% %5zuk | %7.0f %5.1fx | %7.0f %5.1fx | %zu\n",
                    short_name(r.name).c_str(), nb,
                    r.flat_unique_qs32 / 1000, r.flat_qs32_dedup * 100,
                    r.unique_scales / 1000,
                    r.col_avg_unique_qs32, r.col_avg_reuse_qs32,
                    r.col_avg_unique_full34, r.col_avg_reuse_full34,
                    r.same_qs_diff_d);
        }

        cnt++;
        if (cnt % 50 == 0) fprintf(stderr, "  ... %d/%zu\n", cnt, q8n);
    }

    auto t1 = std::chrono::high_resolution_clock::now();
    fprintf(stderr, "\n  NÍVEL 1 concluído em %.1f s\n\n",
            std::chrono::duration<double>(t1 - t0).count());

    // ========================================================================
    // Cross-tensor summary
    // ========================================================================
    fprintf(stderr, "  ── CROSS-TENSOR (todos os Q8_0 juntos) ──\n");
    fprintf(stderr, "  Total blocos:        %zu\n", total_blocks);
    fprintf(stderr, "  Unique qs[32]:       %zu (%.1f%% dedup)\n",
            global_qs_map.size(),
            (1.0 - (double)global_qs_map.size() / total_blocks) * 100.0);
    fprintf(stderr, "  Unique full 34B:     %zu (%.1f%% dedup)\n",
            global_full_map.size(),
            (1.0 - (double)global_full_map.size() / total_blocks) * 100.0);

    // How many qs[32] patterns appear in multiple tensors?
    size_t multi_tensor = 0;
    for (auto & kv : global_qs_map) if (kv.second > 1) multi_tensor++;
    fprintf(stderr, "  qs[32] with count>1: %zu (%.1f%%)\n",
            multi_tensor, (double)multi_tensor / global_qs_map.size() * 100.0);

    // Top-N most frequent qs[32] patterns
    std::vector<std::pair<uint64_t, uint32_t>> top_qs(global_qs_map.begin(), global_qs_map.end());
    std::partial_sort(top_qs.begin(),
                      top_qs.begin() + std::min(size_t(10), top_qs.size()),
                      top_qs.end(),
                      [](const auto & a, const auto & b) { return a.second > b.second; });

    fprintf(stderr, "\n  Top-10 qs[32] mais frequentes:\n");
    for (int i = 0; i < std::min(10, (int)top_qs.size()); i++) {
        fprintf(stderr, "    #%d: hash=%016lx  count=%u (%.4f%%)\n",
                i + 1, top_qs[i].first, top_qs[i].second,
                (double)top_qs[i].second / total_blocks * 100.0);
    }

    // Free global maps before L2
    global_qs_map.clear();
    global_full_map.clear();

    fprintf(stderr, "\n");

    // ========================================================================
    // LEVEL 2: int_dot distribution (simulated input)
    // ========================================================================
    fprintf(stderr, "━━━ NÍVEL 2: Distribuição de int_dot (input simulado) ━━━\n\n");
    fprintf(stderr, "  Para cada coluna c, se X[c] é fixo, quantos resultados\n");
    fprintf(stderr, "  int_dot(W[row][c].qs, X[c].qs) são únicos?\n\n");

    auto t2 = std::chrono::high_resolution_clock::now();

    std::vector<L2Result> l2_results;
    cnt = 0;

    fprintf(stderr, "  %-30s %8s | %10s %10s %10s | %7s %6s\n",
            "Tensor", "rows", "dot_min", "dot_max", "avg|dot|", "unq/col", "reuse");
    fprintf(stderr, "  %-30s %8s | %10s %10s %10s | %7s %6s\n",
            "------------------------------", "--------", "----------", "----------",
            "----------", "-------", "------");

    for (auto & t : gguf.tensors) {
        if (t.type != GGML_Q8_0 || t.data_size == 0) continue;
        if (cnt >= 20) break;

        size_t bpr = t.ne[0] / 32;
        size_t nrows = t.ne[1];
        if (bpr == 0 || nrows < 32) { cnt++; continue; }
        if (bpr * nrows != t.data_size / Q8_0_BLOCK) { cnt++; continue; }

        auto r = analyze_l2(t, gguf.tensor_data(t));
        l2_results.push_back(r);

        fprintf(stderr, "  %-30s %8zu | %10d %10d %10.0f | %7.0f %5.1fx\n",
                short_name(r.name).c_str(), r.n_rows,
                r.min_dot, r.max_dot, r.avg_abs_dot,
                r.col_avg_unique_dots, r.col_avg_dot_reuse);

        cnt++;
    }

    auto t3 = std::chrono::high_resolution_clock::now();
    fprintf(stderr, "\n  NÍVEL 2 concluído em %.1f s\n\n",
            std::chrono::duration<double>(t3 - t2).count());

    // ========================================================================
    // LEVEL 3: Aggregate summary — viability assessment
    // ========================================================================
    fprintf(stderr, "━━━ NÍVEL 3: Avaliação de Viabilidade de Pré-Processamento ━━━\n\n");

    // Aggregate L1 results
    double tot_flat_dedup = 0, tot_col_reuse_qs = 0, tot_col_reuse_full = 0;
    size_t tot_same_qs_diff_d = 0;
    int l1_cnt = 0;

    // Separate by tensor type (attn_q, attn_k, attn_v, attn_output, ffn_gate, ffn_up, ffn_down)
    struct TypeAgg {
        std::string type;
        int count;
        double flat_dedup_sum, col_reuse_qs_sum, col_reuse_full_sum;
        size_t same_qs_diff_d_sum;
        size_t blocks_sum;
    };
    std::vector<TypeAgg> type_aggs;

    auto get_type = [](const std::string & name) -> std::string {
        if (name.find("attn_q.") != std::string::npos) return "attn_q";
        if (name.find("attn_k.") != std::string::npos) return "attn_k";
        if (name.find("attn_v.") != std::string::npos) return "attn_v";
        if (name.find("attn_output.") != std::string::npos) return "attn_out";
        if (name.find("ffn_gate.") != std::string::npos) return "ffn_gate";
        if (name.find("ffn_up.") != std::string::npos) return "ffn_up";
        if (name.find("ffn_down.") != std::string::npos) return "ffn_down";
        if (name.find("token_embd") != std::string::npos) return "tok_embd";
        if (name.find("output.") != std::string::npos) return "output";
        return "other";
    };

    std::unordered_map<std::string, TypeAgg> type_map;

    for (auto & r : l1_results) {
        tot_flat_dedup += r.flat_qs32_dedup;
        tot_col_reuse_qs += r.col_avg_reuse_qs32;
        tot_col_reuse_full += r.col_avg_reuse_full34;
        tot_same_qs_diff_d += r.same_qs_diff_d;
        l1_cnt++;

        std::string tp = get_type(r.name);
        auto & a = type_map[tp];
        a.type = tp;
        a.count++;
        a.flat_dedup_sum += r.flat_qs32_dedup;
        a.col_reuse_qs_sum += r.col_avg_reuse_qs32;
        a.col_reuse_full_sum += r.col_avg_reuse_full34;
        a.same_qs_diff_d_sum += r.same_qs_diff_d;
        a.blocks_sum += r.n_blocks;
    }

    fprintf(stderr, "  ┌─ Por tipo de tensor (média) ────────────────────────────────────────┐\n");
    fprintf(stderr, "  │ %-10s %5s %8s | %10s | %10s | %12s  │\n",
            "Tipo", "N", "blocos", "qs32_dedup", "col_reuse", "same_qs_dif_d");
    fprintf(stderr, "  │ %-10s %5s %8s | %10s | %10s | %12s  │\n",
            "----------", "-----", "--------", "----------", "----------", "------------");

    for (auto & kv : type_map) {
        auto & a = kv.second;
        fprintf(stderr, "  │ %-10s %5d %7zuk | %9.1f%% | %9.1fx | %12zu  │\n",
                a.type.c_str(), a.count, a.blocks_sum / 1000,
                a.count > 0 ? a.flat_dedup_sum / a.count * 100 : 0,
                a.count > 0 ? a.col_reuse_qs_sum / a.count : 1.0,
                a.same_qs_diff_d_sum);
    }
    fprintf(stderr, "  └────────────────────────────────────────────────────────────────────┘\n\n");

    // Aggregate L2 results
    double tot_dot_reuse = 0;
    int l2_cnt = 0;
    for (auto & r : l2_results) {
        tot_dot_reuse += r.col_avg_dot_reuse;
        l2_cnt++;
    }

    // Final verdict
    fprintf(stderr, "╔══════════════════════════════════════════════════════════════════════╗\n");
    fprintf(stderr, "║              RESUMO — Pré-Processamento DedupBlockMap               ║\n");
    fprintf(stderr, "╠══════════════════════════════════════════════════════════════════════╣\n");
    fprintf(stderr, "║                                                                      ║\n");
    fprintf(stderr, "║  DEDUP qs[32] (flat, todo tensor):                                   ║\n");
    fprintf(stderr, "║    Avg dedup: %5.1f%%                                                 ║\n",
            l1_cnt > 0 ? tot_flat_dedup / l1_cnt * 100 : 0);
    fprintf(stderr, "║    Blocos com mesmo qs mas d diferente: %zu                           ║\n",
            tot_same_qs_diff_d);
    fprintf(stderr, "║                                                                      ║\n");
    fprintf(stderr, "║  REUSO POR COLUNA (qs[32]):                                          ║\n");
    fprintf(stderr, "║    Avg reuse:  %5.1fx                                                ║\n",
            l1_cnt > 0 ? tot_col_reuse_qs / l1_cnt : 1.0);
    fprintf(stderr, "║    → Se reuse > 1: int_dot pode ser cachado por coluna                ║\n");
    fprintf(stderr, "║                                                                      ║\n");
    fprintf(stderr, "║  REUSO int_dot (input simulado):                                     ║\n");
    fprintf(stderr, "║    Avg reuse:  %5.1fx                                                ║\n",
            l2_cnt > 0 ? tot_dot_reuse / l2_cnt : 1.0);
    fprintf(stderr, "║    → Quantos rows produzem o mesmo int_dot result                    ║\n");
    fprintf(stderr, "║                                                                      ║\n");

    if ((l1_cnt > 0 ? tot_col_reuse_qs / l1_cnt : 1.0) > 1.3) {
        fprintf(stderr, "║  ✓ VIÁVEL: Pré-computação de int_dot por coluna com grouping        ║\n");
    } else {
        fprintf(stderr, "║  ✗ Reuso de qs[32] por coluna insuficiente para grouping            ║\n");
    }

    if (tot_same_qs_diff_d > total_blocks * 0.01) {
        fprintf(stderr, "║  ✓ VIÁVEL: Separação scale/qs permite dedup adicional               ║\n");
    } else {
        fprintf(stderr, "║  ✗ Separação scale/qs não traz ganho significativo                  ║\n");
    }

    if ((l2_cnt > 0 ? tot_dot_reuse / l2_cnt : 1.0) > 1.3) {
        fprintf(stderr, "║  ✓ VIÁVEL: Cache de resultado int_dot (output-level dedup)          ║\n");
    } else {
        fprintf(stderr, "║  ✗ Resultados int_dot muito diversos para caching                   ║\n");
    }

    fprintf(stderr, "║                                                                      ║\n");
    fprintf(stderr, "╚══════════════════════════════════════════════════════════════════════╝\n\n");

    gguf.cleanup();
    return 0;
}

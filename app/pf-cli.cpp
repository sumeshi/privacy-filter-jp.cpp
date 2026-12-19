// pf-cli — inspect and run the privacy-filter model.
#include "gguf_loader.h"
#include "pf.h"
#include "json11.hpp"
#include "labels.h"
#include "mask.h"
#include "version.h"
#include "model.h"
#include "ner.h"
#include "tokenizer.h"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#ifdef _WIN32
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  include <fcntl.h>
#  include <io.h>
#  include <windows.h>
#endif

static int info(const char * path) {
    pf::model_file mf;
    if (!mf.open(path, /*with_data =*/ false)) {
        std::fprintf(stderr, "error: %s\n", mf.error.c_str());
        return 1;
    }
    const pf::hparams & h = mf.hp;
    std::printf("arch            openai-privacy-filter\n");
    std::printf("kv pairs        %lld\n", (long long) gguf_get_n_kv(mf.guf));
    std::printf("tensors         %lld\n", (long long) gguf_get_n_tensors(mf.guf));
    std::printf("layers          %d\n", h.n_layer);
    std::printf("d_model         %d\n", h.n_embd);
    std::printf("heads           %d q / %d kv, head_dim %d\n", h.n_head, h.n_head_kv, h.n_rot);
    std::printf("experts         %d, top-%d, ff %d\n", h.n_expert, h.n_expert_used, h.n_ff_exp);
    std::printf("swa radius      %d (band diameter %d)\n", h.swa_radius, 2 * h.swa_radius);
    std::printf("rope            theta %.0f, yarn x%.0f (beta %.0f/%.0f, orig_ctx %d, truncate %s)\n",
                h.rope_freq_base, h.yarn_factor, h.yarn_beta_fast, h.yarn_beta_slow,
                h.n_ctx_orig, h.yarn_truncate ? "true" : "false");
    std::printf("rms_eps         %g\n", h.rms_eps);
    std::printf("labels          %d (%s ... %s)\n", h.n_cls,
                mf.labels.front().c_str(), mf.labels.back().c_str());
    return 0;
}

static bool read_i32(const std::string & path, std::vector<int32_t> & out) {
    FILE * f = std::fopen(path.c_str(), "rb");
    if (!f) return false;
    std::fseek(f, 0, SEEK_END);
    long sz = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    out.resize(sz / sizeof(int32_t));
    size_t got = std::fread(out.data(), sizeof(int32_t), out.size(), f);
    std::fclose(f);
    return got == out.size();
}

static bool dump_taps(const pf::tap_map & taps, int64_t n_tok, const std::string & dir) {
    std::string meta = "{\n \"n_tok\": " + std::to_string(n_tok) + ",\n \"taps\": {";
    bool first = true;
    for (const auto & [name, d] : taps) {
        const bool is_i32 = !d.i32.empty();
        const std::string path = dir + "/" + name + (is_i32 ? ".i32" : ".f32");
        FILE * f = std::fopen(path.c_str(), "wb");
        if (!f) {
            std::fprintf(stderr, "cannot write %s\n", path.c_str());
            return false;
        }
        if (is_i32) std::fwrite(d.i32.data(), sizeof(int32_t), d.i32.size(), f);
        else        std::fwrite(d.f32.data(), sizeof(float),   d.f32.size(), f);
        std::fclose(f);
        meta += std::string(first ? "" : ",") + "\n  \"" + name + "\": {\"shape\": [" +
                std::to_string(d.n_rows) + ", " + std::to_string(d.n_cols) +
                "], \"dtype\": \"" + (is_i32 ? "i32" : "f32") + "\"}";
        first = false;
    }
    meta += "\n }\n}\n";
    FILE * f = std::fopen((dir + "/meta.json").c_str(), "wb");
    if (!f) return false;
    std::fwrite(meta.data(), 1, meta.size(), f);
    std::fclose(f);
    return true;
}

// Differential-test workhorse: read a pack of texts ([u32 n] then per text
// [u32 len][bytes]), tokenize each (vocab only, no weights), write a pack of
// results ([u32 n_tok][ids i32 x n][offsets i32 x 2n] per text).
static int tok_batch(const char * gguf, const char * in_path, const char * out_path) {
    pf::model_file mf;
    if (!mf.open(gguf, /*with_data =*/ false)) {
        std::fprintf(stderr, "%s\n", mf.error.c_str());
        return 1;
    }
    pf::tokenizer tk;
    if (!tk.load(mf.guf)) {
        std::fprintf(stderr, "%s\n", tk.error.c_str());
        return 1;
    }
    FILE * in = std::fopen(in_path, "rb");
    FILE * out = std::fopen(out_path, "wb");
    if (!in || !out) {
        std::fprintf(stderr, "cannot open %s / %s\n", in_path, out_path);
        return 1;
    }
    uint32_t n_texts = 0;
    if (std::fread(&n_texts, 4, 1, in) != 1) return 1;
    std::vector<char> buf;
    for (uint32_t i = 0; i < n_texts; i++) {
        uint32_t len = 0;
        if (std::fread(&len, 4, 1, in) != 1) return 1;
        buf.resize(len);
        if (len && std::fread(buf.data(), 1, len, in) != len) return 1;
        const auto toks = tk.encode(buf.data(), len);
        const uint32_t n = (uint32_t) toks.size();
        std::fwrite(&n, 4, 1, out);
        for (const auto & t : toks) std::fwrite(&t.id, 4, 1, out);
        for (const auto & t : toks) {
            std::fwrite(&t.start, 4, 1, out);
            std::fwrite(&t.end, 4, 1, out);
        }
    }
    std::fclose(in);
    std::fclose(out);
    return 0;
}

using json11::Json;
using pf::cli::detection;

static Json entity_json(const std::string & text, const detection & e, int prefix_bytes = 0) {
    Json::object o{{"entity_group", e.label}, {"start", e.start + prefix_bytes}, {"end", e.end + prefix_bytes},
                   {"score", e.score}, {"text", text.substr(e.start, e.end - e.start)}};
    if (e.rule) o["source"] = "rule";
    return o;
}

static int usage(int rc = 2) {
    FILE * out = rc == 0 ? stdout : stderr;
    std::fprintf(out,
        "Usage\n"
        "  pf-cli mask     input.txt   [--model PATH] [options]   Save input.masked.txt\n"
        "  pf-cli redact   [input.txt] [--model PATH] [options]   Write masked text to stdout\n"
        "  pf-cli classify [input.txt] [--model PATH] [options]   Write detections as JSON\n"
        "  pf-cli info                 [--model PATH]             Show model metadata\n"
        "  pf-cli --version                                       Show build and model URL\n"
        "\n"
        "The default model is %s beside pf-cli.\n"
        "redact and classify read stdin when no file is given.\n"
        "\n"
        "Detection options\n"
        "  --model-only           Disable structured rules and the address threshold override\n"
        "  --threshold N          Set a common threshold (defaults to 0.5, or 0.85 for addresses)\n"
        "  --label-threshold LABEL=N  Override a threshold, e.g. private_email=0.4 (repeatable)\n"
        "  --device DEVICE        cpu (default), gpu, cuda, vulkan, cuda:N or vulkan:N\n"
        "  --threads N|auto       CPU threads (default auto)\n"
        "  --window N|auto        Tokens per window (default 4096)\n"
        "\n"
        "mask and redact\n"
        "  --labels               Use labels such as [PERSON] and [ADDRESS]\n"
        "  --replacement TEXT     Set the replacement string (default ***)\n"
        "\n"
        "redact and classify\n"
        "  --jsonl                Read one {\"text\":\"...\"} record per line from a file or stdin\n"
        "  --batch-tokens N       Pack short JSONL records (1-1024, off by default)\n",
        pf::app::model);
    return rc;
}

struct text_cli_args : pf::app::options {
    std::string model;
    std::string input;
    bool jsonl = false;
    int batch_tokens = 0;
};

static bool parse_float(const char * s, float & out) {
    if (!s || !*s) return false;
    char * end = nullptr;
    const float v = std::strtof(s, &end);
    if (!end || *end != '\0' || !std::isfinite(v) || v < 0 || v > 1) return false;
    out = v;
    return true;
}

static bool parse_text_args(int argc, char ** argv, text_cli_args & out) {
    const std::string command = argv[1];
    bool replacement_set = false;
    pf::app::thresholds custom;
    for (int i = 2; i < argc; i++) {
        const std::string a = argv[i];
        if (a == "--model") {
            if (!out.model.empty() || ++i >= argc || !*argv[i] || argv[i][0] == '-') {
                std::fprintf(stderr, "Specify --model PATH once.\n");
                return false;
            }
            out.model = argv[i];
        } else if (command == "info") {
            return false;
        } else if (a == "--model-only") {
            out.model_only = true;
            out.overrides.clear();
        } else if (a == "--threshold" || a == "-t") {
            if (++i >= argc || !parse_float(argv[i], out.threshold)) return false;
            out.overrides.clear();
        } else if (a == "--label-threshold") {
            if (++i >= argc) return false;
            const std::string spec = argv[i];
            const auto eq = spec.find('=');
            float v;
            if (eq == std::string::npos || !parse_float(spec.c_str() + eq + 1, v)) return false;
            const auto label = spec.substr(0, eq);
            if (label != "private_address" && label != "private_person" && label != "private_email" &&
                label != "private_date" && label != "private_phone" && label != "private_url" &&
                label != "account_number" && label != "secret") return false;
            custom[label] = v;
        } else if (a == "--jsonl" && command != "mask") {
            out.jsonl = true;
        } else if (a == "--batch-tokens") {
            if (++i >= argc) return false;
            const std::string v = argv[i];
            const auto end = v.data() + v.size();
            const auto parsed = std::from_chars(v.data(), end, out.batch_tokens);
            if (parsed.ec != std::errc() || parsed.ptr != end ||
                out.batch_tokens < 1 || out.batch_tokens > 1024) return false;
        } else if (a == "--window" || a == "--threads") {
            if (++i >= argc) return false;
            int & n = a == "--threads" ? out.threads : out.window;
            const std::string v = argv[i];
            if (v == "auto") n = 0;
            else {
                const auto end = v.data() + v.size();
                const auto parsed = std::from_chars(v.data(), end, n);
                if (out.threads > GGML_MAX_N_THREADS || parsed.ec != std::errc() || parsed.ptr != end || n < 1) return false;
            }
        } else if (a == "--device" || a == "-d") {
            if (++i >= argc) return false;
            out.device = argv[i];
        } else if (a == "--labels" && command != "classify") {
            out.labels = true;
        } else if (a == "--replacement" && command != "classify") {
            if (++i >= argc) return false;
            out.replacement = argv[i];
            replacement_set = true;
        } else if (a.empty() || a[0] == '-' || !out.input.empty()) {
            return false;
        } else {
            out.input = a;
        }
    }
    if (command == "mask" && out.input.empty()) return false;
    if ((out.batch_tokens && !out.jsonl) || (out.labels && replacement_set)) return false;
    if (!out.input.empty()) {
        auto ext = std::filesystem::u8path(out.input).extension().u8string();
        for (auto & c : ext) if (c >= 'A' && c <= 'Z') c += 'a' - 'A';
        if (ext == ".gguf") {
            std::fprintf(stderr, "Specify the model with --model PATH.\n");
            return false;
        }
        if (out.jsonl && ext != ".jsonl") return false;
    }
    for (const auto & item : custom) out.overrides[item.first] = item.second;
    if (out.model.empty())
        out.model = pf::app::default_model(std::filesystem::u8path(argv[0])).u8string();
    return true;
}

static bool read_stdin(std::string & text, bool & bom) {
    char buf[65536];
    size_t r;
    while ((r = std::fread(buf, 1, sizeof(buf), stdin)) > 0) text.append(buf, r);
    if (std::ferror(stdin)) return false;
    if (text.size() > INT32_MAX) return false;
    bom = text.compare(0, 3, "\xef\xbb\xbf") == 0;
    if (bom) text.erase(0, 3);
    return true;
}

static bool write_result(const text_cli_args & a, const std::string & text, bool classify,
                         std::vector<pf_entity> & ents, bool bom = false) {
    const auto hits = pf::app::detections(text, ents, a);
    std::string result;
    if (classify) {
        Json::array spans;
        for (const auto & e : hits) spans.push_back(entity_json(text, e, bom ? 3 : 0));
        result = Json(std::move(spans)).dump();
    } else {
        result = pf::app::redact(text, hits, a);
        if (a.jsonl) result = Json(Json::object{{"text", std::move(result)}}).dump();
    }
    if (!classify && !a.jsonl) {
        if (bom) std::cout << "\xef\xbb\xbf";
        std::cout << result << std::flush;
    } else {
        std::cout << result << '\n' << std::flush;
    }
    return std::cout.good();
}

static int run_text_mode(bool classify_mode, const text_cli_args & a) {
#ifdef _WIN32
    if (!a.jsonl && a.input.empty()) _setmode(_fileno(stdin), _O_BINARY);
    if (!a.jsonl && !classify_mode) _setmode(_fileno(stdout), _O_BINARY);
#endif
    std::string line;
    bool bom = false;
    std::ifstream file;
    if (!a.input.empty()) {
        const auto input = std::filesystem::u8path(a.input);
        if (a.jsonl) {
            file.open(input);
            if (!file) {
                std::fprintf(stderr, "Cannot open the JSONL file.\n");
                return 1;
            }
        } else {
            const auto error = pf::app::read_text_file(input, line, bom);
            if (!error.empty()) {
                std::fprintf(stderr, "%s\n", error.c_str());
                return 1;
            }
        }
    }

    std::unique_ptr<pf_ctx, decltype(&pf_free)> ctx(pf_load(a.model.c_str(), a.device.c_str(), a.threads), pf_free);
    if (const auto * error = pf_last_error(ctx.get())) {
        std::fprintf(stderr, "load: %s\n", error);
        return 1;
    }
    pf_set_window(ctx.get(), a.window);
    const float minimum = a.minimum_threshold();
    auto fail = [&]() {
        const char * err = pf_last_error(ctx.get());
        std::fprintf(stderr, "classify: %s\n", err ? err : "invalid input size or allocation failure");
        return false;
    };
    auto process = [&](const std::string & text) {
        std::vector<pf_entity> ents;
        if (pf::classify_candidates(ctx.get(), text.data(), text.size(), minimum, ents) != 0) return fail();
        return write_result(a, text, classify_mode, ents, bom);
    };
    if (!a.jsonl) {
        if (a.input.empty() && !read_stdin(line, bom)) {
            std::fprintf(stderr, "failed to read stdin\n");
            return 1;
        }
        return process(line) ? 0 : 1;
    }

    // Bound the read-ahead even for empty records and large individual documents.
    std::vector<std::string> pending;
    size_t bytes = 0;
    auto flush = [&]() {
        if (pending.empty()) return true;
        std::vector<std::vector<pf_entity>> results;
        if (pf::classify_batch(ctx.get(), pending, a.batch_tokens, minimum, results) != 0) return fail();
        for (size_t j = 0; j < pending.size(); ++j)
            if (!write_result(a, pending[j], classify_mode, results[j])) return false;
        pending.clear();
        bytes = 0;
        return true;
    };
    size_t number = 0;
    std::istream & records = file.is_open() ? file : std::cin;
    while (std::getline(records, line)) {
        ++number;
        std::string error;
        const auto row = Json::parse(line, error);
        if (!error.empty() || !row["text"].is_string()) {
            if (!flush()) return 1;
            // Parser diagnostics may include raw input. Never echo PII on error.
            std::fprintf(stderr, "line %zu: expected a JSON object with a text string\n", number);
            return 1;
        }
        const auto & text = row["text"].string_value();
        if (a.batch_tokens && text.size() <= 65536) {
            pending.push_back(text);
            bytes += text.size();
            if ((pending.size() >= 64 || bytes >= 65536) && !flush()) return 1;
        } else if (!flush() || !process(text)) {
            std::fprintf(stderr, "line %zu: processing failed\n", number);
            return 1;
        }
    }
    return flush() && records.eof() && !records.bad() ? 0 : 1;
}

static int run(int argc, char ** argv) {
#ifdef _WIN32
    // The CLI emits UTF-8 (Japanese labels/examples); switch the console
    // away from the OEM codepage so output isn't mojibake'd.
    SetConsoleOutputCP(CP_UTF8);
    SetConsoleCP(CP_UTF8);
#endif
    if (argc < 2 || std::strcmp(argv[1], "--help") == 0 || std::strcmp(argv[1], "-h") == 0) {
        return usage(argc < 2 ? 2 : 0);
    }
    if (argc == 2 && std::strcmp(argv[1], "--version") == 0) {
        std::printf("privacy-filter-jp %s\nRecommended Q8 (Hugging Face)\n%s\nSHA-256 %s\n",
                    pf::app::version, pf::app::download, pf::app::sha256);
        return 0;
    }
    const std::string command = argv[1];
    if (command == "mask" || command == "redact" || command == "classify" || command == "info") {
        if (argc == 3 && (std::strcmp(argv[2], "--help") == 0 || std::strcmp(argv[2], "-h") == 0))
            return usage(0);
        text_cli_args args;
        if (!parse_text_args(argc, argv, args)) return usage();
        if (command == "info") return info(args.model.c_str());
        if (command != "mask") return run_text_mode(command == "classify", args);
        const auto input = std::filesystem::u8path(args.input);
        const auto error = pf::app::mask_file(input, std::filesystem::u8path(args.model), args);
        if (!error.empty()) {
            std::fprintf(stderr, "%s\n", error.c_str());
            return 1;
        }
        std::printf("%s\n", pf::app::output_path(input).u8string().c_str());
        return 0;
    }
    if (argc == 5 && std::strcmp(argv[1], "--tok-batch") == 0) {
        return tok_batch(argv[2], argv[3], argv[4]);
    }
    std::string model_path, tokens_path, taps_dir, logits_path, offsets_path, text_path;
    std::string device = "cpu";
    int threads = 0, window = 4096;
    float threshold = 0.0f;
    for (int i = 1; i + 1 < argc; i += 2) {
        std::string a = argv[i];
        if      (a == "--model")      model_path   = argv[i + 1];
        else if (a == "--tokens")     tokens_path  = argv[i + 1];
        else if (a == "--dump-taps")  taps_dir     = argv[i + 1];
        else if (a == "--logits-out") logits_path  = argv[i + 1];
        else if (a == "--offsets")    offsets_path = argv[i + 1];
        else if (a == "--text")       text_path    = argv[i + 1];
        else if (a == "--device")     device       = argv[i + 1];
        else if (a == "--threads")    threads      = std::atoi(argv[i + 1]);
        else if (a == "--window")     window       = std::atoi(argv[i + 1]);
        else if (a == "--threshold")  threshold    = (float) std::atof(argv[i + 1]);
        else { std::fprintf(stderr, "unknown arg: %s\n", a.c_str()); return 2; }
    }
    if (model_path.empty() || tokens_path.empty()) return usage();

    std::vector<int32_t> ids;
    if (!read_i32(tokens_path, ids)) {
        std::fprintf(stderr, "cannot read %s\n", tokens_path.c_str());
        return 1;
    }

    pf::model m;
    if (!m.load(model_path, device, threads)) {
        std::fprintf(stderr, "load error: %s\n", m.error.c_str());
        return 1;
    }
    std::fprintf(stderr, "loaded %s on %s, %zu tokens\n",
                 model_path.c_str(), m.be.device.c_str(), ids.size());

    pf::tap_map taps;
    std::vector<float> logits;
    if (!m.forward(ids.data(), (int64_t) ids.size(), logits, taps_dir.empty() ? nullptr : &taps)) {
        std::fprintf(stderr, "forward error: %s\n", m.error.c_str());
        return 1;
    }

    if (!taps_dir.empty() && !dump_taps(taps, (int64_t) ids.size(), taps_dir)) {
        return 1;
    }
    if (!logits_path.empty()) {
        FILE * f = std::fopen(logits_path.c_str(), "wb");
        if (!f) { std::fprintf(stderr, "cannot write %s\n", logits_path.c_str()); return 1; }
        std::fwrite(logits.data(), sizeof(float), logits.size(), f);
        std::fclose(f);
    }

    // Span mode: byte offsets from file (the tokenizer lands in P4), text for
    // span extraction. Mirrors the LocalAI TokenClassify response assembly.
    if (!offsets_path.empty() && !text_path.empty()) {
        std::vector<int32_t> offs;
        std::vector<char> text;
        FILE * tf = std::fopen(text_path.c_str(), "rb");
        if (!read_i32(offsets_path, offs) || !tf) {
            std::fprintf(stderr, "cannot read offsets/text\n");
            return 1;
        }
        std::fseek(tf, 0, SEEK_END);
        text.resize(std::ftell(tf));
        std::fseek(tf, 0, SEEK_SET);
        if (std::fread(text.data(), 1, text.size(), tf) != text.size()) { std::fclose(tf); return 1; }
        std::fclose(tf);

        std::vector<pf::ner::tok_span> spans;
        std::string err;
        if (!pf::ner::classify_tokens(m, ids.data(), (int) ids.size(), window, threshold, spans, err)) {
            std::fprintf(stderr, "classify error: %s\n", err.c_str());
            return 1;
        }
        const pf::ner::label_table lt = pf::ner::build_label_table(m.file.labels);
        std::printf("[");
        bool first = true;
        for (const auto & sp : spans) {
            int bstart = offs[2 * sp.tok_begin];
            int bend   = offs[2 * sp.tok_end + 1];
            if (bstart < 0 || bend > (int) text.size() || bstart >= bend) continue;
            // trim leading/trailing ASCII whitespace (o200k folds the leading
            // space into the piece; mask the trimmed form)
            while (bstart < bend && (unsigned char) text[bstart] <= ' ') bstart++;
            while (bend > bstart && (unsigned char) text[bend - 1] <= ' ') bend--;
            if (bstart >= bend) continue;
            std::printf("%s\n {\"entity_group\": \"%s\", \"start\": %d, \"end\": %d, "
                        "\"score\": %.4f, \"text\": \"%.*s\"}",
                        first ? "" : ",", lt.category_name(sp.cat).c_str(), bstart, bend,
                        sp.score, bend - bstart, text.data() + bstart);
            first = false;
        }
        std::printf("\n]\n");
        return 0;
    }

    // print argmax label per token as a quick eyeball
    const int n_cls = m.hp().n_cls;
    for (size_t t = 0; t < ids.size() && t < 32; t++) {
        int best = 0;
        for (int c = 1; c < n_cls; c++) {
            if (logits[t * n_cls + c] > logits[t * n_cls + best]) best = c;
        }
        std::printf("%3zu %-6d %s\n", t, ids[t], m.file.labels[best].c_str());
    }
    return 0;
}

#ifdef _WIN32
// Windows argv uses the active code page. Preserve Japanese filenames on
// non-Japanese systems by converting the wide arguments to the GGML UTF-8 ABI.
int wmain(int argc, wchar_t ** wide) {
    std::vector<std::string> args;
    std::vector<char *> argv;
    for (int i = 0; i < argc; ++i) args.push_back(std::filesystem::path(wide[i]).u8string());
    for (auto & value : args) argv.push_back(value.data());
    return run(argc, argv.data());
}
#else
int main(int argc, char ** argv) {
    return run(argc, argv);
}
#endif

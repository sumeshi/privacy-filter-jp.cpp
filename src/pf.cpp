#include "pf.h"

#include "model.h"
#include "labels.h"
#include "ner.h"
#include "tokenizer.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <string>

struct pf_ctx {
    pf::model            m;
    pf::tokenizer        tok;
    pf::ner::label_table lt;   // owns the category-name strings pf_entity points at
    int32_t              max_forward_tokens = 4096;
    std::string          error;
};

int pf_abi_version(void) { return PF_ABI_VERSION; }

pf_ctx * pf_load(const char * gguf_path, const char * device, int n_threads) {
    if (!gguf_path) return nullptr;
    auto * ctx = new pf_ctx();
    if (!ctx->m.load(gguf_path, device ? device : "cpu", n_threads)) {
        ctx->error = ctx->m.error;
    } else if (!ctx->tok.load(ctx->m.file.guf)) {
        ctx->error = ctx->tok.error;
    } else {
        ctx->lt = pf::ner::build_label_table(ctx->m.file.labels);
    }
    return ctx;
}

void pf_free(pf_ctx * ctx) { delete ctx; }

const char * pf_last_error(const pf_ctx * ctx) {
    if (!ctx) return "NULL context";
    return ctx->error.empty() ? nullptr : ctx->error.c_str();
}

void pf_set_window(pf_ctx * ctx, int32_t max_forward_tokens) {
    if (ctx) ctx->max_forward_tokens = max_forward_tokens;
}

// Separators that terminate a person span: enumeration commas, furigana
// parentheses, slashes -- ASCII and fullwidth (、 ・ ， （ ） ／ ｜). Spaces are
// not separators because names may contain internal spaces (山田　太郎).
static size_t person_separator_len(const char * p, const char * end) {
    const unsigned char c = (unsigned char) *p;
    if (c == '(' || c == ')' || c == '/' || c == ',' || c == '|') return 1;
    if (end - p >= 3) {
        static const char * const seps3[] = {
            "\xE3\x80\x81" /*、*/, "\xE3\x83\xBB" /*・*/, "\xEF\xBC\x8C" /*，*/,
            "\xEF\xBC\x88" /*（*/, "\xEF\xBC\x89" /*）*/, "\xEF\xBC\x8F" /*／*/,
            "\xEF\xBD\x9C" /*｜*/,
        };
        for (const char * s : seps3) {
            if (std::memcmp(p, s, 3) == 0) return 3;
        }
    }
    return 0;
}

// Trim ASCII whitespace (o200k folds the leading space into the piece) and
// U+3000 fullwidth space at the span edges.
void pf::trim_span(const char * text, int32_t & bstart, int32_t & bend, std::string_view label) {
    // BPE can fuse a field delimiter to the value. A secret can itself start with a colon.
    label = normalized_label(label);
    const bool colon = label == "private_email" || label == "private_url" || label == "private_phone" ||
                       label == "private_date" || label == "account_number";
    for (;;) {
        // '=' guards against key=value delimiters folded into the first token;
        // leading-only so base64 '=' padding at the end of secrets survives.
        if (colon && bstart < bend && text[bstart] == ':') { bstart++; continue; }
        if (colon && bend - bstart >= 3 && std::memcmp(text + bstart, "：", 3) == 0) { bstart += 3; continue; }
        if (bstart < bend && ((unsigned char) text[bstart] <= ' ' || text[bstart] == '=')) { bstart++; continue; }
        if (bend - bstart >= 3 && std::memcmp(text + bstart, "\xE3\x80\x80", 3) == 0) { bstart += 3; continue; }
        break;
    }
    for (;;) {
        if (bend > bstart && (unsigned char) text[bend - 1] <= ' ') { bend--; continue; }
        if (bend - bstart >= 3 && std::memcmp(text + bend - 3, "\xE3\x80\x80", 3) == 0) { bend -= 3; continue; }
        break;
    }
    // A quoted international number can start with the single BPE piece '"+'.
    if (label == "private_phone" && bend - bstart >= 3 &&
        text[bstart] == '"' && text[bstart + 1] == '+') ++bstart;
    // A date suffix and the following Japanese possessive particle can also fuse.
    if (label == "private_date" && bend - bstart >= 6 &&
        std::memcmp(text + bend - 6, "日の", 6) == 0) bend -= 3;
}

// Expand a detected credential to include an adjacent Bearer scheme. Do
// not consume another entity, part of a longer word, or a previous line.
static size_t bearer_start(std::string_view text, size_t start, size_t limit) {
    size_t i = start;
    while (i > limit && (text[i-1] == ' ' || text[i-1] == '\t')) --i;
    constexpr std::string_view scheme = "bearer";
    if (i == start || i < limit + scheme.size()) return start;
    i -= scheme.size();
    if (i) {
        const char c = text[i-1];
        if (('a' <= c && c <= 'z') || ('A' <= c && c <= 'Z') ||
            ('0' <= c && c <= '9') || c == '_') return start;
    }
    for (size_t k = 0; k < scheme.size(); ++k) {
        char c = text[i+k];
        if ('A' <= c && c <= 'Z') c += 'a' - 'A';
        if (c != scheme[k]) return start;
    }
    return i;
}

void pf::finalize_spans(std::string_view text, std::vector<pf_entity> & entities) {
    size_t n = 0;
    for (auto e : entities) {
        const size_t prev_end = n ? (size_t) entities[n-1].end : 0;
        const std::string_view label(e.label);
        if (normalized_label(label) == "secret") {
            e.start = (int32_t) bearer_start(text, e.start, prev_end);
        }
        // Keep the original model label. Do not join enumerations, lines or
        // separate table columns. Names in parentheses are separate spans.
        if (n && label == "private_person" && label == entities[n-1].label &&
            prev_end < (size_t) e.start) {
            const auto gap = text.substr(prev_end, e.start - prev_end);
            if (gap == " " || gap == "　") {
                auto & prior = entities[n-1];
                prior.end = e.end;
                prior.score = std::min(prior.score, e.score);
                continue;
            }
        }
        entities[n++] = e;
    }
    entities.resize(n);
}

static void collect_entities(const pf_ctx * ctx, const char * text, size_t len,
                             const std::vector<pf::token_span> & toks, const std::vector<pf::ner::tok_span> & spans,
                             std::vector<pf_entity> & ents) {
    ents.reserve(spans.size());
    for (const auto & sp : spans) {
        int32_t bstart = toks[sp.tok_begin].start;
        int32_t bend   = toks[sp.tok_end].end;
        if (bstart < 0 || bend > (int32_t) len || bstart >= bend) continue;
        // Person enumerations and furigana ("三宅、小田切", "山田太郎（ヤマダタロウ）")
        // can decode as one span; emit each name separately.
        std::vector<std::pair<int32_t, int32_t>> parts;
        if (ctx->lt.category_name(sp.cat) == "private_person") {
            int32_t part_start = bstart;
            int32_t p = bstart;
            while (p < bend) {
                const size_t sep = person_separator_len(text + p, text + bend);
                if (sep > 0) {
                    if (part_start < p) parts.push_back({ part_start, p });
                    p += (int32_t) sep;
                    part_start = p;
                } else {
                    p++;
                }
            }
            if (part_start < bend) parts.push_back({ part_start, bend });
        } else {
            parts.push_back({ bstart, bend });
        }
        for (auto & pr : parts) {
            pf::trim_span(text, pr.first, pr.second, ctx->lt.category_name(sp.cat));
            if (pr.first >= pr.second) continue;
            ents.push_back({ pr.first, pr.second, sp.score, ctx->lt.category_name(sp.cat).c_str() });
        }
    }
}

int pf::classify_candidates(pf_ctx * ctx, const char * text, size_t len, float threshold,
                            std::vector<pf_entity> & ents) {
    ents.clear();
    if (!ctx || !text || len > INT32_MAX) return -1;
    if (!ctx->error.empty()) return -1;

    const std::vector<pf::token_span> toks = ctx->tok.encode(text, len);
    if (toks.empty()) return 0;

    std::vector<int32_t> ids(toks.size());
    for (size_t i = 0; i < toks.size(); i++) ids[i] = toks[i].id;

    std::vector<pf::ner::tok_span> spans;
    std::string err;
    if (!pf::ner::classify_tokens(ctx->m, ids.data(), (int) ids.size(),
                                  ctx->max_forward_tokens, threshold, spans, err, &ctx->lt)) {
        ctx->error = err;
        return -1;
    }

    collect_entities(ctx, text, len, toks, spans, ents);
    return 0;
}

// Pack only complete short records. Each has its own tokenizer, RoPE origin,
// attention block, Viterbi path and mapping back to original byte offsets.
int pf::classify_batch(pf_ctx * ctx, const std::vector<std::string> & texts, int token_limit,
                       float threshold, std::vector<std::vector<pf_entity>> & out) {
    if (!ctx || !ctx->error.empty() || token_limit < 1 || token_limit > 1024) return -1;
    if (ctx->max_forward_tokens > 0) token_limit = std::min(token_limit, ctx->max_forward_tokens);
    out.clear();
    out.resize(texts.size());
    std::vector<std::vector<token_span>> tokens(texts.size());
    for (size_t i = 0; i < texts.size(); ++i) {
        if (texts[i].size() > INT32_MAX) return -1;
        tokens[i] = ctx->tok.encode(texts[i].data(), texts[i].size());
    }

    std::vector<int32_t> ids, positions;
    std::vector<float> emit, document;
    for (size_t first = 0; first < texts.size(); ) {
        ids.clear();
        positions.clear();
        size_t last = first;
        while (last < texts.size() && ids.size() + tokens[last].size() <= (size_t)token_limit) {
            int32_t pos = 0;
            for (auto t : tokens[last]) {
                ids.push_back(t.id);
                positions.push_back(pos++);
            }
            ++last;
        }
        if (last == first) {
            // One oversized record follows the normal halo-window path.
            for (auto t : tokens[last++]) ids.push_back(t.id);
        }
        if (!ids.empty()) {
            if (!ner::emit_logprobs(ctx->m, ids.data(), (int)ids.size(), ctx->max_forward_tokens,
                                    emit, ctx->error, last > first + 1 ? positions.data() : nullptr)) return -1;
            size_t offset = 0;
            for (size_t i = first; i < last; ++i) {
                const size_t end = offset + tokens[i].size() * ctx->m.hp().n_cls;
                if (last > first + 1) document.assign(emit.begin() + offset, emit.begin() + end);
                const auto spans = ner::decode_document(ctx->lt, last > first + 1 ? document : emit,
                                                        (int)tokens[i].size(), threshold);
                collect_entities(ctx, texts[i].data(), texts[i].size(), tokens[i], spans, out[i]);
                offset = end;
            }
        }
        first = last;
    }
    return 0;
}

int pf_classify(pf_ctx * ctx, const char * text, size_t len, float threshold,
                pf_entity ** out, size_t * n_out) {
    if (out) *out = nullptr;
    if (n_out) *n_out = 0;
    if (!out || !n_out) return -1;
    std::vector<pf_entity> ents;
    if (pf::classify_candidates(ctx, text, len, threshold, ents) != 0) return -1;
    if (ents.empty()) return 0;
    pf::finalize_spans({text, len}, ents);
    *out = (pf_entity *) malloc(ents.size() * sizeof(pf_entity));
    if (!*out) return -1;
    std::memcpy(*out, ents.data(), ents.size() * sizeof(pf_entity));
    *n_out = ents.size();
    return 0;
}

void pf_entities_free(pf_entity * ents, size_t) { free(ents); }

int pf_tokenize(pf_ctx * ctx, const char * text, size_t len,
                int32_t ** ids, int32_t ** offsets, size_t * n) {
    if (ids) *ids = nullptr;
    if (offsets) *offsets = nullptr;
    if (n) *n = 0;
    if (!ctx || !text || !ids || !offsets || !n) return -1;
    if (!ctx->error.empty()) return -1;

    const std::vector<pf::token_span> toks = ctx->tok.encode(text, len);
    *ids     = (int32_t *) malloc(std::max<size_t>(toks.size(), 1) * sizeof(int32_t));
    *offsets = (int32_t *) malloc(std::max<size_t>(toks.size(), 1) * 2 * sizeof(int32_t));
    if (!*ids || !*offsets) return -1;
    for (size_t i = 0; i < toks.size(); i++) {
        (*ids)[i] = toks[i].id;
        (*offsets)[2 * i]     = toks[i].start;
        (*offsets)[2 * i + 1] = toks[i].end;
    }
    *n = toks.size();
    return 0;
}

int pf_logits(pf_ctx * ctx, const int32_t * ids, size_t n, float ** logits) {
    if (logits) *logits = nullptr;
    if (!ctx || !ids || n == 0) return -1;
    if (!ctx->error.empty()) return -1;

    const int n_cls = ctx->m.hp().n_cls;
    const int halo = ctx->m.hp().n_layer * ctx->m.hp().swa_radius;
    const int W = pf::ner::resolve_window(ctx->m, (int)n, ctx->max_forward_tokens);
    if ((int) n > W && W <= 2 * halo) {
        ctx->error = "input exceeds the forward window and exact windowing needs window > " +
                     std::to_string(2 * halo);
        return -1;
    }
    std::vector<float> out((size_t) n * n_cls);
    std::vector<float> wlog;
    for (const pf::ner::window & w : pf::ner::make_windows((int) n, W, halo)) {
        if (!ctx->m.forward(ids + w.start, w.wlen, wlog)) {
            ctx->error = ctx->m.error;
            return -1;
        }
        std::memcpy(out.data() + (size_t) (w.start + w.lo) * n_cls,
                    wlog.data() + (size_t) w.lo * n_cls,
                    (size_t) (w.hi - w.lo) * n_cls * sizeof(float));
    }
    *logits = (float *) malloc(out.size() * sizeof(float));
    if (!*logits) return -1;
    std::memcpy(*logits, out.data(), out.size() * sizeof(float));
    return 0;
}

void pf_buf_free(void * buf) { free(buf); }

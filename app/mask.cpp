#include "mask.h"
#include "executable.h"
#include "labels.h"
#include "tokenizer.h"
#include "version.h"

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <fstream>
#include <memory>

#ifndef _WIN32
#include <fcntl.h>
#include <unistd.h>
#endif

namespace pf::app {
namespace fs = std::filesystem;

static const char * redaction_for_label(std::string_view raw) {
    const auto label = pf::normalized_label(raw);
    if (label == "private_person" || label == "JOBTITLE") return "[PERSON]";
    if (label == "private_address") return "[ADDRESS]";
    if (label == "private_email") return "[EMAIL]";
    if (label == "private_phone") return "[PHONE]";
    if (label == "private_date" || label == "AGE") return "[DATE]";
    if (label == "private_url") return "[URL]";
    if (label == "secret") return "[SECRET]";
    if (label == "account_number" || label == "USERNAME" || label == "SSN" ||
        label == "PIN" || label == "CVV" || label == "CREDITCARDNUMBER" ||
        label == "BIC" || label == "VRM" || label == "IPADDRESS" ||
        label == "MAC" || label == "AMOUNT" || label == "HEIGHT") return "[ACCOUNT]";
    return "[REDACTED]";
}

using pf::cli::detection;

std::string redact(const std::string & text, const std::vector<detection> & hits,
                          bool labels, const std::string & replacement) {
    std::string out;
    size_t cursor = 0;
    for (const auto & e : hits) {
        const size_t start = (size_t) e.start;
        const size_t end = (size_t) e.end;
        if (end <= cursor) continue;
        if (start > cursor) out.append(text, cursor, start - cursor);
        if (labels) out += redaction_for_label(e.label);
        else out += replacement;
        cursor = end;
    }
    out.append(text, cursor);
    return out;
}

std::vector<detection> detections(const std::string & text, std::vector<pf_entity> & ents,
                                  const thresholds & overrides, float threshold, bool structured) {
    if (!overrides.empty()) {
        ents.erase(std::remove_if(ents.begin(), ents.end(), [&](const pf_entity & e) {
            const auto it = overrides.find(pf::normalized_label(e.label));
            return e.score < (it == overrides.end() ? threshold : it->second);
        }), ents.end());
    }
    pf::finalize_spans(text, ents);
    std::vector<detection> hits;
    hits.reserve(ents.size());
    for (const auto & e : ents) hits.push_back({e, false});
    if (structured) pf::cli::add_structured(text, hits);

    return hits;
}

fs::path default_model(const fs::path & executable) {
    const auto dir = executable_dir();
    return (dir.empty() ? executable.parent_path() : dir) / model;
}

fs::path output_path(fs::path input) {
    return input.replace_extension(".masked.txt");
}

static std::string save_new(const fs::path & path, const std::string & data) {
    // Exclusive creation also protects existing files and symlinks in a race.
#ifdef _WIN32
    FILE * file = _wfopen(path.c_str(), L"wbx");
#else
    const int fd = open(path.c_str(), O_WRONLY | O_CREAT | O_EXCL, 0600);
    FILE * file = fd == -1 ? nullptr : fdopen(fd, "wb");
    if (fd != -1 && !file) {
        close(fd);
        unlink(path.c_str());
    }
#endif
    if (!file) return errno == EEXIST ? "出力先がすでに存在します。既存のファイルは上書きしません。"
                                      : "出力先を作成できません。フォルダーの書き込み権限を確認してください。";
    const auto written = std::fwrite(data.data(), 1, data.size(), file);
    if (std::fclose(file) != 0 || written != data.size()) {
        std::error_code ec;
        fs::remove(path, ec);
        return "保存できません。ディスクの空き容量を確認してください。";
    }
    return {};
}

std::string mask_file(const fs::path & input, const fs::path & weights) try {
    auto ext = input.extension().u8string();
    for (char & c : ext) if (c >= 'A' && c <= 'Z') c += 'a' - 'A';
    if (ext != ".txt") return "UTF-8 の .txt ファイルを選んでください。";
    const auto output = output_path(input);
    if (fs::exists(output)) return "出力先がすでに存在します。既存のファイルは上書きしません。";
    if (!fs::is_regular_file(input)) return "入力ファイルを開けません。";
    std::ifstream in(input, std::ios::binary | std::ios::ate);
    const auto size = in.tellg();
    if (size < 0 || size > INT32_MAX) return "入力ファイルのサイズを確認してください。";
    std::string text(static_cast<size_t>(size), '\0');
    if (!in.seekg(0).read(text.data(), size)) return "入力ファイルを読み込めません。";
    const bool bom = text.compare(0, 3, "\xef\xbb\xbf") == 0;
    if (bom) text.erase(0, 3);
    if (text.empty() || !is_utf8_text(text)) return "空ではない UTF-8 テキストを選んでください。";
    if (!fs::is_regular_file(weights))
        return std::string("モデルが見つかりません。次の Q8 を実行ファイルと同じ場所に置いてください。\n") + download;

    std::unique_ptr<pf_ctx, decltype(&pf_free)> ctx(pf_load(weights.u8string().c_str(), "cpu", 0), pf_free);
    if (!ctx || pf_last_error(ctx.get())) return "モデルを読み込めません。GGUF ファイルを確認してください。";
    std::vector<pf_entity> ents;
    if (classify_candidates(ctx.get(), text.data(), text.size(), 0.5f, ents) != 0)
        return "マスク処理が失敗しました。出力ファイルは作成していません。";
    auto hits = detections(text, ents, {{"private_address", 0.85f}}, 0.5f, true);
    auto result = redact(text, hits, false, "***");
    if (bom) result.insert(0, "\xef\xbb\xbf");
    return save_new(output, result);
} catch (const std::exception &) {
    return "処理できません。ファイルのパスや空きメモリを確認してください。";
}

} // namespace pf::app

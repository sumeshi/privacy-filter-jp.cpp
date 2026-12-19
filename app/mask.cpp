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

float options::minimum_threshold() const {
    float minimum = threshold;
    for (const auto & entry : overrides) minimum = std::min(minimum, entry.second);
    return minimum;
}

std::string redact(const std::string & text, const std::vector<detection> & hits,
                   const options & opts) {
    std::string out;
    size_t cursor = 0;
    for (const auto & e : hits) {
        const size_t start = (size_t) e.start;
        const size_t end = (size_t) e.end;
        if (end <= cursor) continue;
        if (start > cursor) out.append(text, cursor, start - cursor);
        if (opts.labels) out += redaction_for_label(e.label);
        else out += opts.replacement;
        cursor = end;
    }
    out.append(text, cursor);
    return out;
}

std::vector<detection> detections(const std::string & text, std::vector<pf_entity> & ents,
                                  const options & opts) {
    if (!opts.overrides.empty()) {
        ents.erase(std::remove_if(ents.begin(), ents.end(), [&](const pf_entity & e) {
            const auto it = opts.overrides.find(pf::normalized_label(e.label));
            return e.score < (it == opts.overrides.end() ? opts.threshold : it->second);
        }), ents.end());
    }
    pf::finalize_spans(text, ents);
    std::vector<detection> hits;
    hits.reserve(ents.size());
    for (const auto & e : ents) hits.push_back({e, false});
    if (!opts.model_only) pf::cli::add_structured(text, hits);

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
    if (!file) return errno == EEXIST ? "Output file already exists."
                                      : "Cannot create the output file. Check folder permissions.";
    const auto written = std::fwrite(data.data(), 1, data.size(), file);
    if (std::fclose(file) != 0 || written != data.size()) {
        std::error_code ec;
        fs::remove(path, ec);
        return "Could not save the file. Check free disk space.";
    }
    return {};
}

std::string read_text_file(const fs::path & input, std::string & text, bool & bom) {
    auto ext = input.extension().u8string();
    for (char & c : ext) if (c >= 'A' && c <= 'Z') c += 'a' - 'A';
    if (ext != ".txt") return "Select a UTF-8 .txt file.";
    std::error_code ec;
    if (!fs::is_regular_file(input, ec)) return "Cannot open the input file.";
    std::ifstream in(input, std::ios::binary | std::ios::ate);
    const auto size = in.tellg();
    if (size < 0 || size > INT32_MAX) return "Invalid input file size.";
    text.resize(static_cast<size_t>(size));
    if (!in.seekg(0).read(text.data(), size)) return "Cannot read the input file.";
    bom = text.compare(0, 3, "\xef\xbb\xbf") == 0;
    if (bom) text.erase(0, 3);
    if (text.empty() || !is_utf8_text(text)) return "Select a nonempty UTF-8 text file.";
    return {};
}

std::string mask_file(const fs::path & input, const fs::path & weights, const options & opts) try {
    const auto output = output_path(input);
    if (fs::exists(output)) return "Output file already exists.";
    std::string text;
    bool bom = false;
    const auto error = read_text_file(input, text, bom);
    if (!error.empty()) return error;
    if (!fs::is_regular_file(weights))
        return std::string("Model missing. Save the recommended Q8 next to the executable.\n") + download;

    std::unique_ptr<pf_ctx, decltype(&pf_free)> ctx(
        pf_load(weights.u8string().c_str(), opts.device.c_str(), opts.threads), pf_free);
    if (!ctx || pf_last_error(ctx.get())) return "Could not load the GGUF model.";
    pf_set_window(ctx.get(), opts.window);
    std::vector<pf_entity> ents;
    if (classify_candidates(ctx.get(), text.data(), text.size(), opts.minimum_threshold(), ents) != 0)
        return "Masking failed.";
    auto hits = detections(text, ents, opts);
    auto result = redact(text, hits, opts);
    if (bom) result.insert(0, "\xef\xbb\xbf");
    return save_new(output, result);
} catch (const std::exception &) {
    return "Could not process the file. Check its path and available memory.";
}

} // namespace pf::app

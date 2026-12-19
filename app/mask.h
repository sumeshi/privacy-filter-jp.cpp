#pragma once

#include "structured.h"

#include <filesystem>
#include <map>
#include <string>

namespace pf::app {

using thresholds = std::map<std::string, float, std::less<>>;

// File masking, stdin, JSONL and the Windows app share these defaults.
struct options {
    std::string device = "cpu";
    int window = 4096;
    int threads = 0;
    float threshold = 0.5f;
    thresholds overrides = {{"private_address", 0.85f}};
    bool model_only = false;
    std::string replacement = "***";
    bool labels = false;

    float minimum_threshold() const;
};

std::vector<cli::detection> detections(const std::string & text, std::vector<pf_entity> & ents,
                                       const options & opts);
std::string redact(const std::string & text, const std::vector<cli::detection> & hits,
                   const options & opts);

std::filesystem::path default_model(const std::filesystem::path & executable);
std::filesystem::path output_path(std::filesystem::path input);
std::string read_text_file(const std::filesystem::path & input, std::string & text, bool & bom);
// Both the CLI shortcut and the Windows file picker use the same process.
// Empty on success. Errors do not include input text.
std::string mask_file(const std::filesystem::path & input, const std::filesystem::path & model,
                      const options & opts = {});
}

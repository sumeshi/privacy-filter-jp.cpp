#pragma once

#include "structured.h"

#include <filesystem>
#include <map>
#include <string>

namespace pf::app {

using thresholds = std::map<std::string, float, std::less<>>;
std::vector<cli::detection> detections(const std::string & text, std::vector<pf_entity> & ents,
                                       const thresholds & overrides, float threshold, bool structured);
std::string redact(const std::string & text, const std::vector<cli::detection> & hits,
                   bool labels, const std::string & replacement);

std::filesystem::path default_model(const std::filesystem::path & executable);
std::filesystem::path output_path(std::filesystem::path input);
// Both the CLI shortcut and the Windows file picker use the same process.
// Empty on success. Errors do not include input text.
std::string mask_file(const std::filesystem::path & input, const std::filesystem::path & model);
}

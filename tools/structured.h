#pragma once

#include "pf.h"
#include <string_view>
#include <vector>

namespace pf::cli {

struct detection : pf_entity {
    bool rule = false;
};

// Add high-specificity ASCII patterns without uncovering any model-detected bytes.
void add_structured(std::string_view text, std::vector<detection> & hits);

} // namespace pf::cli

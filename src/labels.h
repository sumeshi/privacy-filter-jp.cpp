#pragma once

#include "pf.h"

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace pf {

// Match scripts/evaluation/labels.py. Keep raw GGUF category names in the C ABI.
inline std::string_view normalized_label(std::string_view name) {
    if (name == "FIRSTNAME" || name == "MIDDLENAME" || name == "LASTNAME" || name == "PREFIX")
        return "private_person";
    if (name == "STREET" || name == "CITY" || name == "STATE" || name == "COUNTY" ||
        name == "ZIPCODE" || name == "BUILDINGNUMBER" || name == "SECONDARYADDRESS")
        return "private_address";
    if (name == "DATE" || name == "DATEOFBIRTH" || name == "TIME") return "private_date";
    if (name == "EMAIL" || name == "EMAILADDRESS" || name == "E_MAIL") return "private_email";
    if (name == "PHONE" || name == "PHONENUMBER" || name == "PHONE_NUMBER" || name == "TELEPHONENUMBER")
        return "private_phone";
    if (name == "URL" || name == "URI") return "private_url";
    if (name == "ACCOUNT" || name == "ACCOUNTNUMBER" || name == "ACCOUNT_NUMBER" ||
        name == "ACCOUNTNAME" || name == "BANKACCOUNT" || name == "BANK_ACCOUNT" || name == "IBAN")
        return "account_number";
    if (name == "SECRET" || name == "APIKEY" || name == "API_KEY" || name == "TOKEN" ||
        name == "PASSWORD" || name == "BEARER") return "secret";
    return name;
}

void trim_span(const char * text, int32_t & start, int32_t & end, std::string_view label);

// Both the C API and CLI filter individual pieces before joining a name.
int classify_candidates(pf_ctx * ctx, const char * text, size_t len, float threshold,
                        std::vector<pf_entity> & out);
int classify_batch(pf_ctx * ctx, const std::vector<std::string> & texts, int token_limit, float threshold,
                   std::vector<std::vector<pf_entity>> & out);
void finalize_spans(std::string_view text, std::vector<pf_entity> & entities);

} // namespace pf

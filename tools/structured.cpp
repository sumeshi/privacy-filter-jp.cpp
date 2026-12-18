#include "structured.h"

#include <initializer_list>
#include <unordered_set>

namespace pf::cli {
namespace {

bool digit(char c) { return '0' <= c && c <= '9'; }
bool alpha(char c) { return ('a' <= c && c <= 'z') || ('A' <= c && c <= 'Z'); }
bool local(char c) { return alpha(c) || digit(c) || c == '.' || c == '_' || c == '+' || c == '-' || c == '%'; }

size_t host_end(std::string_view t, size_t start) {
    size_t i = start;
    // A dotted ASCII host with nonempty labels and an alphabetic TLD.
    for (;;) {
        size_t part = i;
        bool letters = true;
        while (i < t.size() && (alpha(t[i]) || digit(t[i]) || t[i] == '-')) {
            letters &= alpha(t[i]);
            ++i;
        }
        if (i == part || t[part] == '-' || t[i-1] == '-') return start;
        if (i + 1 >= t.size() || t[i] != '.' || !(alpha(t[i+1]) || digit(t[i+1])))
            return part > start && letters && i - part >= 2 ? i : start;
        ++i;
    }
}

size_t phone_end(std::string_view t, size_t pos) {
    if (t[pos] != '0' || (pos && (digit(t[pos-1]) || t[pos-1] == '-'))) return pos;
    size_t i = pos;
    for (int group = 0; group < 3; ++group) {
        if (group && (i >= t.size() || t[i++] != '-')) return pos;
        const size_t start = i;
        while (i < t.size() && digit(t[i]) && i - start < 4) ++i;
        if (i - start < (group == 2 ? 4u : 2u)) return pos;
    }
    if (i < t.size() && (digit(t[i]) || t[i] == '-')) return pos;
    if (i - pos == 12) return i;
    const auto prefix = t.substr(pos, 4);
    return i - pos == 13 && (prefix == "090-" || prefix == "080-" || prefix == "070-" ||
                              prefix == "050-") ? i : pos;
}

void skip_spaces(std::string_view t, size_t & i) {
    while (i < t.size() && (t[i] == ' ' || t[i] == '\t')) ++i;
}

bool ascii_equal(std::string_view text, std::string_view lower) {
    if (text.size() != lower.size()) return false;
    for (size_t i = 0; i < text.size(); ++i) {
        char c = text[i];
        if ('A' <= c && c <= 'Z') c += 'a' - 'A';
        if (c != lower[i]) return false;
    }
    return true;
}

// Service identities are identifiers in a named field. Do not match
// arbitrary "svc-..." substrings, statuses, email prefixes or prose.
size_t service_end(std::string_view t, size_t & start) {
    char quote = 0;
    if (t[start] == '"' || t[start] == '\'') quote = t[start++];
    size_t i = start;
    bool marker = false;
    while (i < t.size() && (alpha(t[i]) || digit(t[i]) || t[i] == '_' || t[i] == '-' || t[i] == '.')) {
        marker |= !alpha(t[i]);
        ++i;
    }
    if (i - start < 3 || !marker || !(alpha(t[start]) || digit(t[start])) ||
        !(alpha(t[i-1]) || digit(t[i-1]))) return 0;
    if (quote) return i < t.size() && t[i] == quote ? i : 0;
    if (i < t.size() && std::string_view(" \t\r\n,;&}").find(t[i]) == std::string_view::npos &&
        t.substr(i, 3) != "。") return 0;
    return i;
}

// Repeated names in a note such as "(氏名様の内線)". Require both an exact
// model-confirmed string in this document and an honorific at the new site.
using name_set = std::unordered_set<std::string_view>;
constexpr size_t max_name_bytes = 48;

size_t repeated_name_end(std::string_view t, size_t pos, const name_set & names, size_t & start) {
    if (names.empty()) return pos;
    size_t i = pos + (t[pos] == '(' ? 1 : 3);
    skip_spaces(t, i);
    start = i;
    for (size_t end = i + 1; end < t.size() && end - i <= max_name_bytes; ++end) {
        if (t[end] == '\n' || t[end] == '\r') break;
        if ((t.substr(end, 3) == "様" || t.substr(end, 6) == "さん" || t.substr(end, 3) == "氏") &&
            names.count(t.substr(start, end - start))) return end;
    }
    return pos;
}

size_t field_end(std::string_view t, size_t pos, const char *& label, size_t & start) {
    size_t i = pos;
    bool authorization = false;
    bool service = false;
    for (std::string_view name : {"APIキー", "パスワード", "認証トークン", "アクセストークン"}) {
        if (t.substr(i, name.size()) == name) {
            label = "secret";
            i += name.size();
            break;
        }
    }
    if (!label) {
        for (std::string_view name : {"サービスアカウントID", "サービスアカウント", "対象アカウント",
                                      "侵害アカウント", "影響を受けたアカウント", "アカウントID"}) {
            if (t.substr(i, name.size()) == name) {
                service = true;
                label = "account_number";
                i += name.size();
                break;
            }
        }
    }
    if (!label) {
        while (i < t.size() && (alpha(t[i]) || t[i] == '_')) ++i;
        const auto key = t.substr(pos, i - pos);
        authorization = ascii_equal(key, "authorization");
        service = ascii_equal(key, "service_account") || ascii_equal(key, "service_account_id");
        if (authorization || ascii_equal(key, "api_key") || ascii_equal(key, "private_api_key") ||
            ascii_equal(key, "password") || ascii_equal(key, "access_token") ||
            ascii_equal(key, "temporary_token") || ascii_equal(key, "aws_secret_access_key")) label = "secret";
        else if (service || ascii_equal(key, "customer_id") || ascii_equal(key, "member_id") ||
                 ascii_equal(key, "account_id") || ascii_equal(key, "user_id") ||
                 ascii_equal(key, "contract_no") || ascii_equal(key, "order_id")) label = "account_number";
        else return pos;
    }
    if (pos && i < t.size() && (t[i] == '"' || t[i] == '\'') && t[pos-1] == t[i]) ++i;
    skip_spaces(t, i);
    if (i < t.size() && (t[i] == '=' || t[i] == ':')) ++i;
    else if (t.substr(i, 3) == "：") i += 3;
    else return pos;
    skip_spaces(t, i);
    if (i == t.size()) return pos;
    if (service) {
        start = i;
        return service_end(t, start);
    }
    // Keep quoted strings intact, including spaces and escaped quotes.
    if (t[i] == '"' || t[i] == '\'') {
        const char quote = t[i++];
        start = i;
        while (i < t.size() && t[i] != quote && t[i] != '\n' && t[i] != '\r') {
            if (t[i] == '\\' && i + 1 < t.size() && (t[i+1] == quote || t[i+1] == '\\')) ++i;
            ++i;
        }
        return i > start ? i : pos;
    }
    start = i;
    // Do not stop after the scheme in e.g. access_token=Bearer <token>.
    const size_t scheme = ascii_equal(t.substr(i, 6), "bearer") ? 6 :
                          ascii_equal(t.substr(i, 5), "basic") ? 5 : 0;
    if (scheme && i + scheme < t.size() && (t[i+scheme] == ' ' || t[i+scheme] == '\t')) {
        i += scheme;
        skip_spaces(t, i);
    } else if (authorization) return pos;
    const size_t value = i;
    while (i < t.size() && t[i] > ' ' && t[i] <= '~' && t[i] != '&' && t[i] != ';' &&
           t[i] != ',' && t[i] != '"' && t[i] != '\'') ++i;
    return i > value ? i : pos;
}

} // namespace

void add_structured(std::string_view t, std::vector<detection> & hits) {
    name_set names;
    for (const auto & e : hits) {
        if (!e.rule && std::string_view(e.label) == "private_person" &&
            (size_t) (e.end - e.start) <= max_name_bytes)
            names.insert(t.substr(e.start, e.end - e.start));
    }
    std::vector<detection> rules;
    for (size_t i = 0; i < t.size(); ++i) {
        size_t start = i, end = i;
        const char * label = nullptr;
        if (t.substr(i, 8) == "https://" || t.substr(i, 7) == "http://") {
            const size_t host = i + (t[i+4] == 's' ? 8 : 7);
            end = host_end(t, host);
            if (end == host) continue;
            if (end < t.size() && std::string_view("/?#:").find(t[end]) != std::string_view::npos) {
                while (end < t.size() && t[end] > ' ' && t[end] <= '~' &&
                       std::string_view("<>\"'\x60").find(t[end]) == std::string_view::npos) ++end;
                while (std::string_view(".,;!)]}").find(t[end-1]) != std::string_view::npos) --end;
            }
            label = "private_url";
        } else if (t[i] == '@' && i && local(t[i-1]) && t[i-1] != '.') {
            while (start && local(t[start-1])) --start;
            while (start < i && t[start] == '.') ++start;
            end = host_end(t, i + 1);
            if (end == i + 1 || (!rules.empty() && start < (size_t) rules.back().end)) continue;
            label = "private_email";
        } else if (t[i] == '0') {
            end = phone_end(t, i);
            label = "private_phone";
        } else if (t[i] == '(' || t.substr(i, 3) == "（") {
            end = repeated_name_end(t, i, names, start);
            label = "private_person";
        } else if ((alpha(t[i]) || (unsigned char) t[i] >= 0xc2) &&
                   (!i || (!local(t[i-1]) && t[i-1] != '@'))) {
            end = field_end(t, i, label, start);
        }
        if (end > i) {
            rules.push_back({{(int32_t) start, (int32_t) end, 1.0f, label}, true});
            i = end - 1;
        }
    }

    // Replace fragments wholly inside a match. Retain overlapping model
    // predictions extending beyond it, including differently labelled PII.
    std::vector<detection> merged;
    size_t next = 0;
    for (const auto & r : rules) {
        while (next < hits.size() && hits[next].start < r.start) merged.push_back(hits[next++]);
        if (!merged.empty() && merged.back().end >= r.end) continue;
        if (std::string_view(r.label) == "private_person" &&
            next < hits.size() && hits[next].start == r.start && hits[next].end >= r.end) continue;
        while (next < hits.size() && hits[next].end <= r.end) ++next;
        merged.push_back(r);
    }
    merged.insert(merged.end(), hits.begin() + next, hits.end());
    hits.swap(merged);
}

} // namespace pf::cli

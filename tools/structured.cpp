#include "structured.h"

#include <algorithm>
#include <string>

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

size_t field_end(std::string_view t, size_t pos, const char *& label, size_t & start) {
    size_t i = pos;
    while (i < t.size() && (alpha(t[i]) || t[i] == '_')) ++i;
    std::string key(t.substr(pos, i - pos));
    for (auto & c : key) if ('A' <= c && c <= 'Z') c += 'a' - 'A';
    if (key == "api_key" || key == "password" || key == "access_token" ||
        key == "temporary_token" || key == "aws_secret_access_key") label = "secret";
    else if (key == "customer_id" || key == "member_id" || key == "account_id" ||
             key == "user_id" || key == "contract_no" || key == "order_id") label = "account_number";
    else return pos;
    if (i >= t.size() || t[i++] != '=') return pos;
    start = i;
    while (i < t.size() && t[i] > ' ' && t[i] <= '~' && t[i] != '&' && t[i] != ';' &&
           t[i] != ',' && t[i] != '"' && t[i] != '\'') ++i;
    return i > start ? i : pos;
}

} // namespace

void add_structured(std::string_view t, std::vector<detection> & hits) {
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
        } else if (alpha(t[i]) && (!i || (!local(t[i-1]) && t[i-1] != '@'))) {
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
        while (next < hits.size() && hits[next].end <= r.end) ++next;
        merged.push_back(r);
    }
    merged.insert(merged.end(), hits.begin() + next, hits.end());
    hits.swap(merged);
}

} // namespace pf::cli

#include "structured.h"

#include <algorithm>
#include <initializer_list>
#include <string>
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

// Read phone punctuation and digits without changing offsets in the original UTF-8.
char ascii_form(std::string_view t, size_t i) {
    if (i >= t.size()) return 0;
    if ((unsigned char)t[i] < 128) return t[i];
    const auto s = t.substr(i, 3);
    if (s >= "０" && s <= "９" && s.size() == 3) return '0' + (unsigned char)s[2] - 0x90;
    if (s == "－" || s == "−" || s == "‐" || s == "–") return '-';
    if (s == "（") return '(';
    if (s == "）") return ')';
    if (s == "＋") return '+';
    if (s == "　") return ' ';
    return 0;
}

size_t phone_end(std::string_view t, size_t pos, bool field = false) {
    if (pos) {
        const char prev = ascii_form(t, (unsigned char)t[pos-1] < 128 || pos < 3 ? pos-1 : pos-3);
        if (digit(prev) || prev == '-' || prev == '+') return pos;
    }
    size_t i = pos;
    auto take = [&](char c) {
        if (ascii_form(t, i) != c) return false;
        i += (unsigned char)t[i] < 128 ? 1 : 3;
        return true;
    };
    const bool intl = take('+');
    std::string prefix = "0";
    if (intl) {
        if (!take('8') || !take('1') || !(take('-') || take(' '))) return pos;
        if (take('(') && !(take('0') && take(')'))) return pos;
    } else if (!take('0')) return pos;
    auto digits = [&](size_t limit) {
        size_t count = 0;
        while (count < limit && digit(ascii_form(t, i))) {
            const char c = ascii_form(t, i);
            if (prefix.size() < 4) prefix += c;
            take(c);
            ++count;
        }
        return count;
    };
    const size_t first = 1 + digits(field ? 10 : 3);
    const bool mobile = prefix.substr(0, 3) == "090" || prefix.substr(0, 3) == "080" ||
                        prefix.substr(0, 3) == "070" || prefix.substr(0, 3) == "050";
    const char sep = ascii_form(t, i);
    if (field && first >= 10) {
        // Contiguous digits are ambiguous outside a named phone field.
        if (first != (mobile ? 11u : 10u) || prefix[1] == '0') return pos;
    } else {
        if (first < 2 || first > 4 || (sep != '-' && sep != ' ' && sep != '(')) return pos;
        take(sep);
        const size_t middle = digits(4);
        if (middle < 2 || !take(sep == '(' ? ')' : sep)) return pos;
        const size_t last = digits(4);
        const bool toll = first == 4 && middle == 3 &&
            ((last == 3 && (prefix == "0120" || prefix == "0570")) ||
             (last == 4 && prefix == "0800"));
        if (!toll && !(last == 4 && (first + middle == 6 || (mobile && first == 3 && middle == 4))))
            return pos;
        if (sep != '-' && prefix[1] == '0') return pos;
    }
    const char after = ascii_form(t, i);
    return digit(after) || after == '-' ? pos : i;
}

void skip_spaces(std::string_view t, size_t & i) {
    while (i < t.size()) {
        if (t[i] == ' ' || t[i] == '\t') ++i;
        else if (t.substr(i, 3) == "　") i += 3;
        else break;
    }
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

// Service names need a separator or digit. For receipt / account references
// require a digit so statuses and descriptions do not qualify.
size_t identifier_end(std::string_view t, size_t & start, bool require_digit) {
    char quote = 0;
    if (t[start] == '"' || t[start] == '\'') quote = t[start++];
    size_t i = start;
    bool marker = false;
    bool ends_alnum = false;
    size_t chars = 0;
    while (i < t.size()) {
        const char c = ascii_form(t, i);
        const bool alnum = alpha(c) || digit(c);
        if (!alnum && (i == start || (c != '_' && c != '-' && c != '.'))) break;
        ends_alnum = alnum;
        ++chars;
        marker |= require_digit ? digit(c) : !alpha(c);
        i += (unsigned char)t[i] < 128 ? 1 : 3;
    }
    if (chars < 3 || !marker || !ends_alnum) return 0;
    if (quote) return i < t.size() && t[i] == quote ? i : 0;
    if (i < t.size() && std::string_view(" \t\r\n,;&}").find(t[i]) == std::string_view::npos &&
        t.substr(i, 3) != "。" && t.substr(i, 3) != "、" && t.substr(i, 3) != "（" &&
        t.substr(i, 3) != "／" && t.substr(i, 3) != "｜" && t.substr(i, 3) != "　") return 0;
    return i;
}

// Repeated names in a note such as "(氏名様の内線)". Require both an exact
// model-confirmed string in this document and an honorific at the new site.
using name_set = std::unordered_set<std::string_view>;
constexpr size_t max_name_bytes = 48;

// Recover at most one missed surname in a short, explicitly labelled roster.
// Every other entry (at least two) must be a complete model-confirmed person.
size_t roster_end(std::string_view text, size_t pos, const std::vector<detection> & hits, size_t & start) {
    if (hits.size() < 2) return pos;
    size_t i = pos;
    skip_spaces(text, i);
    const size_t key = i;
    for (std::string_view s : {"出席者", "同席者", "参加者", "出席", "参加"}) {
        if (text.substr(i, s.size()) == s) {
            i += s.size();
            break;
        }
    }
    if (i == key) return pos;
    skip_spaces(text, i);
    if (text.substr(i, 3) == "：") i += 3;
    else if (text.substr(i, 1) == ":") ++i;
    else return pos;

    auto hit = std::lower_bound(hits.begin(), hits.end(), i,
                                [](const auto & e, size_t index) { return (size_t)e.start < index; });
    int confirmed = 0;
    size_t missing = pos;
    for (int count = 0; count < 12; ++count) {
        skip_spaces(text, i);
        const size_t begin = i;
        while (i + 3 <= text.size() && i - begin < 12) {
            const auto c = text.substr(i, 3);
            if ((c < "一" || c > "鿿") && c != "々") break;
            i += 3;
        }
        if (i - begin < 6) return pos;
        while (hit != hits.end() && (size_t)hit->end <= begin) ++hit;
        if (hit != hits.end() && (size_t)hit->start < i) {
            if ((size_t)hit->start != begin || (size_t)hit->end != i ||
                std::string_view(hit->label) != "private_person") return pos;
            ++confirmed;
        } else {
            const auto word = text.substr(begin, i - begin);
            if (missing != pos || word == "未定" || word == "欠席" || word == "調整中" ||
                word == "代理" || word == "全員") return pos;
            start = begin;
            missing = i;
        }
        skip_spaces(text, i);
        if (i == text.size() || text[i] == '\n' || text[i] == '\r' ||
            text.substr(i, 3) == "（" || text[i] == '(')
            return confirmed >= 2 ? missing : pos;
        if (text[i] == ',' || text[i] == '/') ++i;
        else if (text.substr(i, 3) == "、" || text.substr(i, 3) == "，" || text.substr(i, 3) == "・") i += 3;
        else return pos;
    }
    return pos;
}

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
    bool reference = false;
    auto match = [&](std::initializer_list<std::string_view> keys) {
        for (auto key : keys) {
            if (t.substr(i, key.size()) == key) {
                i += key.size();
                return true;
            }
        }
        return false;
    };
    if (match({"APIキー", "パスワード", "認証トークン", "アクセストークン", "シークレットキー"})) {
        label = "secret";
    } else if (match({"顧客番号", "顧客ID", "会員番号", "会員ID", "受付番号", "受付ID",
                      "注文番号", "申請ID", "契約番号", "申込番号"})) {
        reference = true;
        label = "account_number";
    } else if (match({"電話番号", "電話", "携帯", "連絡先", "折り返し先"})) {
        label = "private_phone";
    } else if (match({"サービスアカウントID", "サービスアカウント", "対象アカウント",
                      "侵害アカウント", "影響を受けたアカウント", "アカウントID"})) {
        service = true;
        label = "account_number";
    } else {
        if (ascii_equal(t.substr(i, 9), "x-api-key")) i += 9;
        else while (i < t.size() && (alpha(t[i]) || t[i] == '_')) ++i;
        const auto key = t.substr(pos, i - pos);
        authorization = ascii_equal(key, "authorization");
        service = ascii_equal(key, "service_account") || ascii_equal(key, "service_account_id");
        reference = ascii_equal(key, "request_id");
        if (authorization || ascii_equal(key, "api_key") || ascii_equal(key, "private_api_key") ||
            ascii_equal(key, "apikey") || ascii_equal(key, "x-api-key") ||
            ascii_equal(key, "client_secret") || ascii_equal(key, "clientsecret") ||
            ascii_equal(key, "refresh_token") || ascii_equal(key, "refreshtoken") ||
            ascii_equal(key, "password") || ascii_equal(key, "access_token") ||
            ascii_equal(key, "temporary_token") || ascii_equal(key, "aws_secret_access_key")) label = "secret";
        else if (ascii_equal(key, "tel") || ascii_equal(key, "fax") || ascii_equal(key, "phone"))
            label = "private_phone";
        else if (service || reference || ascii_equal(key, "customer_id") || ascii_equal(key, "member_id") ||
                 ascii_equal(key, "account_id") || ascii_equal(key, "user_id") ||
                 ascii_equal(key, "contract_no") || ascii_equal(key, "order_id")) label = "account_number";
        else return pos;
    }
    if (pos && i < t.size() && (t[i] == '"' || t[i] == '\'') && t[pos-1] == t[i]) ++i;
    skip_spaces(t, i);
    if (i < t.size() && (t[i] == '=' || t[i] == ':')) ++i;
    else if (t.substr(i, 3) == "：" || t.substr(i, 3) == "＝") i += 3;
    else if (std::string_view(label) == "secret" && t.substr(i, 6) == "は「") i += 3;
    else return pos;
    skip_spaces(t, i);
    if (i == t.size()) return pos;
    if (service || reference) {
        start = i;
        return identifier_end(t, start, reference);
    }
    if (std::string_view(label) == "private_phone") {
        if (t[i] == '"' || t[i] == '\'') ++i;
        start = i;
        const size_t end = phone_end(t, i, true);
        return end == i ? pos : end;
    }
    if (t.substr(i, 3) == "「") {
        start = i + 3;
        size_t end = start;
        while (end < t.size() && t[end] != '\r' && t[end] != '\n' && t.substr(end, 3) != "」") ++end;
        return end > start && t.substr(end, 3) == "」" ? end : pos;
    }
    // Non-ASCII passwords are common in Japanese temporary access notices.
    // Only accept a self-contained field with a digit. Ignore status phrases.
    if (std::string_view(label) == "secret" && (unsigned char)t[i] >= 0xc2) {
        start = i;
        bool has_digit = false;
        while (i < t.size() && (unsigned char)t[i] > ' ' && t[i] != ',' && t[i] != ';' &&
               t.substr(i, 3) != "。" && t.substr(i, 3) != "、" && t.substr(i, 3) != "　") {
            has_digit |= digit(ascii_form(t, i));
            ++i;
        }
        return has_digit ? i : pos;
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
    // A URI-valued credential may have a query containing '&' and ';'.
    if (t.substr(i, 8) == "https://" || t.substr(i, 7) == "http://") {
        while (i < t.size() && t[i] > ' ' && t[i] <= '~' &&
               std::string_view("<>\"'`").find(t[i]) == t.npos) ++i;
        return i;
    }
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
        if ((i == 0 || t[i-1] == '\n') && (end = roster_end(t, i, hits, start)) > i) {
            label = "private_person";
        } else if (t.substr(i, 8) == "https://" || t.substr(i, 7) == "http://") {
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
            if (end == i + 1) continue;
            // A phone-shaped email local part can already have matched. The
            // whole email supersedes contained rules, never drop its domain.
            while (!rules.empty() && start <= (size_t)rules.back().start) rules.pop_back();
            if (!rules.empty()) start = std::max(start, (size_t)rules.back().end);
            label = "private_email";
        } else if (t[i] == '0' || t[i] == '+' || t.substr(i, 3) == "０" || t.substr(i, 3) == "＋") {
            end = phone_end(t, i);
            label = "private_phone";
        } else if (t[i] == '(' || t.substr(i, 3) == "（" || t.substr(i, 3) == "「") {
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

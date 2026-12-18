#include "labels.h"
#include "ner.h"
#include "structured.h"

#include <cstdio>
#include <string>
#include <vector>

static int failures = 0;
#define CHECK(expr) do { if (!(expr)) { ++failures; std::fprintf(stderr, "%d: %s\n", __LINE__, #expr); } } while (0)

static std::string trim(const std::string & text, const char * label) {
    int32_t start = 0, end = (int32_t) text.size();
    pf::trim_span(text.data(), start, end, label);
    return text.substr(start, end - start);
}

int main() {
    for (const char * label : {"private_email", "private_url", "private_phone", "account_number",
                               "private_date", "EMAIL", "URL", "PHONE", "BANKACCOUNT", "DATE"}) {
        CHECK(trim("　: value　", label) == "value");
        CHECK(trim("：value", label) == "value");
    }
    CHECK(trim(":a:b==", "secret") == ":a:b==");
    CHECK(trim("=：token== ", "PASSWORD") == "：token==");
    CHECK(trim("：太郎", "private_person") == "：太郎");
    CHECK(trim("https://example.test:8080", "URL") == "https://example.test:8080");
    CHECK(trim(":　", "EMAIL").empty());
    CHECK(trim("\"+81-00", "PHONE") == "+81-00");
    CHECK(trim("2月3日の", "DATE") == "2月3日");
    CHECK(trim("日の", "private_person") == "日の");

    CHECK(pf::ner::auto_window(5000, 100) == 4096);
    CHECK(pf::ner::auto_window(5000, 2048) == 8192);
    CHECK(pf::ner::auto_window(9000, 2048) == 16384);
    CHECK(pf::ner::auto_window(4096, 4096) == 4096);

    using namespace pf::cli;
    const std::string input = "宛先:t+1@example.test。URL：https://example.jp/a?b=2。\n"
                              "電話:090-0000-0000\napi_key=demo==\ncustomer_id=AB123";
    std::vector<detection> hits;
    add_structured(input, hits);
    const std::vector<std::string> want = {"t+1@example.test", "https://example.jp/a?b=2",
                                            "090-0000-0000", "demo==", "AB123"};
    CHECK(hits.size() == want.size());
    for (size_t i = 0; i < hits.size() && i < want.size(); ++i) {
        CHECK(input.substr(hits[i].start, hits[i].end - hits[i].start) == want[i]);
        CHECK(hits[i].rule);
    }
    hits.clear();
    add_structured("status=200 build_id=abc price=3000 123-1234-5678 a@b https://", hits);
    CHECK(hits.empty());

    const std::string fields = "access_token=Bearer DEMO_TOKEN_1234\n"
                               "Authorization: bEaReR\tDEMO_TOKEN_5678\n"
                               "\"password\": \"a\\\" b\"\n"
                               "APIキー：demo==\n顧客の認証トークン: test-123。";
    add_structured(fields, hits);
    const std::vector<std::string> secrets = {"Bearer DEMO_TOKEN_1234", "bEaReR\tDEMO_TOKEN_5678",
                                             "a\\\" b", "demo==", "test-123"};
    CHECK(hits.size() == secrets.size());
    for (size_t i = 0; i < hits.size() && i < secrets.size(); ++i) {
        CHECK(fields.substr(hits[i].start, hits[i].end - hits[i].start) == secrets[i]);
        CHECK(std::string(hits[i].label) == "secret");
    }
    hits.clear();
    add_structured("password_hint=abc パスワードは未設定\nAuthorization: pending\n"
                   "password:\nstatus=200 api_key='' customer_id ： ", hits);
    CHECK(hits.empty());

    // A rule absorbs fragments, but never drops a model span extending past the match.
    hits = {{{0, 1, .9f, "private_person"}}, {{2, 4, .6f, "private_email"}}, {{9, 19, .7f, "secret"}}};
    add_structured("X a@example.org END", hits);
    CHECK(hits.size() == 3);
    if (hits.size() == 3) {
        CHECK(hits[0].start == 0 && hits[0].end == 1);
        CHECK(hits[1].start == 2 && hits[1].end == 15);
        CHECK(hits[2].start == 9 && hits[2].end == 19);
    }
    return failures != 0;
}

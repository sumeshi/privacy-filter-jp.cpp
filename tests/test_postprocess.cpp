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
    for (std::string gap : {" ", "　", "\n", "\t", "  ", "、", "（", "・"}) {
        const std::string a = "若林", b = "理沙", text = a + gap + b;
        std::vector<pf_entity> parts = {
            {0, (int32_t)a.size(), .51f, "private_person"},
            {(int32_t)(a.size()+gap.size()), (int32_t)text.size(), .98f, "private_person"}
        };
        pf::finalize_spans(text, parts);
        if (gap == " " || gap == "　") {
            CHECK(parts.size() == 1);
            CHECK(parts[0].start == 0 && parts[0].end == (int32_t)text.size() && parts[0].score == .51f);
        } else {
            CHECK(parts.size() == 2);
        }
    }
    for (std::string left : {"Bearer ", "bEARER\t", "notBearer ", "Bearer\n"}) {
        std::string text = left + "demo==";
        std::vector<pf_entity> parts = {{(int32_t)left.size(), (int32_t)text.size(), .9f, "PASSWORD"}};
        pf::finalize_spans(text, parts);
        CHECK(parts[0].start == (left == "Bearer " || left == "bEARER\t" ? 0 : (int32_t)left.size()));
        CHECK(parts[0].end == (int32_t)text.size());
    }
    std::vector<pf_entity> mixed = {{0, 6, .88f, "private_person"}, {7, 12, .9f, "secret"}};
    pf::finalize_spans("Bearer hello", mixed);
    CHECK(mixed.size() == 2 && mixed[1].start == 7);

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

    for (std::string phone : {"０３－００００－０１２３", "045(000)8193", "０６（００００）５７４２",
                              "0120-000-781", "0800-000-7612", "0570-001-002", "+81 3 0000 1090",
                              "090 0000 4881", "+81-70-0000-7712", "+81 (0)90 0000 7682",
                              "０８０００００３２１０", "05000000000"}) {
        const std::string text = "📞電話番号＝　" + phone + "。";
        hits.clear();
        add_structured(text, hits);
        CHECK(hits.size() == 1);
        if (hits.size() == 1) {
            CHECK(text.substr(hits[0].start, hits[0].end-hits[0].start) == phone);
            CHECK(std::string_view(hits[0].label) == "private_phone");
        }
    }
    hits.clear();
    add_structured("0300000123 08000000123 ０９０００００４８３３ +81-90-0000-12345 0120-000-00 "
                   "９０９０－００００－００００ 電話：未登録 tel=090123456789 会員番号：未発行 "
                   "refresh_token_expires_in=600 client_secret_hint=word", hits);
    CHECK(hits.empty());
    const std::string ambiguous = "TEL:08000004814@example.test 電話：0120-000-499+info@example.test "
                                  "client_secret=https://example.test/k?a=1&b=2";
    add_structured(ambiguous, hits);
    CHECK(hits.size() == 3);
    if (hits.size() == 3) {
        CHECK(ambiguous.substr(hits[0].start, hits[0].end-hits[0].start) == "08000004814@example.test");
        CHECK(ambiguous.substr(hits[1].start, hits[1].end-hits[1].start) == "0120-000-499+info@example.test");
        CHECK(ambiguous.substr(hits[2].start, hits[2].end-hits[2].start) == "https://example.test/k?a=1&b=2");
    }
    hits.clear();
    const std::string more = "X-API-Key: demo+7==\n会員番号：ＡＢＣ\n受付ID：R-8127（済）\n"
                             "仮パスワード：「星のテスト 42!」\n\"clientSecret\":\"test/value==\"\n"
                             "refresh_token=demo.7&ok=true\n契約番号：０７１４８２\n";
    add_structured(more, hits);
    const std::vector<std::string> values = {"demo+7==", "R-8127", "星のテスト 42!", "test/value==",
                                             "demo.7", "０７１４８２"};
    CHECK(hits.size() == values.size());
    for (size_t i = 0; i < hits.size() && i < values.size(); ++i)
        CHECK(more.substr(hits[i].start, hits[i].end-hits[i].start) == values[i]);
    hits.clear();
    const std::string jp = "仮パスワードは「かりの 合言葉」です。\nパスワード：サンプル７９！\n"
                           "パスワード：未設定\nパスワードの最小文字数：8文字";
    add_structured(jp, hits);
    CHECK(hits.size() == 2);
    if (hits.size() == 2) {
        CHECK(jp.substr(hits[0].start, hits[0].end-hits[0].start) == "かりの 合言葉");
        CHECK(jp.substr(hits[1].start, hits[1].end-hits[1].start) == "サンプル７９！");
    }

    for (std::string first : {"若林", "未定", "調整中", "外部の方"}) {
        const std::string text = "会合\n参加者：" + first + "、永井、花岡（議長）";
        hits.clear();
        for (const char * name : {"永井", "花岡"}) {
            int32_t at = (int32_t)text.find(name);
            hits.push_back({{at, at + 6, .95f, "private_person"}, false});
        }
        auto one = std::vector<detection>{hits.front()};
        add_structured(text, one);
        CHECK(one.size() == 1);
        add_structured(text, hits);
        CHECK(hits.size() == (first == "若林" ? 3u : 2u));
        if (hits.size() == 3) {
            CHECK(hits[0].rule && text.substr(hits[0].start, hits[0].end-hits[0].start) == first);
        }
    }
    hits.clear();
    const std::string services = "サービスアカウント：svc-export-073\n"
                                 "\"service_account_id\": \"bot.fetch_16\"\n対象アカウント:sa-batch";
    add_structured(services, hits);
    const std::vector<std::string> ids = {"svc-export-073", "bot.fetch_16", "sa-batch"};
    CHECK(hits.size() == ids.size());
    for (size_t i = 0; i < hits.size() && i < ids.size(); ++i) {
        CHECK(services.substr(hits[i].start, hits[i].end - hits[i].start) == ids[i]);
        CHECK(std::string(hits[i].label) == "account_number");
    }
    hits.clear();
    add_structured("service_account=pending\n対象アカウント:未定\n対象アカウント：abc- の確認\n"
                   "対象アカウント：a-b/c\nservice=svc-test-01\nservice_account=\"", hits);
    CHECK(hits.empty());
    const std::string repeat = "若林様宛（若林様の直通） (若林さん)（若林） （秋山様）";
    add_structured(repeat, hits);
    CHECK(hits.empty());
    hits.push_back({{0, 6, .83f, "private_person"}, false});
    add_structured(repeat, hits);
    CHECK(hits.size() == 3);
    for (const auto & hit : hits) {
        CHECK(repeat.substr(hit.start, hit.end - hit.start) == "若林");
        CHECK(hit.rule == (hit.start != 0));
    }
    hits.clear();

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

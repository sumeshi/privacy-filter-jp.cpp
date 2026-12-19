// Native Windows front end. Only the download button opens the browser.
#define NOMINMAX
#define UNICODE
#define _UNICODE
#include <windows.h>
#include <bcrypt.h>
#include <commdlg.h>
#include <shellapi.h>

#include "mask.h"
#include "resource.h"
#include "version.h"

#include <chrono>
#include <future>
#include <memory>

#ifdef _MSC_VER
#pragma comment(linker, "/manifestdependency:\"type='win32' name='Microsoft.Windows.Common-Controls' version='6.0.0.0' processorArchitecture='*' publicKeyToken='6595b64144ccf1df' language='*'\"")
#endif

namespace {
namespace fs = std::filesystem;
constexpr wchar_t title[] = L"Privacy Filter JP";

std::wstring wide(const std::string & utf8) {
    const int n = MultiByteToWideChar(CP_UTF8, 0, utf8.c_str(), -1, nullptr, 0);
    std::wstring result(n, L'\0');
    MultiByteToWideChar(CP_UTF8, 0, utf8.c_str(), -1, result.data(), n);
    if (n) result.pop_back();
    return result;
}

fs::path choose(HWND parent, bool weights) {
    std::wstring path(32768, L'\0');
    OPENFILENAMEW dialog{};
    dialog.lStructSize = sizeof(dialog);
    dialog.hwndOwner = parent;
    dialog.lpstrFile = path.data();
    dialog.nMaxFile = static_cast<DWORD>(path.size());
    dialog.lpstrTitle = weights ? L"ダウンロードした Q8 モデルを選択" : L"マスクする UTF-8 テキストを選択";
    dialog.lpstrFilter = weights ? L"Q8 モデル (*.gguf)\0*.gguf\0" : L"テキスト (*.txt)\0*.txt\0";
    dialog.Flags = OFN_EXPLORER | OFN_FILEMUSTEXIST | OFN_NOCHANGEDIR | OFN_DONTADDTORECENT;
    return GetOpenFileNameW(&dialog) ? fs::path(path.c_str()) : fs::path();
}

// Keep a read handle open until the model is changed or the dialog closes.
// This avoids loading different bytes after the initial checksum check.
using File = std::unique_ptr<void, decltype(&CloseHandle)>;
File verified_model(const fs::path & path) {
    File file(CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                          FILE_FLAG_SEQUENTIAL_SCAN, nullptr), CloseHandle);
    if (file.get() == INVALID_HANDLE_VALUE) {
        file.release();
        return file;
    }
    BCRYPT_ALG_HANDLE algorithm = nullptr;
    BCRYPT_HASH_HANDLE hash = nullptr;
    bool ok = BCryptOpenAlgorithmProvider(&algorithm, BCRYPT_SHA256_ALGORITHM, nullptr, 0) == 0 &&
              BCryptCreateHash(algorithm, &hash, nullptr, 0, nullptr, 0, 0) == 0;
    std::vector<BYTE> buffer(1 << 20);
    while (ok) {
        DWORD n = 0;
        ok = ReadFile(file.get(), buffer.data(), static_cast<DWORD>(buffer.size()), &n, nullptr) != 0;
        if (!ok || n == 0) break;
        ok = BCryptHashData(hash, buffer.data(), n, 0) == 0;
    }
    BYTE digest[32]{};
    ok = ok && BCryptFinishHash(hash, digest, sizeof(digest), 0) == 0;
    if (hash) BCryptDestroyHash(hash);
    if (algorithm) BCryptCloseAlgorithmProvider(algorithm, 0);
    const char hex[] = "0123456789abcdef";
    std::string actual;
    for (BYTE b : digest) {
        actual += hex[b >> 4];
        actual += hex[b & 15];
    }
    if (!ok || actual != pf::app::sha256) file.reset();
    return file;
}

struct Window {
    HWND hwnd = nullptr;
    fs::path weights;
    File verified{nullptr, CloseHandle};
    std::future<std::wstring> job;

    void busy(bool active) {
        EnableWindow(GetDlgItem(hwnd, ID_MASK), !active && verified);
        EnableWindow(GetDlgItem(hwnd, ID_SELECT), !active);
        EnableWindow(GetDlgItem(hwnd, ID_DOWNLOAD), !active);
        DragAcceptFiles(hwnd, !active && verified);
        if (active) SetTimer(hwnd, 1, 100, nullptr);
        else KillTimer(hwnd, 1);
    }

    void select_model(const fs::path & path) {
        busy(true);
        weights = path;
        SetDlgItemTextW(hwnd, ID_MODEL, path.filename().c_str());
        SetDlgItemTextW(hwnd, ID_STATUS, L"モデルの SHA-256 を確認中…");
        job = std::async(std::launch::async, [this] {
            verified = verified_model(weights);
            return std::wstring(verified ? L"モデルを確認しました。テキストを選んでください。"
                                         : L"指定の Q8 と一致しません。再取得して選択してください。");
        });
    }

    void mask(const fs::path & path) {
        busy(true);
        SetDlgItemTextW(hwnd, ID_STATUS, L"マスク処理中…");
        job = std::async(std::launch::async, [this, path] {
            const auto error = pf::app::mask_file(path, weights);
            if (!error.empty()) return wide(error);
            return L"保存しました　" + pf::app::output_path(path).wstring();
        });
    }

    INT_PTR handle(UINT message, WPARAM param) {
        switch (message) {
        case WM_INITDIALOG: {
            const auto caption = std::wstring(title) + L"   " + wide(pf::app::version) +
                                 L"   /   Q8 " + wide(pf::app::revision).substr(0, 8);
            SetWindowTextW(hwnd, caption.c_str());
            const auto path = pf::app::default_model({});
            std::error_code ec;
            if (fs::is_regular_file(path, ec)) select_model(path);
            else {
                busy(false);
                SetDlgItemTextW(hwnd, ID_MODEL, L"初回は Q8 を取得し、ダウンロードしたファイルを選んでください。");
                SetDlgItemTextW(hwnd, ID_STATUS, L"次回からは .exe と同じ場所の Q8 を自動で読み込みます。");
            }
            return TRUE;
        }
        case WM_TIMER:
            if (job.valid() && job.wait_for(std::chrono::seconds(0)) == std::future_status::ready) {
                SetDlgItemTextW(hwnd, ID_STATUS, job.get().c_str());
                busy(false);
            }
            return TRUE;
        case WM_COMMAND:
            if (LOWORD(param) == IDCANCEL) return handle(WM_CLOSE, 0);
            if (job.valid()) return TRUE;
            if (LOWORD(param) == ID_DOWNLOAD) {
                const auto url = wide(pf::app::download) + L"?download=true";
                if (reinterpret_cast<INT_PTR>(ShellExecuteW(hwnd, L"open", url.c_str(), nullptr, nullptr, SW_SHOW)) <= 32)
                    MessageBoxW(hwnd, L"ブラウザーを開けません。配布物の案内から Q8 を取得してください。", title, MB_ICONERROR);
            } else if (LOWORD(param) == ID_SELECT) {
                auto path = choose(hwnd, true);
                if (!path.empty()) select_model(path);
            } else if (LOWORD(param) == ID_MASK && verified) {
                auto path = choose(hwnd, false);
                if (!path.empty()) mask(path);
            }
            return TRUE;
        case WM_DROPFILES: {
            auto drop = reinterpret_cast<HDROP>(param);
            std::wstring path(32768, L'\0');
            if (!job.valid() && verified) {
                if (DragQueryFileW(drop, 0xffffffff, nullptr, 0) == 1 &&
                    DragQueryFileW(drop, 0, path.data(), static_cast<UINT>(path.size()))) mask(path.c_str());
                else SetDlgItemTextW(hwnd, ID_STATUS, L"ファイルは 1 件ずつ選んでください。");
            }
            DragFinish(drop);
            return TRUE;
        }
        case WM_CLOSE:
            if (!job.valid()) EndDialog(hwnd, 0);
            return TRUE;
        }
        return FALSE;
    }
};

INT_PTR CALLBACK dialog(HWND hwnd, UINT msg, WPARAM w, LPARAM l) {
    if (msg == WM_INITDIALOG) SetWindowLongPtrW(hwnd, DWLP_USER, l);
    auto * window = reinterpret_cast<Window *>(GetWindowLongPtrW(hwnd, DWLP_USER));
    if (!window) return FALSE;
    window->hwnd = hwnd;
    try {
        return window->handle(msg, w);
    } catch (const std::exception &) {
        MessageBoxW(hwnd, L"処理できませんでした。ファイルとメモリの空き容量を確認してください。", title, MB_ICONERROR);
        EndDialog(hwnd, 1);
        return TRUE;
    }
}
} // namespace

int WINAPI wWinMain(HINSTANCE instance, HINSTANCE, PWSTR, int) {
    SetProcessDPIAware();
    Window app;
    return static_cast<int>(DialogBoxParamW(instance, MAKEINTRESOURCEW(ID_APP), nullptr, dialog,
                                             reinterpret_cast<LPARAM>(&app)));
}

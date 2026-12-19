"""Smoke-test an unpacked CPU release. Download only when explicitly requested."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time

PIN = json.loads(Path(__file__).with_name("model.json").read_text(encoding="utf-8"))
Q8 = PIN["q8"]
URL = f"https://huggingface.co/{PIN['repo']}/resolve/{PIN['revision']}/{Q8['file']}"
ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "datasets/samples/sample.txt"


def download(path):
    if path.exists():
        raise FileExistsError(path)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        part = Path(tmp) / "model.gguf"
        subprocess.run(["curl", "-fsSL", "--retry", "3", "--proto", "=https", "-o", part, URL], check=True)
        with part.open("rb") as src:
            if hashlib.file_digest(src, "sha256").hexdigest() != Q8["sha256"]:
                raise ValueError("Downloaded Q8 does not match packaging/model.json")
        part.rename(path)


def check_window(exe, with_model):
    """Check the file picker before and after installing the recommended Q8."""
    import ctypes
    from ctypes import wintypes as win

    ui = ctypes.WinDLL("user32", use_last_error=True)
    ui.FindWindowW.argtypes = [win.LPCWSTR, win.LPCWSTR]
    ui.FindWindowW.restype = win.HWND
    ui.GetDlgItem.argtypes = [win.HWND, ctypes.c_int]
    ui.GetDlgItem.restype = win.HWND
    ui.GetWindowThreadProcessId.argtypes = [win.HWND, ctypes.POINTER(win.DWORD)]
    ui.GetDlgItemTextW.argtypes = [win.HWND, ctypes.c_int, win.LPWSTR, ctypes.c_int]
    ui.IsWindowEnabled.argtypes = [win.HWND]
    ui.PostMessageW.argtypes = [win.HWND, win.UINT, win.WPARAM, win.LPARAM]
    with subprocess.Popen([exe]) as proc:
        try:
            deadline = time.monotonic() + 90
            while time.monotonic() < deadline and proc.poll() is None:
                window = ui.FindWindowW("#32770", "Privacy Filter JP")
                pid = win.DWORD()
                if window:
                    ui.GetWindowThreadProcessId(window, ctypes.byref(pid))
                button = ui.GetDlgItem(window, 105) if pid.value == proc.pid else None  # ID_MASK
                if button and bool(ui.IsWindowEnabled(button)) == with_model:
                    text = ctypes.create_unicode_buffer(256)
                    for item, label in [(103, "Download recommended model (1.64 GB)"),
                                        (104, "Select local Q8…"), (105, "Select file…")]:
                        ui.GetDlgItemTextW(window, item, text, len(text))
                        assert text.value == label, (item, text.value)
                    ui.PostMessageW(window, 0x10, 0, 0)  # WM_CLOSE
                    if proc.wait(timeout=10) == 0:
                        print(f"::notice::Verified Windows controls (Q8 installed={with_model}).", flush=True)
                        return
                    break
                time.sleep(0.2)
            raise RuntimeError(f"Windows dialog did not become ready (exit={proc.poll()})")
        finally:
            if proc.poll() is None:
                proc.terminate()


def check_sample(folder, cli):
    sample = folder / SAMPLE.name
    original = sample.read_bytes()
    cmd = [cli, "mask", sample]
    subprocess.run(cmd, check=True)
    output = sample.with_suffix(".masked.txt")
    result = output.read_bytes()
    assert subprocess.check_output([cli, "redact", sample]) == result
    assert b"arch" in subprocess.check_output([cli, "info"])
    hits = json.loads(subprocess.check_output([cli, "classify", sample, "--model", folder / Q8["file"]]))
    assert hits and all(original[h["start"]:h["end"]].decode("utf-8") == h["text"] for h in hits)
    assert b"***" in result and "次回の引継ぎ" in result.decode("utf-8")
    for contact in (b"hanako.sato@example.com", b"090-5555-0147", b"aya.nakamura@example.jp"):
        assert contact in original and contact not in result, contact
    assert sample.read_bytes() == original
    assert subprocess.run(cmd).returncode == 1
    assert output.read_bytes() == result
    print("::notice::Verified mask, redact, classify, info and no-overwrite behavior.", flush=True)


def check(folder, with_model):
    folder = folder.resolve()
    cli = folder / ("pf-cli.exe" if os.name == "nt" else "pf-cli")
    assert json.loads((folder / "model.json").read_text(encoding="utf-8")) == PIN
    assert not list(folder.rglob("*.gguf"))
    assert (folder / "lib").is_dir() and list((folder / "lib").glob("*ggml-cpu-*"))
    assert all((folder / "licenses" / name).is_file() for name in ("LICENSE", "json11.txt", "ggml.txt"))
    assert (folder / SAMPLE.name).read_bytes() == SAMPLE.read_bytes()
    assert not (folder / SAMPLE.name).with_suffix(".masked.txt").exists()
    info = subprocess.check_output([cli, "--version"], encoding="utf-8")
    print(info, flush=True)
    assert URL in info
    for name in ("README.md", "README-JP.md"):
        assert (folder / name).read_bytes() == (ROOT / name).read_bytes()
        assert URL in (folder / name).read_text(encoding="utf-8")
    assert Q8["sha256"] in info
    if os.name == "nt":
        assert (folder / "privacy-filter-jp.exe").is_file()
        if not with_model:
            check_window(folder / "privacy-filter-jp.exe", False)
    if not with_model:
        return
    weights = folder / Q8["file"]
    download(weights)
    if os.name == "nt":
        check_window(folder / "privacy-filter-jp.exe", True)
    check_sample(folder, cli)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--download-q8", action="store_true")
    mode.add_argument("--model-only", type=Path, help="only download and verify the Q8 at a new path")
    args = parser.parse_args()
    if args.model_only and not args.folder:
        download(args.model_only)
    elif args.folder and not args.model_only:
        check(args.folder, args.download_q8)
    else:
        parser.error("provide an extracted folder or --model-only FILE")

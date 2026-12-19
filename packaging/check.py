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
SAMPLES = {
    "sample.txt": (b"taro@example.test",),
    "scan_doc_ja.txt": (b"hanako.sato@example.com", b"090-5555-0147"),
}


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


def check_window(exe, version):
    """Launch the actual GUI and wait for the verified model to enable file selection."""
    import ctypes
    from ctypes import wintypes as win

    ui = ctypes.WinDLL("user32", use_last_error=True)
    ui.FindWindowW.argtypes = [win.LPCWSTR, win.LPCWSTR]
    ui.FindWindowW.restype = win.HWND
    ui.GetDlgItem.argtypes = [win.HWND, ctypes.c_int]
    ui.GetDlgItem.restype = win.HWND
    ui.IsWindowEnabled.argtypes = [win.HWND]
    ui.PostMessageW.argtypes = [win.HWND, win.UINT, win.WPARAM, win.LPARAM]
    caption = f"Privacy Filter JP   {version}   /   Q8 {PIN['revision'][:8]}"
    with subprocess.Popen([exe]) as proc:
        try:
            deadline = time.monotonic() + 90
            while time.monotonic() < deadline and proc.poll() is None:
                window = ui.FindWindowW("#32770", caption)
                button = ui.GetDlgItem(window, 105) if window else None  # ID_MASK
                if button and ui.IsWindowEnabled(button):
                    ui.PostMessageW(window, 0x10, 0, 0)  # WM_CLOSE
                    if proc.wait(timeout=10) == 0:
                        print("::notice::Windows file picker ready with verified Q8.", flush=True)
                        return
                    break
                time.sleep(0.2)
            raise RuntimeError(f"Windows dialog did not become ready (exit={proc.poll()})")
        finally:
            if proc.poll() is None:
                proc.terminate()


def check_samples(folder, cli):
    for name, contacts in SAMPLES.items():
        sample = folder / name
        original = sample.read_bytes()
        cmd = [cli, "mask", sample]
        subprocess.run(cmd, check=True)
        output = sample.with_suffix(".masked.txt")
        result = output.read_bytes()
        assert b"***" in result, name
        if name == "scan_doc_ja.txt":
            assert "■ 追加の長文メモ" in result.decode("utf-8"), name
        for contact in contacts:
            assert contact in original and contact not in result, name
        assert sample.read_bytes() == original
        assert subprocess.run(cmd).returncode == 1
        assert output.read_bytes() == result
        print(f"::notice::Verified Q8 masking and no-overwrite behavior for {name}.", flush=True)


def check(folder, with_model):
    folder = folder.resolve()
    cli = folder / ("pf-cli.exe" if os.name == "nt" else "pf-cli")
    assert json.loads((folder / "model.json").read_text(encoding="utf-8")) == PIN
    assert not list(folder.rglob("*.gguf"))
    assert (folder / "lib").is_dir() and list((folder / "lib").glob("*ggml-cpu-*"))
    assert all((folder / "licenses" / name).is_file() for name in ("LICENSE", "json11.txt", "ggml.txt"))
    for name in SAMPLES:
        assert (folder / name).read_bytes() == Path(__file__).with_name(name).read_bytes(), name
        assert not (folder / name).with_suffix(".masked.txt").exists()
    info = subprocess.check_output([cli, "--version"], encoding="utf-8")
    print(info, flush=True)
    assert URL in info and URL in (folder / "START.txt").read_text(encoding="utf-8")
    assert Q8["sha256"] in info
    if os.name == "nt":
        assert (folder / "privacy-filter-jp.exe").is_file()
    if not with_model:
        return
    weights = folder / Q8["file"]
    download(weights)
    if os.name == "nt":
        check_window(folder / "privacy-filter-jp.exe", info.splitlines()[0].split()[-1])
    check_samples(folder, cli)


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

#!/usr/bin/env python3
"""Build the Japanese training mix, train once and evaluate both GGUFs locally."""
import argparse
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "datasets/jp-data"
BENCH = ROOT / "datasets/benchmark"
EVAL_SETS = [BENCH / f"{name}.jsonl" for name in ("eval2", "formats", "challenge2")]


def run(script, *args):
    print(f"Running {Path(script).name}", flush=True)
    subprocess.run([sys.executable, script, *map(str, args)], cwd=ROOT, check=True)


def prepare(out, args):
    out.mkdir()
    paths = [BENCH / "train.jsonl"]
    paths.extend(DATA / f"generated/synthetic_{kind}_jp.jsonl"
                 for kind in ("boundary", "date_id", "structured_pii"))
    docs_args = []
    if not args.synthetic_only:
        address = out / "synthetic_address_jp.jsonl"
        stockmark = out / "stockmark_ner_jp.jsonl"
        run(DATA / "scripts/gen_synthetic_address_jp.py", "-n", 4000, "--seed", 3, "--out", address,
            *(["--ken-all", args.ken_all.resolve()] if args.ken_all else []))
        run(DATA / "scripts/convert_stockmark_ner.py", "--require-entity", "--out", stockmark,
            *(["--input", args.stockmark.resolve()] if args.stockmark else []))
        paths.extend([address, stockmark])
        docs_args = ["--address-file", address]
    for kind, count, seed in [("phone_id", 4000, 11), ("person", 4000, 12), ("negative", 2000, 13),
                              ("docs", 3000, 14), ("log_pii", 1500, 15), ("records", 2500, 16)]:
        path = out / f"synthetic_{kind}_jp.jsonl"
        run(DATA / f"scripts/gen_synthetic_{kind}_jp.py", "-n", count, "--seed", seed, "--out", path,
            *(docs_args if kind == "docs" else []))
        paths.append(path)

    run(DATA / "scripts/validate_jsonl.py", *paths, "--against", *EVAL_SETS)
    return paths


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base-model", default="OpenMed/privacy-filter-multilingual",
                    help="local base checkpoint directory or HF repo ID")
    ap.add_argument("--out", type=Path, required=True, help="new local run directory")
    ap.add_argument("--cli", type=Path, default=ROOT / "build/release/pf-cli")
    ap.add_argument("--ken-all", type=Path, help="local Japan Post UTF-8 CSV")
    ap.add_argument("--stockmark", type=Path, help="local Stockmark ner.json")
    ap.add_argument("--synthetic-only", action="store_true", help="omit external data and use sample addresses")
    ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--sampling", choices=["random", "group_by_length"], default="random")
    ap.add_argument("--device", default="cpu", help="GGUF evaluation backend")
    args = ap.parse_args()
    out = args.out.resolve()
    if out.exists():
        ap.error("--out must be a new directory to preserve previous runs")
    if args.synthetic_only and (args.stockmark or args.ken_all):
        ap.error("--synthetic-only cannot use external sources")
    if not args.cli.is_file():
        ap.error("build pf-cli first or pass --cli")
    if not (DATA / "scripts/validate_jsonl.py").is_file():
        ap.error("initialize the datasets/jp-data submodule")
    out.mkdir(parents=True)
    paths = prepare(out / "data", args)
    checkpoint = out / "model-ft"
    local = Path(args.base_model)
    run("scripts/training/finetune_jp.py", "--base-model", local.resolve() if local.is_dir() else args.base_model,
        "--data", *paths, "--exclude-templates", *EVAL_SETS, "--out", checkpoint,
        "--epochs", args.epochs, "--lr", "1e-4",
        "--batch-size", args.batch_size, "--max-length", 384, "--sampling", args.sampling)

    f16, q8 = (out / f"privacy-filter-jp-{kind}.gguf" for kind in ("f16", "q8"))
    run("scripts/training/convert.py", "--model", checkpoint, "--outfile", f16, "--name", "privacy-filter-jp")
    run("scripts/training/requant_q8.py", "--in", f16, "--out", q8)
    for model in (f16, q8):
        print(f"eval2 / {model.name}", flush=True)
        run("scripts/eval_gguf.py", "--model", model, "--cli", args.cli.resolve(), "--device", args.device)


if __name__ == "__main__":
    main()

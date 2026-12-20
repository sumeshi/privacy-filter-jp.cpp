#!/usr/bin/env python3
"""Build the Japanese training mix, train once and evaluate both GGUFs locally."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from evaluation.eval_spans import dataset_splits
from training.training_data import prepare_splits

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "datasets"


def run(script, *args):
    print(f"Running {Path(script).name}", flush=True)
    subprocess.run([sys.executable, script, *map(str, args)], cwd=ROOT, check=True)


def prepare(out, args, paths, evaluation):
    # Use the same filenames and input order when replaying a saved data directory.
    generators = {}
    docs_args = []
    if not args.synthetic_only:
        address = out / "synthetic_address_jp.jsonl"
        stockmark = out / "stockmark_ner_jp.jsonl"
        generators[address] = ("gen_synthetic_address_jp.py", "-n", 4000, "--seed", 3,
                               *(["--ken-all", args.ken_all.resolve()] if args.ken_all else []))
        generators[stockmark] = ("convert_stockmark_ner.py", "--require-entity",
                                 *(["--input", args.stockmark.resolve()] if args.stockmark else []))
        docs_args = ["--address-file", address]
    for kind, count, seed in [("phone_id", 4000, 11), ("person", 4000, 12), ("negative", 2000, 13),
                              ("docs", 3000, 14), ("log_pii", 1500, 15)]:
        path = out / f"synthetic_{kind}_jp.jsonl"
        generators[path] = (f"gen_synthetic_{kind}_jp.py", "-n", count, "--seed", seed,
                            *(docs_args if kind == "docs" else []))

    paths = [*paths, *generators]
    # Optional examples must not change which base documents are held out.
    extra = []
    if args.records:
        path = out / "synthetic_records_jp.jsonl"
        generators[path] = ("gen_synthetic_records_jp.py", "-n", 2500, "--seed", 16)
        extra.append(path)
    if args.context:
        path = out / "context.jsonl"
        generators[path] = ("gen_synthetic_records_jp.py", "--context", "-n", 2400, "--seed", 17)
        extra.append(path)

    if args.reuse_data:
        for path in generators:
            source = args.reuse_data / path.name
            if not source.is_file() or not source.stat().st_size:
                raise SystemExit(f"Missing or empty training file: {source}")
        print(f"Reusing {len(generators)} training files from {args.reuse_data}", flush=True)

    out.parent.mkdir(parents=True)
    out.mkdir()
    for path, (script, *options) in generators.items():
        if args.reuse_data:
            shutil.copyfile(args.reuse_data / path.name, path)
        else:
            run(DATA / "scripts" / script, *options, "--out", path)
    run(DATA / "scripts/validate_jsonl.py", *paths, *extra, "--against", *evaluation.values())
    return paths, extra


def export_gguf(checkpoint, f16, q8):
    run("scripts/training/convert.py", "--model", checkpoint, "--outfile", f16, "--name", "privacy-filter-jp")
    run("scripts/training/requant_q8.py", "--in", f16, "--out", q8)


def compare_epochs(cli, selected_q8):
    """Report every epoch without using the development results to select weights."""
    from bench_candidate import compare_development

    checkpoints = selected_q8.parent / "model-ft-checkpoints"
    state = json.loads((checkpoints / "trainer_state.json").read_text(encoding="utf-8"))
    models = {}
    for entry in state["log_history"]:
        if "eval_loss" not in entry:
            continue
        step = entry["step"]
        label = f"epoch {entry['epoch']:g}"
        if step == state["best_global_step"]:
            label += " (best loss)"
            path = selected_q8
        else:
            checkpoint = checkpoints / f"checkpoint-{step}"
            path = checkpoint / selected_q8.name
            with tempfile.TemporaryDirectory(dir=checkpoints) as tmp:
                export_gguf(checkpoint, Path(tmp) / "model-f16.gguf", path)
        models[label] = path
        print(f"{label} | validation loss {entry['eval_loss']:.6g} | {path}", flush=True)

    for name, losses in compare_development(cli, models).items():
        print(f"{name} | splits with newly exposed PII: {', '.join(losses) or 'none'}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base-model", default="OpenMed/privacy-filter-multilingual",
                    help="local base checkpoint directory or HF repo ID")
    ap.add_argument("--out", type=Path, required=True, help="new local run directory")
    ap.add_argument("--cli", type=Path, default=ROOT / "build/release/pf-cli")
    ap.add_argument("--ken-all", type=Path, help="local Japan Post UTF-8 CSV")
    ap.add_argument("--stockmark", type=Path, help="local Stockmark ner.json")
    ap.add_argument("--reuse-data", type=Path, metavar="DIR",
                    help="reuse the selected files, including only explicitly requested supplements")
    ap.add_argument("--synthetic-only", action="store_true", help="omit external data and use sample addresses")
    ap.add_argument("--internal-validation", action="store_true",
                    help="use only the template-capped internal validation split")
    ap.add_argument("--check-data", action="store_true",
                    help="prepare and check the split without loading a model or training")
    ap.add_argument("--records", action="store_true", help="add 2,500 contact records after splitting validation")
    ap.add_argument("--context", action="store_true", help="add 1,200 public/personal pairs after splitting validation")
    ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--compare-epochs", action="store_true",
                    help="keep each checkpoint and compare each epoch's Q8 with the pinned model on development data")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--sampling", choices=["random", "group_by_length"], default="random")
    ap.add_argument("--device", default="cpu", help="GGUF evaluation backend")
    args = ap.parse_args()
    out = args.out.resolve()
    if out.exists():
        ap.error("--out must be a new directory to preserve previous runs")
    if args.synthetic_only and (args.stockmark or args.ken_all):
        ap.error("--synthetic-only cannot use external sources")
    if args.reuse_data and (args.stockmark or args.ken_all):
        ap.error("--reuse-data cannot be combined with --stockmark or --ken-all")
    if args.reuse_data and args.synthetic_only and (args.reuse_data / "synthetic_address_jp.jsonl").exists():
        ap.error("--synthetic-only requires data from a synthetic-only run")
    if not args.check_data and not args.cli.is_file():
        ap.error("build pf-cli first or pass --cli")
    if not (DATA / "scripts/validate_jsonl.py").is_file():
        ap.error("initialize the datasets submodule")
    train, evaluation = dataset_splits(DATA)
    paths, extra = prepare(out / "data", args, train, evaluation)
    validation = None
    if not (args.synthetic_only or args.internal_validation):
        validation = out / "validation-v1.jsonl"
        run(DATA / "scripts/prepare_validation.py", "--out", validation)
    if args.check_data:
        prepare_splits(paths, extra, list(evaluation.values()), validation)
        return
    checkpoint = out / "model-ft"
    local = Path(args.base_model)
    run("scripts/training/finetune_jp.py", "--base-model", local.resolve() if local.is_dir() else args.base_model,
        "--data", *paths, *(["--supplement", *extra] if extra else []),
        *(["--validation", validation] if validation else []),
        "--exclude-templates", *evaluation.values(), "--out", checkpoint,
        "--epochs", args.epochs, "--lr", "1e-4", *(["--save-epochs"] if args.compare_epochs else []),
        "--batch-size", args.batch_size, "--max-length", 384, "--sampling", args.sampling)

    f16, q8 = (out / f"privacy-filter-jp-{kind}.gguf" for kind in ("f16", "q8"))
    export_gguf(checkpoint, f16, q8)
    for model in (f16, q8):
        print(f"Development / {model.name}", flush=True)
        run("scripts/eval_gguf.py", "--model", model, "--cli", args.cli.resolve(), "--device", args.device)
    if args.compare_epochs:
        os.environ["PF_NTHREADS"] = "3"  # Match the candidate benchmark's default.
        compare_epochs(args.cli.resolve(), q8)


if __name__ == "__main__":
    main()

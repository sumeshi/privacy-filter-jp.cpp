#!/usr/bin/env python3
"""Compare pinned Q8 models or benchmark two CPU CLIs. Report only aggregates."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import tempfile
import time

from eval_gguf import micro_f1, preserves_coverage, run_cli
from evaluation.eval_spans import load, mask_metrics, span_set

ROOT = Path(__file__).resolve().parents[1]
JP = json.loads((ROOT / "packaging/model.json").read_text(encoding="utf-8"))
MODELS = {
    "OpenAI": ("LocalAI-io/privacy-filter-GGUF", "935d86882f4b5dc6e0eef05aae48ae5ba0a82a7a",
               "privacy-filter-q8.gguf", "80efc1803eda7c095a79741d2008c07e2e0a57b01bac8825fbeb448fd097998c"),
    "OpenMed": ("LocalAI-io/privacy-filter-multilingual-GGUF", "97a8fa7afd35eee8578594cbb6d4c8662faaba06",
                "privacy-filter-multilingual-q8.gguf", "968135172ba8202374b4c3bd7d353e100c8fc574035da793fa4d13ca441319b7"),
    "JP": (JP["repo"], JP["revision"], JP["q8"]["file"], JP["q8"]["sha256"]),
}


def report(message):
    # GitHub check annotations make the comparison available without storing
    # individual examples, model outputs or the downloaded model as artifacts.
    print(("::notice title=Q8::" if os.getenv("GITHUB_ACTIONS") else "") + message, flush=True)


def verified_q8(folder, repo, revision, filename, digest):
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / filename
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        source = path
        if not path.exists():
            source = Path(tmp) / filename
            url = f"https://huggingface.co/{repo}/resolve/{revision}/{filename}"
            subprocess.run(["curl", "-fsSL", "--proto", "=https", "--retry", "3", "-o", source, url], check=True)
        with source.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != digest:
                raise ValueError(f"SHA-256 mismatch for {filename}")
        if source != path:
            source.rename(path)
    return path


def compare_models(args):
    splits = ["eval2", "formats"]
    if args.challenge2:
        splits.append("challenge2")
    sets = {s: load(ROOT / "datasets/benchmark" / (s + ".jsonl")) for s in splits}
    for name, pin in MODELS.items():
        report(f"Checking {name} Q8")
        path = verified_q8(args.compare_models, *pin)
        for mode, flags in [("standard", []), ("app", ["--structured", "--label-threshold", "private_address=0.85"])]:
            cmd = [args.cli, "classify", str(path), "--jsonl", "--device", "cpu", "--threshold", "0.5", *flags]
            results = [f"{name} {mode}"]
            for split, gold in sets.items():
                pred = run_cli(cmd, gold)
                m = mask_metrics(gold, pred)
                results.append(f"{split} F1 {micro_f1(gold, pred):.4f}, PII {m['covered']}/{m['pii']}, "
                               f"spans {m['complete']}/{m['spans']}, docs {m['safe_docs']}/{m['positive_docs']}, "
                               f"extra {m['extra']}/{m['other']}")
            report(" | ".join(results))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--compare-models", type=Path, metavar="DIR", help="cache and compare three pinned Q8s")
    ap.add_argument("--model")
    ap.add_argument("--baseline")
    ap.add_argument("--cli", default="build/release/pf-cli")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--challenge2", action="store_true", help="include final holdout once")
    args = ap.parse_args()
    if args.rounds < 1 or args.threads < 1:
        ap.error("rounds and threads must be positive")
    os.environ["PF_NTHREADS"] = str(args.threads)
    if args.compare_models:
        if args.model or args.baseline:
            ap.error("--compare-models cannot be combined with --model or --baseline")
        return compare_models(args)
    if not args.model or not args.baseline:
        ap.error("provide --compare-models DIR or both --model and --baseline")
    flags = ["classify", args.model, "--device", "cpu", "--structured", "--jsonl",
             "--label-threshold", "private_address=0.85"]
    commands = {"baseline": [args.baseline, *flags], "candidate": [args.cli, *flags]}
    commands["packed"] = [args.cli, *flags, "--batch-tokens", "256"]
    sets = {k: load(ROOT / "datasets/benchmark" / (k + ".jsonl")) for k in ("eval2", "formats")}
    records = sets["eval2"] + sets["formats"]
    times = {k: [] for k in commands}
    results = {}
    for cmd in commands.values():
        run_cli(cmd, records[:1])
    for step in range(args.rounds):
        for name in (commands if step % 2 == 0 else reversed(commands)):
            start = time.perf_counter()
            pred = run_cli(commands[name], records)
            times[name].append(time.perf_counter() - start)
            if name in results and pred != results[name]:
                raise RuntimeError(f"{name} output changed across runs")
            results[name] = pred
    for name, samples in times.items():
        report(f"{name} {len(records)} docs, {args.threads} threads, median of {len(samples)} "
               f"including startup and JSON: {median(samples):.3f}s, {len(records)/median(samples):.2f} docs/s")

    if args.challenge2:
        sets["challenge2"] = load(ROOT / "datasets/benchmark/challenge2.jsonl")
        for name, cmd in commands.items():
            results[name].extend(run_cli(cmd, sets["challenge2"]))
    start = 0
    lost = False
    for split, gold in sets.items():
        end = start + len(gold)
        changed = sum(span_set(a) != span_set(b)
                      for a, b in zip(results["candidate"][start:end], results["packed"][start:end], strict=True))
        summary = [f"{split} label/offset changes with packing {changed}/{len(gold)}"]
        for name, rows in results.items():
            pred = rows[start:end]
            m = mask_metrics(gold, pred)
            safe = preserves_coverage(gold, results["baseline"][start:end], pred)
            if name == "packed":
                safe &= preserves_coverage(gold, results["candidate"][start:end], pred)
            summary.append(f"{name} F1 {micro_f1(gold, pred):.4f}, PII {m['covered']}/{m['pii']}, "
                           f"spans {m['complete']}/{m['spans']}, docs {m['safe_docs']}/{m['positive_docs']}, "
                           f"extra {m['extra']}/{m['other']}, retained PII {safe}")
            lost |= not safe
        report(" | ".join(summary))
        start = end
    if lost:
        raise SystemExit("Previously masked PII became visible.")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Compare two CPU CLIs on the same GGUF. Only report aggregate results."""
import argparse
import os
from pathlib import Path
from statistics import median
import time

from eval_gguf import micro_f1, preserves_coverage, run_cli
from evaluation.eval_spans import load, mask_metrics, span_set

ROOT = Path(__file__).resolve().parents[1]


def report(message):
    # GitHub check annotations make the comparison available without storing
    # individual examples, model outputs or the downloaded model as artifacts.
    print(("::notice title=Q8::" if os.getenv("GITHUB_ACTIONS") else "") + message, flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True)
    ap.add_argument("--baseline", required=True)
    ap.add_argument("--cli", default="build/release/pf-cli")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--challenge2", action="store_true", help="include final holdout once")
    args = ap.parse_args()
    if args.rounds < 1 or args.threads < 1:
        ap.error("rounds and threads must be positive")
    os.environ["PF_NTHREADS"] = str(args.threads)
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

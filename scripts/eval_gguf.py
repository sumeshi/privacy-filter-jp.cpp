#!/usr/bin/env python3
"""Score the shipping CLI on JSONL, using its actual Viterbi decoder and thresholds."""
import argparse
import json
import math
from pathlib import Path
import subprocess
import sys
import time

from evaluation.eval_spans import character_mask, load, report, score, prf1, mask_metrics, report_mask
from evaluation.labels import CATEGORY_MAP, OUR_LABELS


def convert(text: str, entities: list) -> dict:
    """Map UTF-8 byte boundaries to codepoint offsets. Never silently round."""
    offsets = {0: 0}
    pos = 0
    for i, ch in enumerate(text, 1):
        pos += len(ch.encode("utf-8"))
        offsets[pos] = i
    spans = []
    for e in entities:
        a, b = e["start"], e["end"]
        if a not in offsets or b not in offsets or a >= b:
            raise ValueError("invalid UTF-8 byte offsets from CLI")
        start, end = offsets[a], offsets[b]
        if text[start:end] != e["text"]:
            raise ValueError("CLI returned text inconsistent with its offsets")
        # Retain unknown labels as false positives: redact masks these too.
        raw = e["entity_group"]
        spans.append(dict(start=start, end=end, label=CATEGORY_MAP.get(raw, raw), score=e["score"]))
    return dict(text=text, spans=spans)


def run_cli(cmd, gold, single=False):
    # Only send input text, never annotations. Keep raw CLI results in memory.
    def run(data):
        return subprocess.run(cmd, input=data.encode("utf-8"), stdout=subprocess.PIPE,
                              check=True).stdout.decode("utf-8")

    if single:
        # Legacy pf-cli wrote literal tabs and newlines in entity text. Keep
        # validating every decoded substring against the original byte range.
        results = [json.loads(run(row["text"] + "\n"), strict=False) for row in gold]
    else:
        payload = "".join(json.dumps({"text": r["text"]}, ensure_ascii=False) + "\n" for r in gold)
        results = [json.loads(line) for line in run(payload).split("\n") if line]
    if len(results) != len(gold):
        raise ValueError("CLI returned a different number of records")
    return [convert(row["text"], entities) for row, entities in zip(gold, results)]


def filtered(rows, thresholds, fallback):
    return [dict(text=r["text"], spans=[s for s in r["spans"]
                                        if s["score"] >= thresholds.get(s["label"], fallback)])
            for r in rows]


def preserves_coverage(gold, baseline, trial):
    """Gains elsewhere cannot compensate for exposing a previously hidden character."""
    for g, old, new in zip(gold, baseline, trial, strict=True):
        if not g["text"] == old["text"] == new["text"]:
            raise ValueError("text mismatch")
        masks = map(character_mask, (g, old, new))
        if any(pii and before and not after for pii, before, after in zip(*masks)):
            return False
    return True


def suggest(gold, pred, default, baseline=None):
    """Keep even partial or mislabeled matches that cover annotated PII."""
    if baseline is None:
        baseline = filtered(pred, {}, default)
    ceiling = {}
    for g, old in zip(gold, baseline, strict=True):
        truth = character_mask(g)
        for s in old["spans"]:
            if any(truth[s["start"]:s["end"]]):
                label = s["label"]
                ceiling[label] = min(ceiling.get(label, 1), s["score"])
    best = {}
    for cutoff in sorted({i / 20 for i in range(21)} | {default}):
        rows = baseline if cutoff >= default else pred
        for label, c in score(gold, filtered(rows, {}, cutoff)).items():
            if (label not in OUR_LABELS or c["tp"] + c["fn"] == 0 or
                    cutoff > max(default, ceiling.get(label, 1))):
                continue
            _, recall, f1 = prf1(c["tp"], c["fp"], c["fn"])
            candidate = (f1, recall, -abs(cutoff - default), cutoff)
            if label not in best or candidate > best[label]:
                best[label] = candidate
    return {k: v[-1] for k, v in sorted(best.items()) if v[-1] != default}


def micro_f1(gold, pred):
    counts = score(gold, pred)
    return prf1(*(sum(c[k] for c in counts.values()) for k in ("tp", "fp", "fn")))[2]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True)
    ap.add_argument("--cli", default="build/release/pf-cli")
    ap.add_argument("--gold", default="datasets/benchmark/eval2.jsonl", type=Path)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--label-threshold", action="append", default=[])
    ap.add_argument("--structured", action="store_true")
    ap.add_argument("--window", help="token limit or auto")
    ap.add_argument("--threads", type=int)
    ap.add_argument("--batch-tokens", type=int, help="pack short JSONL records (1-1024)")
    ap.add_argument("--single", action="store_true", help="launch per document for older CLIs")
    ap.add_argument("--out", type=Path, help="optional prediction JSONL containing unredacted input")
    ap.add_argument("--tune", action="store_true", help="suggest per-label thresholds on development data")
    args = ap.parse_args()
    if args.batch_tokens is not None and (args.single or not 1 <= args.batch_tokens <= 1024):
        ap.error("--batch-tokens requires JSONL and a budget of 1-1024")
    if not math.isfinite(args.threshold) or not 0 <= args.threshold <= 1:
        ap.error("threshold must be in [0,1]")
    if args.tune and (args.gold.resolve().stem.startswith("challenge") or args.structured or args.label_threshold):
        ap.error("tune only on development data, without rules or per-label overrides")
    if args.out and args.out.resolve() == args.gold.resolve():
        ap.error("output would overwrite the gold file")
    gold = load(args.gold)
    if not gold:
        ap.error("empty evaluation data")
    cmd = [args.cli, "classify", args.model, "--device", args.device]
    if not args.single:
        cmd.append("--jsonl")
    if args.batch_tokens:
        cmd.extend(["--batch-tokens", str(args.batch_tokens)])
    if args.structured:
        cmd.append("--structured")
    if args.window:
        cmd.extend(["--window", args.window])
    if args.threads is not None:
        cmd.extend(["--threads", str(args.threads)])
    for spec in args.label_threshold:
        cmd.extend(["--label-threshold", spec])

    start = time.monotonic()
    base_cmd = cmd + ["--threshold", str(args.threshold)]
    pred = run_cli(base_cmd, gold, args.single)
    elapsed = time.monotonic() - start
    print(f"{len(gold)} documents in {elapsed:.3f}s including startup and JSON ({len(gold)/elapsed:.2f} docs/s)",
          file=sys.stderr)
    if args.tune:
        print("Baseline (original global threshold)")
    report(score(gold, pred))
    report_mask(mask_metrics(gold, pred))
    if args.tune:
        raw = run_cli(cmd + ["--threshold", "0"], gold, args.single) if args.threshold else pred
        changes = suggest(gold, raw, args.threshold, pred)
        flags = [arg for k, v in changes.items() for arg in ["--label-threshold", f"{k}={v:g}"]]
        # Filtering before name joining can change the output boundaries.
        # Verify the combined settings in the actual CLI before recommending them.
        if flags:
            trial = run_cli(base_cmd + flags, gold, args.single)
            if preserves_coverage(gold, pred, trial) and micro_f1(gold, trial) >= micro_f1(gold, pred):
                print("\nVerified development-set suggestion")
                print(" ".join(flags))
                report(score(gold, trial))
                report_mask(mask_metrics(gold, trial))
            else:
                print("No suggestion: runtime replay lost PII coverage or reduced micro F1.")
        else:
            print("No threshold changes suggested.")
    if args.out:
        with args.out.open("w", encoding="utf-8") as f:
            for row in pred:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()

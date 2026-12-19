#!/usr/bin/env python3
"""Score predicted spans against gold spans: precision/recall/F1 per label.

Both --gold and --pred are JSONL files in this project's span format
(see datasets/README.md), one line per example, in the SAME order (line i
of --pred is scored against line i of --gold; their "text" must match).

This script is decoupled from how predictions were produced -- it doesn't
care whether they came from pf-cli, an HF Transformers pipeline, or anything
else. Run your model over the gold file's "text" values, write the result in
the same span format, then compare:

    uv run scripts/evaluation/eval_spans.py --gold gold.jsonl --pred pred.jsonl
"""
import argparse
import json
from pathlib import Path
import random
from statistics import quantiles
import sys


def dataset_splits(root=Path(__file__).resolve().parents[2] / "datasets"):
    """Resolve the training shards and named evaluation sets from the dataset checkout."""
    manifest = root / "manifest.json"
    if not manifest.is_file():
        raise SystemExit("Initialize the dataset with git submodule update --init datasets")
    splits = json.loads(manifest.read_text(encoding="utf-8"))["splits"]
    train = [root / path for path in splits.pop("train")]
    return train, {name: root / path for name, path in splits.items()}


def load(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def span_set(row: dict) -> set[tuple[int, int, str]]:
    return {(s["start"], s["end"], s["label"]) for s in row["spans"]}


def overlaps(a: tuple[int, int, str], b: tuple[int, int, str]) -> bool:
    a_start, a_end, a_label = a
    b_start, b_end, b_label = b
    return a_label == b_label and a_start < b_end and b_start < a_end


def score(gold_rows: list[dict], pred_rows: list[dict]) -> dict[str, dict[str, int]]:
    if len(gold_rows) != len(pred_rows):
        sys.exit(f"error: gold has {len(gold_rows)} lines, pred has {len(pred_rows)} lines")

    counts: dict[str, dict[str, int]] = {}

    def bump(label: str, key: str, n: int = 1) -> None:
        counts.setdefault(label, {"tp": 0, "fp": 0, "fn": 0, "partial": 0})[key] += n

    for i, (gold, pred) in enumerate(zip(gold_rows, pred_rows)):
        if gold["text"] != pred["text"]:
            sys.exit(f"error: line {i + 1}: gold/pred text mismatch (misaligned files?)")

        gold_spans, pred_spans = span_set(gold), span_set(pred)
        tp = gold_spans & pred_spans
        fn = gold_spans - pred_spans
        fp = pred_spans - gold_spans

        for span in tp:
            bump(span[2], "tp")
        for span in fn:
            bump(span[2], "fn")
            if any(overlaps(span, p) for p in fp):
                bump(span[2], "partial")
        for span in fp:
            bump(span[2], "fp")

    return counts


def prf1(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return precision, recall, f1


def micro_counts(counts):
    return tuple(sum(c[key] for c in counts.values()) for key in ("tp", "fp", "fn"))


def bootstrap_f1(gold, pred, *, samples=10000, seed=0):
    """95% percentile interval for exact micro F1. Keep each document intact."""
    docs = [micro_counts(score([g], [p])) for g, p in zip(gold, pred, strict=True)]
    if not any(tp + fn for tp, _, fn in docs):
        raise ValueError("F1 requires an annotated evaluation set")
    rng = random.Random(seed)
    values = []
    for _ in range(samples):
        tp = fp = fn = 0
        for t, p, n in rng.choices(docs, k=len(docs)):
            tp += t
            fp += p
            fn += n
        values.append(prf1(tp, fp, fn)[2])
    cuts = quantiles(values, n=40, method="inclusive")
    return cuts[0], cuts[-1]


def report(counts: dict[str, dict[str, int]]) -> None:
    header = f"{'label':<22}{'tp':>6}{'fp':>6}{'fn':>6}{'precision':>11}{'recall':>9}{'f1':>9}{'partial-fn':>12}"
    print(header)
    print("-" * len(header))

    total_tp, total_fp, total_fn = micro_counts(counts)
    macro_f1s = []
    for label in sorted(counts):
        c = counts[label]
        p, r, f1 = prf1(c["tp"], c["fp"], c["fn"])
        macro_f1s.append(f1)
        print(f"{label:<22}{c['tp']:>6}{c['fp']:>6}{c['fn']:>6}{p:>11.3f}{r:>9.3f}{f1:>9.3f}{c['partial']:>12}")

    print("-" * len(header))
    micro_p, micro_r, micro_f1 = prf1(total_tp, total_fp, total_fn)
    macro_f1 = sum(macro_f1s) / len(macro_f1s) if macro_f1s else 0.0
    print(f"{'micro (all labels)':<22}{total_tp:>6}{total_fp:>6}{total_fn:>6}{micro_p:>11.3f}{micro_r:>9.3f}{micro_f1:>9.3f}")
    print(f"macro F1 (unweighted mean over labels): {macro_f1:.3f}")


def character_mask(row: dict) -> bytearray:
    mask = bytearray(len(row["text"]))
    for s in row["spans"]:
        a, b = s["start"], s["end"]
        if not 0 <= a < b <= len(mask):
            raise ValueError("span outside text")
        mask[a:b] = b"\x01" * (b - a)
    return mask


def mask_metrics(gold_rows: list[dict], pred_rows: list[dict]) -> dict[str, int]:
    """Coverage of the union of masks, independent of category or segmentation."""
    totals = dict(pii=0, covered=0, other=0, extra=0, spans=0, complete=0, positive_docs=0, safe_docs=0)
    for gold, pred in zip(gold_rows, pred_rows, strict=True):
        if gold["text"] != pred["text"]:
            raise ValueError("text mismatch")
        n = len(gold["text"])
        truth, detected = character_mask(gold), character_mask(pred)
        pii = sum(truth)
        covered = sum(a & b for a, b in zip(truth, detected))
        totals["pii"] += pii
        totals["covered"] += covered
        totals["other"] += n - pii
        totals["extra"] += sum(detected) - covered
        totals["spans"] += len(gold["spans"])
        totals["complete"] += sum(all(detected[s["start"]:s["end"]]) for s in gold["spans"])
        if pii:
            totals["positive_docs"] += 1
            totals["safe_docs"] += covered == pii
    return totals


def report_mask(m):
    for name, a, b in [("PII character recall", "covered", "pii"),
                       ("fully masked spans", "complete", "spans"),
                       ("fully masked positive documents", "safe_docs", "positive_docs"),
                       ("non-PII character overmask rate", "extra", "other")]:
        ratio = f"{m[a] / m[b]:.3f}" if m[b] else "n/a"
        print(f"{name}: {ratio} ({m[a]}/{m[b]})")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gold", required=True)
    ap.add_argument("--pred", required=True)
    args = ap.parse_args()

    gold, pred = load(args.gold), load(args.pred)
    counts = score(gold, pred)
    if not counts:
        print("no spans in either file")
    else:
        report(counts)
    report_mask(mask_metrics(gold, pred))


if __name__ == "__main__":
    main()

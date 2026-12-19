#!/usr/bin/env python3
"""Compare pinned Q8 models or benchmark two CPU CLIs. Report only aggregates."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import tempfile
import time

from eval_gguf import micro_f1, preserves_coverage, run_cli
from evaluation.eval_spans import (bootstrap_f1, character_mask, dataset_splits, load, mask_metrics,
                                   micro_counts, prf1, score, span_set)
from evaluation.labels import OUR_LABELS
from training.training_data import normalized_text, template

ROOT = Path(__file__).resolve().parents[1]
JP = json.loads((ROOT / "packaging/model.json").read_text(encoding="utf-8"))
MODELS = {
    "OpenAI": ("LocalAI-io/privacy-filter-GGUF", "935d86882f4b5dc6e0eef05aae48ae5ba0a82a7a",
               "privacy-filter-q8.gguf", "80efc1803eda7c095a79741d2008c07e2e0a57b01bac8825fbeb448fd097998c"),
    "OpenMed": ("LocalAI-io/privacy-filter-multilingual-GGUF", "97a8fa7afd35eee8578594cbb6d4c8662faaba06",
                "privacy-filter-multilingual-q8.gguf", "968135172ba8202374b4c3bd7d353e100c8fc574035da793fa4d13ca441319b7"),
    "JP": (JP["repo"], JP["revision"], JP["q8"]["file"], JP["q8"]["sha256"]),
}
# The public release and the first development candidate use the same filename.
JP_HISTORY = {
    "20260703.5": ("0c21b7fbebadb729d99893b4b58275c87f128e93",
                   "de9499518ade053d65d20c2eaae2833954e114d29dd77fa7466dade782da9cd6"),
    "jp-01": ("78475438e390e339d3f019b8295dd0870943d34f",
              "8d601be998a0351869aa7b4357150969e6d8a138c26c643d5179f2db71655067"),
}


def report(message):
    # Actions displays at most ten notices per step. Group metrics by split.
    if os.getenv("GITHUB_ACTIONS"):
        data = message.replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")
        message = "::notice title=Q8::" + data
    print(message, flush=True)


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


def jp_revision(folder, name):
    repo, revision, filename, digest = MODELS["JP"]
    if name != "JP":
        revision, digest = JP_HISTORY[name]
    return verified_q8(folder / revision, repo, revision, filename, digest)


def benchmark_sets(holdout):
    _, splits = dataset_splits()
    names = ["development", "formats", "context"]
    if holdout:
        names.append("holdout")
    return {name: load(splits[name]) for name in names}


def summary(gold, pred):
    m = mask_metrics(gold, pred)
    flagged = sum(not g["spans"] and bool(p["spans"]) for g, p in zip(gold, pred, strict=True))
    negatives = len(gold) - m["positive_docs"]
    return (f"complete documents {m['safe_docs']}/{m['positive_docs']}, "
            f"missed characters {m['pii'] - m['covered']}/{m['pii']}, "
            f"extra characters {m['extra']}/{m['other']}" +
            (f", negative documents flagged {flagged}/{negatives}" if negatives else ""))


def without_label(rows, label):
    """Omit only the selected spans. Keep the same documents and all other predictions."""
    return [{"text": row["text"], "spans": [s for s in row["spans"] if s["label"] != label]}
            for row in rows]


def model_summary(gold, pred):
    m = mask_metrics(gold, pred)
    extra = f"extra characters {m['extra']}/{m['other']}"
    if not m["positive_docs"]:
        flagged = sum(bool(row["spans"]) for row in pred)
        return f"false-positive documents {flagged}/{len(gold)}, {extra}"
    tp, fp, fn = micro_counts(score(gold, pred))
    precision, recall, f1 = prf1(tp, fp, fn)
    low, high = bootstrap_f1(gold, pred)
    return (f"TP {tp}, FP {fp}, FN {fn}, precision {precision:.4f}, recall {recall:.4f}, "
            f"micro F1 {f1:.4f} (95% CI {low:.4f}–{high:.4f}), "
            f"covered characters {m['covered']}/{m['pii']}, "
            f"complete documents {m['safe_docs']}/{m['positive_docs']}, {extra}")


def relative_f1(jp, baseline):
    """Compare unrounded F1 values for the same set of documents and labels."""
    return f"{jp / baseline - 1:+.1%}" if baseline else "n/a"


def coverage_changes(gold, current, candidate, zero=None):
    """Count transitions at the same gold character positions, regardless of predicted type."""
    exposed, protected, recovered = Counter(), Counter(), Counter()
    if zero is not None:
        extra = mask_metrics(gold, zero)["extra"]
    for j, (g, old, new) in enumerate(zip(gold, current, candidate, strict=True)):
        if not g["text"] == old["text"] == new["text"]:
            raise ValueError("text mismatch")
        before, after = map(character_mask, (old, new))
        at_zero = character_mask(zero[j]) if zero is not None else None
        # Gold spans are validated as non-overlapping. Predictions can overlap.
        for span in g["spans"]:
            label = span["label"]
            for i in range(span["start"], span["end"]):
                if before[i] and not after[i]:
                    exposed[label] += 1
                    if at_zero is not None and at_zero[i]:
                        recovered[label] += 1
                elif after[i] and not before[i]:
                    protected[label] += 1

    def counts(values):
        labels = ", ".join(f"{k}={v}" for k, v in sorted(values.items()))
        return f"{values.total()} ({labels})" if labels else "0"

    changes = f"newly exposed {counts(exposed)} | newly protected {counts(protected)}"
    if zero is None:
        return changes
    return (f"{changes} | of newly exposed, covered at threshold 0: {counts(recovered)} | "
            f"extra characters at threshold 0: {extra}")


def report_validation_history(candidate):
    """Only show numeric metrics from an adjacent train_jp.py run, if present."""
    path = candidate.parent / "model-ft-checkpoints" / "trainer_state.json"
    if not path.is_file():
        return
    try:
        state = json.loads(path.read_text(encoding="utf-8"))
        history = []
        for entry in state["log_history"]:
            if "eval_loss" in entry:
                best = " (best)" if entry["step"] == state.get("best_global_step") else ""
                history.append(f"epoch {entry['epoch']:g}={entry['eval_loss']:.6g}{best}")
    except (OSError, KeyError, TypeError, ValueError):
        report("Could not read validation loss from trainer_state.json")
        return
    if history:
        report("Validation loss | " + ", ".join(history))


def compare_development(cli, candidates, diagnose=False):
    """Compare local Q8s with the same baseline and report coverage losses per model."""
    if not candidates or "current" in candidates:
        raise ValueError("provide at least one candidate with a distinct name")
    for path in candidates.values():
        if not path.is_file():
            raise SystemExit(f"Missing candidate model: {path}")
    current = verified_q8(ROOT / "runs/models", *MODELS["JP"])
    splits = benchmark_sets(holdout=False)
    records = [row for rows in splits.values() for row in rows]

    # JSONL records are independent. Load each model once per setting across all splits.
    def predict(model, *flags):
        cmd = [cli, "classify", "--model", str(model), "--jsonl", "--device", "cpu", *flags]
        return run_cli(cmd, records)

    raw, defaults = {}, {}
    for name, model in {"current": current, **candidates}.items():
        raw[name] = predict(model, "--model-only", "--threshold", "0.5")
        defaults[name] = predict(model)
    if diagnose:
        for model in candidates.values():
            report_validation_history(model)
        # Run the real CLI again: thresholding precedes name joining and structured rules.
        zero = {name: predict(model, "--threshold", "0") for name, model in candidates.items()}

    lost = {name: [] for name in candidates}
    start = 0
    for split, gold in splits.items():
        section = slice(start, start + len(gold))
        start = section.stop
        for name, pred in defaults.items():
            report(f"{split} {name} | model-only micro F1 {micro_f1(gold, raw[name][section]):.4f} | "
                   f"application defaults: {summary(gold, pred[section])}")
            if name == "current":
                continue
            before, after = defaults["current"][section], pred[section]
            if not preserves_coverage(gold, before, after):
                lost[name].append(split)
            if diagnose:
                report(f"{split} PII characters | {coverage_changes(gold, before, after, zero[name][section])}")
    return lost


def compare_candidate(cli, candidate, diagnose=False):
    """Check a local model against the pinned JP Q8 on development data only."""
    lost = compare_development(cli, {"candidate": candidate}, diagnose)["candidate"]
    if lost:
        raise SystemExit("Previously masked PII became visible in " + ", ".join(lost))


def compare_models(args):
    sets = benchmark_sets(args.holdout)
    if args.external:
        paths = sorted(args.external.glob("*.jsonl"))
        if not paths:
            raise ValueError("no external evaluation JSONL files")
        for path in paths:
            sets[f"{args.external.name}/{path.stem}"] = load(path)

    # Audit the published training shards. Never filter test examples after seeing scores.
    train, _ = dataset_splits()
    rows = [row for path in train for row in load(path)]
    texts = {normalized_text(r["text"]) for r in rows}
    templates = set(map(template, rows))
    audit = []
    for split, gold in sets.items():
        if not gold:
            raise ValueError(f"empty evaluation set: {split}")
        matches = sum(normalized_text(r["text"]) in texts for r in gold)
        shared = sum(template(r) in templates for r in gold)
        audit.append(f"{split} | {len(gold)} documents vs {len(rows)} bundled training rows: "
                     f"{matches} normalized text matches, {shared} template matches")
    report("\n".join(audit))

    scores = {}

    def summarize(name, split, gold, pred):
        if not args.only and any(row["spans"] for row in gold):
            scores.setdefault(split, {})[name] = micro_f1(gold, pred)
        return f"{name} {split} | {model_summary(gold, pred)}"

    for name in ([args.only] if args.only else MODELS):
        if name in JP_HISTORY:
            path = jp_revision(args.compare_models, name)
        else:
            path = verified_q8(args.compare_models, *MODELS[name])
        cmd = [args.cli, "classify", "--model", str(path), "--jsonl", "--device", "cpu",
               "--model-only", "--threshold", "0.5", "--window", "4096", "--threads", str(args.threads)]
        for split, gold in sets.items():
            pred = run_cli(cmd, gold)
            lines = [summarize(name, split, gold, pred)]
            counts = score(gold, pred)
            breakdown = ", ".join(f"{k} {c['tp']}/{c['fp']}/{c['fn']}" for k, c in sorted(counts.items()))
            lines.append(f"{name} {split} by label (TP/FP/FN) | {breakdown or 'none'}")
            if args.exclude_label:
                # Always show the full result first. Reuse exactly the same inference.
                label = args.exclude_label
                lines.append(summarize(name, f"{split} excluding {label}",
                                       without_label(gold, label), without_label(pred, label)))
            report("\n".join(lines))

    for split, values in scores.items():
        comparisons = [f"vs {name} {relative_f1(values['JP'], values[name])}" for name in MODELS if name != "JP"]
        report(f"{split} | JP relative micro F1 change: {', '.join(comparisons)}")


def time_inference(commands, records, holdout, rounds, threads):
    """Time application inference on development documents. Score the holdout separately."""
    times = {k: [] for k in commands}
    results = {}
    for cmd in commands.values():
        run_cli(cmd, records[:1])
    order = list(commands)
    for step in range(rounds):
        # Rotate the first model to balance startup and cache effects.
        offset = step % len(order)
        for name in order[offset:] + order[:offset]:
            start = time.perf_counter()
            pred = run_cli(commands[name], records)
            times[name].append(time.perf_counter() - start)
            if name in results and pred != results[name]:
                raise RuntimeError(f"{name} output changed across runs")
            results[name] = pred
    for name, samples in times.items():
        report(f"{name} {len(records)} docs, {threads} threads, median of {len(samples)} "
               f"including startup and JSON: {median(samples):.3f}s, {len(records)/median(samples):.2f} docs/s")

    if holdout:
        for name, cmd in commands.items():
            results[name].extend(run_cli(cmd, holdout))
    return results


def compare_revisions(args):
    """Compare earlier Japanese Q8 releases with the pinned model under one CLI."""
    commands = {}
    for name in [*JP_HISTORY, "JP"]:
        path = jp_revision(args.compare_revisions, name)
        commands[name] = [args.cli, "classify", "--model", str(path), "--jsonl", "--device", "cpu"]

    sets = benchmark_sets(args.holdout)
    holdout = sets.get("holdout", [])
    records = [row for key, rows in sets.items() if key != "holdout" for row in rows]
    defaults = time_inference(commands, records, holdout, args.rounds, args.threads)
    raw = {name: run_cli([*cmd, "--model-only", "--threshold", "0.5"], records + holdout)
           for name, cmd in commands.items()}

    def describe(split, gold, section):
        lines = []
        for name in commands:
            pred = defaults[name][section]
            lines.append(f"{split} {name} model | {model_summary(gold, raw[name][section])}")
            lines.append(f"{split} {name} app | {summary(gold, pred)}")
            if name != "JP":
                delta = coverage_changes(gold, pred, defaults["JP"][section])
                lines.append(f"{split} {name} to JP | {delta}")
        report("\n".join(lines))

    describe("combined", records, slice(0, len(records)))
    start = 0
    for split, gold in sets.items():
        if split == "holdout":
            continue
        describe(split, gold, slice(start, start + len(gold)))
        start += len(gold)
    if holdout:
        describe("holdout", holdout, slice(start, None))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--compare-models", type=Path, metavar="DIR",
                    help="compare pinned Q8s with --model-only and a fixed threshold of 0.5")
    ap.add_argument("--compare-revisions", type=Path, metavar="DIR",
                    help="compare historical JP Q8s with the pinned model, including application defaults")
    ap.add_argument("--candidate", type=Path, metavar="GGUF", help="check a local model against the pinned JP Q8")
    ap.add_argument("--diagnose", action="store_true",
                    help="with --candidate, inspect validation loss and masking changes by label at defaults and threshold 0")
    ap.add_argument("--only", choices=[*MODELS, *JP_HISTORY], help="compare a single model or a historical JP Q8")
    ap.add_argument("--external", type=Path, metavar="DIR", help="also compare on each JSONL file in DIR")
    ap.add_argument("--exclude-label", choices=sorted(OUR_LABELS),
                    help="also score the same predictions without this label in either gold or predictions")
    ap.add_argument("--model")
    ap.add_argument("--baseline")
    ap.add_argument("--cli", default="build/release/pf-cli")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--holdout", action="store_true", help="include the public v1 holdout")
    ap.add_argument("--model-only", action="store_true", help="disable the application rules and address override")
    args = ap.parse_args()
    if args.rounds < 1 or args.threads < 1:
        ap.error("rounds and threads must be positive")
    os.environ["PF_NTHREADS"] = str(args.threads)
    if args.compare_revisions:
        if any((args.model, args.baseline, args.compare_models, args.candidate, args.diagnose,
                args.external, args.only, args.exclude_label, args.model_only)):
            ap.error("--compare-revisions uses fixed models and settings")
        return compare_revisions(args)
    if args.candidate:
        if any((args.model, args.baseline, args.compare_models, args.external, args.only,
                args.exclude_label, args.holdout, args.model_only)):
            ap.error("--candidate uses fixed settings and only the local development splits")
        return compare_candidate(args.cli, args.candidate, args.diagnose)
    if args.diagnose:
        ap.error("--diagnose requires --candidate")
    if args.compare_models:
        if args.model or args.baseline:
            ap.error("--compare-models cannot be combined with --model or --baseline")
        return compare_models(args)
    if args.external or args.only or args.exclude_label:
        ap.error("--external, --only and --exclude-label require --compare-models")
    if not args.model:
        ap.error("provide --compare-models DIR, --compare-revisions DIR, --candidate GGUF or --model FILE")
    flags = ["classify", "--model", args.model, "--device", "cpu", "--jsonl"]
    if args.model_only:
        flags.append("--model-only")
    commands = {"default": [args.cli, *flags], "packed": [args.cli, *flags, "--batch-tokens", "256"]}
    if args.baseline:
        commands["baseline"] = [args.baseline, *flags]
    sets = benchmark_sets(args.holdout)
    records = [row for key, rows in sets.items() if key != "holdout" for row in rows]
    results = time_inference(commands, records, sets.get("holdout"), args.rounds, args.threads)
    start = 0
    lost = False
    for split, gold in sets.items():
        end = start + len(gold)
        changed = sum(span_set(a) != span_set(b)
                      for a, b in zip(results["default"][start:end], results["packed"][start:end], strict=True))
        messages = [f"{split} label/offset changes with packing {changed}/{len(gold)}"]
        reference = results.get("baseline", results["default"])[start:end]
        for name, rows in results.items():
            pred = rows[start:end]
            safe = preserves_coverage(gold, reference, pred)
            if name == "packed":
                safe &= preserves_coverage(gold, results["default"][start:end], pred)
            messages.append(f"{name} {summary(gold, pred)}, retained PII {safe}")
            lost |= not safe
        report(" | ".join(messages))
        start = end
    if lost:
        raise SystemExit("Previously masked PII became visible.")


if __name__ == "__main__":
    main()

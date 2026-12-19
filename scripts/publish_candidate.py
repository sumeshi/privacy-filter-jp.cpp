#!/usr/bin/env python3
"""Check a local train_jp run and publish its GGUF pair to the HF develop branch.

Local runs are offline by default. --card-only reads the published evaluation and never uploads weights.
Uploads use HTTP (LFS) by default. Set HF_HUB_DISABLE_XET=0 to opt into Xet.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from eval_gguf import run_cli
from evaluation.eval_spans import dataset_splits, load, mask_metrics

REPO_ROOT = Path(__file__).resolve().parents[1]
MODEL = json.loads((REPO_ROOT / "packaging/model.json").read_text(encoding="utf-8"))
REPO = MODEL["repo"]
NAMES = {kind: MODEL[kind]["file"] for kind in ("f16", "q8")}
BRANCH = "develop"
ARCH = "openai-privacy-filter"
PINNED = {name: MODEL[kind]["sha256"] for kind, name in NAMES.items()}


def payload_hash(path, length):
    with path.open("rb") as f:
        f.seek(-length, 2)
        h = hashlib.sha256()
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
        return h.digest()


def prepare_pair(run, temp):
    """Check expert quantization and the shared classifier. Never edit the run."""
    import gguf
    import numpy as np
    from training.requant_q8 import EXPERT_WEIGHTS

    f16, q8 = (run / NAMES[k] for k in ("f16", "q8"))
    original = gguf.GGUFReader(f16)
    if original.fields["general.architecture"].contents() != ARCH:
        raise ValueError("unexpected model architecture")
    try:
        quant = gguf.GGUFReader(q8)
    except KeyError as error:
        if "Duplicate GGUF.version " not in str(error):
            raise
        # Older requant_q8.py copied virtual header fields to the metadata.
        # Stage a clean copy only if recreating it preserves every tensor byte.
        print("Legacy Q8 header detected. Checking a temporary copy...", flush=True)
        fixed = temp / q8.name
        subprocess.run([sys.executable, str(REPO_ROOT / "scripts/training/requant_q8.py"),
                        "--in", str(f16), "--out", str(fixed)], check=True)
        quant = gguf.GGUFReader(fixed)
        size = fixed.stat().st_size - quant.data_offset
        if size <= 0 or q8.stat().st_size < size or payload_hash(fixed, size) != payload_hash(q8, size):
            raise ValueError("recreated Q8 weights differ from the local Q8")
        q8 = fixed

    for key in ["general.architecture", ARCH + ".block_count", ARCH + ".classifier.output_labels"]:
        if original.fields[key].contents() != quant.fields[key].contents():
            raise ValueError(f"F16/Q8 metadata mismatch: {key}")
    src = {t.name: t for t in original.tensors}
    dst = {t.name: t for t in quant.tensors}
    if src.keys() != dst.keys() or "cls.output.weight" not in src:
        raise ValueError("mismatched GGUF tensor names or missing classifier")
    experts = 0
    for name, t in src.items():
        q = dst[name]
        if not np.array_equal(t.shape, q.shape):
            raise ValueError(f"shape mismatch: {name}")
        if name.endswith(EXPERT_WEIGHTS):
            experts += 1
            if t.tensor_type != gguf.GGMLQuantizationType.F16 or q.tensor_type != gguf.GGMLQuantizationType.Q8_0:
                raise ValueError(f"expected F16 and Q8_0 for {name}")
        elif t.tensor_type != q.tensor_type or not np.array_equal(t.data, q.data):
            raise ValueError(f"unquantized tensor mismatch: {name}")
    if not experts or experts != 3 * original.fields[ARCH + ".block_count"].contents():
        raise ValueError("missing expert weights")
    return [f16, q8]


def evaluate(cli, files, holdout):
    _, splits = dataset_splits()
    rows = []
    for split in (["development", "holdout"] if holdout else ["development"]):
        gold = load(splits[split])
        for path in files:
            cmd = [str(cli), "classify", "--model", str(path), "--jsonl", "--device", "cpu"]
            m = mask_metrics(gold, run_cli(cmd, gold))
            result = (f"| {split.title()} | {path.name} | {m['safe_docs']}/{m['positive_docs']} | "
                      f"{m['pii'] - m['covered']}/{m['pii']} | {m['extra']}/{m['other']} |")
            rows.append(result)
            print(result, flush=True)
    return rows


def model_card(digests, results):
    revision = MODEL["revision"] if digests == PINNED else BRANCH
    q8 = NAMES["q8"]
    checksums = "\n".join(f"{digest}  {name}" for name, digest in digests.items())
    scores = "\n".join(results)
    return f"""---
license: apache-2.0
base_model: OpenMed/privacy-filter-multilingual
base_model_relation: finetune
pipeline_tag: token-classification
library_name: gguf
language: [ja]
tags: [gguf, pii, ner, privacy, redaction]
---

# Privacy Filter JP GGUF

Privacy Filter JP detects personal information in Japanese forms, correspondence and support logs.
It is a Japanese fine-tune of [OpenMed Privacy Filter Multilingual](https://huggingface.co/OpenMed/privacy-filter-multilingual),
based on [OpenAI Privacy Filter](https://huggingface.co/openai/privacy-filter).

Training examples include names with honorifics, addresses with building and room numbers, and Japanese identifiers.

## Quick start

Download [privacy-filter-jp.cpp](https://github.com/sumeshi/privacy-filter-jp.cpp/releases) and run these commands
from the extracted directory. Q8 (1.64 GB) is the recommended model. F16 (2.82 GB) is also available.

```sh
uvx --from huggingface-hub hf download {REPO} {q8} --revision {revision} --local-dir .
./pf-cli mask sample.txt
```

The output is `sample.masked.txt`. The repository uses `main` for releases and `develop` for candidates.
A full Hugging Face commit ID pins a specific version.

## Japanese evaluation

The [Q8 comparison](https://github.com/sumeshi/privacy-filter-jp.cpp/tree/develop#evaluation) reports exact-match micro F1
for OpenAI, OpenMed and Privacy Filter JP on two Japanese benchmarks, [Privacy Filter JP Datasets v1](https://github.com/sumeshi/privacy-filter-jp-datasets/tree/14e8b1c0f62316b4aecc12345f7a9fb914046baf/benchmark/v1)
and [Sumi](https://huggingface.co/datasets/NagaYu/sumi-ja-pii-corpus/tree/c7cc4536f00d78d00504c33ea14cc74931764014).
All three use a threshold of 0.5 with structured detection disabled.

### Application defaults

The counts below use the default CPU masking settings on Privacy Filter JP Datasets v1, including structured detection.
A document counts as complete when every annotated character is masked.
The document count excludes records with nothing to mask.

| Split | File | Complete documents | Sensitive characters missed | Other characters masked |
| --- | --- | ---: | ---: | ---: |
{scores}

Both benchmarks use synthetic personal information. The public v1 holdout has been used to compare multiple
model versions. Performance on real documents may differ.

## SHA-256

```text
{checksums}
```
""".encode("utf-8")


def verify_weights(info, digests):
    remote = {f.rfilename: f.lfs.sha256 for f in info.siblings if f.lfs}
    if any(remote.get(k) != v for k, v in digests.items()):
        raise RuntimeError(f"Could not verify GGUF checksums at {info.sha}")


def refresh_card(api, add, upload):
    """Keep the published evaluation for the pinned weights. Never re-run the holdout."""
    head = api.model_info(REPO, revision=BRANCH, files_metadata=True)
    verify_weights(head, PINNED)
    original = Path(api.hf_hub_download(REPO, "README.md", revision=head.sha)).read_bytes()
    rows = []
    for line in original.decode("utf-8").splitlines():
        if line.startswith(("| Development | ", "| Formats | ", "| Holdout | ")):
            rows.append(line)
        elif line.startswith(("| eval2 | ", "| challenge2 | ", "| formats | ")):
            # Import the published counts for these exact weights without rerunning the holdout.
            split, name, _, coverage, _, complete, extra = (s.strip() for s in line.strip("|").split("|"))
            title = {"eval2": "Development", "challenge2": "Holdout", "formats": "Formats"}[split]
            covered, total = map(int, coverage.split("/"))
            rows.append(f"| {title} | {name} | {complete} | {total - covered}/{total} | {extra} |")
    if not all(any(line.startswith(f"| Development | {name} | ") for line in rows) for name in PINNED):
        raise ValueError("Missing published evaluation for the pinned GGUFs")
    card = model_card(PINNED, rows)
    if not upload:
        sys.stdout.buffer.write(card)
        return
    if original == card:
        print("Model card is up to date.")
        return
    commit = api.create_commit(repo_id=REPO, revision=BRANCH, parent_commit=head.sha,
                               operations=[add(path_in_repo="README.md", path_or_fileobj=card)],
                               commit_message="Update Japanese GGUF usage, provenance and evaluation notes")
    verify_weights(api.model_info(REPO, revision=commit.oid, files_metadata=True), PINNED)
    if Path(api.hf_hub_download(REPO, "README.md", revision=commit.oid)).read_bytes() != card:
        raise RuntimeError(f"Could not verify README.md at {commit.oid}")
    print(f"Verified {commit.oid} at https://huggingface.co/{REPO}/tree/{BRANCH}")


def publish(api, add, files, digests, card):
    # The target branch and filenames are fixed. A concurrent push must not be overwritten.
    if [p.name for p in files] != list(NAMES.values()):
        raise ValueError("unexpected candidate filenames")
    operations = [add(path_in_repo=p.name, path_or_fileobj=str(p)) for p in files]
    operations.append(add(path_in_repo="README.md", path_or_fileobj=card))
    api.create_branch(REPO, branch=BRANCH, exist_ok=True)
    head = api.model_info(REPO, revision=BRANCH).sha
    commit = api.create_commit(repo_id=REPO, revision=BRANCH, parent_commit=head,
                               operations=operations, commit_message="Update Japanese GGUF candidate and evaluation")
    info = api.model_info(REPO, revision=commit.oid, files_metadata=True)
    verify_weights(info, digests)
    print(f"Verified {commit.oid} at https://huggingface.co/{REPO}/tree/{BRANCH}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run", type=Path, nargs="?", help="local train_jp run directory")
    ap.add_argument("--cli", type=Path, default=REPO_ROOT / "build/release/pf-cli")
    ap.add_argument("--holdout", action="store_true", help="include aggregate v1 holdout scores")
    ap.add_argument("--card-only", action="store_true", help="refresh README.md using the published scores")
    ap.add_argument("--upload", action="store_true", help="commit to Hugging Face develop")
    args = ap.parse_args()
    if args.card_only:
        if args.run or args.holdout:
            ap.error("--card-only uses published scores and cannot take a run or --holdout")
    else:
        if not args.run:
            ap.error("provide a local run directory or --card-only")
        for path in [args.cli, *(args.run / n for n in NAMES.values())]:
            if not path.is_file():
                ap.error(f"missing file: {path}")
    if args.upload or args.card_only:
        # Hub reads this once at import. Xet can fail with ENOENT during
        # session setup, before it receives either GGUF path (e.g. on WSL).
        os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
        from huggingface_hub import HfApi, CommitOperationAdd, constants, get_token
        if args.upload and not get_token():
            ap.error("run 'uv run --group hub hf auth login' locally with write access to " + REPO)
    if args.card_only:
        return refresh_card(HfApi(token=args.upload), CommitOperationAdd, args.upload)
    with tempfile.TemporaryDirectory(dir=args.run) as temp:
        files = prepare_pair(args.run, Path(temp))
        digests = {p.name: payload_hash(p, p.stat().st_size).hex() for p in files}
        print(f"Target: {REPO} ({BRANCH})")
        for name, digest in digests.items():
            print(f"{digest}  {name}")
        results = evaluate(args.cli.resolve(), files, args.holdout)
        card = model_card(digests, results)
        if args.upload:
            if constants.HF_HUB_DISABLE_XET:
                print("Uploading via HTTP (LFS) with Xet disabled...", flush=True)
            publish(HfApi(token=True), CommitOperationAdd, files, digests, card)
        else:
            print("Dry run complete. Add --upload to publish to develop.")


if __name__ == "__main__":
    main()

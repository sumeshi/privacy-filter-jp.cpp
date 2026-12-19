#!/usr/bin/env python3
"""Check a local train_jp run and publish its GGUF pair to the HF develop branch.

Dry runs are offline. Only the two GGUFs and a fresh model card are uploaded.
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

from eval_gguf import micro_f1, run_cli
from evaluation.eval_spans import load, mask_metrics

REPO_ROOT = Path(__file__).resolve().parents[1]
MODEL = json.loads((REPO_ROOT / "packaging/model.json").read_text(encoding="utf-8"))
REPO = MODEL["repo"]
NAMES = {kind: MODEL[kind]["file"] for kind in ("f16", "q8")}
BRANCH = "develop"
ARCH = "openai-privacy-filter"
OPTIONS = ["--structured", "--label-threshold", "private_address=0.85"]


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


def evaluate(cli, files, challenge):
    rows = []
    for split in (["eval2", "challenge2"] if challenge else ["eval2"]):
        gold = load(REPO_ROOT / "datasets/benchmark" / (split + ".jsonl"))
        for path in files:
            cmd = [str(cli), "classify", str(path), "--jsonl", "--device", "cpu", *OPTIONS]
            pred = run_cli(cmd, gold)
            m = mask_metrics(gold, pred)
            result = (f"| {split} | {path.name} | {micro_f1(gold, pred):.3f} | "
                      f"{m['covered']}/{m['pii']} | {m['complete']}/{m['spans']} | "
                      f"{m['safe_docs']}/{m['positive_docs']} | {m['extra']}/{m['other']} |")
            rows.append(result)
            print(result, flush=True)
    return rows


def model_card(digests, results):
    lines = [
        "---", "license: apache-2.0", "base_model: OpenMed/privacy-filter-multilingual",
        "base_model_relation: finetune", "pipeline_tag: token-classification",
        "library_name: gguf", "language: [ja]", "tags: [gguf, pii, ner, privacy, redaction]", "---",
        "", "# privacy-filter-jp GGUF (develop)", "",
        "This branch tracks the latest candidate. For a reproducible download, use the full "
        "commit ID from Files and versions as the revision. See the "
        "[model guide](https://github.com/sumeshi/privacy-filter-jp.cpp/blob/develop/docs/models.md).", "",
        "Japanese token classification for privacy filtering. Experimental weights from "
        "OpenMed/privacy-filter-multilingual, fine-tuned with synthetic Japanese examples "
        "and training data described in the [training guide]"
        "(https://github.com/sumeshi/privacy-filter-jp.cpp/blob/develop/docs/finetuning-jp.md).",
        "", "Download these files using revision `develop`. The Q8 variant quantizes the "
        "MoE expert matrices to Q8_0. Check outputs before use. Sensitive information can remain visible.",
        "", "## SHA-256", "",
        *[f"- `{name}` — `{digest}`" for name, digest in digests.items()],
        "", "## Local CPU evaluation", "",
        "The [develop CLI](https://github.com/sumeshi/privacy-filter-jp.cpp/tree/develop) used "
        f"`{' '.join(OPTIONS)}` and a global threshold of 0.5. The address threshold and "
        "post-processing were selected using eval2. That split measures development performance.",
        "", "| Split | File | Exact micro F1 | PII characters masked | Complete spans | "
        "Fully masked positive documents | Extra characters masked |",
        "|---|---|---:|---:|---:|---:|---:|", *results, "",
    ]
    return "\n".join(lines).encode("utf-8")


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
    remote = {f.rfilename: f.lfs.sha256 for f in info.siblings if f.lfs}
    if any(remote.get(k) != v for k, v in digests.items()):
        raise RuntimeError(f"Commit {commit.oid} exists but remote checksums could not be verified")
    print(f"Verified {commit.oid} at https://huggingface.co/{REPO}/tree/{BRANCH}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run", type=Path, help="local train_jp run directory")
    ap.add_argument("--cli", type=Path, default=REPO_ROOT / "build/release/pf-cli")
    ap.add_argument("--challenge2", action="store_true", help="include aggregate final holdout scores")
    ap.add_argument("--upload", action="store_true", help="publish both weights and card to develop")
    args = ap.parse_args()
    for path in [args.cli, *(args.run / n for n in NAMES.values())]:
        if not path.is_file():
            ap.error(f"missing file: {path}")
    if args.upload:
        # Hub reads this once at import. Xet can fail with ENOENT during
        # session setup, before it receives either GGUF path (e.g. on WSL).
        os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
        from huggingface_hub import HfApi, CommitOperationAdd, constants, get_token
        if not get_token():
            ap.error("run 'uv run hf auth login' locally with write access to " + REPO)
    with tempfile.TemporaryDirectory(dir=args.run) as temp:
        files = prepare_pair(args.run, Path(temp))
        digests = {p.name: payload_hash(p, p.stat().st_size).hex() for p in files}
        print(f"Target: {REPO} ({BRANCH})")
        for name, digest in digests.items():
            print(f"{digest}  {name}")
        results = evaluate(args.cli.resolve(), files, args.challenge2)
        card = model_card(digests, results)
        if args.upload:
            if constants.HF_HUB_DISABLE_XET:
                print("Uploading via HTTP (LFS) with Xet disabled...", flush=True)
            publish(HfApi(token=True), CommitOperationAdd, files, digests, card)
        else:
            print("Dry run complete. Add --upload to publish to develop.")


if __name__ == "__main__":
    main()

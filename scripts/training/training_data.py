"""Text deduplication and grouped holdouts for span-annotated JSONL."""
import json
import random
import re
import unicodedata


def normalized_text(text: str) -> str:
    """Compare Japanese templates across width, case and spacing variants."""
    return "".join(unicodedata.normalize("NFKC", text).casefold().split())


def template(row: dict) -> tuple:
    """Remove variable entities and numbers without treating the label as text."""
    text = row["text"]
    key, cursor = [], 0
    for s in sorted(row["spans"], key=lambda s: s["start"]):
        key.append((text[cursor:s["start"]], s["label"]))
        cursor = s["end"]
    key.append((text[cursor:], None))
    return tuple((re.sub(r"\d+", "#", normalized_text(part)), label) for part, label in key)


def load_training_rows(paths: list[str], skip_first_lines: int) -> list[dict]:
    unique = {}
    annotations = {}
    for path in paths:
        with open(path, encoding="utf-8") as f:
            remaining = skip_first_lines
            for i, line in enumerate(f, 1):
                if not line.strip():
                    continue
                if remaining:
                    remaining -= 1
                    continue
                row = json.loads(line)
                text = row["text"]
                key = text.strip()
                offset = len(text) - len(text.lstrip())
                spans = sorted((s["start"] - offset, s["end"] - offset, s["label"])
                               for s in row["spans"])
                if key in unique:
                    if annotations[key] != spans:
                        raise ValueError(f"{path}:{i}: duplicate text with conflicting annotations")
                    continue
                unique[key] = row
                annotations[key] = spans
    return list(unique.values())


def exclude_templates(rows: list[dict], benchmarks: list[str]) -> list[dict]:
    """Keep numerical variants and alternate PII values of evaluation cases out of training."""
    texts, reserved = set(), set()
    for path in benchmarks:
        with open(path, encoding="utf-8") as f:
            for row in (json.loads(line) for line in f if line.strip()):
                texts.add(normalized_text(row["text"]))
                reserved.add(template(row))
    # The same text can have inconsistent annotations, hence a different template.
    return [row for row in rows if normalized_text(row["text"]) not in texts and template(row) not in reserved]


def add_supplement(train, validation, extra, benchmarks, seed):
    """Keep the control run's validation split fixed and the training pairs intact."""
    texts = {normalized_text(row["text"]) for row in train + validation}
    reserved = {template(row) for row in validation}
    if len(exclude_templates(extra, benchmarks)) != len(extra):
        raise ValueError("supplement overlaps benchmark data")
    if any(normalized_text(row["text"]) in texts or template(row) in reserved for row in extra):
        raise ValueError("supplement duplicates existing text or a validation template")
    combined = train + extra
    random.Random(seed).shuffle(combined)
    return combined


def split_rows(rows: list[dict], fraction: float, seed: int, by_template=True):
    if not rows or not 0 <= fraction < 1:
        raise ValueError("need nonempty training data and 0 <= val-fraction < 1")
    rng = random.Random(seed)
    groups = {}
    for row in rows:
        key = template(row) if by_template else row["text"]
        groups.setdefault(key, []).append(row)
    blocks = list(groups.values())
    rng.shuffle(blocks)
    target = int(len(rows) * fraction)
    train, val = [], []
    for block in blocks:
        # Keep each template intact. Prefer a smaller deviation from the target.
        if len(block) < 2 * (target - len(val)) and len(val) + len(block) < len(rows):
            val.extend(block)
        else:
            train.extend(block)
    if target and not val:
        raise ValueError("no suitable holdout group; use --split text or --val-fraction 0")
    rng.shuffle(train)
    rng.shuffle(val)
    return train, val

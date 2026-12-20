"""Model-free tests for evaluation, training splits and HF post-processing."""
from collections import Counter
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import train_jp
from bench_candidate import (compare_candidate, compare_development, compare_models, compare_revisions,
                             model_summary, relative_f1, report_validation_history, without_label)
from eval_gguf import convert, micro_f1, preserves_coverage, run_cli, suggest
from evaluation.eval_spans import bootstrap_f1, mask_metrics, micro_counts, score
from evaluation.run_pf_hf import postprocess, remap_and_merge
from training.training_data import (add_supplement, exclude_templates, load_training_rows,
                                    prepare_splits, split_rows, template, validation_sample)


def row(text, *ranges):
    return dict(text=text, spans=[dict(start=a, end=b, label="private_email") for a, b in ranges])


class WorkflowTests(unittest.TestCase):
    @patch("bench_candidate.report")
    @patch("bench_candidate.verified_q8")
    @patch("bench_candidate.benchmark_sets")
    @patch("bench_candidate.run_cli")
    def test_revision_comparison_is_paired_and_keeps_holdout_separate(self, run, sets, fetch, report):
        first, second = row("ab", (0, 2)), row("xyz", (0, 3))
        sets.return_value = {"development": [first], "holdout": [second], "context": [row("public")]}
        fetch.side_effect = lambda folder, *args: folder / "model.gguf"

        def predict(cmd, records):
            if "--model-only" in cmd:
                self.assertEqual(cmd[-2:], ["--threshold", "0.5"])
                return list(records)
            if records == [second]:
                return [row("xyz")]
            start = int(cmd[cmd.index("--model") + 1] == str(fetch.call_args.args[0] / "model.gguf"))
            return [row("ab", (start, start + 1)), row("public")][:len(records)]

        run.side_effect = predict
        compare_revisions(SimpleNamespace(cli="pf-cli", compare_revisions=Path("cache"),
                                          rounds=2, threads=3, holdout=True))
        self.assertEqual(len({c.args[0] for c in fetch.call_args_list}), 3)
        for call in fetch.call_args_list:
            self.assertEqual(call.args[0].name, call.args[2])
        messages = [c.args[0] for c in report.call_args_list]
        combined = next(m for m in messages if m.startswith("combined "))
        self.assertIn("JP model | TP 1, FP 0, FN 0", combined)
        self.assertIn("missed characters 1/2", combined)
        self.assertIn("newly exposed 1 (private_email=1) | newly protected 1 (private_email=1)", combined)
        self.assertNotIn("threshold 0", combined)
        self.assertIn("missed characters 3/3", messages[-1])
        self.assertNotIn("xyz", "".join(messages))

    @patch("bench_candidate.report")
    @patch("bench_candidate.verified_q8")
    @patch("bench_candidate.benchmark_sets")
    @patch("bench_candidate.run_cli")
    def test_epochs_share_one_reference_and_track_losses_separately(self, run, sets, fetch, report):
        first, second = row("abc", (0, 3)), row("def", (0, 3))
        sets.return_value = {"development": [first], "context": [second]}
        gold = [first, second]
        run.side_effect = [gold, gold, gold, [row("abc"), second],
                           gold, [first, row("def")], gold, gold]
        losses = compare_development("pf-cli", {name: Path(__file__) for name in ("one", "two", "three")})
        self.assertEqual(losses, {"one": ["development"], "two": ["context"], "three": []})
        sets.assert_called_once_with(holdout=False)
        fetch.assert_called_once()
        self.assertEqual(run.call_count, 8)
        self.assertTrue(all(call.args[1] == gold for call in run.call_args_list))

    @patch("builtins.print")
    @patch("bench_candidate.compare_development", return_value={})
    @patch("train_jp.export_gguf")
    def test_epoch_exports_reuse_selected_q8_and_skip_training_log_entries(self, export, compare, _):
        with tempfile.TemporaryDirectory() as tmp:
            selected = Path(tmp) / "privacy-filter-jp-q8.gguf"
            folder = Path(tmp) / "model-ft-checkpoints"
            folder.mkdir()
            state = {"best_global_step": 20, "log_history": [
                {"epoch": 1, "step": 10, "eval_loss": 0.2},
                {"epoch": 1.5, "step": 15, "loss": 0.12},
                {"epoch": 2, "step": 20, "eval_loss": 0.1},
                {"epoch": 3, "step": 30, "eval_loss": 0.3}]}
            (folder / "trainer_state.json").write_text(json.dumps(state), encoding="utf-8")
            train_jp.compare_epochs("pf-cli", selected)
            self.assertEqual([call.args[0].name for call in export.call_args_list],
                             ["checkpoint-10", "checkpoint-30"])
            compare.assert_called_once_with("pf-cli", {
                "epoch 1": folder / "checkpoint-10" / selected.name,
                "epoch 2 (best loss)": selected,
                "epoch 3": folder / "checkpoint-30" / selected.name})

    @patch("bench_candidate.report")
    @patch("bench_candidate.verified_q8")
    @patch("bench_candidate.benchmark_sets")
    @patch("bench_candidate.run_cli")
    def test_candidate_cannot_trade_an_existing_mask_for_a_new_one(self, run, sets, fetch, report):
        gold = [row("a b", (0, 1), (2, 3)), row("public")]
        sets.return_value = {"context": gold}
        run.side_effect = [gold, [row("a b", (0, 1)), row("public", (1, 2))],
                           gold, [row("a b", (2, 3)), row("public")]]
        with self.assertRaisesRegex(SystemExit, "visible in context"):
            compare_candidate("pf-cli", Path(__file__))
        sets.assert_called_once_with(holdout=False)
        self.assertEqual(["--model-only" in c.args[0] for c in run.call_args_list], [True, False, True, False])
        self.assertIn("negative documents flagged 1/1", report.call_args_list[0].args[0])
        self.assertIn("negative documents flagged 0/1", report.call_args_list[1].args[0])

    @patch("bench_candidate.report")
    @patch("bench_candidate.verified_q8")
    @patch("bench_candidate.benchmark_sets")
    @patch("bench_candidate.run_cli")
    def test_diagnosis_uses_gold_labels_and_keeps_the_default_gate(self, run, sets, fetch, report):
        # Even if threshold zero recovers a loss, the candidate still fails.
        name = "山田太郎"
        person = row(name, (0, 4))
        person["spans"][0]["label"] = "private_person"
        gold = [person, row("public"), row("abc", (0, 3))]
        sets.return_value = {"development": gold[:2], "formats": gold[2:]}
        old = [row(name, (0, 3)), row("public"), row("abc", (0, 2))]
        new = [row(name, (2, 4)), row("public"), row("abc", (1, 3))]
        probe = [row(name, (1, 4)), row("public", (0, 2)), row("abc", (0, 3))]
        run.side_effect = [gold, old, gold, new, probe]
        with self.assertRaisesRegex(SystemExit, "visible in development, formats"):
            compare_candidate("pf-cli", Path(__file__), diagnose=True)
        self.assertEqual(run.call_count, 5)
        cmd, records = run.call_args.args
        self.assertEqual(records, gold)
        self.assertNotIn("--model-only", cmd)
        self.assertEqual(cmd[-2:], ["--threshold", "0"])
        messages = [call.args[0] for call in report.call_args_list]
        self.assertNotIn(name, "".join(messages))
        self.assertIn("development PII characters | newly exposed 2 (private_person=2)", messages[2])
        self.assertIn("newly protected 1 (private_person=1)", messages[2])
        self.assertIn("covered at threshold 0: 1 (private_person=1)", messages[2])
        self.assertIn("extra characters at threshold 0: 2", messages[2])
        self.assertIn("formats PII characters | newly exposed 1 (private_email=1)", messages[5])
        self.assertIn("covered at threshold 0: 1 (private_email=1)", messages[5])

    @patch("bench_candidate.report")
    def test_validation_history_is_optional_and_reports_only_loss(self, report):
        with tempfile.TemporaryDirectory() as tmp:
            candidate = Path(tmp) / "candidate.gguf"
            report_validation_history(candidate)
            report.assert_not_called()
            path = candidate.parent / "model-ft-checkpoints" / "trainer_state.json"
            path.parent.mkdir()
            path.write_text(json.dumps({"best_global_step": 10, "log_history": [
                {"step": 5, "loss": 0.2},
                {"step": 10, "epoch": 1.0, "eval_loss": 0.13, "comment": "private"},
                {"step": 20, "epoch": 2.0, "eval_loss": 0.17}]}), encoding="utf-8")
            report_validation_history(candidate)
            report.assert_called_once_with("Validation loss | epoch 1=0.13 (best), epoch 2=0.17")
            path.write_text("incomplete", encoding="utf-8")
            report_validation_history(candidate)
            self.assertIn("Could not read", report.call_args.args[0])

    def test_relative_change_uses_the_baseline_as_denominator(self):
        self.assertEqual(relative_f1(0.60, 0.50), "+20.0%")
        self.assertEqual(relative_f1(0.50, 0.60), "-16.7%")
        self.assertEqual(relative_f1(0.60, 0.00), "n/a")

    def test_exact_micro_f1_counts_wrong_types_boundaries_and_negatives(self):
        gold = [row("a bc de", (0, 1), (2, 4), (5, 7)), row("x")]
        pred = [row("a bc de", (0, 1), (2, 4), (5, 6)), row("x", (0, 1))]
        pred[0]["spans"][1]["label"] = "secret"
        self.assertEqual(micro_counts(score(gold, pred)), (1, 3, 2))
        self.assertAlmostEqual(micro_f1(gold, pred), 2 / 7)
        self.assertIn("micro F1 0.2857", model_summary(gold, pred))
        self.assertEqual(bootstrap_f1(gold[:1], gold[:1], samples=100), (1, 1))
        self.assertEqual(bootstrap_f1(gold, pred, samples=100), (0, 1/3))
        negatives = model_summary(gold[1:], pred[1:])
        self.assertIn("false-positive documents 1/1", negatives)
        self.assertNotIn("F1", negatives)

    @patch("bench_candidate.report")
    @patch("bench_candidate.run_cli")
    @patch("bench_candidate.verified_q8")
    def test_external_benchmark_can_target_the_public_release(self, fetch, run, report):
        run.side_effect = lambda cmd, rows: rows
        with tempfile.TemporaryDirectory() as tmp, patch("bench_candidate.benchmark_sets", return_value={}):
            folder = Path(tmp)
            (folder / "sample.jsonl").write_text(json.dumps(row("public")), encoding="utf-8")
            compare_models(SimpleNamespace(holdout=False, external=folder, only="20260703.5",
                                           compare_models=folder, cli="pf-cli", threads=3, exclude_label=None))
            fetch.assert_called_once()
            cache, _, rev, _, digest = fetch.call_args.args
            self.assertEqual(cache, folder / rev)
            self.assertTrue(rev.startswith("0c21b7fb") and digest.startswith("de949951"))
        run.assert_called_once()
        self.assertIn("--model-only", run.call_args.args[0])
        self.assertIn("20260703.5", report.call_args.args[0])

    @patch("bench_candidate.report")
    @patch("bench_candidate.run_cli")
    @patch("bench_candidate.verified_q8")
    def test_fixed_q8_comparison(self, fetch, run, report):
        run.side_effect = lambda cmd, rows: rows
        with tempfile.TemporaryDirectory() as tmp, patch("bench_candidate.benchmark_sets", return_value={}):
            path = Path(tmp) / "example.jsonl"
            path.write_text(json.dumps(row("example")), encoding="utf-8")
            compare_models(SimpleNamespace(holdout=False, external=Path(tmp), only=None, compare_models=tmp,
                                           cli="pf-cli", threads=3, exclude_label="private_date"))
        self.assertEqual(run.call_count, 3)
        lines = [line for c in report.call_args_list for line in c.args[0].splitlines()]
        self.assertEqual(sum("excluding private_date" in line for line in lines), 3)
        self.assertEqual(sum("false-positive documents" in line for line in lines), 6)
        for call in run.call_args_list:
            cmd, gold = call.args
            self.assertEqual(gold, [row("example")])
            self.assertIn("--model-only", cmd)
            self.assertEqual(cmd[cmd.index("--threshold")+1], "0.5")
            self.assertNotIn("--label-threshold", cmd)

    def test_label_analysis_preserves_documents_and_unrelated_errors(self):
        gold = [row("abcd", (0, 1), (1, 2)), row("d", (0, 1))]
        pred = [row("abcd", (0, 1), (1, 2), (2, 3)), row("d", (0, 1))]
        for span in (gold[0]["spans"][1], gold[1]["spans"][0], pred[0]["spans"][2]):
            span["label"] = "private_date"
        g, p = (without_label(rows, "private_date") for rows in (gold, pred))
        self.assertEqual(g, [row("abcd", (0, 1)), row("d")])
        self.assertEqual(micro_counts(score(g, p)), (1, 2, 0))
        self.assertEqual(micro_counts(score(gold, pred)), (1, 3, 2))

    def test_boundary(self):
        for sep in [":", "：", " =：　"]:
            text = sep + "abc@x.test"
            self.assertEqual(postprocess([[0, len(text), "private_email"]], text),
                             [[len(sep), len(text), "private_email"]])
        self.assertEqual(postprocess([[0, 5, "secret"]], ":ab=="), [[0, 5, "secret"]])

        self.assertEqual(postprocess([[0, 5, "private_date"]], "2月3日の"), [[0, 4, "private_date"]])
        self.assertEqual(postprocess([[0, 4, "private_phone"]], '"+81'), [[1, 4, "private_phone"]])

    def test_byte_offsets(self):
        e = dict(start=7, end=8, entity_group="EMAIL", text="x", score=0.9)
        self.assertEqual(convert("日🐱x", [e])["spans"],
                         [dict(start=2, end=3, label="private_email", score=0.9)])
        with self.assertRaises(ValueError):
            convert("日🐱x", [dict(e, start=4)])

    def test_names_and_bearer(self):
        label = "private_person"
        for gap in [" ", "　", "\n", "\t", "、", "（"]:
            text = "星野" + gap + "誠"
            spans = [[0, 2, label], [3, 4, label]]
            result = postprocess(remap_and_merge(spans, text), text)
            self.assertEqual(result, [[0, 4, label]] if gap in (" ", "　") else spans)
        self.assertEqual(postprocess([[8, 11, "secret"]], "：bEarEr abc"), [[1, 11, "secret"]])
        self.assertEqual(postprocess([[8, 11, "secret"]], "xBearer abc"), [[8, 11, "secret"]])

    def test_mask_union_and_negative(self):
        gold = [row("太郎様です", (0, 2), (3, 5)), row("OK")]
        pred = [row("太郎様です", (0, 1), (1, 3), (2, 4)), row("OK", (0, 1))]
        pred[0]["spans"][0]["label"] = "secret"
        self.assertEqual(mask_metrics(gold, pred),
                         dict(pii=4, covered=3, other=3, extra=2, spans=2,
                              complete=1, positive_docs=1, safe_docs=0))

    @patch("eval_gguf.subprocess.run")
    def test_invalid_jsonl_rejected(self, run):
        run.return_value.stdout = b'[{"entity_group":"EMAIL","start":0,"end":3,"score":1,"text":"a\nb"}]'
        rows = [row("a\nb", (0, 3))]
        with self.assertRaises(json.JSONDecodeError):
            run_cli(["pf-cli"], rows)

    def test_threshold_suggestions(self):
        gold = [row("abc", (0, 1))]
        pred = [row("abc", (0, 1), (1, 2))]
        for s, v in zip(pred[0]["spans"], [.43, .23]):
            s["score"] = v
        self.assertEqual(suggest(gold, pred, .5), {"private_email": .4})

    def test_tune_keeps_partial_and_mislabeled_masks(self):
        # A higher threshold improves exact F1 by discarding a useful fragment.
        for label in ("private_email", "secret"):
            gold = [row("ab cd!", (0, 2), (3, 5))]
            gold[0]["spans"][1]["label"] = label
            pred = [row("ab cd!", (0, 2), (3, 4), (5, 6))]
            for s, v in zip(pred[0]["spans"], [.95, .61, .52]):
                s["score"] = v
            self.assertEqual(suggest(gold, pred, .5), {"private_email": .55})
        self.assertFalse(preserves_coverage(gold, [row("ab cd!", (0, 2))],
                                            [row("ab cd!", (3, 5))]))

    def test_templates_never_cross_splits(self):
        rows = [row(p + name, (2, 3)) for p in ["名:", "名：", "姓:", "姓："] for name in "甲乙"]
        train, val = split_rows(rows, .5, 9)
        self.assertEqual(len(val), 4)
        self.assertFalse(set(map(template, train)) & set(map(template, val)))
        self.assertEqual((train, val), split_rows(rows, .5, 9))
        self.assertEqual(template(row("Ａ ： 田中", (4, 6))), template(row("a:山", (2, 3))))
        self.assertEqual(split_rows(rows, 0, 9)[1], [])

    def test_cap_templates_after_split_and_keep_training_fixed(self):
        rows = [row(prefix + str(i)) for prefix in "甲乙丙丁戊己庚辛壬癸" for i in range(10)]
        train, held = split_rows(rows, .2, 0)
        external = [row("新規", (0, 1)), row("条文")]
        validation = validation_sample(held, external, 0)
        self.assertEqual(validation, validation_sample(held, external, 0))
        self.assertEqual(len(train), 80)
        self.assertEqual(len(held), 20)
        self.assertEqual(len(validation), 10)
        self.assertEqual(max(Counter(map(template, validation)).values()), 4)
        self.assertEqual(set(map(template, validation)), set(map(template, held + external)))
        self.assertFalse(set(map(template, validation)) & set(map(template, train)))

    def test_external_validation_cannot_overlap_any_input(self):
        with tempfile.TemporaryDirectory() as folder:
            def save(name, rows):
                path = Path(folder) / name
                path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
                return path

            base = [row(c + str(i)) for c in "甲乙丙丁戊己庚辛壬癸" for i in range(10)]
            paths = [save("base", base)]
            extra = [save("extra", [row("窓口:林", (3, 4))])]
            bench = [save("benchmark", [row("試験1")])]
            new = row("検証文書")
            validation = save("validation", [new])
            train, val = prepare_splits(paths, [], bench, validation)
            with_extra, val_extra = prepare_splits(paths, extra, bench, validation)
            self.assertEqual(train, split_rows(base, .1, 0)[0])
            self.assertCountEqual(with_extra, train + [row("窓口:林", (3, 4))])
            self.assertEqual(val, val_extra)
            self.assertIn(new, val)
            for conflict in [row("試験２"), row("甲 ０", (0, 1)), row("乙99"),
                             row("窓口：森", (3, 4)), row("検証 文書")]:
                with self.subTest(conflict=conflict), self.assertRaisesRegex(ValueError, "validation"):
                    prepare_splits(paths, extra, bench, save("validation", [new, conflict]))

    @patch("train_jp.prepare_splits")
    @patch("train_jp.prepare")
    @patch("train_jp.run")
    def test_check_data_uses_no_model_or_cli(self, run, prepare, split):
        prepare.return_value = (["train"], ["extra"])
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder) / "new"
            for option in [[], ["--internal-validation"], ["--synthetic-only"]]:
                with patch.object(sys, "argv", ["train_jp", "--check-data", "--cli", "missing",
                                               "--out", str(out), *option]):
                    train_jp.main()
                if option:
                    run.assert_not_called()
                else:
                    run.assert_called_once_with(train_jp.DATA / "scripts/prepare_validation.py",
                                                "--out", out / "validation-v1.jsonl")
                self.assertEqual(split.call_args.args[3], None if option else out / "validation-v1.jsonl")
                run.reset_mock()

    @unittest.skipUnless(importlib.util.find_spec("transformers"), "requires training dependencies")
    def test_validation_keeps_the_tail_and_ignores_ambiguous_fields(self):
        with patch.object(sys, "path", [str(train_jp.ROOT / "scripts/training"), *sys.path]):
            from finetune_jp import bioes_labels_for_row

        def tokenize(text, **options):
            self.assertFalse(options["truncation"])
            return {"offset_mapping": [(0, 0), (0, 1), (1, 3), (3, 4), (4, 6)]}

        example = row("日1日 甲乙", (4, 6))
        example["ignore_spans"] = [dict(start=1, end=3, labels=["date"])]
        label_ids = {"O": 0, "S-private_email": 1}
        self.assertEqual(bioes_labels_for_row(example, tokenize, label_ids, None)["labels"],
                         [-100, 0, -100, 0, 1])

    def test_exclude_benchmark_templates(self):
        with tempfile.TemporaryDirectory() as d:
            bench = Path(d) / "eval.jsonl"
            bench.write_text(json.dumps(row("宛先:a", (3, 4))) + "\n" + json.dumps(row("v2.1")), encoding="utf-8")
            rows = [row("宛先：bbbB", (3, 7)), row("宛先： Ａ"), row("Ｖ１３.22"), row("合計13.22")]
            self.assertEqual(exclude_templates(rows, [bench]), rows[3:])

    def test_deduplicate_before_split(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "data.jsonl"
            rows = [row(" 太郎", (1, 3)), row("太郎", (0, 2))]
            path.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
            self.assertEqual(load_training_rows([path, path], 0), rows[:1])
            path.write_text("\n".join(map(json.dumps, rows + [row("太郎")])), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_training_rows([path], 0)

    @patch("train_jp.run")
    def test_reuse_data_copies_only_selected_files_in_training_order(self, run):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "previous" / "data"
            source.mkdir(parents=True)
            names = ["synthetic_address_jp.jsonl", "stockmark_ner_jp.jsonl"]
            names += [f"synthetic_{kind}_jp.jsonl" for kind in
                      ("phone_id", "person", "negative", "docs", "log_pii")]
            records = "synthetic_records_jp.jsonl"
            for name in [*reversed(names), records, "context.jsonl", "unrelated.jsonl"]:
                (source / name).write_bytes((json.dumps(row(name)) + "\r\n").encode())
            for requested in [[], [records], ["context.jsonl"], [records, "context.jsonl"]]:
                args = SimpleNamespace(reuse_data=source, synthetic_only=False, stockmark=None,
                                       ken_all=None, records=records in requested, context="context.jsonl" in requested)
                out = root / ("run-" + "-".join(requested)) / "data"
                base = [root / "train.jsonl"]
                evaluation = {"development": root / "development.jsonl"}
                paths, extra = train_jp.prepare(out, args, base, evaluation)
                self.assertEqual(paths, [*base, *(out / name for name in names)])
                self.assertEqual(extra, [out / name for name in requested])
                self.assertCountEqual(out.iterdir(), [*paths[1:], *extra])
                for copy in out.iterdir():
                    self.assertEqual(copy.read_bytes(), (source / copy.name).read_bytes())
                run.assert_called_once_with(train_jp.DATA / "scripts/validate_jsonl.py",
                                            *paths, *extra, "--against", *evaluation.values())
                run.reset_mock()

    @patch("train_jp.run")
    def test_missing_reuse_input_cannot_trigger_regeneration(self, run):
        with tempfile.TemporaryDirectory() as folder:
            args = SimpleNamespace(reuse_data=Path(folder), synthetic_only=True, records=False, context=False)
            out = Path(folder) / "new"
            with self.assertRaisesRegex(SystemExit, "synthetic_phone_id_jp.jsonl"):
                train_jp.prepare(out / "data", args, [], {})
            self.assertFalse(out.exists())
            run.assert_not_called()

    def test_supplement_does_not_change_validation(self):
        train = [row("original")]
        val = [row("窓口：甲", (3, 4))]
        extra = [row("休業は6月"), row("来店は6月", (3, 5))]
        self.assertCountEqual(add_supplement(train, val, extra, [], 42), train + extra)
        self.assertEqual(val, [row("窓口：甲", (3, 4))])
        for duplicate in (row("ORIGINAL"), row("窓口:乙", (3, 4))):
            with self.assertRaisesRegex(ValueError, "validation"):
                add_supplement(train, val, extra + [duplicate], [], 42)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "held.jsonl"
            path.write_text(json.dumps(row("休業は8月")), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "benchmark"):
                add_supplement(train, val, extra, [path], 42)

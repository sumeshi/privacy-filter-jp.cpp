"""Integration tests. Set PF_TEST_GGUF to any compatible local GGUF."""
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

CLI = os.getenv("PF_TEST_CLI", str(Path(__file__).resolve().parents[1] / "build/release/pf-cli"))
GGUF = os.getenv("PF_TEST_GGUF")


@unittest.skipUnless(GGUF, "set PF_TEST_GGUF to run the CLI integration tests")
class CliTests(unittest.TestCase):
    def test_mask_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "お客様 控え.TXT"
            output = path.with_suffix(".masked.txt")
            raw = "宛先：taro@example.test\r\n".encode("utf-8-sig")
            path.write_bytes(raw)
            cmd = [CLI, "mask", str(path), "--model", GGUF]
            result = subprocess.run(cmd, check=True, capture_output=True)
            self.assertNotIn(b"taro@", result.stdout + result.stderr)
            self.assertEqual(path.read_bytes(), raw)
            stdout = subprocess.check_output([CLI, "redact", "--model", GGUF, str(path)])
            self.assertEqual(output.read_bytes(), stdout)
            hits = json.loads(subprocess.check_output([CLI, "classify", str(path), "--model", GGUF]))
            self.assertTrue(any("taro@example.test" in hit["text"] for hit in hits))
            for hit in hits:
                self.assertEqual(raw[hit["start"]:hit["end"]].decode("utf-8"), hit["text"])
            pipe = subprocess.check_output([CLI, "redact", "--model", GGUF], input=raw)
            self.assertEqual(stdout, pipe)
            self.assertEqual(output.read_bytes(), "宛先：***\r\n".encode("utf-8-sig"))
            output.write_bytes(b"keep")
            self.assertEqual(subprocess.run(cmd, capture_output=True).returncode, 1)
            self.assertEqual(output.read_bytes(), b"keep")

    def test_mask_rejects_binary_and_wrong_extension(self):
        with tempfile.TemporaryDirectory() as tmp:
            for name, data in [("bad.txt", b"private\xff"), ("data.txt", b"a\0b"),
                               ("blank.txt", b""), ("file.pdf", b"private")]:
                path = Path(tmp) / name
                path.write_bytes(data)
                result = subprocess.run([CLI, "mask", str(path), "--model", GGUF], capture_output=True)
                self.assertEqual(result.returncode, 1)
                self.assertFalse(path.with_suffix(".masked.txt").exists())
                self.assertNotIn(b"private", result.stdout + result.stderr)

    def test_mapped_and_buffered_loads(self):
        cmd = [CLI, "classify", "--model", GGUF, "--jsonl", "--threshold", "0"]
        text = '{"text":"電話：080-0000-0419"}\n{"text":"テスト 様"}\n'
        env = os.environ.copy()
        env.pop("PF_NO_MMAP", None)
        mapped = subprocess.check_output(cmd, env=env, input=text, encoding="utf-8")
        buffered = subprocess.check_output(cmd, env=dict(env, PF_NO_MMAP="1"), input=text, encoding="utf-8")
        self.assertEqual(mapped, buffered)
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / "truncated.gguf"
            # Sparse payload, valid directory, missing the end of the last tensor.
            with open(GGUF, "rb") as src, bad.open("wb") as dst:
                dst.write(src.read(16 << 20))
                dst.truncate(Path(GGUF).stat().st_size - 1024)
            result = subprocess.run([CLI, "classify", "--model", str(bad)], input=b"x", capture_output=True, env=env)
            self.assertEqual(result.returncode, 1)
            self.assertIn(b"load:", result.stderr)

    def cli(self, command, *opts, data, check=True):
        return subprocess.run([CLI, command, "--model", GGUF, *opts], input=data, capture_output=True,
                              encoding="utf-8", check=check)

    def test_records(self):
        texts = ['担当「山田」\n"引用"\t🐱\\', '', 'Mail:test@example.test', 'あ\x00い']
        payload = ''.join(json.dumps(dict(text=t, metadata="ignored")) + '\n' for t in texts)
        lines = self.cli("classify", "--jsonl", "--window", "auto", "--threshold", "0", data=payload)
        spans = list(map(json.loads, lines.stdout.splitlines()))
        self.assertEqual(len(spans), len(texts))
        for t, record in zip(texts, spans):
            single = self.cli("classify", "--threshold", "0", data=t)
            self.assertEqual(json.loads(single.stdout), record)
            for hit in record:
                self.assertEqual(t.encode()[hit["start"]:hit["end"]].decode(), hit["text"])
        self.assertEqual(spans[1], [])

    def test_invalid_line_stops_without_echo(self):
        for invalid in ['{"text":false}', 'bad input', '{}', '{"text":"secret"', '']:
            data = '{"text":""}\n' + invalid + '\n{"text":"unreachable"}\n'
            proc = self.cli("redact", "--jsonl", data=data, check=False)
            self.assertNotEqual(proc.returncode, 0)
            self.assertEqual(json.loads(proc.stdout), {"text": ""})
            self.assertIn("line 2", proc.stderr)
            self.assertNotIn("secret", proc.stderr)

    def test_packed_jsonl(self):
        def run(texts, *options):
            data = ''.join(json.dumps({"text": t}) + '\n' for t in texts)
            output = self.cli("classify", "--jsonl", "--threshold", "0",
                              "--label-threshold", "private_address=0.85", *options, data=data)
            # Different matrix shapes can change low-order probability bits.
            return [[(e["start"], e["end"], e["entity_group"], e["text"]) for e in json.loads(line)]
                    for line in output.stdout.splitlines()]

        texts = ["", "宛先:room1@example.test", "🐱", "a\x00b", "", "TEL:080-0000-6458",
                 "担当者の変更\n" * 12, "client_secret=demo/abc==", ""] + [""] * 64
        expected = run(texts)
        self.assertEqual(expected, run(texts, "--batch-tokens", "40"))
        self.assertEqual(expected[::-1], run(texts[::-1], "--batch-tokens", "128"))
        self.assertEqual(expected, run(texts, "--batch-tokens", "1"))
        for flags in [("--batch-tokens", "8"), ("--jsonl", "--batch-tokens", "0"),
                      ("--jsonl", "--batch-tokens", "1025")]:
            self.assertNotEqual(self.cli("classify", *flags, data="", check=False).returncode, 0)

        data = '{"text":"a@example.test"}\n{"text":"do-not-print"\n'
        proc = self.cli("redact", "--jsonl", "--batch-tokens", "64", data=data, check=False)
        self.assertEqual(proc.returncode, 1)
        self.assertEqual(json.loads(proc.stdout), {"text": "***"})
        self.assertIn("line 2", proc.stderr)
        self.assertNotIn("do-not-print", proc.stderr)

    def test_cli_syntax(self):
        for command in ("classify", "redact", "mask", "info"):
            help_text = subprocess.check_output([CLI, command, "--help"])
            self.assertIn(b"--model PATH", help_text)
            for args in (["--model"], ["--model", "--labels"], ["--models", GGUF],
                         ["--model", GGUF, "--model", GGUF], [GGUF]):
                with self.subTest(command=command, args=args):
                    result = subprocess.run([CLI, command, *args], input=b"", capture_output=True)
                    self.assertEqual(result.returncode, 2)
        self.assertIn(b"arch", subprocess.check_output([CLI, "info", "--model", GGUF]))

    def test_file_and_stdin(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "input.txt"
            text = "宛先：test@example.test"
            path.write_text(text, encoding="utf-8")
            for command in ("redact", "classify"):
                file = self.cli(command, str(path), data="ignored")
                pipe = self.cli(command, data=text)
                self.assertEqual(file.stdout, pipe.stdout)
            records = path.with_suffix(".jsonl")
            data = json.dumps({"text": text}) + "\n"
            records.write_text(data, encoding="utf-8")
            file = self.cli("classify", str(records), "--jsonl", data="")
            self.assertEqual(file.stdout, self.cli("classify", "--jsonl", data=data).stdout)
            self.cli("mask", str(path), "--labels", data="")
            self.assertEqual(path.with_suffix(".masked.txt").read_text(encoding="utf-8"),
                             self.cli("redact", str(path), "--labels", data="").stdout)

    def test_threshold(self):
        text = "連絡:test@example.test"
        normal = self.cli("classify", "--threshold", "1", data=text)
        model = self.cli("classify", "--threshold", "1", "--model-only", data=text)
        self.assertTrue(json.loads(normal.stdout))
        self.assertFalse(any(hit.get("source") == "rule" for hit in json.loads(model.stdout)))
        self.assertNotEqual(self.cli("classify", "--label-threshold", "typo=0.1",
                                     data=text, check=False).returncode, 0)
        self.assertNotEqual(self.cli("classify", "--threshold", "nan",
                                     data=text, check=False).returncode, 0)

    def test_redact_does_not_copy_metadata(self):
        email = "test@example.test"
        data = json.dumps(dict(text=email, original=email)) + "\n"
        proc = self.cli("redact", "--jsonl", data=data)
        self.assertEqual(json.loads(proc.stdout), {"text": "***"})

    def test_redact_keeps_no_bearer_value(self):
        text = 'access_token=Bearer DEMO_TOKEN_1234\n"password": "sample p@ss"\nAPIキー：test=='
        proc = self.cli("redact", "--threshold", "1", data=text)
        self.assertEqual(proc.stdout, 'access_token=***\n"password": "***"\nAPIキー：***')

    def test_structured_account_fields(self):
        text = '対象アカウント：svc-sync-017\nservice_account_id="job_782"'
        result = self.cli("redact", "--labels", "--threshold", "1", data=text)
        self.assertEqual(result.stdout, '対象アカウント：[ACCOUNT]\nservice_account_id="[ACCOUNT]"')


if __name__ == "__main__":
    unittest.main()

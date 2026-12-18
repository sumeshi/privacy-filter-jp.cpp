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
    def test_mapped_and_buffered_loads(self):
        cmd = [CLI, "classify", GGUF, "--jsonl", "--threshold", "0"]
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
            result = subprocess.run([CLI, "classify", str(bad)], input=b"x", capture_output=True, env=env)
            self.assertEqual(result.returncode, 1)
            self.assertIn(b"load:", result.stderr)

    def cli(self, command, *opts, data, check=True):
        return subprocess.run([CLI, command, GGUF, *opts], input=data, capture_output=True,
                              encoding="utf-8", check=check)

    def test_records(self):
        texts = ['担当「山田」\n"引用"\t🐱\\', '', 'Mail:test@example.test', 'あ\x00い']
        payload = ''.join(json.dumps(dict(text=t, metadata="ignored")) + '\n' for t in texts)
        lines = self.cli("classify", "--jsonl", "--window", "auto", "--threshold", "0", data=payload)
        spans = list(map(json.loads, lines.stdout.splitlines()))
        self.assertEqual(len(spans), len(texts))
        for t, record in zip(texts, spans):
            single = self.cli("classify", "--threshold", "0", data=t + "\n")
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

    def test_legacy_and_threshold(self):
        text = "連絡:test@example.test"
        a = self.cli("--classify", "0.5", "cpu", data=text)
        b = self.cli("classify", "--threshold", "0.5", data=text)
        self.assertEqual(a.stdout, b.stdout)
        self.assertNotEqual(self.cli("classify", "--label-threshold", "typo=0.1",
                                     data=text, check=False).returncode, 0)
        self.assertNotEqual(self.cli("classify", "--threshold", "nan",
                                     data=text, check=False).returncode, 0)

    def test_redact_does_not_copy_metadata(self):
        email = "test@example.test"
        data = json.dumps(dict(text=email, original=email)) + "\n"
        proc = self.cli("redact", "--structured", "--jsonl", data=data)
        self.assertEqual(json.loads(proc.stdout), {"text": "***"})

    def test_redact_keeps_no_bearer_value(self):
        text = 'access_token=Bearer DEMO_TOKEN_1234\n"password": "sample p@ss"\nAPIキー：test=='
        proc = self.cli("redact", "--structured", "--threshold", "1", data=text)
        self.assertEqual(proc.stdout, 'access_token=***\n"password": "***"\nAPIキー：***\n')

    def test_structured_account_fields(self):
        text = '対象アカウント：svc-sync-017\nservice_account_id="job_782"'
        result = self.cli("redact", "--labels", "--structured", "--threshold", "1", data=text)
        self.assertEqual(result.stdout, '対象アカウント：[ACCOUNT]\nservice_account_id="[ACCOUNT]"\n')


if __name__ == "__main__":
    unittest.main()

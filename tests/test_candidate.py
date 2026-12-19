"""Offline tests. No credentials or network calls, including in upload tests."""
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import publish_candidate as candidate


class PublicationTests(unittest.TestCase):
    def test_card_refresh_preserves_scores_and_never_uploads_weights(self):
        api = Mock()
        info = SimpleNamespace(sha="head", siblings=[
            SimpleNamespace(rfilename=name, lfs=SimpleNamespace(sha256=digest))
            for name, digest in candidate.PINNED.items()
        ])
        api.model_info.return_value = info
        api.create_commit.return_value.oid = "new"
        original = [f"| {split} | {name} | 0.500 | 1/3 | 1/2 | 1/2 | 0/3 |"
                    for split in ("eval2", "challenge2") for name in candidate.PINNED]
        rows = [f"| {split} | {name} | 1/2 | 2/3 | 0/3 |"
                for split in ("Development", "Holdout") for name in candidate.PINNED]
        with tempfile.TemporaryDirectory() as directory, patch("builtins.print"):
            path = Path(directory) / "README.md"
            api.hf_hub_download.return_value = path
            path.write_text("# Old card\n" + "\n".join(original), encoding="utf-8")
            updated = Path(directory) / "updated.md"
            updated.write_bytes(candidate.model_card(candidate.PINNED, rows))
            api.hf_hub_download.side_effect = [path, updated]
            candidate.refresh_card(api, dict, True)
            kwargs = api.create_commit.call_args.kwargs
            self.assertEqual((kwargs["revision"], kwargs["parent_commit"]), ("develop", "head"))
            op, = kwargs["operations"]
            self.assertEqual(op["path_in_repo"], "README.md")
            content = op["path_or_fileobj"].decode("utf-8")
            self.assertIn(candidate.MODEL["revision"], content)
            self.assertIn("Sumi", content)
            self.assertIn("exact-match micro F1", content)
            self.assertIn("Application defaults", content)
            self.assertNotIn("/docs/", content)
            for row in rows:
                self.assertIn(row, content)
            api.create_commit.reset_mock()
            api.hf_hub_download.side_effect = None
            api.hf_hub_download.return_value = updated
            candidate.refresh_card(api, dict, True)
            api.hf_hub_download.return_value = path
            path.write_text("no scores", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "evaluation"):
                candidate.refresh_card(api, dict, True)
            info.siblings.pop()
            with self.assertRaisesRegex(RuntimeError, "checksums"):
                candidate.refresh_card(api, dict, True)
            api.create_commit.assert_not_called()

    def test_upload_defaults_to_http_before_hub_import(self):
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory)
            for name in candidate.NAMES.values():
                (run / name).touch()
            # Like the real SDK, read the setting at import. Stop before any
            # authentication or file processing, even when the SDK is installed.
            (run / "huggingface_hub.py").write_text(
                "import os\nprint(os.getenv('HF_HUB_DISABLE_XET'))\nraise SystemExit(0)\n",
                encoding="utf-8")
            cmd = [sys.executable, "-S", candidate.__file__, directory, "--cli", __file__, "--upload"]
            env = dict(os.environ, PYTHONPATH=directory)
            env.pop("HF_HUB_DISABLE_XET", None)
            self.assertEqual(subprocess.check_output(cmd, env=env, text=True).strip(), "1")
            env["HF_HUB_DISABLE_XET"] = "0"
            self.assertEqual(subprocess.check_output(cmd, env=env, text=True).strip(), "0")

    def test_develop_only_two_weights_and_new_card(self):
        api = Mock()
        digests = {name: str(i) * 64 for i, name in enumerate(candidate.NAMES.values())}
        paths = list(map(Path, digests))
        api.model_info.return_value = SimpleNamespace(
            sha="previous", siblings=[SimpleNamespace(rfilename=name, lfs=SimpleNamespace(sha256=digest))
                                      for name, digest in digests.items()])
        api.create_commit.return_value.oid = "uploaded"
        card = candidate.model_card(digests, ["summary"])
        self.assertIn(b"summary", card)
        self.assertNotIn(b"2026-07-03", card)
        with patch("builtins.print"):
            candidate.publish(api, dict, paths, digests, card)
        api.create_branch.assert_called_once_with(candidate.REPO, branch="develop", exist_ok=True)
        kwargs = api.create_commit.call_args.kwargs
        self.assertEqual(kwargs["revision"], "develop")
        self.assertEqual(kwargs["parent_commit"], "previous")
        self.assertEqual([op["path_in_repo"] for op in kwargs["operations"]], list(digests) + ["README.md"])
        self.assertEqual(kwargs["operations"][-1]["path_or_fileobj"], card)
        api.model_info.assert_called_with(candidate.REPO, revision="uploaded", files_metadata=True)
        api.model_info.return_value.siblings.pop()
        with self.assertRaisesRegex(RuntimeError, "checksums"):
            candidate.publish(api, dict, paths, digests, card)

    @unittest.skipUnless(importlib.util.find_spec("gguf"), "use uv run --group train-cpu for GGUF checks")
    def test_requantization_and_legacy_header(self):
        import gguf
        import numpy as np
        from training.requant_q8 import EXPERT_WEIGHTS

        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory)
            temp = run / "stage"
            temp.mkdir()
            f16, q8 = (run / name for name in candidate.NAMES.values())
            w = gguf.GGUFWriter(f16, candidate.ARCH)
            w.add_block_count(1)
            w.add_file_type(gguf.LlamaFileType.MOSTLY_F16)
            w.add_array(candidate.ARCH + ".classifier.output_labels", ["O", "S-secret"])
            for name in ("cls.output.weight", *("blk.0." + s for s in EXPERT_WEIGHTS)):
                w.add_tensor(name, np.ones((2, 32), dtype=np.float16))
            w.write_header_to_file()
            w.write_kv_data_to_file()
            w.write_tensors_to_file()
            w.close()
            cmd = [sys.executable, str(candidate.REPO_ROOT / "scripts/training/requant_q8.py"),
                   "--in", str(f16), "--out", str(q8)]
            subprocess.run(cmd, check=True)
            self.assertEqual(candidate.prepare_pair(run, temp), [f16, q8])
            clean = q8.read_bytes()
            # An old Q8 began with an extra, invalid copy of the header version.
            # Exercise the compatibility path with a fixture, leaving its tensor tail unchanged.
            import struct
            key = b"GGUF.version"
            duplicate = struct.pack("<Q", len(key)) + key + struct.pack("<II", 4, 3)
            old = clean[:24] + duplicate + clean[24:]
            q8.write_bytes(old)
            pair = candidate.prepare_pair(run, temp)
            self.assertEqual(pair[1].read_bytes(), clean)
            self.assertEqual(q8.read_bytes(), old)
            q8.write_bytes(old[:-1] + bytes([old[-1] ^ 1]))
            with self.assertRaisesRegex(ValueError, "weights differ"):
                candidate.prepare_pair(run, temp)


if __name__ == "__main__":
    unittest.main()

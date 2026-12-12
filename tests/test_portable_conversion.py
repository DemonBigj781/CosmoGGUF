"""Check the portable Llama probe against the same exact upstream fixtures."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from safetensors.numpy import save_file

from test_upstream_conversion import digest, write_fixture

REPO = Path(__file__).resolve().parents[1]


class PortableConversion(unittest.TestCase):
    def run_portable(self, model, output):
        env = os.environ.copy()
        env.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", PYTHONNOUSERSITE="1",
                   PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION="python")
        if APE:
            env.pop("PYTHONPATH", None)
            env.pop("PYTHONHOME", None)
            cmd = ["bash", "-c", '"$@"', "cosmogguf-test", str(APE),
                   "--probe-convert-llama-f32"]
        else:
            cmd = [sys.executable, str(REPO / "python/local_llama_f32.py")]
        return subprocess.run(
            [*cmd, str(model), str(output)], env=env,
            capture_output=True, text=True, timeout=90,
        )

    def test_full_models(self):
        from gguf import GGUFReader
        import test_upstream_conversion as upstream

        check = upstream.UpstreamConversion()
        for heads in (1, 2):
            with self.subTest(heads=heads), tempfile.TemporaryDirectory() as d:
                root = Path(d)
                model, output = root / "local model", root / "portable output.gguf"
                weights, vocab = write_fixture(model, heads)
                before = {p.name: digest(p) for p in model.iterdir()}
                result = self.run_portable(model, output)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                check.assert_conversion(output, weights, vocab, heads)
                check.assert_runtime_load(output)
                self.assertEqual({p.name: digest(p) for p in model.iterdir()}, before)

                if os.environ.get("COSMOGGUF_COMPARE_UPSTREAM") == "1":
                    oracle = root / "oracle output.gguf"
                    result = check.run_converter(model, oracle, root / "empty-hf-home")
                    self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                    actual, expected = GGUFReader(output), GGUFReader(oracle)
                    def semantic_fields(reader):
                        general = {"general.architecture", "general.file_type",
                                   "general.quantization_version", "general.type"}
                        return {key: field.contents() for key, field in reader.fields.items()
                                if key in general or key.startswith(("llama.", "tokenizer."))}
                    got, wanted = semantic_fields(actual), semantic_fields(expected)
                    missing = sorted(wanted.keys() - got.keys())
                    unexpected = sorted(got.keys() - wanted.keys())
                    different = {
                        key: (repr(got[key])[:120], repr(wanted[key])[:120])
                        for key in sorted(wanted.keys() & got.keys()) if got[key] != wanted[key]
                    }
                    self.assertFalse(missing or unexpected or different,
                                     f"missing={missing}; unexpected={unexpected}; "
                                     f"different (portable, upstream)={different}")
                    expected_tensors = {tensor.name: tensor.data for tensor in expected.tensors}
                    self.assertEqual(set(expected_tensors), {tensor.name for tensor in actual.tensors})
                    for tensor in actual.tensors:
                        np.testing.assert_array_equal(tensor.data, expected_tensors[tensor.name])

                result = self.run_portable(model, output)
                self.assertNotEqual(result.returncode, 0, result.stderr)
                self.assertIn("Choose a new .gguf output file", result.stderr)
                check.assert_conversion(output, weights, vocab, heads)

    def test_unsupported_or_damaged_inputs_leave_no_output(self):
        for mode in ("config", "dtype", "truncated", "shard"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as d:
                root = Path(d)
                model, output = root / "local model", root / "no output.gguf"
                weights, _ = write_fixture(model)
                if mode == "config":
                    config = model / "config.json"
                    spec = json.loads(config.read_text())
                    spec["rope_scaling"] = {"rope_type": "linear", "factor": 2}
                    config.write_text(json.dumps(spec))
                    expected_error = "minimal dense Llama"
                elif mode == "dtype":
                    name = "lm_head.weight"
                    weights[name] = weights[name].astype(np.float16)
                    save_file(weights, model / "model.safetensors")
                    expected_error = "dtype or shape"
                elif mode == "shard":
                    (model / "model-00002-of-00002.safetensors").touch()
                    expected_error = "unsupported model files"
                else:
                    (model / "model.safetensors").write_bytes(b"\x01\x00")
                    expected_error = "header"
                result = self.run_portable(model, output)
                self.assertNotEqual(result.returncode, 0, result.stderr)
                self.assertIn(expected_error.lower(), result.stderr.lower())
                self.assertFalse(output.exists())
                self.assertFalse(list(root.glob(".cosmogguf-*")))


if __name__ == "__main__":
    import test_upstream_conversion as upstream

    llama = Path(sys.argv.pop(1)).resolve()
    sys.path.insert(0, str(llama / "gguf-py"))
    upstream.CONVERTER = llama / "convert_hf_to_gguf.py"
    runtime = os.environ.get("COSMOGGUF_LLAMA_SIMPLE")
    upstream.LLAMA_SIMPLE = Path(runtime).resolve() if runtime else None
    ape = os.environ.get("COSMOGGUF_CONVERTER_APE")
    APE = Path(ape).resolve() if ape else None
    for executable in (upstream.LLAMA_SIMPLE, APE):
        if executable is not None and (not executable.is_file() or not os.access(executable, os.X_OK)):
            sys.exit(f"Not an executable: {executable}")
    unittest.main()

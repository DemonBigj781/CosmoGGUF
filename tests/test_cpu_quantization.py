"""Verify the separate local CPU Q4_0 command and its GGUF outputs."""

import hashlib
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import gguf
import numpy as np
from safetensors.numpy import save_file

from test_upstream_conversion import write_fixture

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "python"))
APE = os.environ.get("COSMOGGUF_QUANT_APE")
ORACLE = os.environ.get("COSMOGGUF_LLAMA_QUANTIZE")
RUNTIME = os.environ.get("COSMOGGUF_LLAMA_SIMPLE")
Q = gguf.GGMLQuantizationType


def invoke(cmd, *args):
    return subprocess.run([*cmd, *map(str, args)], capture_output=True,
                          text=True, timeout=90)


def command(sub):
    if APE:
        return ["env", "-u", "PYTHONHOME", "-u", "PYTHONPATH",
                "PYTHONNOUSERSITE=1", "bash", "-c", '"$@"', "cosmogguf-test", APE, sub]
    module = {"convert-llama-f32": "local_llama_f32.py",
              "quantize-llama-q4-0": "local_llama_q4.py"}[sub]
    return [sys.executable, str(REPO / "python" / module)]


def metadata(reader):
    return {name: field.contents() for name, field in reader.fields.items()
            if not name.startswith("GGUF.") and name not in
            {"general.file_type", "general.quantization_version"}}


class CPUQuantization(unittest.TestCase):
    def convert(self, root, hidden=32):
        src = root / "fixture"
        weights, _ = write_fixture(src, kv_heads=1, hidden=hidden)
        # Signed values with unambiguous extrema, deterministic across runners.
        rng = np.random.default_rng(841)
        weights = {n: (np.ones_like(a) if a.ndim == 1 else
                       rng.uniform(-0.05, 0.05, a.shape).astype(np.float32))
                   for n, a in weights.items()}
        save_file(weights, src / "model.safetensors", metadata={"format": "pt"})
        if hidden == 32:
            values = np.tile(np.arange(-8, 8, dtype=np.float32), 2)
            values *= np.float32(1.0 / 64.0)
            weights["lm_head.weight"][0, :] = values
            save_file(weights, src / "model.safetensors", metadata={"format": "pt"})
        gguf_path = root / "source input.gguf"
        r = invoke(command("convert-llama-f32"), src, gguf_path)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        return gguf_path

    def test_q4_reduces_weights_and_preserves_the_model(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            src = self.convert(root)
            before = hashlib.sha256(src.read_bytes()).hexdigest()
            out = root / "quantized output.gguf"
            r = invoke(command("quantize-llama-q4-0"), src, out)
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            self.assertEqual(hashlib.sha256(src.read_bytes()).hexdigest(), before)
            self.assertLess(out.stat().st_size, src.stat().st_size)
            f32, q4 = gguf.GGUFReader(src), gguf.GGUFReader(out)
            self.assertEqual(metadata(f32), metadata(q4))
            self.assertEqual(q4.fields["general.file_type"].contents(), 2)
            self.assertEqual(q4.fields["general.quantization_version"].contents(),
                             gguf.GGML_QUANT_VERSION)
            originals = {t.name: t for t in f32.tensors}
            self.assertCountEqual(originals.keys(), [t.name for t in q4.tensors])
            for item in q4.tensors:
                origin = originals[item.name]
                self.assertEqual(tuple(item.shape), tuple(origin.shape))
                self.assertEqual(item.tensor_type, Q.Q4_0 if origin.data.ndim == 2 else Q.F32)
                if item.tensor_type == Q.F32:
                    np.testing.assert_array_equal(item.data, origin.data)
                else:
                    step = np.max(np.abs(origin.data.reshape(-1, 32)), axis=1) / 8
                    actual = gguf.quants.dequantize(item.data, Q.Q4_0)
                    error = np.max(np.abs(actual.reshape(-1, 32)
                                          - origin.data.reshape(-1, 32)), axis=1)
                    self.assertTrue(np.all(error <= step * 1.005), item.name)
            output = next(t for t in q4.tensors if t.name == "output.weight")
            expected = np.array([0, 36] + [17 * i for i in range(16)], dtype=np.uint8)
            np.testing.assert_array_equal(output.data[0], expected)

            if ORACLE:
                reference = root / "native-oracle.gguf"
                r = invoke([ORACLE, "--pure"], src, reference, "Q4_0", 1)
                self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
                oracle = {t.name: t for t in gguf.GGUFReader(reference).tensors}
                for t in q4.tensors:
                    self.assertEqual(t.tensor_type, oracle[t.name].tensor_type, t.name)
                    np.testing.assert_array_equal(t.data, oracle[t.name].data,
                                                  err_msg=t.name)
            if RUNTIME:
                r = invoke([RUNTIME, "-m"], out, "-ngl", 0, "-n", 1, "the fox")
                self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
                self.assertRegex(r.stderr, r"(?m)^main: decoded [01] tokens in ")

            out_before = hashlib.sha256(out.read_bytes()).hexdigest()
            r = invoke(command("quantize-llama-q4-0"), src, out)
            self.assertNotEqual(r.returncode, 0, r.stderr)
            self.assertEqual(hashlib.sha256(out.read_bytes()).hexdigest(), out_before)
            reused = root / "requantized.gguf"
            r = invoke(command("quantize-llama-q4-0"), out, reused)
            self.assertNotEqual(r.returncode, 0, r.stderr)
            self.assertIn("F32", r.stderr)
            self.assertFalse(reused.exists())

    def test_malformed_or_misaligned_input_is_rejected_before_publish(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            src = self.convert(root, hidden=8)
            invalid = root / "broken.gguf"
            invalid.write_bytes(b"GGUF\x03")
            out = root / "must-not-be-created.gguf"
            for path, message in ((src, "32"), (invalid, "GGUF")):
                r = invoke(command("quantize-llama-q4-0"), path, out)
                self.assertNotEqual(r.returncode, 0, r.stderr)
                self.assertIn(message, r.stderr)
                self.assertFalse(out.exists())
                self.assertFalse(list(root.glob(".cosmogguf-*")))


if __name__ == "__main__":
    unittest.main()

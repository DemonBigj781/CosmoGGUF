"""Offline end-to-end contract for the pinned llama.cpp converter.

Run: python tests/test_upstream_conversion.py /path/to/pinned/llama.cpp
Requires the native upstream conversion dependencies and safetensors to write
the synthetic fixture. Neither a Hugging Face account nor model download is used.
"""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from safetensors.numpy import save_file
import sentencepiece as spm


def write_fixture(model):
    model.mkdir()
    corpus = model / "corpus.txt"
    corpus.write_text("the quick brown fox jumps over the lazy dog\n" * 8,
                      encoding="utf-8")
    spm.SentencePieceTrainer.train(
        input=str(corpus), model_prefix=str(model / "tokenizer"),
        vocab_size=48, hard_vocab_limit=False, model_type="bpe",
        unk_id=0, bos_id=1, eos_id=2, num_threads=1, minloglevel=2,
    )
    vocab = spm.SentencePieceProcessor(model_file=str(model / "tokenizer.model"))
    hidden, intermediate, vocab_size = 8, 16, vocab.get_piece_size()
    (model / "config.json").write_text(json.dumps({
        "architectures": ["LlamaForCausalLM"],
        "model_type": "llama",
        "vocab_size": vocab_size,
        "hidden_size": hidden,
        "intermediate_size": intermediate,
        "num_hidden_layers": 1,
        "num_attention_heads": 2,
        "num_key_value_heads": 2,
        "max_position_embeddings": 32,
        "rms_norm_eps": 1e-5,
        "bos_token_id": 1,
        "eos_token_id": 2,
        "tie_word_embeddings": False,
    }), encoding="utf-8")
    shapes = {
        "model.embed_tokens.weight": (vocab_size, hidden),
        "model.norm.weight": (hidden,),
        "lm_head.weight": (vocab_size, hidden),
        **{f"model.layers.0.self_attn.{p}_proj.weight": (hidden, hidden) for p in "qkvo"},
        "model.layers.0.input_layernorm.weight": (hidden,),
        "model.layers.0.post_attention_layernorm.weight": (hidden,),
        "model.layers.0.mlp.gate_proj.weight": (intermediate, hidden),
        "model.layers.0.mlp.up_proj.weight": (intermediate, hidden),
        "model.layers.0.mlp.down_proj.weight": (hidden, intermediate),
    }
    tensors = {name: (np.arange(np.prod(shape), dtype=np.float32) / 64).reshape(shape)
               for name, shape in shapes.items()}
    save_file(tensors, model / "model.safetensors", metadata={"format": "pt"})
    return tensors["model.embed_tokens.weight"]


def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


class UpstreamConversion(unittest.TestCase):
    def run_converter(self, model, outfile, hf_home):
        env = os.environ.copy()
        env.pop("NO_LOCAL_GGUF", None)
        env.pop("HF_TOKEN", None)
        env.pop("HUGGING_FACE_HUB_TOKEN", None)
        env.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HOME=str(hf_home))
        return subprocess.run(
            [sys.executable, str(CONVERTER), str(model), "--outfile", str(outfile),
             "--outtype", "f32"], env=env, capture_output=True, text=True, timeout=120,
        )

    def test_local_llama_safetensors_outputs_gguf(self):
        from gguf import GGUFReader

        with tempfile.TemporaryDirectory(prefix="cosmogguf-") as tmp:
            root = Path(tmp)
            model, output = root / "local model", root / "converted model.gguf"
            expected = write_fixture(model)
            baseline = {p.name: digest(p) for p in model.iterdir()}
            result = self.run_converter(model, output, root / "empty-hf-home")
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            with output.open("rb") as file:
                self.assertEqual(file.read(4), b"GGUF")
            reader = GGUFReader(output)
            field = reader.fields["general.architecture"]
            self.assertEqual(field.parts[field.data[0]].tobytes(), b"llama")
            tensors = {t.name: t for t in reader.tensors}
            self.assertEqual(len(tensors), 12)
            np.testing.assert_array_equal(tensors["token_embd.weight"].data, expected)
            self.assertEqual({p.name: digest(p) for p in model.iterdir()}, baseline)
            del reader, tensors, field

    def test_truncated_safetensors_cannot_produce_gguf(self):
        with tempfile.TemporaryDirectory(prefix="cosmogguf-") as tmp:
            root = Path(tmp)
            model, output = root / "local model", root / "broken.gguf"
            write_fixture(model)
            (model / "model.safetensors").write_bytes(b"\x01\x00")
            result = self.run_converter(model, output, root / "empty-hf-home")
            self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertIn("Could not read complete metadata", result.stderr)
            self.assertFalse(output.exists())


if __name__ == "__main__":
    llama = Path(sys.argv.pop(1)).resolve()
    CONVERTER = llama / "convert_hf_to_gguf.py"
    if not CONVERTER.is_file():
        sys.exit(f"Converter not found: {CONVERTER}")
    sys.path.insert(0, str(llama / "gguf-py"))
    unittest.main()

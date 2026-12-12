"""Offline end-to-end contract for the pinned llama.cpp converter.

Run: python tests/test_upstream_conversion.py /path/to/pinned/llama.cpp
Requires the native upstream conversion dependencies and safetensors to write
the synthetic fixture. Neither a Hugging Face account nor model download is used.
Set COSMOGGUF_LLAMA_SIMPLE to the pinned CPU llama-simple executable to require
real model loading and a prompt evaluation in addition to exact GGUF checks.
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


# Input names, output names and values are checked independently of gguf-py's
# tensor name map so a wrong rename or permutation cannot bless itself.
NAME_MAP = {
    "model.embed_tokens.weight": "token_embd.weight",
    "model.norm.weight": "output_norm.weight",
    "lm_head.weight": "output.weight",
    "model.layers.0.self_attn.q_proj.weight": "blk.0.attn_q.weight",
    "model.layers.0.self_attn.k_proj.weight": "blk.0.attn_k.weight",
    "model.layers.0.self_attn.v_proj.weight": "blk.0.attn_v.weight",
    "model.layers.0.self_attn.o_proj.weight": "blk.0.attn_output.weight",
    "model.layers.0.input_layernorm.weight": "blk.0.attn_norm.weight",
    "model.layers.0.post_attention_layernorm.weight": "blk.0.ffn_norm.weight",
    "model.layers.0.mlp.gate_proj.weight": "blk.0.ffn_gate.weight",
    "model.layers.0.mlp.up_proj.weight": "blk.0.ffn_up.weight",
    "model.layers.0.mlp.down_proj.weight": "blk.0.ffn_down.weight",
}
Q_ROWS = [0, 2, 1, 3, 4, 6, 5, 7]
K_ROWS = {2: Q_ROWS, 1: [0, 2, 1, 3]}


def write_fixture(model, kv_heads=2, hidden=8):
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
    intermediate, vocab_size = 2 * hidden, vocab.get_piece_size()
    (model / "config.json").write_text(json.dumps({
        "architectures": ["LlamaForCausalLM"],
        "model_type": "llama",
        "vocab_size": vocab_size,
        "hidden_size": hidden,
        "intermediate_size": intermediate,
        "num_hidden_layers": 1,
        "num_attention_heads": 2,
        "num_key_value_heads": kv_heads,
        "max_position_embeddings": 32,
        "rms_norm_eps": 1e-5,
        "bos_token_id": 1,
        "eos_token_id": 2,
        "unk_token_id": 0,
        "tie_word_embeddings": False,
    }), encoding="utf-8")
    shapes = {
        "model.embed_tokens.weight": (vocab_size, hidden),
        "model.norm.weight": (hidden,),
        "lm_head.weight": (vocab_size, hidden),
        **{f"model.layers.0.self_attn.{p}_proj.weight": (hidden, hidden) for p in "qo"},
        **{f"model.layers.0.self_attn.{p}_proj.weight": (hidden // 2 * kv_heads, hidden) for p in "kv"},
        "model.layers.0.input_layernorm.weight": (hidden,),
        "model.layers.0.post_attention_layernorm.weight": (hidden,),
        "model.layers.0.mlp.gate_proj.weight": (intermediate, hidden),
        "model.layers.0.mlp.up_proj.weight": (intermediate, hidden),
        "model.layers.0.mlp.down_proj.weight": (hidden, intermediate),
    }
    tensors = {name: (index + np.arange(np.prod(shape), dtype=np.float32) / 64).reshape(shape)
               for index, (name, shape) in enumerate(shapes.items())}
    save_file(tensors, model / "model.safetensors", metadata={"format": "pt"})
    return tensors, vocab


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

    def assert_conversion(self, output, source, vocab, kv_heads):
        from gguf import GGMLQuantizationType, GGUFReader

        with output.open("rb") as file:
            self.assertEqual(file.read(4), b"GGUF")
        reader = GGUFReader(output)
        expected_metadata = {
            "general.architecture": "llama",
            "llama.block_count": 1,
            "llama.embedding_length": 8,
            "llama.feed_forward_length": 16,
            "llama.context_length": 32,
            "llama.rope.dimension_count": 4,
            "llama.attention.head_count": 2,
            "llama.attention.head_count_kv": kv_heads,
            "tokenizer.ggml.model": "llama",
            "tokenizer.ggml.pre": "default",
            "tokenizer.ggml.bos_token_id": vocab.bos_id(),
            "tokenizer.ggml.eos_token_id": vocab.eos_id(),
            "tokenizer.ggml.unknown_token_id": vocab.unk_id(),
            "tokenizer.ggml.tokens": [vocab.id_to_piece(i) for i in range(vocab.vocab_size())],
            "tokenizer.ggml.scores": [vocab.get_score(i) for i in range(vocab.vocab_size())],
            "tokenizer.ggml.token_type": [
                2 if vocab.is_unknown(i) else 3 if vocab.is_control(i) else 1
                for i in range(vocab.vocab_size())
            ],
        }
        for name, value in expected_metadata.items():
            with self.subTest(metadata=name):
                self.assertEqual(reader.fields[name].contents(), value)
        tensors = {tensor.name: tensor for tensor in reader.tensors}
        self.assertCountEqual([tensor.name for tensor in reader.tensors], NAME_MAP.values())
        for source_name, gguf_name in NAME_MAP.items():
            with self.subTest(tensor=gguf_name):
                expected = source[source_name]
                if gguf_name == "blk.0.attn_q.weight":
                    expected = expected[Q_ROWS]
                elif gguf_name == "blk.0.attn_k.weight":
                    expected = expected[K_ROWS[kv_heads]]
                actual = tensors[gguf_name]
                self.assertEqual(actual.tensor_type, GGMLQuantizationType.F32)
                self.assertEqual(tuple(actual.shape), expected.shape[::-1])
                self.assertEqual(actual.data.shape, expected.shape)
                np.testing.assert_array_equal(actual.data, expected)

    def assert_runtime_load(self, output):
        if LLAMA_SIMPLE is None:
            return
        result = subprocess.run(
            [str(LLAMA_SIMPLE), "-m", str(output), "-n", "1", "-ngl", "0", "the fox"],
            capture_output=True, text=True, timeout=60,
        )
        log = result.stdout + result.stderr
        self.assertEqual(result.returncode, 0, log)
        # Generation may immediately produce EOS on synthetic weights. The
        # summary still follows a successful llama_process call in this build.
        self.assertRegex(result.stderr, r"(?m)^main: decoded [01] tokens in ", log)

    def test_local_llama_safetensors_outputs_gguf(self):
        for kv_heads in (2, 1):
            with self.subTest(kv_heads=kv_heads), tempfile.TemporaryDirectory(prefix="cosmogguf-") as tmp:
                root = Path(tmp)
                model, output = root / "local model", root / "converted model.gguf"
                source, vocab = write_fixture(model, kv_heads)
                baseline = {p.name: digest(p) for p in model.iterdir()}
                result = self.run_converter(model, output, root / "empty-hf-home")
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assert_conversion(output, source, vocab, kv_heads)
                self.assert_runtime_load(output)
                self.assertEqual({p.name: digest(p) for p in model.iterdir()}, baseline)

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
    runtime = os.environ.get("COSMOGGUF_LLAMA_SIMPLE")
    LLAMA_SIMPLE = Path(runtime).resolve() if runtime else None
    if runtime is not None and (LLAMA_SIMPLE is None or not LLAMA_SIMPLE.is_file()
                                or not os.access(LLAMA_SIMPLE, os.X_OK)):
        sys.exit(f"Not an executable llama-simple: {runtime!r}")
    CONVERTER = llama / "convert_hf_to_gguf.py"
    if not CONVERTER.is_file():
        sys.exit(f"Converter not found: {CONVERTER}")
    sys.path.insert(0, str(llama / "gguf-py"))
    unittest.main()

"""Strict local dense Llama F32 conversion probe; not a general HF converter."""

import argparse
import json
import math
import os
from pathlib import Path
import sys
import tempfile

import gguf
from gguf.llama_layout import permute_llama_attention
import numpy as np
from safetensors import SafetensorError, safe_open

from sentencepiece_vocab import read_pieces


ARCH = gguf.MODEL_ARCH.LLAMA
T = gguf.MODEL_TENSOR
F32 = np.dtype(np.float32)
DIMENSIONS = (
    "vocab_size", "hidden_size", "intermediate_size", "num_hidden_layers",
    "num_attention_heads", "num_key_value_heads", "max_position_embeddings",
)
IDS = ("bos_token_id", "eos_token_id", "unk_token_id")
CONFIG_FIELDS = frozenset(DIMENSIONS + IDS + (
    "architectures", "model_type", "rms_norm_eps", "tie_word_embeddings",
))
UNSUPPORTED_SIDECARS = {
    "adapter_config.json", "adapter_model.safetensors", "tokenizer.json",
    "tokenizer_config.json", "special_tokens_map.json", "added_tokens.json",
    "generation_config.json", "model.safetensors.index.json",
}


def read_config(model):
    if not model.is_dir():
        raise ValueError("Expected a local model directory")
    files = {p.name for p in model.iterdir()}
    extras = UNSUPPORTED_SIDECARS.intersection(files)
    extras |= {name for name in files if name != "model.safetensors"
               and name.endswith((".safetensors", ".pt", ".pth", ".bin"))}
    if extras:
        raise ValueError("Unsupported model files: " + ", ".join(sorted(extras)))
    with (model / "config.json").open("rb") as handle:
        raw = handle.read(1024 * 1024 + 1)
    if len(raw) > 1024 * 1024:
        raise ValueError("Model configuration exceeds 1 MiB")
    config = json.loads(raw)
    if not isinstance(config, dict) or set(config) != CONFIG_FIELDS:
        raise ValueError("This probe requires the minimal dense Llama configuration")
    if (config["model_type"] != "llama" or config["architectures"] != ["LlamaForCausalLM"]
            or config["tie_word_embeddings"] is not False):
        raise ValueError("Only dense LlamaForCausalLM with untied weights is supported")
    if any(type(config[key]) is not int or not 0 < config[key] < 2**31 for key in DIMENSIONS):
        raise ValueError("Invalid model dimensions")
    h, heads, kv = (config[key] for key in ("hidden_size", "num_attention_heads", "num_key_value_heads"))
    if h % heads or h // heads % 2 or heads % kv:
        raise ValueError("Invalid model attention dimensions")
    # This acceptance probe is bounded to small models, not a release path.
    layers = config["num_hidden_layers"]
    if layers > 64:
        raise ValueError("Probe supports at most 64 transformer blocks")
    ids = [config[k] for k in IDS]
    if (any(type(i) is not int or not 0 <= i < config["vocab_size"] for i in ids)
            or len(set(ids)) != len(ids)):
        raise ValueError("Invalid tokenizer special IDs")
    eps = config["rms_norm_eps"]
    if type(eps) not in (int, float) or not 1e-12 <= eps <= 1e-1:
        raise ValueError("Invalid RMS normalization epsilon")
    return config


def expected_tensor_shapes(c):
    vocab, h, ff, n, q, kv, _ = (c[key] for key in DIMENSIONS)
    # Keys describe the output schema, and canonical names come from gguf-py.
    result = {
        gguf.TENSOR_NAMES[T.TOKEN_EMBD] + ".weight": (vocab, h),
        gguf.TENSOR_NAMES[T.OUTPUT] + ".weight": (vocab, h),
        gguf.TENSOR_NAMES[T.OUTPUT_NORM] + ".weight": (h,),
    }
    kv_width = (h // q) * kv
    per_block = {
        T.ATTN_Q: (h, h), T.ATTN_K: (kv_width, h), T.ATTN_V: (kv_width, h),
        T.ATTN_OUT: (h, h), T.ATTN_NORM: (h,), T.FFN_NORM: (h,),
        T.FFN_GATE: (ff, h), T.FFN_UP: (ff, h), T.FFN_DOWN: (h, ff),
    }
    for bid in range(n):
        result.update({
            gguf.TENSOR_NAMES[kind].format(bid=bid) + ".weight": shape
            for kind, shape in per_block.items()
        })
    return result


def add_metadata(writer, config, pieces):
    if len(pieces) != config["vocab_size"] or any(
        piece.kind not in {gguf.TokenType.NORMAL, gguf.TokenType.UNKNOWN, gguf.TokenType.CONTROL}
        or not piece.text or not math.isfinite(piece.score) for piece in pieces
    ):
        raise ValueError("Only matching basic SentencePiece vocabularies are supported by this probe")
    for key, kind in zip(IDS, (gguf.TokenType.CONTROL, gguf.TokenType.CONTROL, gguf.TokenType.UNKNOWN)):
        if pieces[config[key]].kind != kind:
            raise ValueError("Tokenizer special ID does not match its SentencePiece type")
    writer.add_type(gguf.GGUFType.MODEL)
    writer.add_file_type(gguf.LlamaFileType.ALL_F32)
    writer.add_quantization_version(gguf.GGML_QUANT_VERSION)
    writer.add_vocab_size(config["vocab_size"])
    writer.add_embedding_length(config["hidden_size"])
    writer.add_feed_forward_length(config["intermediate_size"])
    writer.add_block_count(config["num_hidden_layers"])
    writer.add_head_count(config["num_attention_heads"])
    writer.add_head_count_kv(config["num_key_value_heads"])
    writer.add_context_length(config["max_position_embeddings"])
    writer.add_layer_norm_rms_eps(config["rms_norm_eps"])
    # Match the pinned upstream converter's LlamaConfig defaults. Explicit
    # custom head dimensions or RoPE parameters are outside the probe schema.
    head_dim = config["hidden_size"] // config["num_attention_heads"]
    writer.add_key_length(head_dim)
    writer.add_value_length(head_dim)
    writer.add_rope_dimension_count(head_dim)
    writer.add_rope_freq_base(10000.0)
    writer.add_tokenizer_model("llama")
    writer.add_tokenizer_pre("default")
    writer.add_token_list([p.text for p in pieces])
    writer.add_token_scores([p.score for p in pieces])
    writer.add_token_types([p.kind for p in pieces])
    writer.add_bos_token_id(config["bos_token_id"])
    writer.add_eos_token_id(config["eos_token_id"])
    writer.add_unk_token_id(config["unk_token_id"])


def convert(model, output):
    model, output = Path(model), Path(output)
    if output.suffix != ".gguf" or output.exists() or output.is_symlink():
        raise ValueError("Choose a new .gguf output file")
    c = read_config(model)
    mapping = gguf.get_tensor_name_map(ARCH, c["num_hidden_layers"])
    shapes = expected_tensor_shapes(c)
    # Bound the probe before any weights are materialized.
    if sum(math.prod(shape) * F32.itemsize for shape in shapes.values()) > 128 * 1024**2:
        raise ValueError("Probe supports at most 128 MiB of F32 tensors")
    pieces = read_pieces(model / "tokenizer.model")
    with safe_open(model / "model.safetensors", framework="np", device="cpu") as weights:
        entries = []
        seen = set()
        for src in weights.keys():
            match = mapping.get_type_and_name(src, (".weight",))
            if match is None or match[1] not in shapes or match[1] in seen:
                raise ValueError(f"Unexpected tensor: {src}")
            kind, name = match
            view = weights.get_slice(src)
            if view.get_dtype() != "F32" or tuple(view.get_shape()) != shapes[name]:
                raise ValueError(f"Unsupported tensor dtype or shape: {src}")
            seen.add(name)
            entries.append((src, kind, name))
        if seen != shapes.keys():
            raise ValueError("Missing required Llama tensors: " + ", ".join(sorted(shapes.keys() - seen)))
        # Stage in the same directory and publish without ever replacing a file.
        with tempfile.TemporaryDirectory(prefix=".cosmogguf-", dir=output.parent) as tmp:
            partial = Path(tmp) / "model.gguf"
            writer = gguf.GGUFWriter(partial, gguf.MODEL_ARCH_NAMES[ARCH])
            try:
                add_metadata(writer, c, pieces)
                writer.add_name(model.name)
                for _, _, name in entries:
                    shape = shapes[name]
                    writer.add_tensor_info(name, shape, F32, math.prod(shape) * F32.itemsize)
                writer.write_header_to_file()
                writer.write_kv_data_to_file()
                writer.write_ti_data_to_file()
                for src, kind, _ in entries:
                    data = weights.get_tensor(src)
                    if kind in {T.ATTN_Q, T.ATTN_K}:
                        heads = c["num_attention_heads"]
                        kv_heads = c["num_key_value_heads"] if kind == T.ATTN_K else heads
                        data = permute_llama_attention(data, heads, kv_heads)
                    writer.write_tensor_data(data)
            finally:
                writer.close()
            os.link(partial, output)


def main(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("output")
    args = parser.parse_args(argv)
    try:
        convert(args.model, args.output)
    except (ValueError, OSError, SafetensorError) as exc:
        print(f"Conversion failed: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

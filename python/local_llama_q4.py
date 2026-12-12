"""Bounded standalone CPU Q4_0 quantization for the local dense Llama F32 subset."""

import argparse
import math
import os
from pathlib import Path
import stat
import struct
import sys
import tempfile

import gguf
from gguf.quants import quantize
import numpy as np

from local_llama_f32 import DIMENSIONS, expected_tensor_shapes


QTYPE = gguf.GGMLQuantizationType.Q4_0
F32 = gguf.GGMLQuantizationType.F32
F32_LIMIT = 128 * 1024**2
OUTPUT_FORMATS = {
    QTYPE: (gguf.LlamaFileType.MOSTLY_Q4_0, 8),
    gguf.GGMLQuantizationType.Q1_0: (gguf.LlamaFileType.MOSTLY_Q1_0, 1),
}
META_DIMS = (
    "llama.vocab_size", "llama.embedding_length", "llama.feed_forward_length", "llama.block_count",
    "llama.attention.head_count", "llama.attention.head_count_kv", "llama.context_length",
)


def scalar(reader, key):
    field = reader.get_field(key)
    return None if field is None else field.contents()


def read_f32(path):
    if path.suffix != ".gguf" or not stat.S_ISREG(path.stat().st_mode):
        raise ValueError("Expected a local F32 GGUF file")
    with path.open("rb") as file:
        header = file.read(24)
        if len(header) != 24 or path.stat().st_size > F32_LIMIT + 8 * 1024**2:
            raise ValueError("Truncated GGUF or input exceeds the preview size limit")
        magic, version, tensors, fields = struct.unpack("<4sIQQ", header)
        if magic != b"GGUF" or version != 3 or not 1 <= tensors <= 3 + 64 * 9 or not 1 <= fields <= 128:
            raise ValueError("Expected little-endian GGUF v3 with a bounded model header")
    reader = gguf.GGUFReader(path)
    if (scalar(reader, "general.architecture") != "llama"
            or scalar(reader, "general.type") != "model"
            or scalar(reader, "general.file_type") != gguf.LlamaFileType.ALL_F32
            or reader.alignment != gguf.GGUF_DEFAULT_ALIGNMENT
            or any(key.startswith("split.") for key in reader.fields)):
        raise ValueError("Expected an unsharded dense Llama F32 GGUF with standard alignment")
    return reader


def validate_tensors(reader, qtype):
    block, _ = gguf.GGML_QUANT_SIZES[qtype]
    values = tuple(scalar(reader, key) for key in META_DIMS)
    if any(type(v) is not int or not 0 < v < 2**31 for v in values):
        raise ValueError("Missing or invalid Llama dimensions")
    _, hidden, intermediate, layers, heads, kv_heads, _ = values
    if layers > 64 or hidden % heads or hidden // heads % 2 or heads % kv_heads:
        raise ValueError("Unsupported Llama attention dimensions or layer count")
    if hidden % block or intermediate % block:
        raise ValueError(f"{qtype.name} requires hidden and feed-forward widths divisible by {block}")
    expected = expected_tensor_shapes(dict(zip(DIMENSIONS, values)))
    names = [t.name for t in reader.tensors]
    if len(names) != len(set(names)) or set(names) != set(expected):
        raise ValueError("Unexpected, duplicate, or missing dense Llama tensor")
    if sum(math.prod(shape) * 4 for shape in expected.values()) > F32_LIMIT:
        raise ValueError(f"{qtype.name} preview supports at most 128 MiB of F32 weights")
    spans = []
    for t in reader.tensors:
        shape = expected[t.name]
        if (t.tensor_type != F32 or t.data.dtype != np.float32 or t.data.shape != shape
                or t.n_bytes != math.prod(shape) * 4):
            raise ValueError(f"Unsupported F32 tensor shape or dtype: {t.name}")
        spans.append((t.data_offset, t.data_offset + t.n_bytes))
    spans.sort()
    if any(nxt[0] < prev[1] for prev, nxt in zip(spans, spans[1:])):
        raise ValueError("Overlapping tensor data ranges")


def preserve_metadata(writer, reader, file_type):
    replaced = {"general.architecture", "general.file_type", "general.quantization_version",
                "GGUF.version", "GGUF.tensor_count", "GGUF.kv_count"}
    for key, field in reader.fields.items():
        if key in replaced:
            continue
        if len(field.types) == 1 and field.types[0] != gguf.GGUFValueType.ARRAY:
            writer.add_key_value(key, field.contents(), field.types[0])
        elif (len(field.types) == 2 and field.types[0] == gguf.GGUFValueType.ARRAY
              and field.types[1] != gguf.GGUFValueType.ARRAY):
            writer.add_key_value(key, field.contents(), field.types[0], field.types[1])
        else:
            raise ValueError(f"Unsupported GGUF metadata type: {key}")
    writer.add_file_type(file_type)
    writer.add_quantization_version(gguf.GGML_QUANT_VERSION)


def quantize_file(source, dest, qtype=QTYPE):
    file_type, max_abs_factor = OUTPUT_FORMATS[qtype]
    source, dest = Path(source), Path(dest)
    if dest.suffix != ".gguf" or dest.exists() or dest.is_symlink():
        raise ValueError("Choose a new .gguf output file")
    reader = read_f32(source)
    validate_tensors(reader, qtype)
    # The same-directory staging and no-clobber hard link are shared policy
    # with conversion; a failed or cancelled run never publishes a partial.
    with tempfile.TemporaryDirectory(prefix=".cosmogguf-", dir=dest.parent) as tmp:
        partial = Path(tmp) / "model.gguf"
        writer = gguf.GGUFWriter(partial, "llama")
        try:
            preserve_metadata(writer, reader, file_type)
            for t in reader.tensors:
                if t.data.ndim == 1:
                    writer.add_tensor_info(t.name, t.data.shape, t.data.dtype, t.n_bytes)
                else:
                    byte_shape = gguf.quant_shape_to_byte_shape(t.data.shape, qtype)
                    writer.add_tensor_info(t.name, byte_shape, np.dtype(np.uint8),
                                           math.prod(byte_shape), raw_dtype=qtype)
            writer.write_header_to_file()
            writer.write_kv_data_to_file()
            writer.write_ti_data_to_file()
            for t in reader.tensors:
                if not np.isfinite(t.data).all():
                    raise ValueError(f"Non-finite F32 weights: {t.name}")
                if t.data.ndim == 1:
                    writer.write_tensor_data(t.data)
                else:
                    if np.max(np.abs(t.data)) > max_abs_factor * float(np.finfo(np.float16).max):
                        raise ValueError(f"F32 weights exceed the {qtype.name} scale range: {t.name}")
                    with np.errstate(over="raise", invalid="raise"):
                        writer.write_tensor_data(quantize(t.data, qtype))
        finally:
            writer.close()
        os.link(partial, dest)


def run(argv, qtype):
    parser = argparse.ArgumentParser(
        description=f"Bounded standalone CPU {qtype.name} quantization of local Llama F32 GGUF.")
    parser.add_argument("source")
    parser.add_argument("dest")
    args = parser.parse_args(argv)
    try:
        quantize_file(args.source, args.dest, qtype)
    except (ValueError, OSError, FloatingPointError, KeyError, IndexError) as exc:
        print(f"CPU {qtype.name} quantization failed: {exc}", file=sys.stderr)
        return 2
    return 0


def main(argv=None):
    return run(argv, QTYPE)


if __name__ == "__main__":
    raise SystemExit(main())

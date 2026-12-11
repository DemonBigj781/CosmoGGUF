"""Bounded metadata reader; tensor payloads remain on disk."""
import json
import math
import os
import struct

WIDTHS = {"F64":8,"F32":4,"F16":2,"BF16":2,"I64":8,"U64":8,
          "I32":4,"U32":4,"I16":2,"U16":2,"I8":1,"U8":1,"BOOL":1}
MAX_HEADER = 100_000_000

def unique_pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate header key")
        result[key] = value
    return result

def inspect(path):
    with open(path, "rb") as f:
        size = os.fstat(f.fileno()).st_size
        prefix = f.read(8)
        if len(prefix) != 8:
            raise ValueError("truncated header length")
        length = struct.unpack("<Q", prefix)[0]
        if not 2 <= length <= min(MAX_HEADER, size - 8):
            raise ValueError("invalid header length")
        raw = f.read(length)
        if not raw.startswith(b"{"):
            raise ValueError("invalid header prefix")
        header = json.loads(raw.decode("utf-8"), object_pairs_hook=unique_pairs)
        if not isinstance(header, dict):
            raise ValueError("header must be an object")
        metadata = header.pop("__metadata__", {})
        if not isinstance(metadata, dict) or any(not isinstance(v, str) for v in metadata.values()):
            raise ValueError("invalid metadata")
        spans = []
        for name, tensor in header.items():
            if not isinstance(tensor, dict):
                raise ValueError("invalid tensor descriptor")
            dtype = tensor.get("dtype")
            shape = tensor.get("shape")
            offsets = tensor.get("data_offsets")
            if not isinstance(dtype, str) or dtype not in WIDTHS:
                raise ValueError("unsupported dtype")
            if not isinstance(shape, list) or any(type(d) is not int or d < 0 for d in shape):
                raise ValueError("invalid shape")
            if not isinstance(offsets, list) or len(offsets) != 2 or any(type(o) is not int for o in offsets):
                raise ValueError("invalid offsets")
            start, end = offsets
            if not 0 <= start <= end <= size - 8 - length:
                raise ValueError("offset outside payload")
            if end - start != math.prod(shape) * WIDTHS[dtype]:
                raise ValueError("tensor size mismatch")
            spans.append((start, end))
        cursor = 0
        for start, end in sorted(spans):
            if start != cursor:
                raise ValueError("overlap or gap in payload")
            cursor = end
        if cursor != size - 8 - length:
            raise ValueError("unindexed payload")
        return {"metadata": metadata, "tensors": header, "data_start": 8 + length}

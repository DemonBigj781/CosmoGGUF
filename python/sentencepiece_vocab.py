"""Read SentencePiece model vocabulary without a native tokenizer.

This is an explicit converter adapter, not a replacement tokenizer and not a
module named sentencepiece. The caller still owns GGUF mappings and metadata.
"""

from dataclasses import dataclass
from pathlib import Path

from google.protobuf.message import DecodeError
from sentencepiece_model_pb2 import ModelProto


@dataclass(frozen=True)
class Piece:
    text: str
    score: float
    kind: int


def read_pieces(path: Path) -> tuple[Piece, ...]:
    """Return model pieces in token ID order using the upstream schema."""
    model = ModelProto()
    with path.open("rb") as source:
        payload = source.read(64 * 1024 * 1024 + 1)
    if len(payload) > 64 * 1024 * 1024:
        raise ValueError("SentencePiece model exceeds the 64 MiB metadata limit")
    try:
        model.ParseFromString(payload)
    except DecodeError as exc:
        raise ValueError("Invalid SentencePiece model") from exc
    if not model.pieces or not model.IsInitialized():
        raise ValueError("SentencePiece model has no valid vocabulary")
    return tuple(Piece(item.piece, item.score, item.type) for item in model.pieces)

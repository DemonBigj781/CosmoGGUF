"""Exercise the original binding without importing a tensor framework."""
import importlib
from pathlib import Path
import sys

mode = sys.argv[1]
if mode == "package":
    root = Path(__file__).resolve().parent / "site"
    sys.path.insert(0, str(root))
    import safetensors as api
    assert Path(api.__file__).resolve() == root / "safetensors" / "__init__.py"
    extension = importlib.import_module("safetensors._safetensors_rust")
    assert api.deserialize is extension.deserialize
else:
    assert mode == "bare"
    extension = api = importlib.import_module("_safetensors_rust")

assert extension.__spec__.origin == "built-in", extension.__spec__
fixture = bytes.fromhex(
    "40000000000000007b2270726f6265223a7b226474797065223a2246333222"
    "2c227368617065223a5b325d2c22646174615f6f666673657473223a5b30"
    "2c385d7d7d2020202020200000a03f000020c0"
)
assert len(fixture) == 80
tensors = dict(api.deserialize(fixture))
assert set(tensors) == {"probe"}, tensors
tensor = tensors["probe"]
assert tensor["dtype"] == "F32" and tensor["shape"] == [2], tensor
assert bytes(tensor["data"]) == bytes.fromhex("0000a03f000020c0"), tensor
try:
    api.deserialize(fixture[:-1])
except api.SafetensorError:
    pass
else:
    raise AssertionError("truncated tensor was accepted")
assert not any(name.split(".")[0] in {"torch", "numpy"} for name in sys.modules)
print(f"Safetensors embedded {mode} passed")

"""Remove unused native I/O modules from a CPython 3.12 generated inittab.

This does not edit the original source or archive. The workflow recompiles
the table into a private copy of the archive and checks the linked image.
"""

from pathlib import Path
import re
import sys


def reduce_inittab(source: str) -> str:
    for name, init in (("readline", "PyInit_readline"), ("_gdbm", "PyInit__gdbm"),
                       ("_uuid", "PyInit__uuid")):
        pattern = rf'^[ \t]*\{{\s*"{name}"\s*,\s*{init}\s*\}}\s*,[ \t]*\n'
        source, count = re.subn(pattern, "", source, flags=re.MULTILINE)
        if count != 1:
            raise ValueError(f"Expected exactly one generated entry for {name}, found {count}")
    return source


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("Usage: reduce_python_inittab.py ORIGINAL_CONFIG_C NEW_CONFIG_C")
    original = Path(sys.argv[1]).read_text(encoding="utf-8")
    with Path(sys.argv[2]).open("x", encoding="utf-8") as output:
        output.write(reduce_inittab(original))

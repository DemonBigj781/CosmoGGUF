import unittest
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ci"))
from reduce_python_inittab import reduce_inittab


class ReduceBuiltinModules(unittest.TestCase):
    # CPython 3.12's generated Modules/config.c registers these in _PyImport_Inittab.
    source = """extern PyObject* PyInit_readline(void);
extern PyObject* PyInit__gdbm(void);
extern PyObject* PyInit__uuid(void);
struct _inittab _PyImport_Inittab[] = {
    {"_ssl", PyInit__ssl},
    {"readline", PyInit_readline},
    {"_gdbm", PyInit__gdbm},
    {"_uuid", PyInit__uuid},
    {"readline_extra", PyInit_readline_extra},
    {0, 0}
};
"""

    def test_removes_only_named_entries(self):
        result = reduce_inittab(self.source)
        self.assertEqual(result, self.source.replace(
            '    {"readline", PyInit_readline},\n', "").replace(
            '    {"_gdbm", PyInit__gdbm},\n', "").replace(
            '    {"_uuid", PyInit__uuid},\n', ""))

    def test_fails_closed_on_unexpected_or_duplicate_entry(self):
        for bad in (self.source.replace('"_gdbm"', '"other"'),
                    self.source.replace('{"_gdbm", PyInit__gdbm},',
                                        '{"_gdbm", PyInit__gdbm},\n{"_gdbm", PyInit__gdbm},')):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                reduce_inittab(bad)


if __name__ == "__main__":
    unittest.main()

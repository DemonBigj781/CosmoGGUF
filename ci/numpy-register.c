#include <Python.h>
extern PyObject *PyInit__multiarray_umath(void);

int main(void) {
    if (PyImport_AppendInittab("numpy._core._multiarray_umath",
                              PyInit__multiarray_umath) < 0)
        return 2;
    Py_Initialize();
    int rc = PyRun_SimpleString(
        "import _imp\n"
        "assert _imp.is_builtin('numpy._core._multiarray_umath')\n"
        "print('Static NumPy core registered')\n");
    if (Py_FinalizeEx() < 0) return 3;
    return rc != 0;
}

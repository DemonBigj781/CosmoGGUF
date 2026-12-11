#include <Python.h>
#include <stdio.h>
#include <string.h>

extern PyObject *PyInit__safetensors_rust(void);

int main(int argc, char **argv) {
    const char *module;
    if (argc != 4) return 2;
    if (strcmp(argv[3], "bare") == 0)
        module = "_safetensors_rust";
    else if (strcmp(argv[3], "package") == 0)
        module = "safetensors._safetensors_rust";
    else
        return 2;

    if (PyImport_AppendInittab(module, PyInit__safetensors_rust) < 0) return 3;
    PyConfig config;
    PyConfig_InitIsolatedConfig(&config);
    config.parse_argv = 0;
    config.write_bytecode = 0;
    config.site_import = 0;
    PyStatus status = PyConfig_SetBytesString(&config, &config.home, argv[1]);
    if (!PyStatus_Exception(status))
        status = PyConfig_SetBytesArgv(&config, argc - 2, argv + 2);
    if (!PyStatus_Exception(status))
        status = Py_InitializeFromConfig(&config);
    PyConfig_Clear(&config);
    if (PyStatus_Exception(status)) Py_ExitStatusException(status);

    FILE *script = fopen(argv[2], "r");
    if (!script) {
        perror(argv[2]);
        Py_FinalizeEx();
        return 4;
    }
    int result = PyRun_SimpleFileEx(script, argv[2], 1);
    return (Py_FinalizeEx() < 0 || result != 0) ? 1 : 0;
}

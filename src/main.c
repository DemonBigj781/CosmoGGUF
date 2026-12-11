#include <stdio.h>
#include <string.h>

int main(int argc, char **argv) {
    if (argc == 2 && strcmp(argv[1], "--help") == 0) {
        puts("Usage: CosmoGGUF.com --help | --version\nConversion is not implemented yet.");
        return 0;
    }
    if (argc == 2 && strcmp(argv[1], "--version") == 0) {
        puts("CosmoGGUF 0.0.1-dev");
        return 0;
    }
    fputs("Unsupported or missing arguments; use --help.\n", stderr);
    return 2;
}

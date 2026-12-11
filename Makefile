COSMOCC ?= cosmocc
PYTHON ?= python3
CFLAGS ?= -O2 -Wall -Wextra -Werror
.PHONY: all native test test-ape clean
all: CosmoGGUF.com
CosmoGGUF.com: src/main.c
	$(COSMOCC) $(CFLAGS) $< -o $@
native: CosmoGGUF-native
CosmoGGUF-native: src/main.c
	$(CC) $(CFLAGS) $< -o $@
test: native
	$(PYTHON) tests/smoke.py ./CosmoGGUF-native
test-ape: all
	$(PYTHON) tests/smoke.py ./CosmoGGUF.com
clean:
	rm -f CosmoGGUF.com CosmoGGUF-native

# Host-Python reference only. This does not run or build a Cosmopolitan binary.
LLAMA_DIR ?= upstream/llama.cpp
.PHONY: test-upstream
test-upstream:
	$(PYTHON) tests/test_upstream_conversion.py "$(LLAMA_DIR)"

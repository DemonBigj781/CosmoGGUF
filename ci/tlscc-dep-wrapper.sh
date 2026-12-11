#!/usr/bin/env bash
set -euo pipefail
compiler=$1
shift
args=()
for arg in "$@"; do
    if [[ "$arg" == -MQ ]]; then
        args+=(-MT)
    else
        args+=("$arg")
    fi
done
exec "$compiler" "${args[@]}"

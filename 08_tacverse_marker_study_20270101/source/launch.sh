#!/bin/bash
set -eu
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2
exec "$(dirname "$PWD")/.venv/bin/python" -u "$@"

#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
CXX=${CXX:-g++}
SHIM=tools/cuda_shim
FLAGS="-std=c++20 -fsyntax-only -Wall -Wextra -I$SHIM -Iinclude"
echo "checking cuda/human_kernels.cu (launch syntax filtered, stub runtime)"
sed -E 's/<<<[^>]*>>>//g' cuda/human_kernels.cu | $CXX $FLAGS -D__CUDACC__ -Wno-unused-variable -include "$SHIM/cuda_runtime.h" -x c++ -Icuda -
echo "checking src/human_gpu.cpp (BIOBRAIN_HAVE_CUDA branch)"
$CXX $FLAGS -DBIOBRAIN_HAVE_CUDA -Icuda src/human_gpu.cpp
echo "cuda syntax check passed"

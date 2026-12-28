#!/bin/sh
# usage: build.sh LLAMA_CPP_SOURCE_DIR DIR_WITH_LIBLLAMA_SO
g++ -O3 -march=native -fopenmp -std=c++17 -Wall -Wextra \
    "$(dirname "$0")/capture.cpp" -o "$(dirname "$0")/capture" \
    -I"$1/include" -I"$1/ggml/include" -L"$2" -lllama -lggml -lggml-base -Wl,-rpath,"$2"

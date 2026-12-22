#!/bin/sh
# Builds itto_tts/libitts.so. Compiler: $CC, else gcc/clang/cc, else zig (pip install ziglang).
set -e
cd "$(dirname "$0")/.."
if [ -n "$CC" ]; then :
elif command -v gcc >/dev/null 2>&1; then CC=gcc
elif command -v clang >/dev/null 2>&1; then CC=clang
elif command -v cc >/dev/null 2>&1; then CC=cc
elif "${PYTHON:-python3}" -c "import ziglang" >/dev/null 2>&1; then CC="${PYTHON:-python3} -m ziglang cc"
else echo "No C compiler found. Install gcc or clang, or run: pip install ziglang" >&2; exit 1; fi
$CC -O3 -march=haswell -ffp-contract=fast -fno-math-errno -std=gnu11 -Wall -Wno-misleading-indentation -shared -fPIC src/itts.c \
    -o itto_tts/libitts.so.tmp -lm -pthread
mv itto_tts/libitts.so.tmp itto_tts/libitts.so
echo "built itto_tts/libitts.so"

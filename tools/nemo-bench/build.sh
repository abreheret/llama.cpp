#!/bin/sh
set -e
cd "$(dirname "$0")"
clang++ -std=c++17 -O2 -fobjc-arc bench.mm -framework Metal -framework Foundation -o bench

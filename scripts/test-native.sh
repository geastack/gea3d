#!/bin/sh
set -eu

output=${GEA_TEST_BUILD_DIR:-../compiler/measurements}
for source in tests/*.cpp; do
  name=${source##*/}
  binary="$output/gea3d-${name%.cpp}"
  echo "==> $source"
  "${CXX:-c++}" -std=c++17 -O2 -Isrc/native -Inode_modules/@geastack/core/include "$source" -o "$binary"
  "$binary"
done

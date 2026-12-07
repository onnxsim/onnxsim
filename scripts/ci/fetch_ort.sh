#!/bin/bash
# fetch_ort.sh VERSION DEST [RID]
# A prebuilt ONNX Runtime C/C++ SDK in the layout of the old GitHub release tarballs,
# DEST/onnxruntime-<os>-<arch>-VERSION/{include,lib}, assembled from the official NuGet package
# Microsoft.ML.OnnxRuntime (build/native/include and runtimes/<RID>/native). The GitHub releases
# (github.com/microsoft/onnxruntime) answer 404 since December 2026.
#   RID: linux-x64 (default), linux-arm64, osx-arm64, win-x64
# Prints the SDK directory on stdout.
set -euo pipefail
ver=$1; dest=$2; rid=${3:-linux-x64}
case $rid in
  linux-x64) name=onnxruntime-linux-x64-$ver ;;
  linux-arm64) name=onnxruntime-linux-aarch64-$ver ;;
  osx-arm64) name=onnxruntime-osx-arm64-$ver ;;
  win-x64) name=onnxruntime-win-x64-$ver ;;
  *) echo "fetch_ort.sh: unknown RID $rid" >&2; exit 2 ;;
esac
out=$dest/$name
if [ -f "$out/include/onnxruntime_cxx_api.h" ]; then echo "$out"; exit 0; fi
tmp=$(mktemp -d); trap 'rm -rf "$tmp"' EXIT
curl --fail --location --silent --show-error --retry 3 -o "$tmp/ort.nupkg" \
  "https://api.nuget.org/v3-flatcontainer/microsoft.ml.onnxruntime/$ver/microsoft.ml.onnxruntime.$ver.nupkg"
unzip -q "$tmp/ort.nupkg" "build/native/include/*" "runtimes/$rid/native/*" -d "$tmp/x"
mkdir -p "$out/include" "$out/lib"
cp "$tmp/x/build/native/include/"* "$out/include/"
cp "$tmp/x/runtimes/$rid/native/"* "$out/lib/"
if [ -f "$out/lib/libonnxruntime.so" ]; then   # the tarballs' names: the SONAME (.so.1) and the versioned file
  mv "$out/lib/libonnxruntime.so" "$out/lib/libonnxruntime.so.$ver"
  ln -s "libonnxruntime.so.$ver" "$out/lib/libonnxruntime.so.1"
  ln -s "libonnxruntime.so.1" "$out/lib/libonnxruntime.so"
fi
echo "$out"

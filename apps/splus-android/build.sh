#!/usr/bin/env bash
set -euo pipefail
# Run from the repository root. Android tools and signing key are external.
src=apps/splus-android
sdk_tools=$1
source=$2
dest=$3
key=$4
work=$(mktemp -d)
py=${PYTHON:-.venv/bin/python}
jdk="$sdk_tools/jdk/bin"
platform="$sdk_tools/android-35/android.jar"
bt="$sdk_tools/android-15"
ndk="$sdk_tools/android-ndk-r27c/toolchains/llvm/prebuilt/linux-x86_64"
export JAVA_HOME="$sdk_tools/jdk"
export PATH="$jdk:$PATH"

mkdir -p "$work/classes" "$work/dex" "$work/assets" "$work/lib/arm64-v8a"
PYTHONPATH="$PWD" "$py" "$src/bundle.py" "$source" "$work"
cp "$work/playground.html" "$work/champion.json" "$work/assets/"
"$ndk/bin/aarch64-linux-android26-clang++" -std=c++17 -O2 -ffp-contract=off \
  -shared -static-libstdc++ -fPIC -Wl,-z,max-page-size=16384 \
  -I static_agent_training/native -I "$work" "$src/live.cpp" -o "$work/lib/arm64-v8a/liblittlesplus.so"
"$jdk/javac" -encoding UTF-8 -source 8 -target 8 -bootclasspath "$platform" -d "$work/classes" "$src/Playground.java"
mapfile -t classes < <(find "$work/classes" -name '*.class' -type f)
"$bt/d8" --min-api 26 --lib "$platform" --output "$work/dex" "${classes[@]}"
"$bt/aapt2" link -I "$platform" --manifest "$src/AndroidManifest.xml" -A "$work/assets" -o "$work/base.apk"
"$py" - "$work" <<'PY'
from pathlib import Path
import sys,zipfile
root=Path(sys.argv[1])
with zipfile.ZipFile(root/'base.apk','a') as zip:
    zip.write(root/'dex/classes.dex','classes.dex',zipfile.ZIP_DEFLATED)
    lib='lib/arm64-v8a/liblittlesplus.so'
    zip.write(root/lib,lib,zipfile.ZIP_STORED)
PY
"$bt/zipalign" -f -P 16 4 "$work/base.apk" "$work/aligned.apk"
if [[ ! -e "$key" ]]; then
 "$jdk/keytool" -genkeypair -keystore "$key" -alias local -keyalg RSA -keysize 2048 \
   -validity 3650 -storepass android -keypass android -dname 'CN=Little S Plus Development'
fi
"$bt/apksigner" sign --ks "$key" --ks-key-alias local --ks-pass pass:android --out "$dest" "$work/aligned.apk"
"$bt/apksigner" verify --verbose "$dest"
"$bt/zipalign" -c -P 16 4 "$dest"
cat "$work/champion.json"

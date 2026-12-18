#!/usr/bin/env bash
set -euo pipefail
tools=$1
output=$2
key=$3
src=apps/buddy-monitor
work=$(mktemp -d)
export JAVA_HOME="$tools/jdk"
export PATH="$JAVA_HOME/bin:$PATH"
bt="$tools/android-15"
android="$tools/android-35/android.jar"
mkdir "$work/classes" "$work/dex"
javac --release 8 -classpath "$android" -d "$work/classes" "$src/Monitor.java"
find "$work/classes" -name '*.class' -print0 | xargs -0 "$bt/d8" --min-api 26 --lib "$android" --output "$work/dex"
"$bt/aapt2" link -I "$android" --manifest "$src/AndroidManifest.xml" -o "$work/base.apk"
.venv/bin/python - "$work" <<'PY'
from pathlib import Path
import sys,zipfile
work=Path(sys.argv[1])
with zipfile.ZipFile(work/'base.apk','a',compression=zipfile.ZIP_DEFLATED) as archive:
    archive.write(work/'dex/classes.dex','classes.dex')
PY
"$bt/zipalign" -f 4 "$work/base.apk" "$work/aligned.apk"
"$bt/apksigner" sign --ks "$key" --ks-key-alias local --ks-pass pass:android --out "$output" "$work/aligned.apk"
"$bt/apksigner" verify --verbose "$output"

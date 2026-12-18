#!/usr/bin/env bash
set -euo pipefail

# Run from the repository root with an unused output path.
out=${1:?"Usage: bash research/re_representation/package_alignment/reproduce.sh runs/my-new-assessment"}
py=${PYTHON:-.venv/bin/python}
module=research.re_representation.package_alignment
mkdir "$out"
export OPENBLAS_NUM_THREADS=1
"$py" -m "$module.merge_audit" runs/splus-full-build-001-direct-merge-learning-20261211-120518 "$out/merge.json" --generation 620
"$py" -m "$module.run" "$out"
"$py" -m "$module.run" "$out" --sources activation2 --arms joint sensors-only --seeds 20261212 20261213 20261214
"$py" -m "$module.run" "$out" --sources direct expectation1 expectation2 activation1 --arms joint local-covers
"$py" -m "$module.run" "$out" --sources activation2 activation1 --arms checked --seeds 20261204 20261217 20261218
"$py" -m "$module.run" "$out" --sources direct expectation1 expectation2 --arms checked
stress() { "$py" -m "$module.stress" "$out" "$@"; }
stress
stress --checked
stress --checked --new-seeds
stress --checked --combined-shift
stress --subsets
stress --subsets --combined-shift
stress --subsets --combined-shift --new-seeds
stress --validate-directions
for name in activation1 activation2; do
    "$py" -m "$module.package" "$out/$name-package.json.gz" --package "$name" --subsets
done
"$py" -m "$module.report" "$out"
"$py" -m "$module.routing" "$out"
for gate in --protect --confirm; do
    stress --subsets "$gate"
    stress --validate-directions "$gate"
done
stress --subsets --window 3000
stress --validate-directions --window 3000
"$py" -m "$module.stability" "$out"

# A shared sensor mapping for S+ packages

This is an opt-in research learner. The existing experiment runners still use their saved policies and learning rules. The source checkpoints are listed in [sources.json](sources.json). The recorded assessment directory is `runs/splus-package-alignment-20261211-g620/`. See [the research report](REPORT.md).

## Run or resume an animal

Use the project virtual environment, a C++17 compiler and NumPy. Matplotlib is needed to regenerate the figure. Work from the root of the WSL checkout. The first call compiles a research-only variant of the native evaluator. Python handles serialization, scheduling and applying a chosen permutation to the rows. C++ performs the interactions, records counts and searches for the mapping. The shared learner has no CUDA or workspace training option.

```python
from pathlib import Path
import random
from research.re_representation.package_alignment.package import CalibratedPackage
from research.re_representation.package_alignment.run import grid, GOALS
from static_agent_training.experimental.agent_s_plus_environment import RewiredNumberLine

root = Path("runs/splus-package-alignment-20261211-g620")
animal = CalibratedPackage.restore(root / "activation1-package.json.gz")
environment = RewiredNumberLine.create(901)
tasks = random.Random("stress:901:exposure").choices(grid(GOALS, "left"), k=100000)
done = 0
for end in [100, *range(500, 100001, 500)]:
    animal.block(tasks[done:end], f"stress:replay:901:exposure:{done}", environment)
    done = end
animal.save(root / "my-adapted-package.json.gz")
result = animal.block(grid(GOALS, "right"), "specialist-assessment:frozen:0",
                      environment, learning=False)
print(result["successes"], "out of 820")
```

Use `None` for the original world. Continue with the same animal for a genuine return test. A saved package includes the original source, calibration and current frame. Restoring a package requires supplying the next batch, explicit seed and block boundary. The caller owns the task stream. Saving refuses to replace a file. The main assessment histories also store the frames separately so a replay can reuse the immutable source.

## Reproduce the study

```bash
bash research/re_representation/package_alignment/reproduce.sh runs/my-new-assessment
OPENBLAS_NUM_THREADS=1 .venv/bin/python -m unittest tests.test_splus_package_alignment
```

The script requires the five inputs, saved initial union and Build 001 specialist files. They are in the experiment archive, with source and results relative to the repository root. Use an independent directory for the archive. A new results directory is mandatory. Replaying only the 12 directional cases takes one command, `.venv/bin/python -m research.re_representation.package_alignment.stress runs/my-other-assessment --validate-directions`.

## Estimator

Let p(i) be the source column assigned to observed channel i. Only permutations preserving region membership (index parity) are legal. Both coordinate tables are transformed together. Embedding intercepts, canonical terms, reduction budget, successor links, internal activation, action and mode rows remain fixed. The initial local coverings are materialized once. Reapplying the fitted permutation always starts from those saved rows.

The native recorder sees the sensor at the start and every available measurement. Each 1,441-number profile stores an episode count, 24 × 24 counts of jointly active start bits and nine 24 × 4 tables of bit transitions. For the transition table an interval must contain exactly one physical proposal. This excludes ambiguous batches and groups simultaneous measurements. The recorder uses only the existing sensory stream. Its motor index distinguishes the nine physical signals, with no semantics for direction or step size.

Let H(u,v) = sum of squared differences of square roots of corresponding frequencies. The loss sums H over the four outcomes for each unordered pair of start bits, comparing current frequencies at (i,j) to reference frequencies at (p(i),p(j)). For each wire and bit, add the same loss on the 01 and 10 entries of the normalized transition tables, weighted by n / (n + 32) / 9 where n is the smaller wire count. A missing wire contributes zero. An unscaled pilot overemphasized policy-dependent frequencies. All reported arms use the nine-wire average when motor terms are enabled.

The fit tries the incumbent, identity and ten deterministic region-preserving shuffles. Each start descends by best improving pair swaps. There is no guarantee of a global minimum. Online counts begin with the reference rescaled to 1,000 starts. Each incoming block of b episodes updates U to 2^(-b/1000) U plus the block counts. The original reference remains fixed. Phase boundaries reset the block schedule, never the evidence. The historical production rule instead uses an evidence clock tied to individual prediction feedback.

The checked fit requires the largest absolute discrepancy among all initial 11 co-occurrence frequencies, including diagonals, to be at most sqrt(0.5 (1/Nref + 1/U[0]) log(24 × 25 / 0.01)). This is an engineering tolerance. The decayed observations, repeated checks and selected mapping preclude a literal 99% confidence interpretation.

When the whole reference fails, the conditional version checks profiles for every possible initial bit and value. Counts for zero follow by subtraction. It excludes contexts with fewer reference samples than the current effective count, screens sorted marginals by region, then takes the lowest-loss compatible candidate. If none qualifies, the existing mapping stays in place and evidence keeps accumulating. Including 24 one-bit reference profiles uses 26 × 1,441 doubles for the reference, recent evidence and conditional counts, about 293 KiB before serialization and working memory.

Two optional diagnostic rules further check proposed changes using the current block alone. `--protect` keeps the incumbent when its co-occurrences fall within tolerance for the selected reference. `--confirm` instead requires the proposed fit to reduce the current block's loss relative to the incumbent. The latest block is also in the decayed profile. This is a consistency check, not independent validation. The main results and saved packages use neither extra rule.

A separate temporal control, `--window 3000`, uses the shortest trailing sequence of whole blocks containing at least 3,000 episodes. It waits for that many actual episodes before changing the mapping. There is no reference pseudocount or exponential tail in this arm. Both the accumulated window and the mapping continue across world changes. Compare the follow-ups with `stability.py`. The study used Python 3.14.4, NumPy 2.5.4 and Matplotlib 3.11.2 on WSL.

## Code map

- `profile.hpp` and `alignment.py` implement recording, fitting and remapping. The conditional hooks in the three native evaluators compile only when the research header defines `SPLUS_RECORD_SENSOR`.
- `merge_audit.py` reconstructs the actual fusion and runs the 16 counterfactuals per side, plus baseline probes.
- `run.py` compares the existing and experimental learners. `stress.py` tests task mixtures, reflection, disjoint starts, directional transfer and return.
- `package.py` saves and restores the complete calibrated animal. `routing.py` traces executed actions. `report.py` builds the CSV, JSON and figure.
- Frozen tests use 64 rounds maximum, the native task limits and the same five replay seeds in every probe. Unchanged frozen results can be reused for an identical permutation. Evaluation never contributes to the fitting profile.

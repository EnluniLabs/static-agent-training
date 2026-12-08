# Agent S+ technical manuscript

Working draft, December 6, 2026. Author: Ryan MacDonald, Enluni Labs.

- `draft.md`: readable draft with numbered citations and links to references.
- `manuscript.md`: authoritative text, equations, and citation keys.
- `main.tex`: generated LaTeX submission source, replacing the old November proposal.
- `references.json` / `references.md`: bibliography metadata and readable sources.
- `figures/`: PNG and vector-PDF plots generated from frozen histories.
- `data/`: immutable result snapshots, candidate provenance and SHA-256 manifest.
- `archive/november-proposal.tex`: preserved prior manuscript.

## Build and validation

From the repository root:

```sh
.venv/bin/python papers/structural-constraints-continual-learning/build_figures.py
.venv/bin/python papers/structural-constraints-continual-learning/build_manuscript.py
.venv/bin/python papers/structural-constraints-continual-learning/verify_paper.py
```

With an external LaTeX installation:

```sh
cd papers/structural-constraints-continual-learning
pdflatex -interaction=nonstopmode -halt-on-error main.tex
pdflatex -interaction=nonstopmode -halt-on-error main.tex
```

The revised manuscript compiled successfully with the desktop editor compiler on December 6, 2026. A terminal LaTeX engine is not installed in WSL. The standalone scientific figures have been rendered and visually inspected; a final page-by-page submission layout review remains outstanding.

## Scope

The nine requested sections distinguish mathematical structure, empirical covering, and measured behavior. S+ is explicitly not classified as a JEPA. The lifetime case study uses one standalone generation-831 left candidate, not the bridged 2D agent. The expanded evidence includes three independently evolved S+ specialist ancestries, a completed five-seed qualified-composition control study, and a three-seed historical architecture pilot. These studies are distinguished from replication of the current lifetime-recovery experiment; they do not establish a causal coherence advantage.

The primary data consists of a shared 10,000-episode grounding, right-only and rewired-left exposure conditions, 100,000 return episodes, and a left-only stationary control. Frozen assessments use 4,100 episodes per direction. The adaptation and evaluation task domains overlap; the paper does not label these retention assessments as unseen-combination generalization.

The evolutionary table is a fixed intermediate snapshot at left generation 860/right 944, even though those training runs have since resumed. Raw paths, source hashes and implementation hashes are in `data/MANIFEST.json`. Its base commit alone does not capture the previously uncommitted runtime code; the listed implementation hashes identify the inspected files.

## Submission work remaining

- Independent evolutionary and adaptation-seed replication.
- Competence- and capacity-matched coherence and arbitrary-structure controls.
- Same covering restriction on a conventional frozen-module baseline.
- Formal incompatible-physics and inactive-bank shielding tests.
- Quantified acquisition-versus-recovery budgets and uncertainty.
- Final source-code commit and public artifact identifiers.
- Final page-by-page layout review before submission.

No publication or GitHub push is implied by creation of this working draft.

## Revision 0.2

Expanded cumulative-knowledge motivation; added the TikZ architecture figure; included synchronization, result-sharing, conditional statistical efficiency and periodic-sequence separation results with explicit hypotheses; consolidated broad cautions in limitations; added historical multi-seed and matched-control evidence, including adverse results. No new training campaigns were run for this revision.

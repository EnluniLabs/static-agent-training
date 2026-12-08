# Independent native architecture pilot — fixed protocol

Recorded before launching the main pilot. This is an executed pilot, not a general architecture-separation theorem.

## Systems and budgets

Six fresh systems: Z+ lifetime off; Z+ empirical only; Z+ both; an anonymous deterministic graph with both local update types; an independently initialized tanh MLP; and an independently initialized GRU. MLP/GRU have no supplied lambda terms, graph or route labels. An Elman reference is also implemented/tested but not included in the pilot matrix.

Three independent ancestry seeds: 101, 211, 307. Per cell: population 48, 80 generations, 160 training episodes per candidate; 18 cells, 11,059,200 training episodes total. Two worker processes. All lifetimes and neural forward/backward computations use full native C++. No training campaign is reduced after seeing test scores.

Same 24-bit reflection-balanced number-line observation, two sensory partitions, action alphabet/mapping, -20..20 states, 12-action limit and 64-round cap. No extra feedback after actions: measurement arrives only if an expectation is emitted. Common training tasks and replay seeds per generation. Goals ±3,±7,±12,±17 are excluded from training; progress tests never rank candidates. All systems receive goal-success fitness for evolution and no lifetime goal-reward gradients. Speciation, merging and crossover are off in ALL systems to share one selection policy: top quarter parent pool, preserve one elite, mutate remaining offspring.

## Capacity and prior differences, explicitly acknowledged

Use a shared NUMERIC PARAMETER CEILING of 59*32=1888 parameters. Z+ has at most 32 developed pairs and can use fewer; record actual counts each generation. Reject oversized structural offspring, retaining/rebuilding their parent structure instead. This is a resource-bounded research variant of the existing seed mutation/build operators, not an unmodified historical training campaign.

Anonymous controls have 32 nodes with independently sampled deterministic successors (10% terminal at initialization). One edge may be rewired on a structural mutation event with probability matching the chance of any Z structural mutation operator being selected. This is NOT a matched distribution of graph changes; topology/search-operator differences remain a limitation. It uses the existing full native local-learning evaluator on index graphs.

The MLP and GRU choose the largest integer hidden width fitting the ceiling (MLP 31 units/1863 parameters, GRU 12 units/1774 parameters). Z+ may use substantially fewer parameters. Thus capacity is ceiling-matched, NOT exact-used-parameter matched. Neural hidden state is continuous, Z+ activation is discrete. Both facts must be reported. The fixed-graph oracle from previous validation is not an independent competitor and is not trained in this matrix.

All numeric genomes mutate with probability 0.8, Gaussian standard deviation 0.1. Z+ uses the production baseline structural seed operators and development rules subject to the stated pair cap. Neural initialization uses standard fan-scaled independent Gaussians; Z+/anonymous rows use the existing 0.5 initialization scale. No initializer or optimizer search is done from final tests.

## Lifetime learning

Z+/anonymous retain the actual pre-update empirical and structural corrections, threshold 0.1 and rates 0.05 when enabled. Evolved mode/action heads have no direct lifetime updates. Lifetime evaluation learns on a clone; inherited genomes are unchanged, as in the production runner.

MLP/GRU predict sensory bits using Bernoulli heads and conventional gradients on actual returned observations. Prediction-head SGD rate is 0.05. Hidden/input/recurrent rate is 0.005 on the mean-bit loss; GRU uses online truncated BPTT of length one with stopped previous-state gradients. Motor/mode output rows are evolution-only; changing shared hidden features may INDIRECTLY change their policy. Hidden states reset per episode; learned weights persist within a lifetime. Cached sensory input updates only on actual feedback. These are named neuroevolution-plus-prediction-gradient systems, NOT a test of every standard optimizer, PPO agent or transformer. The Z+ both-vs-neural comparison also differs in structural objective; the empirical-only Z+ arm exposes this distinction.

## Metrics and checkpoints

Record generation population mean and champion training success, frozen held-goal progress, actual parameter count and rejected structural proposals. Save resumable population/RNG checkpoints every ten generations and final inherited champions selected only by training fitness.

Final inherited assessment uses all 1640 nontrivial start-goal pairs, plus left, right and distance>12 subsets with shared replay seeds. Report success, actions, rounds, prediction coverage, exact-prediction accuracy and bit accuracy. Conditional prediction accuracy is policy-dependent and is not a full environmental explanation test.

Then adapt a fresh champion clone for 1000 common training-goal episodes using its assigned learning mode, save the resulting state, and repeat the IDENTICAL frozen assessment. Evaluation never changes weights. The held-goal progress sample is separate from the full-grid descriptive test; the full grid includes previously trainable states and is not falsely labeled wholly unseen.

## Prespecified audit and interpretation

With explicit evolved gates, Z+ empirical-only corrections cannot change physical trajectories compared with off under coupled randomness and fixed theta/graph. Because lifetime parameters are not inherited and selection uses goal success, the two Z evolutionary runs should have identical inherited goal curves and champions. Test this invariant rather than reinterpret an unexpected mismatch as a discovery.

A frozen mixed success of at least 20% is a descriptive competence flag. Failure makes a weak-skill comparison inconclusive about successful explanation learning. Report all cells, means, medians, standard deviations, paired differences and exploratory candidate-ancestry bootstrap intervals. Three ancestry seeds do not establish a population-wide architecture claim. No post-hoc seed selection.

The pilot can reveal advantages or failures of these COMPLETE systems under this budget. It cannot causally attribute a difference solely to coherence given the acknowledged capacity/operator differences, prove a generic superiority over neural networks, or demonstrate explanatory universality. The source mathematical proof status is reported separately.

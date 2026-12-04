# Agent D: anonymous stochastic-state control

This is a new control family, not a reinterpretation of historical W-based Agent D. Historical `agent-d` artifacts remain readable by their original implementation. The new command is `./project agent-d-control`.

## What is removed

No lambda terms, lambda seed pairs, normal forms, reduction/development, mathematical pair identities or fixed successor table are constructed or serialized. Anonymous IDs are stable bookkeeping keys only. Every specialist and bridge state has transition logits over its anonymous nodes plus an end-of-chain outcome. Each visit samples a next node independently:

`T(next | node) = softmax(transition_logits[node])`.

Transitions are inherited and mutated through evolution, frozen during an episode. They may evolve strongly concentrated distributions, but there is no mathematically prescribed successor. A terminal outcome empties that regional chain. The node-ID descriptor used for speciation measures node-set overlap, not coherent graph distance. It does not claim functional similarity or capture differences between stochastic transition tables.

## What remains

Specialists retain the current Z+ interface: balanced 24-bit number-line observations, separately sampled regional input embeddings, Bernoulli expectation emissions, evolved action/expectation gates, evolved nine-action categorical outputs, physical transformations, shared post-batch expectation feedback and vacant-slot local coactivation. Lifetime learning is disabled and rejected; no new structural-learning objective is invented for stochastic successors. External task success drives evolution only.

A D bridge has its own anonymous states, sensory embedding, stochastic transitions, and internal-address continuation distributions. It can activate any anonymous state in either frozen D specialist or itself. It has no motor head and never emits an environmental action. Both frozen specialists start inactive; only the bridge receives initial environmental input. A specialist activated by the bridge can locally coactivate its own empty regions using feedback from its own expectations. Specialist embedding spaces never compete. Bridge activations replace region zero by default, including occupied slots, preserving the restored coherent-bridge execution convention. Optional vacant-only behavior is separately serialized. Only the new bridge evolves, with all inherited specialist graphs, transition tables and parameters frozen.

Specialists and bridges are both independently trainable, serializable and resumable. A bridge is not obtained by simply relabeling a coherent graph. D cannot silently import Z+ checkpoints as a capacity-matched control; the stochastic genotype and evolutionary history differ.

## Training

Native CPU is the default. These are example commands, not experiments executed by implementation:

```sh
./project agent-d-control --role specialist --left-only --regions 2 --initial-nodes 31 --population 1000 --generations 1000 --episodes 500 --speciation --learning off --workspace-directory runs/d-control-left
./project agent-d-control --role specialist --right-only --regions 2 --initial-nodes 14 --population 1000 --generations 1000 --episodes 500 --speciation --learning off --workspace-directory runs/d-control-right
./project agent-d-control --role bridge --regions 1 --parent-a runs/d-control-left/best-population.json.gz --parent-b runs/d-control-right/best-population.json.gz --parent-a-index 1 --parent-b-index 1 --initial-nodes 22 --population 1000 --generations 1000 --episodes 500 --speciation --learning off --workspace-directory runs/d-control-bridge
./project agent-d-control --resume runs/d-control-bridge --generations 2000
./project agent-d-control --candidate runs/d-control-bridge/snapshots/01000.json.gz --role bridge --regions 1 --episodes 500 --learning off
```

Choose the desired role in workspace setup (Agent D stochastic control). The bridge role takes two saved specialist candidate sets and member indices. `--create-only --output new-candidate.json.gz` constructs an untrained specialist or bridge without evaluating it. Both roles appear in session history and support stop/resume/extension, candidate saving/loading, frozen assessments, playground replay, and stochastic-state graph inspection. Historical lambda labels in the generic progress UI are not mathematical descriptions of D states. D graphs display stochastic transition probabilities.

Schemas: `crt-agent-d-control-stochastic-v1` (specialist), `crt-agent-d-control-bridge-v1` (combined animal), `crt-agent-d-control-population-v1`, `crt-agent-d-control-checkpoint-v1`, and `crt-agent-d-control-run-v1`. Files include no lambda pair/term payloads or fixed successor dictionaries. Checkpoints store parent snapshots once. Learned rows inherit by anonymous source and target identity when nodes are inserted/deleted.

## Evolution and assessment

Initialization defaults to 16 anonymous nodes and can match chosen repertoire sizes explicitly. Initial weights are independent Gaussian samples. Node insertion/deletion and numerical parameter mutations use the same shared baseline/exploratory profile and survivor/speciation infrastructure as the current bridge runner. There is no crossover. Anonymous node insertion replaces lambda-seed development; all added parameter rows are initialized, existing destination weights are remapped by ID, and the end-of-chain destination remains separate.

All members receive the same generation task list and replay seed. Selection uses training successes only; a disjoint-goal frozen assessment evaluates the champion without modifying weights. Number-line limits remain -20..20, 12 physical actions and 64 rounds. Left/right-only task restrictions are optional; the bridge normally trains on mixed tasks.

## Native path and validation

`native/evaluate_d_control.cpp` runs an entire specialist lifetime in C++; `native/evaluate_internal_bridge.cpp` also supports D specialists and stochastic bridge transitions. No Python callbacks occur inside either loop. The shared coherent runtime takes its original fixed-successor branch when stochastic buffers are absent, retaining its previous seeded draw order.

Tests verify full trace/parameter parity, no Python callbacks in native execution, stochastic transitions including termination, fixed input snapshots, anonymous serialization, no lambda development, bridge motor exclusion, deterministic evolution resume for both roles, and the workspace lifecycle. Only tiny deterministic integration sessions were executed during implementation. No performance conclusions or comparative training campaigns were run.

## Control interpretation and limitations

This tests the combined removal of lambda-derived development and fixed successor constraints. It does not isolate the effect of mathematical coherence alone: stochastic transitions add parameters and sampling, alter termination statistics, and change evolutionary accessibility. Dense transition tables cost O(N squared) parameters, rather than a fixed successor index per state. Explicitly report node count, parameter count, transition entropy, termination rate, compute and evolutionary seeds in comparisons. Matching state count alone does not match capacity.

The current control supports the number-line interface and evolution-only training. It does not implement historical W/D compatibility reinforcement, puzzle adapters, lifetime structural learning, or recursive packaging of already composed agents. Those would require their own matched definitions. Stable anonymous IDs do not confer computational semantics; their only purposes are addressing, inheritance, serialization and speciation bookkeeping.

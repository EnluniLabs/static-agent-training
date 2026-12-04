# Fixed-graph architecture control: validation result

**Result:** the index-only fixed-graph neural control reproduces the source Z+ in all 16 paired lifetime settings (six episodes each): two backends x two action policies x four lifetime modes. Full traces and learned weights match. Off-mode weights remain frozen; empirical-only updates leave embeddings fixed; structural-only updates leave expectation rows fixed. Source candidates remain unchanged. Control serialization contains no lambda terms.

The controller intentionally receives Z+'s developed graph, arrays and learning kernels. It is NOT an independently learned GRU and does NOT establish a neural discovery advantage. It validates the equivalence control needed before such a comparison. Full native CPU lifetime execution is supported through the existing C++ evaluator.

Lean verifies successor-table equivalence to a one-hot recurrent 0/1 matrix and the empty-slot case. It also verifies a generic multiround simulation implication, but the full floating-point/stochastic program-refinement theorem remains unproved. No positive architectural separation is claimed.

23 combined deterministic Python tests passed. No training campaign was launched. See the comparison specification for the pending independent generator and conventional feature-learning comparisons.

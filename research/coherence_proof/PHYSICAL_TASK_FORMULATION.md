# Refinement: physical tasks, quantum channels and coherent representations

Status: proposed formulation, not a proof of coherent-chain universality. This supplements, rather than silently changes, UNIVERSALITY_CONJECTURE.md.

## Why change the target?

A single prescribed trajectory says little about what would happen from other inputs. A transformation model should specify its behavior on an admissible input domain, including alternative actions, outcome statistics and successive use. Constructor theory provides task-level language; finite-dimensional quantum information provides concrete operational transformations and error measures. Neither by itself proves that the lambda recurrence realizes them.

## Constructor-theoretic layer

A task is specified by input/output attributes, schematically A={x_i -> y_i}. An attribute is a set of substrate states, not necessarily one fully specified microstate. A task's possibility is a physical statement about arbitrarily accurate and reliable repeatable performance by constructors, not merely the existence of one favorable trajectory or a halting program.

Proposed target: for a chosen effectively specified family of tasks and compositions, construct lambda structures and a fixed representational semantics that preserve specified input/output behavior and serial/parallel composition. For a semantics R, demand, where defined and physically meaningful,

    R(A ; B) ~ R(B) o R(A),
    R(A tensor B) ~ R(A) tensor R(B).

The equivalence ~ must be defined operationally, with approximation tolerances if relevant. These equations are requirements on a proposed representation, NOT properties already proved for the pair successor. Task specifications may be coarse-grained and may admit multiple implementations; they are not automatically single quantum channels.

Possibility requires separate physical justification. A syntactic lambda computation representing an impossible task is not a physical constructor for that task. A useful explanation should not assert that an impossible task is realizable. Representing a task as a specification and realizing it physically are distinct claims. Constructor theory's composition principle is itself part of that theoretical framework, not a consequence of this repository's coherence condition.

## Quantum operational layer

Restrict initially to finite-dimensional systems, computably specified preparations and channels, and finite action histories. A deterministic action a is a completely positive trace-preserving map Phi_a on density operators. Sequential evolution is

    rho_n = Phi_a_n o ... o Phi_a_1(rho_0).

A measurement with recorded outcomes uses an instrument {I_y}: completely positive trace-nonincreasing maps whose sum is trace preserving. For initial rho, outcome y has probability tr(I_y(rho)), and the normalized conditional output is I_y(rho)/tr(I_y(rho)) when that probability is nonzero. The model must predict the outcome distribution AND the postmeasurement state needed for later interventions. An autonomous deterministic chain can represent that distribution or a process description; it cannot be assumed to reproduce an arbitrary individual random outcome as a deterministic prerecorded trajectory.

For approximation, define d_diamond(Phi,Psi)=one-half ||Phi-Psi||_diamond. If every simulated primitive action channel has error at most epsilon_i, then the composed channel has error at most sum_i epsilon_i. This compares behavior on arbitrary input states including entanglement with a reference system.

Proof of the composition bound: telescope the difference of the two channel products into a sum of terms with one primitive difference each. Apply the triangle inequality and submultiplicativity of the diamond norm. Every surrounding channel has diamond norm one, leaving the sum of primitive errors; dividing by two gives the displayed bound. This is a channel-composition result, not a proof that the lambda construction supplies those channels.

## Revised open conjecture, with an explicit finite horizon

For every effectively specified finite-dimensional quantum process description P, finite horizon H and rational error epsilon>0, there is a uniformly constructible coherent structure plus a fixed non-simulating readout that represents the process on all admissible inputs and action histories up to H, within operational error epsilon, preserving the specified composition relationships. Any necessary macro steps, branching mechanism and resource growth must be stated.

To make this a theorem rather than a slogan, fix the process syntax, action interface, input-state interface, channel/instrument representation, readout grammar and error definition before construction. A channel description read from a chain is not enough if a separate unrestricted interpreter performs all composition: specify which compositional work the recurrence itself performs. A state-dependent sampler/readout cannot be silently added to a single autonomous successor chain.

The finite-horizon quantum conjecture is a distinct target, not claimed equivalent to exact infinite classical trajectory universality. Classical stochastic systems occur as a restricted operational case. No efficient classical simulation claim, representation of noncomputable amplitudes, or physical implementation of all mathematically expressible tasks is implied.

## Decisive remaining obligation

Exhibit a uniform realization of the chosen task/channel composition algebra using S(B,A)=(NF(B A),B), with the fixed readout and explicit branching/macro-step convention. Quantum theory specifies what correct behavior means. Constructor theory specifies the distinction between a task and its physical possibility. The lambda-realization construction remains unproved.

## Primary references

- Deutsch and Marletto, Constructor theory of information (2015): https://arxiv.org/abs/1405.5563 ; https://www.constructortheory.org/wp-content/uploads/2016/03/ct-info.pdf
- Watrous, The Theory of Quantum Information, channels and channel distance: https://johnwatrous.com/wp-content/uploads/TQI.pdf

Definitions above paraphrase these sources. The proposed linkage to the repository and open conjecture are our formulation, not claims established by those authors.

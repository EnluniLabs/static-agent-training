# Proofs: coherence, expressiveness and efficiency

Research notes, 2026-12-06. These are mathematical arguments for the idealized untyped lambda-calculus model; they are not Lean-verified results or empirical claims about the current agents.

## 1. Definitions

Application associates to the left. Write NF(M) for the beta-normal form of M, when it exists, modulo alpha-equivalence, and write M →* N for zero or more beta contractions. Uniqueness of normal forms follows from the Church–Rosser theorem.

The repository uses ordered seed pairs (A,B), with C = NF(B A) and the next pair (B,C). Thus, numbering terms from zero, the coherence law is

$$T_{i+1}=\operatorname{NF}(T_i T_{i-1}),\quad i\geq 1.$$

A general historical-selection chain instead uses

$$T_{i+1}=\operatorname{NF}(T_i T_{j_i}),\quad 0\leq j_i\leq i.$$

The inclusive upper bound allows self-application, as in the earlier CA/CB/CC comparison; exclude it if the definition requires strictly earlier terms. The selection rule may depend on the history, provided it is computable. The initial terms are closed. A chain stops if the required normal form does not exist; a finite implementation budget being exhausted does not prove nonexistence.

An environmental interpretation additionally requires a representational mapping. Computational expressiveness of an abstract chain is not by itself a proof that it constitutes an adequate physical explanation.

## 2. Structural restriction and counting

**Proposition 1 (unique continuation).** For a fixed ordered seed, at most one coherent chain of any given finite length exists.

**Proof.** The seed determines the first application; uniqueness of beta-normal forms determines the next term if it exists. Apply the same argument inductively to the new ordered pair. No independently chosen continuation is introduced. QED.

**Proposition 2 (historical selection).** Fix a seed and suppose the first reduction exists. After that reduction there are three term positions available. For n subsequent continuation steps, the number of candidate index histories is

$$3\cdot4\cdots(n+2)=\frac{(n+2)!}{2}.$$

Each step adds a position. Distinct positions may hold the same term and distinct histories may give identical chains; some may not normalize. Hence the expression is an upper bound on distinct valid chains, not a lower bound. If self-application is excluded the corresponding count is 2·3···(n+1) = (n+1)!.

Coherence has at most one valid continuation per seed, i.e. constant structural branching; general historical selection has O(i) candidate positions at stage i. Enumerating every position history has factorial growth. This is not a claim that a *specified* general recursive law is expensive to execute: a fixed law might select its index efficiently.

**Proposition 3 (conditional vanishing density).** Suppose a baseline admits m independent continuation choices at every step for n steps (m > 1), starting from a fixed seed. There are m^n baseline histories. A coherent restriction that selects a single history has relative density at most m^(-n). More generally, a restricted family permitting at most k choices at each step has relative density at most (k/m)^n, which tends to zero if k < m. The comparison is between histories in the same baseline space; it requires the stated branching and inclusion assumptions. It does not hold for every environment.

The factorial upper bound in Proposition 2 cannot establish vanishing density relative to a fixed exponential baseline: the bound eventually exceeds the baseline count. Nor does it prove that the actual number of valid general recursive chains grows factorially.

If arbitrary recursive rules are admitted, any prescribed finite index history can be realized by a computable rule (a finite lookup table followed by a default). Merely requiring computability does not exclude finite histories. Similarly, permitting an arbitrary initialization prefix allows any finite admissible prefix to precede a recursive continuation.

With infinitely many seeds, cardinality alone is not informative: both classes of finite chains are at most countable. The per-seed result remains valid. With a finite seed set S there are at most |S| coherent chains of any fixed length. A finite syntax-size cutoff on closed terms (using de Bruijn indices or alpha-equivalence) is one way to obtain such a set.

## 3. Computational universality of the fixed coherence law

**Theorem 1.** For every partial computable state transition f on natural numbers, there exist closed beta-normal seed terms and a fixed decoder such that the coherent recurrence simulates every defined step of f from a given initial state. In particular, any total computable sequence of natural numbers, or any sequence of effectively encoded finite objects, can be decoded from a coherent chain.

### 3.1 Computable state transition

By the standard lambda-definability theorem (equivalence of lambda-definable and partial recursive numerical functions), choose a closed untyped lambda term F representing f on Church numerals. For every defined transition, F applied to the normal-form numeral s reduces to the normal-form numeral f(s).

An arbitrary computable history-dependent transition can be reduced to this setting by encoding its finite history as a natural-number state and computing the next encoded history. Likewise, a total computable sequence a(n) can be generated by a transition on states encoding (n,a(n)). This is a standard state-augmentation construction and requires no finite bound on the size of a state.

### 3.2 A normal-form encoding of an arbitrary program

Let I = λz.z. Choose a variable a fresh for F, alpha-renaming bound variables as necessary. Define the syntactic translation E_a by

- E_a(x) = x;
- E_a(λx.M) = λx.E_a(M);
- E_a(M N) = a E_a(M) E_a(N).

Put Q = λa.E_a(F). Every application introduced by this translation has a variable at its head. Structural induction shows that Q is closed and beta-normal. Furthermore,

$$Q I\to^* F.$$

After substituting I for a, reduce the inserted identity applications, recursively under abstractions where necessary. Each original application node contributes one identity contraction. This reconstructs F syntactically, modulo alpha-equivalence, without having to normalize F itself.

### 3.3 A coherent state representation

Define the fixed closed normal-form auxiliary term

$$H=\lambda k\,q\,t\,r\,s\,x.\ x\,k\,q\,(q\,I\,s).$$

The variables t and r are deliberately unused. Define

$$U(s)=\lambda x.\ x\,H\,Q\,s.$$

For closed beta-normal states s, U(s) is closed and beta-normal. In particular, the state representation contains no active redex.

For consecutive states p and s, compute:

$$
\begin{aligned}
U(s)U(p)
&\to U(p)\,H\,Q\,s\\
&\to H\,H\,Q\,p\,Q\,s\\
&\to^{5}\lambda x.\ x\,H\,Q\,(Q\,I\,s)\\
&\to^*\lambda x.\ x\,H\,Q\,(F\,s)\\
&\to^*U(f(s)).
\end{aligned}
$$

The first two arrows are single beta contractions; the third line uses five. The last line exists when f(s) is defined. Since U(f(s)) is normal, it is the unique normal form of the original application.

Consequently,

$$\operatorname{NF}(U(s)U(p))=U(f(s)).$$

For the initial ordered pair use (U(s_0),U(s_0)); the repeated seed makes the state at index 1 equal to s_0, and subsequent terms represent f(s_0), f²(s_0), and so on. Alternatively, use (U(s_0),U(s_1)) when the first successor is already available. Induction proves the simulation for every defined transition.

### 3.4 Fixed decoding

Use the decoder

$$D=\lambda k\,q\,s.s.$$

Then U(s) D →* s in four beta contractions. D is independent of F, the history and the step number; it only extracts the stored state, rather than computing its successor.

For general encoded objects, a fixed effective decoding of the numeral or state representation is additionally required. To obtain a sequence output from an augmented state, use a fixed projection, such as the second component of (n,a(n)).

This completes the proof. QED.

### 3.5 Consequences and boundaries

A computable historical-selection law can be simulated by a coherent chain: encode the finite history, compute the selected application and its normal form, and store the updated history. Lambda syntax, index selection and a normal-order reducer are effectively encodable. This yields a computable transition on histories wherever the selected application normalizes.

The theorem establishes representability under a fixed recurrence, not literal equality of the simulated terms with the wrapper terms U(s), and not representability of noncomputable infinite sequences.

The program F is stored in the initial lambda terms, not in the decoder or an externally selected continuation. The proof therefore establishes that no extra recurrence law is required for computational expressiveness in unrestricted lambda calculus. It does not establish that the program is easy to discover, or that its initial encoding is a short explanation of the physical environment.

## 4. Simulation overhead and description complexity

**Theorem 2 (beta-contraction overhead).** Let a(F) be the number of application nodes in the chosen lambda term F. Suppose C_F(n) is the total number of beta contractions in selected terminating reductions of F s_i to s_(i+1), for n transitions between normal-form encoded states. There exists a reduction schedule for the coherent simulation with contraction count

$$C_{\mathrm{coh}}(n)\leq C_F(n)+n(8+a(F)).$$

**Proof.** The first three lines of the calculation in Section 3.3 cost seven contractions. Reconstructing F from Q I costs one contraction for the outer abstraction and a(F) contractions for the inserted identities. This can be done inside the wrapper before reducing F s_i. Then follow the chosen original reduction to the next normal-form state. Summation over n transitions proves the bound. QED.

For a fixed F the additive overhead is O(n), i.e. constant additional beta contractions per transition. Extracting each state, if needed, adds four further contractions per extraction.

Important limitations:

- This is an existence bound for a particular reduction schedule. It is not a bound on every strategy, including the repository's stochastic redex selector.
- A beta contraction can copy large terms. Constant extra contraction count does not imply constant extra wall-clock time, memory or AST-size overhead.
- The bound compares against the lambda-encoded transition F on the same encoded state representation. Encoding histories, interpreting general laws, and decoding domain objects may themselves have costs.
- The simulator can exceed the repository's finite term-size and contraction budgets; this theorem concerns ideal, unrestricted terms.

**Corollary (description overhead).** In the ordinary named-variable AST-node measure, Q has O(|F|) nodes and U(s) has O(|F|+|s|) nodes: each original application adds only a constant number of nodes. This is a syntactic size bound, not a universal bit-complexity claim. A binary encoding of variables or de Bruijn indices may have different costs.

For a fixed coherent seed and a fixed effective reducer, a finite chain of length n can be described by the seed, the recurrence and n. In a standard self-delimiting description model, its Kolmogorov complexity is at most the description complexity of the seed plus O(log(n+2)), up to a fixed constant (using a standard encoding of n). Reconstruction need not be computationally cheap.

A fixed computable general recurrence has a similar description bound once its rule and initial data are supplied. The distinctive feature of coherence is the absence of a separately chosen continuation law, not exclusive possession of algorithmic compressibility. The theorem also shows why this does not automatically imply a learning advantage: the information in F can be moved into the seed.

## 5. Bridging, coactivation and explanation

The current research architecture permits coherent subagents, probabilistic representational associations and coherent bridges that learn which subagents to activate. A bridge can be viewed as a candidate explanation of the conditions under which other explanations apply. Long-range dependencies may be represented through stored state, reactivation of other coherent structures, or composition of such structures.

The universality theorem does not require bridging. It establishes a baseline result against which the compositional architecture can be studied. It does not prove that the implemented bridge can realize every general recursive dependency under its actual activation constraints, or that network-level search avoids combinatorial explosion.

The principle of comprehensibility remains conjectural: physical environments admit adequate coherent representations (possibly networks), where the representational mapping preserves relevant possibilities, impossibilities and predictive relationships, rather than merely reproducing a finite observed history. Computational universality alone is insufficient to establish this physical claim, explanatory compression, or discoverability.

## 6. Summary of status

| Claim | Status |
|---|---|
| Unique coherent continuation per fixed seed | Proved in the ideal model |
| Factorial count of unrestricted historical index histories | Proved under the stated selection convention; upper bound on valid distinct chains |
| Vanishing relative density | Proved conditionally under common baseline branching assumptions |
| Simulation of arbitrary computable state transitions with closed normal-form seeds | Constructive proof |
| Fixed decoder independent of the simulated law | Constructive proof |
| Constant additional beta contractions per step for a fixed encoded F | Proved for an explicit reduction schedule |
| Actual runtime or learning advantage over general recursion | Not established |
| Expressive equivalence of the implemented constrained bridge network | Not established |
| Physical principle of comprehensibility | Conjecture |

## Background and verification

Standard background used: Church–Rosser (uniqueness of beta-normal forms) and the classical equivalence of lambda-definable and partial recursive numerical functions. See H. P. Barendregt, *The Lambda Calculus: Its Syntax and Semantics*, and standard computability texts. The wrapper construction and overhead accounting above are given explicitly rather than inferred from universality alone.

The arguments are paper-and-pencil proofs and have not been machine-checked in Lean. No change to training code or runtime configuration is made by this document.

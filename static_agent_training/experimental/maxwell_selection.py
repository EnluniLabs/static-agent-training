"""Optional selection using proximity rank, without changing the task.

Retain the top quarter globally. Use the remaining survivor places for
the best unrepresented species, then fill any vacancies in rank order.
Spread offspring evenly over the top quarter, maintaining the existing
intra-parent mutations and species assignment.
"""
def competition_plan(rank, assignments):
    size = len(assignments)
    if len(rank) != size or set(rank) != set(range(size)) or size < 2:
        raise ValueError("Expected a ranked permutation of a population of at least two")
    limit = max(1, size // 2)
    parents = list(rank[:max(1, size//4)])
    survivors = parents.copy()
    represented = {assignments[i] for i in parents}
    for i in rank:
        if len(survivors) >= limit:
            break
        if assignments[i] not in represented:
            represented.add(assignments[i])
            survivors.append(i)
    selected = set(survivors)
    survivors.extend(i for i in rank if i not in selected)
    survivors = survivors[:limit]
    return survivors, [parents[j % len(parents)] for j in range(size - limit)]


def unique_first(rank, values):
    """Prefer one representative per distinct replay before repeating a rollout.

    The 13 counters are a behavioral proxy. Equality does not imply identical
    genotypes. Never reuse one model's adapted covering for another model.
    """
    first, repeats, seen = [], [], set()
    for i in rank:
        key = tuple(values[i])
        (repeats if key in seen else first).append(i)
        seen.add(key)
    return first + repeats, len(first)


def adapt_offspring(parents, rank, finalists):
    """One extra child for upper-half finalists, taken from the lower half."""
    result = parents.copy()
    k = min(finalists,len(set(parents))) // 2
    for better,worse in zip(rank[:k],rank[k:2*k]):
        if worse in result:
            result[result.index(worse)] = better
    return result

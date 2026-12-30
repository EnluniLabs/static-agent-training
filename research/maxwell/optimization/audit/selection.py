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

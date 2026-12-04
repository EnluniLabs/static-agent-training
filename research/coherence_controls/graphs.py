"""Matched deterministic substrates. Lambda metadata never enters the runtime."""
from collections import Counter
import random
from static_agent_training.experimental.agent_z import Structure
from static_agent_training.initialize import Config,generate_term

ARMS=('lambda','arbitrary_fixed','degree_matched','topology_matched')

def lambda_graph(seed,initial_pairs=4):
    rng=random.Random(seed);config=Config()
    seeds=[(generate_term(rng,config),generate_term(rng,config)) for _ in range(initial_pairs)]
    graph,stops=Structure.develop(seeds,budget=64,seed=seed,max_nodes=256,max_transitions=32)
    ids=tuple(graph.pairs);index={q:i for i,q in enumerate(ids)}
    return dict(nodes=len(ids),edges=[index.get(graph.successors.get(q),-1) for q in ids],lambda_pairs=dict(graph.pairs),lambda_successors=dict(graph.successors),seeds=seeds,development_stops=stops)

def substrate(base,arm,seed):
    n=base['nodes'];original=list(base['edges']);rng=random.Random(seed)
    if arm=='lambda':edges=original[:]
    elif arm=='arbitrary_fixed':edges=[rng.randrange(n) if t>=0 else -1 for t in original]
    elif arm=='degree_matched':
        sources=[i for i,t in enumerate(original) if t>=0];targets=[original[i] for i in sources];rng.shuffle(targets);edges=original[:]
        for s,t in zip(sources,targets):edges[s]=t
    elif arm=='topology_matched':
        permutation=list(range(n));rng.shuffle(permutation);edges=[-1]*n
        for s,t in enumerate(original):edges[permutation[s]]=permutation[t] if t>=0 else -1
    else:raise ValueError('Unknown substrate arm')
    if len(edges)!=n or any(type(t)is not int or not -1<=t<n for t in edges):raise ValueError('Invalid deterministic graph')
    if sum(t>=0 for t in edges)!=sum(t>=0 for t in original):raise AssertionError('Outdegree/terminal budget changed')
    if arm=='degree_matched':
        assert Counter(t for t in edges if t>=0)==Counter(t for t in original if t>=0)
        assert [t>=0 for t in edges]==[t>=0 for t in original]
    return dict(nodes=n,edges=edges,arm=arm,generator_seed=seed,changed_edges=sum(a!=b for a,b in zip(edges,original)))

def statistics(graph):
    edges=graph['edges'];n=len(edges);cycles=set();distances=[]
    for start in range(n):
        seen={};path=[];q=start
        while q>=0 and q not in seen:
            seen[q]=len(path);path.append(q);q=edges[q]
        if q>=0:
            cycle=path[seen[q]:];cycles.add(tuple(sorted(cycle)))
        distances.append(len(path))
    return dict(nodes=n,edges=sum(t>=0 for t in edges),terminals=sum(t<0 for t in edges),self_loops=sum(i==t for i,t in enumerate(edges)),cycle_lengths=sorted(len(c) for c in cycles),max_distinct_path=max(distances),indegrees=sorted(Counter(t for t in edges if t>=0).get(i,0) for i in range(n)))

def fixed_logits(graph):
    n=graph['nodes'];return [[1000. if j==(target if target>=0 else n) else -1000. for j in range(n+1)] for target in graph['edges']]

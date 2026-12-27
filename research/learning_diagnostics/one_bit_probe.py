"""Small conditional search benchmark, separate from the agent and its training."""
import numpy as np
from oriented_goal_audit import VIEWS, NEXT, NAMES, fixed_search, baseline
from static_agent_training.experimental.oriented_light_grid import eligible_tasks, task_split, observation


def bits(tasks):
    return (np.asarray([observation(s,g) for s,g in tasks])[:,None] >> np.arange(23,-1,-1)) & 1


def outcomes(tasks,plan):
    pose, goal = np.array(tasks).T
    success = np.zeros(len(goal),bool)
    for a in plan:
        pose = NEXT[a,pose]
        success |= VIEWS[pose] == VIEWS[goal]
    return success


def probe(axis):
    split=task_split(11)
    tr=np.array(eligible_tasks(tuple(split['training']),axis))
    test=np.array(eligible_tasks(tuple(split['assessment']),axis))
    flags=bits(tr)
    choices=[]
    for j in range(24):
        groups=[tr[flags[:,j]==v] for v in (0,1)]
        if any(len(g)==0 for g in groups):
            continue
        plans=[fixed_search(g) for g in groups]
        choices.append((sum(outcomes(g,p).sum() for g,p in zip(groups,plans)),j,plans))
    hits,j,plans=max(choices)
    # Counterfactual control exactly integrates the same-start decoy distribution.
    start=test[:,0]
    bt=bits(test)[:,j]
    pb=np.bincount(start,weights=bt)[start]/np.bincount(start)[start]
    a,b=[outcomes(test,p) for p in plans]
    return dict(axis=axis,significant_first_bit_index=int(j),plans=[[NAMES[x] for x in p] for p in plans],
                train=float(hits/len(tr)),held=float(np.where(bt,b,a).mean()),
                decoy=float(((1-pb)*a+pb*b).mean()),blind=baseline(test,fixed_search(tr)))


if __name__=='__main__':
    for axis in ['mixed','horizontal','vertical']:
        print(probe(axis))

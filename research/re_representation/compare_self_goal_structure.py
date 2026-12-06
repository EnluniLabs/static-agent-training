import json,time
from pathlib import Path
from collections import Counter
from datetime import datetime
from static_agent_training.experimental.agent_z_experiment import read_z_artifact
from static_agent_training.experimental.agent_s_plus import AgentSPlus,evaluate
from static_agent_training.experimental.agent_s_experiment import grid
n=Path(Path('runs/AGENT_S_PLUS_SELF_SCORED_CURRENT_RUN.txt').read_text().strip());o=Path(Path('runs/AGENT_S_PLUS_MULTISEED_CURRENT_RUN.txt').read_text().strip())/'seed-11/left'
while not (n/'snapshots/01000.json.gz').exists():time.sleep(2)
out=Path('runs')/('self-goal-structure-'+datetime.now().strftime('%Y%m%d-%H%M%S'));out.mkdir();results={}
for name,p in [('self-scored',n),('goal-only',o)]:
 m=AgentSPlus.from_data(read_z_artifact(p/'snapshots/01000.json.gz'));b=m.base;edges={i:j for i,(j,s) in enumerate(zip(b.plan['next'],b.plan['status'])) if j>=0 and s==0};seen=set();cycles=[]
 for q in range(len(b.ids)):
  path=[];ix={};c=q
  while c in edges and c not in seen and c not in ix:ix[c]=len(path);path.append(c);c=edges[c]
  if c in ix:cycles.append(path[ix[c]:])
  seen.update(path)
 r=evaluate(m,grid(tuple(range(-20,21)),'left'),seed=81001,learning='off',trace=True);t=r.pop('trace');cnt=Counter(x['pair'] for x in t);cyclic={b.ids[i] for cycle in cycles for i in cycle}
 d=dict(pairs=len(b.ids),terms=len(b.term_ids),links=len(edges),cycle_lengths=[len(x) for x in cycles],junctions=sum(v>1 for v in Counter(edges.values()).values()),active_pairs=len(cnt),active_results=len(set(x['result'] for x in t if x.get('result'))),action_pairs=len(set(x['pair'] for x in t if x.get('mode')=='action')),top_pair_share=cnt.most_common(1)[0][1]/len(t),cyclic_execution_share=sum(x['pair'] in cyclic for x in t)/len(t),goal_success=r['successes']/r['episodes'],actions_per_episode=r['actions']/r['episodes'],tests_per_episode=r['tested']/r['episodes'],source=str(p/'snapshots/01000.json.gz'),stats=r)
 results[name]=d;print(name,json.dumps(d),flush=True)
write=out/'comparison.json';write.write_text(json.dumps(results,indent=2));print('OUTPUT',write,flush=True)

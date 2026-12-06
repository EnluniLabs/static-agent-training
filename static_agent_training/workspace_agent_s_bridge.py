"""Workspace adapters for native S bridges and separately frozen specialist banks."""
from .experimental.agent_s_bridge import AgentSBridge,evaluate,retain_lifetime
from .workspace_agent_s import graph as specialist_graph
from .experimental.probability import softmax

def build(snapshot):return AgentSBridge.from_data(snapshot)
def evaluate_frozen(model,tasks,*,seed):return evaluate(model,tasks,seed=seed)
def graph(model):
 nodes=[];edges=[];core=model.core
 for bit in range(model.width):nodes.append(dict(id=f'input:{bit}',label=f'Bridge input {bit}',kind='input',region=0))
 for i,q in enumerate(core.ids):
  nodes.append(dict(id='bridge:'+q,label=f'Bridge pair {i+1}',kind='state',pair_id=q))
  for bit in sorted(range(model.width),key=lambda j:-abs(core.embedding[i][j+1]))[:4]:edges.append(dict(source=f'input:{bit}',target='bridge:'+q,kind='embedding',value=core.embedding[i][bit+1]))
  c=core.plan['result'][i];n=core.plan['next'][i]
  if c>=0:edges.append(dict(source='bridge:'+q,target='bridge-term:'+core.term_ids[c],kind='successor',value=1,measure='NF(B A)'))
  if n>=0:edges.append(dict(source='bridge:'+q,target='bridge:'+core.ids[n],kind='successor',value=1,measure='(C,B)'))
 for i,t in enumerate(model.term_ids):
  nodes.append(dict(id='bridge-term:'+t,label=f'Internal result {i+1}',kind='state',term_id=t))
  p=softmax(model.target_logits[i])
  for j in sorted(range(len(p)),key=lambda j:-p[j])[:4]:
   bank,q=model.targets[j];target='bridge:'+q if bank==len(model.parents) else f'bank:{bank}:'+q
   edges.append(dict(source='bridge-term:'+t,target=target,kind='prediction',value=p[j],measure='internal anchor activation; no physical output'))
 for bank,parent in enumerate(model.parents):
  g=specialist_graph(parent)
  for node in g['nodes']:nodes.append(dict(node,id=f'bank:{bank}:'+node['id'],label=f'Frozen bank {bank+1}: '+node['label']))
  for edge in g['edges']:edges.append(dict(edge,source=f'bank:{bank}:'+edge['source'],target=f'bank:{bank}:'+edge['target']))
 return dict(nodes=nodes,edges=edges,sensory_partitions=1,action_policy='internal bridge / frozen S banks / batch',connection_limit=4)
def attempt(model,start,goal,seed,learning,mode='input-evidence',*,environment='original',action_policy='batch'):
 if learning and mode not in ('empirical','off'):raise ValueError('S bridge supports empirical lifetime learning')
 if environment!='original' or action_policy!='batch':raise ValueError('S bridge uses original number-line batch actions')
 enabled=learning and mode!='off';result=evaluate(model,[(start,goal)],seed=seed,trace=True,learning=mode if enabled else 'off',return_weights=enabled);groups={}
 if enabled:model.__dict__.update(retain_lifetime(model,result).__dict__)
 for e in result['trace']:groups.setdefault(e['round'],[]).append(e)
 frames=[dict(position=start,actions=0,label='Bridge sensory activation',done=False)]
 for events in groups.values():
  tail=events[-1];frames.append(dict(position=tail['position'],actions=tail['actions'],label='Internal bridge / frozen S execution',done=False,emissions=events,active_pairs=[dict(region=e['region'],pair=e['pair'],bank=e['bank']) for e in events],current_pairs=[dict(region=e['region'],pair=e['next_pair'],bank=e['bank']) for e in events if e['next_pair'] is not None]))
 frames[-1].update(done=True,success=bool(result['successes']),reason='target' if result['successes'] else 'action_limit' if result['actions']>=12 else 'round_limit')
 return frames,result['tested'] if enabled else 0,0

"""Native workspace graph/playback for J and S+ (including J bridges)."""
from .experimental.agent_j import AgentJ,evaluate as evaluate_j
from .experimental.agent_j_bridge import AgentJBridge,evaluate as evaluate_bridge
from .experimental.agent_s_plus import AgentSPlus,evaluate as evaluate_plus
from .experimental.agent_s_bridge import identity

def build(data):
 classes={AgentJ.schema:AgentJ,AgentJBridge.schema:AgentJBridge,AgentSPlus.schema:AgentSPlus};return classes[data['schema_version']].from_data(data)
def graph(model):
 if isinstance(model,AgentJBridge):
  from .workspace_agent_s_bridge import graph
  return graph(model)
 from .workspace_agent_s import graph
 if isinstance(model,AgentJ):return graph(model)
 from .experimental.agent_s import AgentS
 return graph(AgentS.from_data(model.base.to_data()|dict(embedding=model.embedding,expectations=model.expectations)))
def attempt(model,start,goal,seed,learning,mode='input-evidence',*,environment='original',action_policy='batch'):
 if action_policy!='batch':raise ValueError('Batch physical actions required')
 bridge=isinstance(model,AgentJBridge);mode={'both':'global','structural':'global','empirical':'local-legacy','input':'local','input-evidence':'local'}.get(mode,mode) if not bridge else ('input-evidence' if mode in ('both','input','input-evidence') else mode)
 enabled=learning and mode!='off';call=evaluate_bridge if bridge else evaluate_j if isinstance(model,AgentJ) else evaluate_plus
 kwargs={'return_weights':enabled} if bridge else {'return_state':enabled};r=call(model,[(start,goal)],seed=seed,learning=mode if enabled else 'off',environment=environment,trace=True,**kwargs)
 if enabled:
  if bridge:
   data=model.to_data();data['controller']['embedding']=r['embedding']
   for i,p in enumerate(data['parents']):p['embedding']=r['bank_embeddings'][i];p['expectations']=r['bank_expectations'][i]
   data['parent_ids']=[identity(AgentJ.from_data(p)) for p in data['parents']];updated=AgentJBridge.from_data(data)
  else:updated=type(model).from_data(r['state'])
  model.__dict__.clear();model.__dict__.update(updated.__dict__)
 groups={}
 for e in r['trace']:groups.setdefault(e['round'],[]).append(e)
 frames=[dict(position=start,actions=0,label='Initial sensory activation',done=False)]
 for events in groups.values():
  last=events[-1];frames.append(dict(position=last['position'],actions=last['actions'],label='Native lambda execution',done=False,emissions=events,active_pairs=[dict(region=e['region'],pair=e['pair']) for e in events],current_pairs=[dict(region=e['region'],pair=e['next_pair']) for e in events if e['next_pair']]))
 frames[-1].update(done=True,success=bool(r['successes']),reason='target' if r['successes'] else 'action_limit' if r['actions']>=12 else 'round_limit')
 return frames,r['tested'] if enabled else 0,0

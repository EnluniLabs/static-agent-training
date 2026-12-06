"""Agent S native workspace playback and pair-to-result-term brain graph."""
from .experimental.agent_s import AgentS,evaluate
from .experimental.agent_z_kernels import sigmoid
from .experimental.probability import softmax

def build(snapshot):return AgentS.from_data(snapshot)

def graph(model):
 nodes=[];edges=[]
 for bit in range(model.width):
  nodes.append(dict(id=f'input:{bit}',label=f'Input bit {bit}',kind='input',region=bit%model.regions))
  nodes.append(dict(id=f'output:{bit}',label=f'Expectation bit {bit}',kind='output'))
  for i in sorted(range(len(model.ids)),key=lambda i:-abs(model.embedding[i][bit+1]))[:4]:edges.append(dict(source=f'input:{bit}',target=model.ids[i],kind='embedding',value=model.embedding[i][bit+1]))
 for i,q in enumerate(model.ids):
  nodes.append(dict(id=q,label=f'Input pair {i+1}',kind='state',pair_id=q,bias=model.embedding[i][0]))
  c=model.plan['result'][i];target=model.plan['next'][i]
  if c>=0:edges.append(dict(source=q,target='term:'+model.term_ids[c],kind='successor',value=1,measure='NF(B A)'))
  if target>=0:edges.append(dict(source=q,target=model.ids[target],kind='successor',value=1,measure='evolved successor' if model.schema=='crt-agent-j-free-links-v1' else 'next pair (C,B)'))
 for i,t in enumerate(model.term_ids):
  nodes.append(dict(id='term:'+t,label=f'Shared result term {i+1}',kind='state',term_id=t,action_probability=sigmoid(model.mode_logits[i][0])))
  for bit in sorted(range(model.width),key=lambda j:-abs(model.expectations[i][j]))[:4]:edges.append(dict(source='term:'+t,target=f'output:{bit}',kind='prediction',value=sigmoid(model.expectations[i][bit]),measure='term expectation probability'))
  for action,p in enumerate(softmax(model.action_logits[i])):edges.append(dict(source='term:'+t,target=f'action:{action}',kind='output',value=p,measure='evolved categorical action probability'))
 nodes.extend(dict(id=f'action:{a}',label=f'Physical signal {a+0x70:02x}',kind='output') for a in range(9))
 return dict(nodes=nodes,edges=edges,sensory_partitions=model.regions,action_policy='beta-derived result term; evolved categorical actions',connection_limit=4)

def attempt(model,start,goal,seed,learning,mode='input-evidence',*,environment='original',action_policy='batch'):
 if environment!='original' or action_policy!='batch':raise ValueError('Agent S supports original number-line batch execution')
 if learning and mode not in ('empirical','input','input-evidence','off'):raise ValueError('Agent S supports empirical-only lifetime learning')
 enabled=learning and mode!='off';r=evaluate(model,[(start,goal)],seed=seed,learning=mode if enabled else 'off',trace=True,return_weights=enabled)
 if enabled:model.expectations=r['expectations'];model.embedding=r['embedding']
 frames=[dict(position=start,actions=0,label='Initial pair embedding',done=False)]
 by_round={}
 for e in r['trace']:by_round.setdefault(e['round'],[]).append(e)
 for events in by_round.values():
  tail=events[-1];mapped=[dict(e,chain=dict(region=e['region'],pair=e['pair']),successor=e['next_pair'],mismatched_bits=e['mismatches']) for e in events]
  frames.append(dict(position=tail['position'],actions=tail['actions'],label='Beta reduction / shared term interpretation',done=False,emissions=mapped,active_pairs=[dict(region=e['region'],pair=e['pair']) for e in events],current_pairs=[dict(region=e['region'],pair=e['next_pair']) for e in events if e['next_pair'] is not None],tested=sum(e['observation'] is not None for e in events),correct=sum(e['mismatches']==0 for e in events)))
 frames[-1].update(done=True,success=bool(r['successes']),reason='target' if r['successes'] else 'action_limit' if frames[-1]['actions']>=12 else 'round_limit' if r['rounds']>=64 else 'chains_ended')
 return frames,r['tested'] if enabled else 0,0

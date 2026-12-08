"""Evolutionary pilot of a real lambda bridge across frozen original/adapted covers."""
import argparse,random,json
from pathlib import Path
from ..evolution import TrainingConfig,partitions
from ..structure_profiles import apply_structure_arguments
from ..initialize import generate_term
from ..mutation import mutate_seed_pairs
from ..experiment import write_json
from .agent_z_experiment import read_z_artifact
from .agent_s_plus import AgentSPlus
from .agent_s_plus_lambda_bridge import AgentSPlusLambdaBridge,materialize
from .agent_s_bridge import evaluate
from .agent_s_bridge_experiment import build,sample
from .agent_s_plus_environment import RewiredNumberLine

def run(source,output,*,population=32,generations=20,episodes=128,seed=7):
 output=Path(output);output.mkdir(parents=True,exist_ok=False);source=Path(source);raw=source.read_bytes()
 adapted=AgentSPlus.from_data(read_z_artifact(source));covers=[adapted.reset_covering(),adapted];parents=[materialize(m) for m in covers];unchanged=[m.to_data() for m in parents]
 rng=random.Random(seed);config=apply_structure_arguments(TrainingConfig(),{'structure_preset':'baseline'});env=RewiredNumberLine.create();split=partitions(seed,include_zero=True,environment='original')
 write_json(output/'config.json',dict(source=str(source),population=population,generations=generations,episodes_per_environment=episodes,seed=seed,direction='left',training_environments=['original',env.to_data()],learning='bridge evolution only',backend='native CPU',frozen_coverings=True))
 members=[]
 for _ in range(population):
  seeds=[(generate_term(rng,config.mutation.generator),generate_term(rng,config.mutation.generator)) for _ in range(config.initial_pairs)];budgets=[config.chain_budget]*len(seeds);m,stops=build(seeds,budgets,rng,config,parents=parents);members.append((m,seeds,budgets,stops))
 history=[]
 for gen in range(generations):
  tasks=sample(f'cover-lambda:{seed}:train:{gen}',episodes,split['training'],'left',1,40)
  scores=[sum(evaluate(m,tasks,seed=f'cover-lambda:{seed}:{gen}',environment=world)['successes'] for world in ['original',env]) for m,*_ in members]
  ranks=sorted(range(population),key=lambda i:-scores[i]);champ=members[ranks[0]][0]
  held=sample(f'cover-lambda:{seed}:held',episodes,split['assessment'],'left',1,40)
  row=dict(generation=gen+1,mean=sum(scores)/(population*episodes*2),best=scores[ranks[0]]/(episodes*2),held_original=evaluate(champ,held,seed='cover-lambda:held',environment='original')['successes']/episodes,held_rewired=evaluate(champ,held,seed='cover-lambda:held',environment=env)['successes']/episodes)
  history.append(row);write_json(output/'history.json',history);write_json(output/'champion.json.gz',AgentSPlusLambdaBridge(covers,champ).to_data());print(row,flush=True)
  pool=[members[i] for i in ranks[:max(1,population//4)]];children=[pool[0]]
  while len(children)<population:
   parent,seeds,budgets,stops=rng.choice(pool);mut=config.mutation;probs=dict(subtree=mut.subtree_probability,term=mut.term_probability,insert=mut.insertion_probability,delete=mut.deletion_probability);selected={k:rng.random()<p for k,p in probs.items()};newseeds,newbudgets,_=mutate_seed_pairs(seeds,budgets,config=mut,selected=selected,seeds={k:rng.getrandbits(64) for k in probs});same=newseeds==seeds and newbudgets==budgets
   child,stops=build(newseeds,newbudgets,rng,config,parents=parents,parent=parent,inherited_structure=(parent.structure,stops) if same else None,mutate_weights=rng.random()<mut.weight_probability);children.append((child,newseeds,newbudgets,stops))
  members=children
  write_json(output/'checkpoint.json.gz',dict(generation=gen+1,rng=rng.getstate(),population=[dict(individual=m.to_data(),seeds=s,budgets=b,stops=t) for m,s,b,t in members],history=history))
 assert [p.to_data() for p in parents]==unchanged and source.read_bytes()==raw
 write_json(output/'summary.json',dict(status='completed',history=history,frozen_banks_unchanged=True,source_unchanged=True))
 return output
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--source',required=True);p.add_argument('--output',required=True);a=p.parse_args();run(a.source,a.output)

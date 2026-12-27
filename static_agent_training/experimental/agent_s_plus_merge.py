"""Direct S/S+ repertoire union, without bridge modules or specialist banks."""
import argparse,hashlib,json
from pathlib import Path
from .agent_s import AgentS
from .agent_s_plus import AgentSPlus
from .agent_z_experiment import read_z_artifact
from ..experiment import write_json

def materialized_source(model):
 if isinstance(model,AgentSPlus):
  data=model.base.to_data();data.update(embedding=model.embedding,expectations=model.expectations);return AgentS.from_data(data)
 if isinstance(model,AgentS):return AgentS.from_data(model.to_data())
 raise ValueError('Expected an S or S+ specialist, not a bridge')

def merge_agents(first,second):
 first,second=map(materialized_source,(first,second))
 for attr in ['width','regions','balanced_input','reduction_budget','max_nodes','action_count']:
  if getattr(first,attr)!=getattr(second,attr):raise ValueError('Specialists must share '+attr)
 pairs=dict(sorted(dict(first.pairs|second.pairs).items()));terms=dict(sorted(dict(first.terms|second.terms).items()))
 def rows(name,keys,input_rows=False):
  result=[]
  for key in keys:
   values=[]
   for parent in [first,second]:
    index=parent.index if input_rows else parent.output_index
    if key in index:values.append(getattr(parent,name)[index[key]])
   result.append(values[0][:] if len(values)==1 else [a*.5+b*.5 for a,b in zip(*values)])
  return result
 merged=AgentS(pairs,rows('embedding',pairs,True),rows('expectations',terms),rows('action_logits',terms),rows('mode_logits',terms),terms=terms,regions=first.regions,width=first.width,balanced_input=first.balanced_input,reduction_budget=first.reduction_budget,max_nodes=first.max_nodes,reduction_seed=first.reduction_seed,action_count=first.action_count)
 return AgentSPlus(merged)

def population(model,copies=1):
 if type(copies)is not int or copies<1:raise ValueError('Positive population size required')
 # Each existing pair is an explicit zero-development-budget seed. Unchanged
 # children retain the exact merged structure; ordinary structural mutations
 # develop from these seeds using the established evolutionary machinery.
 row=dict(individual=model.to_data(),seeds=list(model.base.pairs.values()),budgets=[0]*len(model.ids),stops=[])
 return dict(schema_version='crt-agent-s-plus-population-v1',name='Directly merged S+ specialists',source_type='direct_repertoire_union',config=dict(model='agent-s-plus',environment='original',sensory_partitions=model.regions),members=[dict(row) for _ in range(copies)])

def main():
 parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('first',type=Path);parser.add_argument('second',type=Path);parser.add_argument('--output',type=Path,required=True);parser.add_argument('--copies',type=int,default=1);args=parser.parse_args()
 if args.output.exists():parser.error('Choose a new output file')
 models=[]
 for path in [args.first,args.second]:
  d=read_z_artifact(path);models.append(AgentSPlus.from_data(d) if d.get('schema_version') in (AgentSPlus.schema,AgentSPlus.legacy_schema) else AgentS.from_data(d))
 merged=merge_agents(*models);data=population(merged,args.copies);data['merge']=dict(method='Canonical pair/term union; arithmetic mean of shared parameter rows; retain unique rows',normalization_seed='Retain first specialist reduction_seed; a single merged model has a single seed',sources=[dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest()) for path in [args.first,args.second]],shared_pairs=len(set(models[0].ids)&set(models[1].ids)),initial_population='Identical merged candidates; no unrelated random agents')
 write_json(args.output,data);print(json.dumps(dict(pairs=len(merged.ids),terms=len(merged.term_ids),copies=args.copies,output=str(args.output))))
if __name__=='__main__':main()

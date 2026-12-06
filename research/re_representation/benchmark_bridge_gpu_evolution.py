"""Real bridge trace parity and full copied-generation timing."""
import argparse,json,time,copy
from pathlib import Path
from static_agent_training.experimental.agent_z_experiment import read_z_artifact
from static_agent_training.experimental.agent_s_bridge import AgentSBridge,evaluate
from static_agent_training.experimental.agent_s_bridge_resident import ResidentBridge
from static_agent_training.experimental.agent_s_bridge_experiment import run
from static_agent_training.experimental.agent_s_bridge_population_eval import PROTOCOL
from static_agent_training.experiment import write_json

def benchmark(source,output):
 out=Path(output);out.mkdir(parents=True,exist_ok=True);source=Path(source);payload=source.read_bytes();(out/'source-checkpoint.json.gz').write_bytes(payload);original=read_z_artifact(out/'source-checkpoint.json.gz');start=len(original['history']);models=[AgentSBridge.from_data(x['individual']) for x in original['population'][:16]];gpu=ResidentBridge(models);tasks=[(0,-15),(0,15),(-20,20),(20,-20),(4,4),(0,-1)]
 jobs=[(i,t,f'bridge-real:{i}:{e}') for i in range(16) for e,t in enumerate(tasks)];result=gpu.evaluate(jobs,trace=True)
 for k,(i,t,s) in enumerate(jobs):
  ref=evaluate(models[i],[t],seed=s,learning='off',trace=True);assert result['traces'][k]==ref['trace'],k;assert all(ref[n]==v for n,v in result['rows'][k].items()),k
 write_json(out/'validation.json',dict(real_trace_jobs=len(jobs),full_trace_and_stats_exact=True));print('REAL TRACE PARITY',len(jobs),flush=True);del models,gpu,result
 results={}
 for backend in ['native','gpu']:
  directory=out/backend;directory.mkdir(exist_ok=True);saved=copy.deepcopy(original);settings=dict(saved['settings']);settings['backend']=backend
  if backend=='gpu':settings['evaluation_protocol']=PROTOCOL
  else:settings.pop('evaluation_protocol',None)
  saved['settings']=settings;write_json(directory/'checkpoint.json.gz',saved,fast=True);parents=[AgentSBridge.from_data(saved['population'][0]['individual']).parents][0];kw={k:v for k,v in settings.items() if k!='parent_ids'};kw['generations']=start+1;t=time.perf_counter();r=run(directory=directory,parents=parents,resume=True,**kw);wall=time.perf_counter()-t;timing=json.loads((directory/'timings'/f'{start+1:05d}.json').read_text());results[backend]=dict(timing=timing,wall_including_load=wall,history=r['history'][-1]);write_json(out/'partial.json',results);print(backend,results[backend],flush=True)
 assert source.read_bytes()==payload;write_json(out/'summary.json',dict(status='completed',validation_jobs=96,results=results,population=original['settings']['population'],episodes=original['settings']['episodes'],source_unchanged=True,note='native arm uses historical serial RNG, GPU has explicitly versioned independent episodes; throughput comparison, not identical histories'))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('source');p.add_argument('output');a=p.parse_args();benchmark(a.source,a.output)

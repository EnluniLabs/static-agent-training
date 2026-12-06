"""Complete-generation copied-checkpoint performance and evolution parity."""
from pathlib import Path
import argparse,json,time,copy
from static_agent_training.experimental.agent_s_plus_training import run
from static_agent_training.experimental.agent_z_experiment import read_z_artifact
from static_agent_training.experimental.agent_s_plus_population_eval import PROTOCOL
from static_agent_training.experiment import write_json

def benchmark(source,output):
 source=Path(source);payload=source.read_bytes();out=Path(output);out.mkdir(parents=True,exist_ok=True);(out/'source-checkpoint.json.gz').write_bytes(payload);original=read_z_artifact(out/'source-checkpoint.json.gz');start=len(original['history']);target=start+3;results={}
 for backend in ['native','cpu-batch','gpu']:
  directory=out/backend;directory.mkdir();saved=copy.deepcopy(original);settings=dict(saved['settings']);settings['backend']=backend
  if backend=='native':settings.pop('evaluation_protocol',None)
  else:settings['evaluation_protocol']=PROTOCOL
  saved['settings']=settings;write_json(directory/'checkpoint.json.gz',saved,fast=True);kwargs=settings|dict(generations=target);t=time.perf_counter();result=run(directory=directory,resume=True,**kwargs);wall=time.perf_counter()-t
  timings=[json.loads((directory/'timings'/f'{g:05d}.json').read_text()) for g in range(start+1,target+1)];results[backend]=dict(wall_including_resume=wall,timings=timings,history=result['history'][-3:]);write_json(out/'partial.json',results);print(backend,results[backend],flush=True)
 a=read_z_artifact(out/'cpu-batch/checkpoint.json.gz');b=read_z_artifact(out/'gpu/checkpoint.json.gz')
 parity={k:a[k]==b[k] for k in ['population','rng','niches','history']};assert all(parity.values()),parity;assert source.read_bytes()==payload
 write_json(out/'summary.json',dict(status='completed',population=original['settings']['population'],episodes=original['settings']['episodes'],generations=3,seed_protocol_parity=parity,source_unchanged=True,results=results,legacy_native_note='historical serial-episode RNG differs; timings are throughput context, not identical fitness values'))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('source');p.add_argument('output');a=p.parse_args();benchmark(a.source,a.output)

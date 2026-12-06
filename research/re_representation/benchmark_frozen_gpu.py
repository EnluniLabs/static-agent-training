"""Real-candidate frozen batch parity and end-to-end hybrid timing."""
import argparse,time,json,statistics
from pathlib import Path
from static_agent_training.experimental.agent_s_plus import AgentSPlus,evaluate
from static_agent_training.experimental.agent_s_frozen_gpu import FrozenBatch
from static_agent_training.experimental.agent_z_experiment import read_z_artifact
from static_agent_training.experiment import write_json

def run(out):
 out=Path(out);out.mkdir(parents=True,exist_ok=True);root=Path(Path('runs/AGENT_S_PLUS_MULTISEED_CURRENT_RUN.txt').read_text().strip());source=[]
 if (out/'source-models.json.gz').exists():source=read_z_artifact(out/'source-models.json.gz')
 else:
  for side in ['left','right']:
   path=root/f'seed-11/{side}/best-population.json.gz';raw=read_z_artifact(path);source.extend([dict(side=side,generation=x['generation'],individual=x['individual']) for x in raw['members'][:16]])
  write_json(out/'source-models.json.gz',source)
 models=[AgentSPlus.from_data(x['individual']) for x in source];before=[m.to_data() for m in models];cpu=FrozenBatch(models,backend='cpu');gpu=FrozenBatch(models,backend='gpu')
 jobs=[]
 import random
 rng=random.Random(99)
 for i in range(32):
  for e in range(128):
   start=rng.randrange(-20,21);goal=rng.choice([g for g in range(-20,21) if g!=start]);jobs.append((i,(start,goal),f'gpu-real:{i}:{e}'))
 # Check real traces, not only totals, against existing independent native calls.
 subset=[jobs[i*128] for i in range(32)];a=cpu.evaluate(subset,trace=True);b=gpu.evaluate(subset,trace=True,check_probabilities=True);assert a['rows']==b['rows'] and a['traces']==b['traces']
 for j,(index,task,seed) in enumerate(subset):
  ref=evaluate(models[index],[task],seed=seed,learning='off',trace=True);assert ref['trace']==a['traces'][j]
  assert all(ref[k]==v for k,v in a['rows'][j].items())
 validation=dict(real_models=32,native_reference_jobs=32,trace_parity=True,max_probability_error=b['max_probability_error']);write_json(out/'validation.json',validation)
 cpu.evaluate(jobs[:16]);gpu.evaluate(jobs[:16]);results=[]
 for n in [32,512,4096]:
  timings={};last={}
  for name,backend in [('cpu_batch',cpu),('gpu_hybrid',gpu)]:
   rows=[]
   for _ in range(3):
    start=time.perf_counter();value=backend.evaluate(jobs[:n]);wall=time.perf_counter()-start;rows.append(dict(wall_seconds=wall,native_loop_seconds=value['seconds'],activation_including_transfers_seconds=value['activation_seconds'],requests=value['activation_requests']));last[name]=value['rows']
   timings[name]=rows
  assert last['cpu_batch']==last['gpu_hybrid'],'CPU/GPU per-job trajectory outcomes diverged'
  c=statistics.median(x['wall_seconds'] for x in timings['cpu_batch']);g=statistics.median(x['wall_seconds'] for x in timings['gpu_hybrid']);row=dict(jobs=n,models_referenced=len(set(x[0] for x in jobs[:n])),cpu_wall_median=c,gpu_wall_median=g,end_to_end_speedup=c/g,per_job_stats_exact=True,timings=timings);results.append(row);write_json(out/'results.json',results);print(row,flush=True)
 assert before==[m.to_data() for m in models];write_json(out/'summary.json',dict(status='completed',validation=validation,results=results,frozen_models_unchanged=True,learning_supported=False,semantics='24bit balanced number line, old wire-sorted batch, explicitly independent seeded jobs; not original serial RNG across multiple episodes'))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('output');run(p.parse_args().output)

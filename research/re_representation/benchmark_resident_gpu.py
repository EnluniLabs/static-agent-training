"""Second frozen GPU prototype: whole lifetime resident, includes setup timings."""
import json,time,random,statistics,argparse
from pathlib import Path
from static_agent_training.experimental.agent_s_plus import AgentSPlus,evaluate
from static_agent_training.experimental.agent_s_frozen_gpu import FrozenBatch
from static_agent_training.experimental.agent_s_frozen_resident import ResidentFrozen
from static_agent_training.experimental.agent_z_experiment import read_z_artifact
from static_agent_training.experiment import write_json

def run(source,out):
 out=Path(out);out.mkdir(parents=True,exist_ok=True);source=Path(source);payload=source.read_bytes();raw=read_z_artifact(source);write_json(out/'source-models.json.gz',raw);models=[AgentSPlus.from_data(x['individual']) for x in raw];before=[m.to_data() for m in models]
 t=time.perf_counter();gpu=ResidentFrozen(models);setup=time.perf_counter()-t;cpu=FrozenBatch(models,backend='cpu');rng=random.Random(17);tasks=[]
 for e in range(1024):
  start=rng.randrange(-20,21);goal=rng.choice([g for g in range(-20,21) if g!=start]);tasks.append((start,goal))
 jobs=[(i,tasks[e],f'resident-real:{e}') for i in range(32) for e in range(1024)]
 # Check budget prefixes on real models, including pooled and failed prefixes.
 checked=gpu.check_prefixes([0,1,2,3,8,16,32,64,65,96,128]);subset=[jobs[i*1024+j] for i in range(32) for j in range(2)];r=gpu.evaluate(subset,trace=True);ref=cpu.evaluate(subset,trace=True);assert r['rows']==ref['rows'] and r['traces']==ref['traces']
 for k,(i,task,seed) in enumerate(subset):
  old=evaluate(models[i],[task],seed=seed,learning='off',trace=True);assert r['traces'][k]==old['trace'];assert all(old[n]==v for n,v in r['rows'][k].items())
 validation=dict(prefix_cases=checked,real_reference_trace_jobs=len(subset),all_exact=True,model_setup_seconds=setup,native_plan_upload_seconds=gpu.setup_seconds)
 write_json(out/'validation.json',validation);print('VALIDATION',validation,flush=True);gpu.evaluate(jobs[:32]);results=[]
 for n in [32,4096,32768]:
  selected=jobs[:n];bundle=gpu.prepare_jobs(selected);timings={};last={}
  for name in ['cpu_batch','gpu_upload_included','gpu_jobs_resident']:
   vals=[]
   for _ in range(3):
    t=time.perf_counter()
    value=cpu.evaluate(selected) if name=='cpu_batch' else gpu.evaluate(selected) if name=='gpu_upload_included' else gpu.evaluate_prepared(bundle)
    vals.append(time.perf_counter()-t);last[name]=value['rows']
   timings[name]=vals
  assert last['cpu_batch']==last['gpu_upload_included']==last['gpu_jobs_resident']
  # Current serial native throughput context: different RNG convention, same tasks.
  grouped={}
  for i,task,seed in selected:grouped.setdefault(i,[]).append(task)
  serial=[]
  for _ in range(3):
   t=time.perf_counter();old=[evaluate(models[i],ts,seed='serial-resident-context',learning='off') for i,ts in grouped.items()];serial.append(time.perf_counter()-t)
  row=dict(jobs=n,models=len(grouped),timings=timings,cpu_median=statistics.median(timings['cpu_batch']),gpu_wall_median=statistics.median(timings['gpu_upload_included']),gpu_prepared_median=statistics.median(timings['gpu_jobs_resident']),existing_native_serial_median=statistics.median(serial),exact_per_job_stats=True,seed_upload_seconds=bundle['setup_seconds']);row['gpu_speedup_vs_same_seed_cpu']=row['cpu_median']/row['gpu_wall_median'];row['gpu_throughput_ratio_vs_serial_context']=row['existing_native_serial_median']/row['gpu_wall_median'];results.append(row);write_json(out/'results.json',results);print(row,flush=True)
 assert source.read_bytes()==payload and before==[m.to_data() for m in models];write_json(out/'summary.json',dict(status='completed',validation=validation,results=results,source_unchanged=True,learning='off',stochastic_protocol='explicit independent episode seed shared across models, not historical serial stream',setup_included_in_job_wall=True,one_time_model_setup_seconds=setup))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('source');p.add_argument('output');a=p.parse_args();run(a.source,a.output)

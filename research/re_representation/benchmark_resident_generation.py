"""128-agent x 500 episode generation-shaped frozen resident probe."""
from pathlib import Path
import json,time,random,statistics
from static_agent_training.experimental.agent_s_plus import AgentSPlus,evaluate
from static_agent_training.experimental.agent_s_frozen_gpu import FrozenBatch
from static_agent_training.experimental.agent_s_frozen_resident import ResidentFrozen,reduction_prefix
from static_agent_training.experimental.agent_z_experiment import read_z_artifact
from static_agent_training.experiment import write_json

def run(out):
 out=Path(out);out.mkdir(exist_ok=True);root=Path(Path('runs/AGENT_S_PLUS_MULTISEED_CURRENT_RUN.txt').read_text().strip());raw=read_z_artifact(root/'seed-11/left/checkpoint.json.gz');sources=[x['individual'] for x in raw['population'][:128]];write_json(out/'source-generation-models.json.gz',sources);models=[AgentSPlus.from_data(x) for x in sources];rng=random.Random(112);tasks=[]
 for e in range(500):
  x=rng.randrange(-20,21);g=rng.choice([v for v in range(-20,21) if v!=x]);tasks.append((x,g))
 jobs=[(i,t,f'generation-frozen:{e}') for i in range(128) for e,t in enumerate(tasks)];t=time.perf_counter();gpu=ResidentFrozen(models);model_setup=time.perf_counter()-t;t=time.perf_counter();gpu.kernel(False);compile_seconds=time.perf_counter()-t;t=time.perf_counter();result=gpu.evaluate(jobs);jobwall=time.perf_counter()-t;rows=result['rows'];cold=model_setup+compile_seconds+jobwall
 cpu=FrozenBatch(models,backend='cpu');t=time.perf_counter();ref=cpu.evaluate(jobs);cpu_batch=time.perf_counter()-t;assert ref['rows']==rows
 measurements=[]
 for repeat in range(3):
  t=time.perf_counter();fresh=ResidentFrozen(models);value=fresh.evaluate(jobs);wall=time.perf_counter()-t;assert value['rows']==rows;measurements.append(wall)
 serial=[]
 for repeat in range(3):
  t=time.perf_counter();old=[evaluate(m,tasks,seed='generation-serial-context',learning='off') for m in models];serial.append(time.perf_counter()-t)
 summary=dict(jobs=len(jobs),models=128,episodes_per_model=500,exact_same_seed_batch_stats=True,initial_model_setup=model_setup,first_kernel_compile=compile_seconds,cold_total=cold,gpu_job_wall=jobwall,gpu_job_setup=result['job_setup_seconds'],gpu_resident=result['resident_seconds'],cpu_same_seed_batch_wall=cpu_batch,warm_rebuild_and_evaluate=measurements,warm_rebuild_median=statistics.median(measurements),existing_serial_context=serial,existing_serial_median=statistics.median(serial),prefix_cache=str(reduction_prefix.cache_info()),note='warm rebuild includes model preparation/upload and job setup; serial context has different RNG convention; cold total includes NVRTC compile')
 write_json(out/'generation-shaped-summary.json',summary);print(json.dumps(summary,indent=2),flush=True)
if __name__=='__main__':
 import sys;run(sys.argv[1])

"""Validate production-population parity, then resume the same 2D run on GPU."""
import json,time,subprocess,sys,hashlib
from pathlib import Path
from static_agent_training.experimental.agent_z_experiment import read_z_artifact
from static_agent_training.experimental.agent_s_bridge import AgentSBridge,evaluate
from static_agent_training.experimental.agent_s_bridge_population_eval import scores
from static_agent_training.experimental.agent_s_bridge_resident import ResidentBridge
from static_agent_training.experimental.grid_2d_environment import task_split,sample_tasks
from static_agent_training.experiment import write_json
p=Path(Path('runs/AGENT_S_BRIDGE_2D_CURRENT_RUN.txt').read_text().strip())
while json.loads((p/'report.json').read_text())['status']=='running':time.sleep(2)
assert json.loads((p/'report.json').read_text())['status']=='stopped'
source=p/'checkpoint.json.gz';digest=hashlib.sha256(source.read_bytes()).hexdigest();saved=read_z_artifact(source);models=[AgentSBridge.from_data(r['individual']) for r in saved['population']];g=len(saved['history']);seed=saved['settings']['seed'];tasks=sample_tasks('grid-gpu-migration-check',16,task_split(seed)['training'])
t=time.perf_counter();native=scores(models,tasks,seed='production-grid-parity',backend='cpu-batch',environment='grid-2d');native_seconds=time.perf_counter()-t
print('Native population validation done',flush=True)
t=time.perf_counter();gpu=scores(models,tasks,seed='production-grid-parity',backend='gpu',environment='grid-2d');gpu_seconds=time.perf_counter()-t
assert native==gpu,'Production population scores differ'
subset=models[:4];actual=ResidentBridge(subset,environment='grid-2d').evaluate_serial_population(tasks,seed='production-grid-trace',trace=True)
for i,m in enumerate(subset):
 ref=evaluate(m,tasks,seed='production-grid-trace',environment='grid-2d',trace=True);assert ref['trace']==actual['traces'][i]
assert hashlib.sha256(source.read_bytes()).hexdigest()==digest
write_json(p/'gpu-2d-parity-validation.json',dict(generation=g,models=len(models),episodes_per_model=len(tasks),all_stats_exact=True,trace_episodes=4*len(tasks),traces_exact=True,native_seconds=native_seconds,gpu_seconds=gpu_seconds,checkpoint_sha256=digest,checkpoint_unchanged=True))
with (p/'training.log').open('a') as log:proc=subprocess.Popen([sys.executable,'-u','-m','static_agent_training.experimental.agent_s_bridge_experiment','--resume',str(p),'--generations',str(saved['settings']['generations']),'--migrate-gpu'],stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
print(json.dumps(dict(status='launched',pid=proc.pid,generation=g,all_stats_exact=True,native_seconds=native_seconds,gpu_seconds=gpu_seconds)),flush=True)

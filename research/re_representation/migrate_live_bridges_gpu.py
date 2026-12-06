"""Checkpoint-safe exact-stream migration of existing bridge runs only."""
from pathlib import Path
import json,os,signal,time,subprocess,sys,concurrent.futures
from static_agent_training.experiment import write_json

def run(root):
 root=Path(root).resolve()
 # Retire only the old orchestration process, never an unrelated Python process.
 for p in Path('/proc').iterdir():
  if not p.name.isdigit():continue
  try:args=[x.decode() for x in (p/'cmdline').read_bytes().split(b'\0') if x]
  except (OSError,UnicodeError):continue
  if len(args)>3 and args[1]=='-u' and args[2].endswith('research/re_representation/splus_multiseed_specialists.py') and Path(args[3]).resolve()==root:os.kill(int(p.name),signal.SIGTERM)
 def worker(seed):
  pair=root/f'seed-{seed}';directory=pair/'bridge';report=directory/'report.json';rep=json.loads(report.read_text())
  if rep['status']=='completed':return dict(seed=seed,status='completed_before_migration')
  (directory/'STOP').touch()
  for _ in range(300):
   rep=json.loads(report.read_text())
   if rep['status']!='running':break
   time.sleep(1)
  if rep['status']=='running':raise RuntimeError('Bridge did not reach stop boundary')
  if rep['config']['backend']!='native':raise ValueError('Expected native bridge checkpoint')
  generation=json.loads((directory/'history.json').read_text())[-1]['generation'];target=rep['config']['generations'];write_json(pair/'status.json',dict(status='migrating_bridge_gpu',seed=seed,generation=generation))
  log=open(directory.with_suffix('.log'),'a');p=subprocess.Popen([sys.executable,'-u','-m','static_agent_training.experimental.agent_s_bridge_experiment','--resume',str(directory),'--generations',str(target),'--migrate-gpu'],stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
  write_json(pair/'status.json',dict(status='training_bridge',seed=seed,pid=p.pid,backend='gpu',migration_generation=generation,rng_protocol='native-serial-v1'));print(seed,'GPU bridge resumed',p.pid,'at',generation,flush=True)
  while p.poll()is None:
   if (root/'STOP').exists():(directory/'STOP').touch()
   time.sleep(3)
  log.close();rep=json.loads(report.read_text());status=dict(status='completed' if p.returncode==0 and rep['status']=='completed' else 'stopped_or_failed',seed=seed,backend='gpu',bridge=str(directory));write_json(pair/'status.json',status);return status
 with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:result=list(pool.map(worker,[11,23,37]))
 write_json(root/'summary.json',{str(x['seed']):x for x in result})
if __name__=='__main__':
 import sys;run(sys.argv[1])

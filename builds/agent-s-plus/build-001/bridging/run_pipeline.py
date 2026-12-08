"""Sequential Full Build 01 bridge conditions; stop on any incomplete/failed run."""
from pathlib import Path
import json,os,subprocess,traceback
base=Path(__file__).resolve().parent
config=json.loads((base/'pipeline.json').read_text())
def write(path,data):
 tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(data,indent=2)+'\n');tmp.replace(path)
def status(**kw):write(base/'pipeline-status.json',dict(pid=os.getpid(),**kw))
try:
 for job in config['conditions']:
  run=Path(job['run']);condition=job['condition'];status(status='running',condition=condition,run=str(run));registry=json.loads((base/'conditions.json').read_text())
  for row in registry['conditions']:
   if row['condition']==condition:row['status']='running'
  write(base/'conditions.json',registry);(base/'CURRENT_RUN.txt').write_text(str(run)+'\n');(Path(config['root'])/'runs/SPLUS_FULL_BUILD_001_BRIDGE_CURRENT_RUN.txt').write_text(str(run)+'\n')
  with (run/'training.log').open('ab',buffering=0) as log:
   log.write(('\nPipeline launching condition '+str(condition)+' with generation target 100.\n').encode());child=subprocess.Popen(job['args'],cwd=config['root'],stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
   write(run/'pipeline-launch.json',dict(pid=child.pid,args=job['args'],condition=condition));code=child.wait()
  report=json.loads((run/'report.json').read_text()) if (run/'report.json').exists() else {};history=json.loads((run/'history.json').read_text()) if (run/'history.json').exists() else [];generation=history[-1]['generation'] if history else 0
  registry=json.loads((base/'conditions.json').read_text())
  for row in registry['conditions']:
   if row['condition']==condition:row.update(status=report.get('status','failed'),generation=generation)
  write(base/'conditions.json',registry)
  if code or report.get('status')!='completed' or generation!=100:
   status(status='halted',condition=condition,returncode=code,run_status=report.get('status'),generation=generation);raise SystemExit(1)
 status(status='completed',completed_conditions=[2,3])
except Exception:
 status(status='failed',error=traceback.format_exc());raise

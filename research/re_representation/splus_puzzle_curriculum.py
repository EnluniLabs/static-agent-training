"""Sequential native S+ puzzle evolution, complete population transfer."""
import argparse,json,subprocess,sys,time
from pathlib import Path
from static_agent_training.experimental.agent_z_experiment import read_z_artifact
from static_agent_training.experiment import write_json

def run(root):
 root=Path(root).resolve();root.mkdir(parents=True,exist_ok=True)
 config=dict(population=1000,generations_per_stage=1000,episodes_per_agent=500,learning='off',speciation=True,backend='native',seed=7,stages=['lights-out-2x2','lights-out'],transfer='all 1000 final checkpoint population members, preserving seeds/budgets and inherited parameters; no random replacements',sensor='same 24-bit board integer encoding; 2 regions',action_mapping='existing environment-specific nine-signal puzzle adapter; meanings differ between 2x2 and 3x3')
 write_json(root/'config.json',config)
 stages=[root/'stage1-2x2',root/'stage2-3x3'];initial=None
 for index,(directory,environment) in enumerate(zip(stages,config['stages'])):
  report=directory/'report.json'
  if report.exists() and json.loads(report.read_text())['status']=='completed':pass
  else:
   if report.exists():raise ValueError('Stage already exists and is not completed; resume it explicitly rather than silently restarting')
   Path('runs/AGENT_S_PLUS_PUZZLE_CURRENT_RUN.txt').write_text(str(directory))
   write_json(root/'status.json',dict(status='running',stage=index+1,environment=environment,run=str(directory)))
   cmd=[sys.executable,'-u','-m','static_agent_training.experimental.agent_s_plus_training','--workspace-directory',str(directory),'--environment',environment,'--population','1000','--generations','1000','--episodes','500','--learning','off','--speciation','--seed','7','--backend','native']
   if initial is not None:cmd+=['--initial-population',str(initial)]
   with open(directory.with_suffix('.log'),'a') as log:
    child=subprocess.Popen(cmd,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT);write_json(root/'status.json',dict(status='running',stage=index+1,environment=environment,run=str(directory),pid=child.pid));code=child.wait()
   if code or not report.exists() or json.loads(report.read_text())['status']!='completed':
    write_json(root/'status.json',dict(status='stopped_or_failed',stage=index+1,exit_code=code));return
  if index==0:
   saved=read_z_artifact(directory/'checkpoint.json.gz');assert len(saved['population'])==1000
   initial=root/'transfer-population.json.gz'
   write_json(initial,dict(schema_version='crt-agent-s-plus-population-v1',source_type='complete-final-checkpoint',name='2x2-to-3x3',config=saved['settings'],members=saved['population']))
   write_json(root/'transfer-provenance.json',dict(source=str(directory/'checkpoint.json.gz'),source_generations=len(saved['history']),members=1000,weights_reset=False,structure_reset=False,evolutionary_niches_reinitialized=True,notes='3x3 board split and task objective are new; no assumption that 2x2 button meanings coincide with 3x3'))
 write_json(root/'status.json',dict(status='completed',stages=[str(p) for p in stages]))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('root');run(p.parse_args().root)

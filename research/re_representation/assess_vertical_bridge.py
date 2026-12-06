"""Prepared assessment entry point; never modifies original bridge checkpoints."""
import argparse,hashlib,json
from pathlib import Path
from datetime import datetime
from static_agent_training.experimental.agent_z_experiment import read_z_artifact
from static_agent_training.experimental.agent_s_bridge import AgentSBridge
from static_agent_training.experimental.agent_s_experiment import grid
from static_agent_training.experimental.vertical_line_environment import evaluate_bridge
from static_agent_training.experiment import write_json

def main():
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--candidate',type=Path);ap.add_argument('--output',type=Path);ap.add_argument('--seed',type=int,default=81001);ap.add_argument('--replays',type=int,default=5);args=ap.parse_args()
 source=args.candidate or Path(Path('runs/PRESERVED_SEED11_MIXED_CURRENT.txt').read_text().strip())/'mixed-champion.json.gz'
 if args.replays<1:raise ValueError('Positive replay count required')
 digest=hashlib.sha256(source.read_bytes()).hexdigest();m=AgentSBridge.from_data(read_z_artifact(source));tasks=grid(tuple(range(-20,21)),'mixed');out=args.output or Path('runs')/('vertical-bridge-assessment-'+datetime.now().strftime('%Y%m%d-%H%M%S'));out.mkdir(parents=True,exist_ok=False)
 write_json(out/'config.json',dict(source=str(source.resolve()),source_sha256=digest,world='vertical-line',geometry='(0,y), y=-20..20',motor_mapping='existing signed steps on vertical axis',sensor='unchanged balanced y, goal-y, four vertical neighbors',learning='off',evolution=False,episodes_per_replay=len(tasks),replays=args.replays,seed=args.seed,native=True,limitation='Pure rotation is exactly isomorphic, not a test of learning a new axis or a representational mapping'))
 rows=[]
 for i in range(args.replays):
  for direction in ['left','right']:
   selected=tuple(t for t in tasks if (t[1]<t[0])==(direction=='left'));r=evaluate_bridge(m,selected,seed=args.seed+i,learning='off');rows.append(dict(replay=i,direction='down' if direction=='left' else 'up',success=r['successes']/len(selected),**r));write_json(out/'results.json',rows)
 assert hashlib.sha256(source.read_bytes()).hexdigest()==digest
 print(json.dumps(dict(output=str(out),results=rows),indent=2))
if __name__=='__main__':main()

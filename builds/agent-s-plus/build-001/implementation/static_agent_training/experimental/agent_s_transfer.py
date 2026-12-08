"""Native S bridge: puzzle lifetime adaptation followed by frozen retention."""
import argparse,datetime,hashlib,json,math,os,random
from pathlib import Path
from .agent_s_bridge import AgentSBridge,evaluate,retain_lifetime,identity
from .agent_z_experiment import read_z_artifact
from ..experiment import write_json

def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def compact(result,width):
 return dict(episodes=result['episodes'],successes=result['successes'],success=result['successes']/result['episodes'],actions_per_episode=result['actions']/result['episodes'],tested=result['tested'],correct_predictions=result['correct'],prediction_accuracy=result['correct']/result['tested'] if result['tested'] else None,bit_accuracy=result['correct_prediction_bits']/(width*result['tested']) if result['tested'] else None,input_corrections=result['input_corrections'])
def assess(model,puzzle):
 result={}
 for side in ['left','right']:
  tasks=[(x,g) for x in range(-20,21) for g in range(-20,21) if (g<x if side=='left' else g>x)]
  rows=[evaluate(model,tasks,seed=s,learning='off') for s in [81001,81002,81003,81004,81005]]
  result[side]=dict(episodes=len(tasks)*len(rows),successes=sum(r['successes'] for r in rows),success=sum(r['successes'] for r in rows)/(len(tasks)*len(rows)))
 result['number_line_mixed']=(result['left']['success']+result['right']['success'])/2
 result['puzzle']=compact(evaluate(model,puzzle,seed='s-transfer:puzzle-assessment:7',environment='lights-out-2x2',learning='off'),model.width)
 return result

def weight_changes(before,after):
 def compare(a,b):
  changes=[v-u for row,new in zip(a,b) for u,v in zip(row,new)]
  return dict(parameters=len(changes),modified=sum(v!=0 for v in changes),l2=math.sqrt(sum(v*v for v in changes)),maximum_absolute=max(map(abs,changes),default=0))
 return dict(bridge_input=compare(before.embedding,after.embedding),banks=[dict(input=compare(a.embedding,b.embedding),expectations=compare(a.expectations,b.expectations),actions=compare(a.action_logits,b.action_logits),gates=compare(a.mode_logits,b.mode_logits)) for a,b in zip(before.parents,after.parents)],routing=compare(before.target_logits,after.target_logits))

def run(source,directory,episodes=30000,chunk=1000,rate=.05):
 source=Path(source).resolve();directory=Path(directory).resolve();directory.mkdir(parents=True,exist_ok=True)
 configuration=dict(protocol='agent-s-actual-activation-transfer-v1',source=str(source),source_sha256=digest(source),adaptation_episodes=episodes,chunk=chunk,rate=rate,puzzle_assessment_episodes=30000,number_line_assessment_episodes=8200,environment='lights-out-2x2',backend='native CPU',learning='empirical',action_limit=12,round_limit=64,observation='24-bit zero-padded board mask; no number-line translation',action_mapping='original repository Lights Out 2x2 nine-signal mapping',note='Only tested expectations update originating input activations and term decoders; gates/actions/bridge routes/structure fixed.')
 path=directory/'config.json'
 if path.exists() and json.loads(path.read_text())!=configuration:raise ValueError('Experiment configuration differs')
 write_json(path,configuration)
 original=AgentSBridge.from_data(read_z_artifact(source));before_data=original.to_data();model=AgentSBridge.from_data(before_data)
 def status(value,completed):write_json(directory/'status.json',dict(status=value,completed_adaptation_episodes=completed,pid=os.getpid(),config=configuration))
 puzzle=[(board,0) for board in range(1,16) for _ in range(2000)];random.Random('s-transfer:puzzle-tasks:7').shuffle(puzzle)
 adaptation=random.Random('s-transfer:adaptation-tasks:7').choices([(b,0) for b in range(1,16)],k=episodes)
 config_sources=['agent_s_bridge.py','agent_s_bridge_kernels.py','agent_s.py','agent_s_kernels.py']
 source_files=[Path(__file__)]+[Path(__file__).with_name(p) for p in config_sources]+[Path(__file__).resolve().parents[1]/'native'/p for p in ['evaluate_agent_s_bridge.cpp','evaluate_agent_s.cpp','evaluate_agent_z.cpp','agent_s_learning.hpp']]
 hashes={str(p.relative_to(Path.cwd())):digest(p) for p in source_files}
 if (directory/'source-hashes.json').exists() and json.loads((directory/'source-hashes.json').read_text())!=hashes:raise ValueError('Experiment source changed')
 write_json(directory/'source-hashes.json',hashes)
 for p in source_files:
  target=directory/'source'/p.relative_to(Path.cwd());target.parent.mkdir(parents=True,exist_ok=True)
  if not target.exists():target.write_bytes(p.read_bytes())
 try:
  status('baseline',0)
  baseline_path=directory/'before.json'
  if baseline_path.exists():before=json.loads(baseline_path.read_text())
  else:
   before=assess(original,puzzle);write_json(baseline_path,before)
   known=source.parent/'merged-assessment.json'
   if known.exists():
    expected=json.loads(known.read_text());assert before['left']['success']==expected['left']['success'] and before['right']['success']==expected['right']['success'],'Original frozen scores did not reproduce'
  assert original.to_data()==before_data
  print('BEFORE',json.dumps(before),flush=True)
  checkpoint=directory/'checkpoint.json.gz';done=0;history=[]
  if checkpoint.exists():
   saved=read_z_artifact(checkpoint);model=AgentSBridge.from_data(saved['candidate']);done=saved['episodes'];history=saved['history']
  while done<episodes:
   stop=min(done+chunk,episodes);status('adapting',done)
   result=evaluate(model,adaptation[done:stop],seed=f's-transfer:adaptation:{done}:7',environment='lights-out-2x2',learning='empirical',rate=rate,return_weights=True)
   model=retain_lifetime(model,result);done=stop;history.append(dict(episodes=done,**{'batch':compact(result,model.width)}))
   write_json(checkpoint,dict(schema_version='agent-s-transfer-checkpoint-v1',episodes=done,candidate=model.to_data(),history=history));write_json(directory/'adaptation-history.json',history)
   print('ADAPTED',done,json.dumps(history[-1]['batch']),flush=True)
  write_json(directory/'adapted-candidate.json.gz',model.to_data());status('frozen-after',done)
  after=assess(model,puzzle);write_json(directory/'after.json',after)
  changes=weight_changes(original,model);write_json(directory/'weight-changes.json',changes)
  assert digest(source)==configuration['source_sha256'],'Original file changed'
  assert changes['routing']['modified']==0 and all(b['actions']['modified']==0 and b['gates']['modified']==0 for b in changes['banks'])
  assert original.core.pairs==model.core.pairs and all(a.pairs==b.pairs for a,b in zip(original.parents,model.parents))
  metrics=[('Number line mixed',before['number_line_mixed'],after['number_line_mixed']),('Left',before['left']['success'],after['left']['success']),('Right',before['right']['success'],after['right']['success']),('Lights Out 2x2',before['puzzle']['success'],after['puzzle']['success'])]
  lines=['# Agent S bridge: puzzle lifetime learning and number-line retention','',configuration['note'],'','30,000 adaptation episodes; frozen assessments on 30,000 puzzle episodes and 8,200 number-line episodes. Original candidate file unchanged. No evolution or selection.','', '| Metric | Before | After | Change (pp) |','|---|---:|---:|---:|']
  lines.extend(f'| {label} | {a:.2%} | {b:.2%} | {(b-a)*100:+.2f} |' for label,a,b in metrics)
  lines+=['','Learning uses actual originating activation eligibility weighted by mean empirical negative log likelihood. Input and output weights are retained across adaptation chunks. Evaluation learning is off and never changes the candidate. The chunked adaptation schedule and all seeds are fixed in the implementation.','', 'Puzzle sensory signals are zero-padded board masks in the existing 24-bit interface. The original nine physical transformations (including the existing idle signal) are used without frequency suppression or remapping.','', 'One selected combined candidate, one adaptation sequence: this is a diagnostic, not independent architectural replication. Retention or loss cannot by itself establish structural shielding.']
  (directory/'REPORT.md').write_text('\n'.join(lines)+'\n');status('completed',done);print('AFTER',json.dumps(after),flush=True)
 except BaseException:status('failed',0);raise

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source',required=True,type=Path);p.add_argument('--output',required=True,type=Path);a=p.parse_args();run(a.source,a.output)
if __name__=='__main__':main()

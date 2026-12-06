"""Isolated native blind-order counterfactual; does not patch production kernels."""
import ctypes,subprocess,json
from pathlib import Path
from static_agent_training.experimental import agent_s_plus_kernels as kernels
from static_agent_training.experimental.agent_s_plus import AgentSPlus,evaluate
from static_agent_training.experimental.agent_s import AgentS
from static_agent_training.experimental.agent_s_experiment import grid
from static_agent_training.experimental.agent_z_experiment import read_z_artifact
from static_agent_training.experiment import write_json

def run(out):
 out=Path(out);native=out/'blind-native';native.mkdir(exist_ok=True)
 for name in ['evaluate_agent_s_plus.cpp','evaluate_agent_s.cpp','evaluate_agent_z.cpp','agent_s_learning.hpp']:(native/name).write_bytes((Path('static_agent_training/native')/name).read_bytes())
 p=native/'evaluate_agent_z.cpp';s=p.read_text().replace('int remaining = 12;','int remaining = 12;\n    int arbitration_round = 0;',1)
 old='        for (int code = 0; code < action_count; ++code) {\n            for (int i = 0; i < actions[code] && !done(); ++i) {\n                if (puzzle) position ^= moves[code];\n                else position = std::clamp(position + moves[code], -20, 20);\n                --remaining;\n            }\n        }'
 new='        std::vector<int> execution;\n        if(vote){for(int code=0;code<action_count;++code)for(int i=0;i<actions[code];++i)execution.push_back(code);}\n        else {for(int i=0;i<regions;++i){const auto& e=emitted[(arbitration_round+i)%regions];if(e.pair<0)continue;const int wire=(puzzle||bits==24)?e.signal&255:e.signal;if(explicit_modes?e.chosen_action:is_action(wire))execution.push_back(wire-action_base);}}\n        ++arbitration_round;\n        for(int code:execution){if(done())break;if(puzzle)position^=moves[code];else position=std::clamp(position+moves[code],-20,20);--remaining;}'
 assert old in s;s=s.replace(old,new,1);p.write_text(s);libpath=native/'blind.so';subprocess.run(['g++','-std=c++17','-O3','-ffp-contract=off','-shared','-fPIC',str(native/'evaluate_agent_s_plus.cpp'),'-o',str(libpath)],check=True)
 oldlib=kernels.library();blind=ctypes.CDLL(str(libpath.resolve()));blind.sp_evaluate.argtypes=oldlib.sp_evaluate.argtypes;blind.sp_evaluate.restype=ctypes.c_int
 results=[]
 for order,lib in [('wire-sorted',oldlib),('blind-rotating-slot',blind)]:
  kernels.library=lambda:lib
  for specialist in ['left','right']:
   for reflection in ['source','mirrored']:
    m=AgentSPlus.from_data(read_z_artifact(out/(specialist+'-'+reflection+'.json.gz')));side=specialist if reflection=='source' else 'right' if specialist=='left' else 'left';tasks=grid(tuple(range(-20,21)),side);rows=[evaluate(m,tasks,seed=s,learning='off') for s in range(81001,81026)]
    row=dict(order=order,specialist=specialist,reflection=reflection,task_direction=side,episodes=20500,success=sum(x['successes'] for x in rows)/20500);results.append(row);print(row,flush=True)
 write_json(out/'native-order-counterfactual.json',results)
 # Step-size interventions are diagnostic policy edits, not a training rule.
 kernels.library=lambda:oldlib;interventions=[]
 from static_agent_training.experimental.agent_z_environment import BalancedNeighborNumberLine
 moves=list(BalancedNeighborNumberLine().actions.values())
 for specialist,swaps in [('left',[(-1,-2),(-1,-3)]),('right',[(2,1),(2,3)])]:
  m=AgentSPlus.from_data(read_z_artifact(out/(specialist+'-source.json.gz')))
  for a,b in swaps:
   d=m.base.to_data();i,j=moves.index(a),moves.index(b)
   for row in d['action_logits']:row[i],row[j]=row[j],row[i]
   changed=AgentSPlus(AgentS.from_data(d));tasks=grid(tuple(range(-20,21)),specialist);rows=[evaluate(changed,tasks,seed=s,learning='off') for s in range(81001,81006)];interventions.append(dict(specialist=specialist,swap=[a,b],success=sum(x['successes'] for x in rows)/4100))
 write_json(out/'step-size-interventions.json',interventions);print('step interventions',interventions)
if __name__=='__main__':
 import sys;run(sys.argv[1])

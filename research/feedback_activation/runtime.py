"""Native/Python bounded-feedback runtime, without modifying Agent Z+."""
import ctypes
import hashlib
import math
import random
import subprocess
import tempfile
from pathlib import Path
from functools import lru_cache
from collections import defaultdict
from static_agent_training.experimental.agent_z import bits, signal_from_bits
from static_agent_training.experimental.agent_z_kernels import PythonKernels, TraceRecord, sigmoid
from static_agent_training.experimental.agent_z_environment import BalancedNeighborNumberLine

VARIANTS = ("original", "extra_persistent", "feedback_refresh")

@lru_cache(maxsize=1)
def library():
    source = Path(__file__).with_name("native_feedback.cpp")
    production = source.parents[1].parent / "static_agent_training/native/evaluate_agent_z.cpp"
    key = hashlib.sha256(source.read_bytes()+production.read_bytes()).hexdigest()[:24]
    cache = Path.home()/".cache/static-agent-training"
    cache.mkdir(parents=True,exist_ok=True)
    target = cache/("feedback-ablation-"+key+".so")
    if not target.exists():
        with tempfile.TemporaryDirectory(dir=cache) as tmp:
            artifact = Path(tmp)/target.name
            subprocess.run(["g++","-std=c++17","-O3","-ffp-contract=off","-shared","-fPIC",str(source),"-o",str(artifact)],check=True,capture_output=True)
            artifact.replace(target)
    lib = ctypes.CDLL(str(target))
    i=ctypes.POINTER(ctypes.c_int);v=ctypes.POINTER(ctypes.c_double)
    lib.feedback_evaluate.argtypes = [ctypes.c_int]*4+[i]*3+[ctypes.POINTER(ctypes.c_uint32)]+[v]*2+[ctypes.c_double]*2+[i,ctypes.POINTER(TraceRecord),v,v,ctypes.c_int,i]
    lib.feedback_evaluate.restype = ctypes.c_int
    return lib

def evaluate(agent,tasks,seed,learning="both",variant="original",round_limit=64,trace=False,return_weights=False,backend="native"):
    if variant not in VARIANTS or learning not in ("off","empirical","structural","both"):
        raise ValueError("Unknown learning mode or activation variant")
    if not agent.balanced_input or agent.width!=24 or not 1<=agent.regions<=4:
        raise ValueError("Expected balanced evolved-mode Z+, at most four regions")
    if type(round_limit) is not int or round_limit<0:
        raise ValueError("Invalid round limit")
    tasks=list(tasks)
    if any(len(t)!=2 or any(type(v) is not int or not -20<=v<=20 for v in t) for t in tasks):
        raise ValueError("Expected original number-line tasks")
    if backend=="python":
        return reference(agent,tasks,seed,learning,variant,round_limit,trace,return_weights)
    if backend!="native":raise ValueError("Unknown backend")
    n=len(agent.ids);width=24;slots=agent.regions*(1 if variant=="original" else 2)
    capacity=len(tasks)*round_limit*slots
    if max(capacity,len(tasks),round_limit,n*25)>2**31-1:raise ValueError("Native index range exceeded")
    successors=(ctypes.c_int*n)(*(agent.index.get(agent.structure.successors.get(q),-1) for q in agent.ids))
    task_buffer=(ctypes.c_int*(len(tasks)*2))(*(v for t in tasks for v in t))
    actions=BalancedNeighborNumberLine().actions
    moves=(ctypes.c_int*9)(*(actions[a] for a in sorted(actions)))
    state=(ctypes.c_uint32*625)(*random.Random(seed).getstate()[1])
    vector=lambda rows:(ctypes.c_double*sum(map(len,rows)))(*(v for row in rows for v in row))
    theta=vector(agent.embedding);phi=vector(agent.continuation)
    motor=vector(agent.action_logits);gate=vector(agent.mode_logits)
    stats=(ctypes.c_int*7)();diagnostics=(ctypes.c_int*4)()
    records=(TraceRecord*capacity)() if trace else None
    rc=library().feedback_evaluate(n,agent.regions,len(tasks),round_limit,successors,task_buffer,moves,state,theta,phi,.05 if learning in ("empirical","both") else 0,.05 if learning in ("structural","both") else 0,stats,records,motor,gate,VARIANTS.index(variant),diagnostics)
    if rc:raise RuntimeError("Native feedback lifetime failed")
    wins,rounds,emitted,actions,tested,correct,successful_actions=stats
    result=dict(successes=wins,episodes=len(tasks),rounds=rounds,actions=actions,tested=tested,correct=correct,successful_actions=successful_actions,
        feedback_rounds=diagnostics[0],feedback_activations=diagnostics[1],chain_emissions=diagnostics[2],max_active=diagnostics[3])
    if trace:
        result["trace"]=[dict(round=r.round,slot=r.region,region=r.region%agent.regions,pair=r.pair,successor=r.successor,signal=r.signal,observation=r.observation,mismatches=r.mismatches,position=r.position,actions=r.actions,compatibility=r.compatibility) for r in records[:emitted]]
    if return_weights:result.update(embedding=[list(theta[j:j+25]) for j in range(0,n*25,25)],continuation=[list(phi[j:j+24]) for j in range(0,n*24,24)])
    return result

def reference(agent,tasks,seed,learning,variant,round_limit,trace,return_weights):
    # Independent implementation, same frozen-within-round updates and RNG order.
    theta=[r[:] for r in agent.embedding];phi=[r[:] for r in agent.continuation]
    rng=random.Random(seed);world=BalancedNeighborNumberLine();regions=agent.regions
    slots=regions*(1 if variant=="original" else 2);rows=[]
    wins=rounds=actions=tested=correct=successful_actions=0
    feedback_rounds=feedback_activations=chain_emissions=max_active=0
    def activate(slot,observation):
        p=PythonKernels.embedding(theta,range(len(agent.ids)),bits(observation,24),slot%regions,regions)
        return rng.choices(range(len(agent.ids)),weights=p)[0]
    for task in tasks:
        initial=world.reset(task);active=[activate(s,initial) for s in range(slots)]
        for _ in range(round_limit):
            if world.done or not any(p>=0 for p in active):break
            occupied=[s for s,p in enumerate(active) if p>=0];signals=[];modes=[];events=[]
            max_active=max(max_active,len(occupied));chain_emissions+=len(occupied)
            for slot in occupied:
                pair=active[slot];p=PythonKernels.probabilities(phi[pair]);action=rng.random()<sigmoid(agent.mode_logits[pair][0])
                if action:
                    logits=agent.action_logits[pair];peak=max(logits)
                    signal=bytes(2)+rng.choices(sorted(world.actions),weights=[math.exp(v-peak) for v in logits])[0]
                else:signal=signal_from_bits(tuple(int(rng.random()<v) for v in p))
                successor=agent.index.get(agent.structure.successors.get(agent.ids[pair]),-1)
                active[slot]=successor;signals.append(signal);modes.append(action);events.append((slot,pair,successor,signal,p))
            feedback=world.interpret(signals,action_mask=modes)
            target=bits(feedback.observation,24) if feedback.observation is not None else None
            empirical=defaultdict(list);structural=defaultdict(list)
            for j,(slot,pair,successor,signal,p) in enumerate(events):
                mismatch=-1;compatibility=-1.;obs=-1
                if j in feedback.recipients:
                    obs=int.from_bytes(feedback.observation,"big");expected=bits(signal,24)
                    mismatch=sum(a!=b for a,b in zip(expected,target));tested+=1;correct+=mismatch==0
                    if learning in ("empirical","both"):
                        for bit,delta in enumerate(PythonKernels.gradient(p,target,.05)):empirical[pair,bit].append(delta)
                    if successor>=0 and (trace or learning in ("structural","both")):
                        embedded=PythonKernels.embedding(theta,range(len(agent.ids)),expected,slot%regions,regions)
                        compatibility=embedded[successor]
                        if learning in ("structural","both") and compatibility<.1:
                            for row,v in enumerate(embedded):
                                delta=.05*(int(row==successor)-v)
                                for column in [0]+[b+1 for b in range(slot%regions,24,regions) if expected[b]]:structural[row,column].append(delta)
                if trace:rows.append(dict(round=rounds,slot=slot,region=slot%regions,pair=pair,successor=successor,signal=int.from_bytes(signal,"big"),observation=obs,mismatches=mismatch,position=world.position,actions=12-world.remaining,compatibility=compatibility))
            if feedback.observation is not None and not feedback.done:
                feedback_rounds+=1
                for slot in range(slots):
                    if active[slot]<0 or (variant=="feedback_refresh" and slot>=regions):
                        active[slot]=activate(slot,feedback.observation);feedback_activations+=1
            for weights,updates in [(phi,empirical),(theta,structural)]:
                for (row,column),deltas in updates.items():weights[row][column]+=math.fsum(sorted(deltas))
            rounds+=1
        win=world.position==world.goal;wins+=win;actions+=12-world.remaining
        if win:successful_actions+=12-world.remaining
    result=dict(successes=wins,episodes=len(tasks),rounds=rounds,actions=actions,tested=tested,correct=correct,successful_actions=successful_actions,feedback_rounds=feedback_rounds,feedback_activations=feedback_activations,chain_emissions=chain_emissions,max_active=max_active)
    if trace:result["trace"]=rows
    if return_weights:result.update(embedding=theta,continuation=phi)
    return result

"""Fresh-mapping deterministic graph controls; isolated, resumable native pilot."""
import argparse,hashlib,json,random,time,statistics,os,subprocess
from pathlib import Path
from datetime import datetime
from static_agent_training.evolution import partitions
from static_agent_training.experimental.agent_z_experiment import sample_tasks,sample_mirrored_tasks,read_z_artifact
from static_agent_training.experiment import write_json
from .graphs import ARMS,lambda_graph,substrate,statistics as graph_statistics
from .models import initialize,mutate,load,evaluate_frozen,trainable_count

PROTOCOL='coherence-controls-fresh-mappings-v1'

def task_set(seed,count,role,split='training'):
    held_out={3,7,12,17}
    goals=[g for g in range(-20,21) if (abs(g) in held_out)==(split=='assessment')]
    if role=='left':goals=[-g for g in goals]
    return sample_mirrored_tasks(seed,count,goals,left_only=role=='left',right_only=role=='right')

def train_stage(path,graph,seed,role,settings,parents=()):
    path.mkdir(parents=True,exist_ok=True);checkpoint=path/'checkpoint.json.gz';rng=random.Random(f'{seed}:{role}:selection');history=[];start=0
    signature=dict(graph=graph,seed=seed,role=role,settings=settings,parent_ids=[p.to_data() for p in parents])
    signature_hash=hashlib.sha256(json.dumps(signature,sort_keys=True).encode()).hexdigest()
    if checkpoint.exists():
        saved=read_z_artifact(checkpoint)
        if saved['signature_hash']!=signature_hash:raise ValueError('Resume signature differs')
        members=[load(d) for d in saved['members']];history=saved['history'];start=saved['generation']
        v,state,gauss=saved['rng'];rng.setstate((v,tuple(state),gauss))
        if saved['complete']:return members,history
    else:members=[initialize(graph,f'{seed}:{role}:init:{i}',parents) for i in range(settings['population'])]
    transition_snapshot=members[0].transitions
    test=task_set(f'{seed}:{role}:progress',settings['episodes'],role,'assessment')
    def save(generation,complete):
        write_json(checkpoint,dict(protocol=PROTOCOL,signature_hash=signature_hash,generation=generation,complete=complete,history=history,rng=rng.getstate(),members=[m.to_data() for m in members]))
    if not checkpoint.exists():save(0,False)
    for generation in range(start,settings['generations']):
        tasks=task_set(f'{seed}:{role}:train:{generation}',settings['episodes'],role)
        results=[evaluate_frozen(m,tasks,f'{seed}:{role}:replay:{generation}',.1 if role!='bridge' else 0) for m in members]
        ranks=sorted(range(len(members)),key=lambda i:-results[i].get('fitness',results[i]['successes']))
        row=dict(generation=generation+1,mean=sum(r['successes'] for r in results)/(len(members)*len(tasks)),best=results[ranks[0]]['successes']/len(tasks))
        if generation==0 or (generation+1)%10==0 or generation+1==settings['generations']:
            row['held_out_progress']=evaluate_frozen(members[ranks[0]],test,f'{seed}:{role}:progress')['successes']/len(test)
        history.append(row)
        ranked=[members[i] for i in ranks]
        if generation+1<settings['generations']:
            survivors=ranked[:max(1,len(ranked)//2)];members=list(survivors)
            for _ in range(settings['population']-len(survivors)):members.append(mutate(rng.choice(survivors),rng,settings['mutation_std']))
        else:members=ranked
        assert all(m.transitions==transition_snapshot for m in members)
        save(generation+1,generation+1==settings['generations'])
        write_json(path/'history.json',history)
        if 'held_out_progress' in row:print(path.name,seed,role,row,flush=True)
    return members,history

def assess(model,tasks,seed):
    if not tasks:return dict(successes=0,episodes=0,success=None,actions_per_episode=None)
    result=evaluate_frozen(model,tasks,seed)
    return dict(successes=result['successes'],episodes=len(tasks),success=result['successes']/len(tasks),actions_per_episode=result['actions']/len(tasks))

def relabel_check(model):
    # Pure renaming preserves enumeration, probability tables and successor indices.
    m=model.copy();mapping={q:'d:renamed:'+str(i) for i,q in enumerate(m.ids)}
    from static_agent_training.experimental.agent_d_control import AnonymousStates
    m.ids=tuple(mapping[q] for q in m.ids);m.index={q:i for i,q in enumerate(m.ids)}
    # State object is metadata only for this sanity check; native uses .ids/.index.
    if hasattr(m,'targets'):m.targets=tuple((p,mapping[q] if p==2 else q) for p,q in m.targets)
    tasks=[(-20,20),(20,-20),(0,1),(0,0)]*4
    a=evaluate_frozen(model,tasks,991);b=evaluate_frozen(m,tasks,991)
    if a!=b:raise AssertionError('Pure relabeling changed behavior')

def run(output,seeds=(11,29,47),population=32,generations=40,episodes=150,calibration_episodes=800,evaluation_episodes=2000,mutation_std=.1):
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    settings=dict(population=population,generations=generations,episodes=episodes,mutation_std=mutation_std)
    config=dict(protocol=PROTOCOL,seeds=list(seeds),arms=list(ARMS),settings=settings,calibration_episodes=calibration_episodes,evaluation_episodes=evaluation_episodes,competence_tolerance=.05,backend='native',lifetime_learning=False,structural_mutation=False,speciation='one fixed substrate per arm; top-half selection',node_budget='matched to independently developed lambda substrate for each ancestry/role',initialization='fresh Gaussian mappings, identical arrays at equal node indices across arms',selection='training success plus0.1 success-conditioned efficiency for specialists; success only for bridges',primary='combined minus strongest standalone specialist; retention by side and directional specialist oracle reference',label='validated pilot; not full evolutionary campaign',held_out_absolute_goals=[3,7,12,17])
    try:config['git_revision']=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    except Exception:config['git_revision']='unavailable'
    # Source hashes identify uncommitted code as well as the repository commit.
    config['source_hashes']={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),Path(__file__).with_name('graphs.py'),Path(__file__).with_name('models.py'),Path('static_agent_training/native/evaluate_d_control.cpp'),Path('static_agent_training/native/evaluate_internal_bridge.cpp')]}
    manifest=output/'config.json'
    if manifest.exists() and json.loads(manifest.read_text())!=config:raise ValueError('Existing experiment configuration differs')
    write_json(manifest,config);results=[];graph_metadata=[]
    try:
        for seed in seeds:
            byarm={};bases={role:lambda_graph(f'{seed}:{role}:graph') for role in ('left','right','bridge')}
            for arm in ARMS:
                stages={}
                for role in ('left','right'):
                    graph=substrate(bases[role],arm,f'{seed}:{role}:control')
                    graph_metadata.append(dict(seed=seed,role=role,**graph,statistics=graph_statistics(graph)))
                    members,history=train_stage(output/f'seed-{seed}'/arm/role,graph,seed,role,settings)
                    relabel_check(members[0])
                    calibration=task_set(f'{seed}:{role}:calibration',calibration_episodes,role,'assessment')
                    scores=[assess(m,calibration,f'{seed}:{role}:calibration-replay')['success'] for m in members]
                    stages[role]=dict(members=members,calibration=scores)
                byarm[arm]=stages
                write_json(output/'graphs.json',dict(base_lambda=bases,graphs=graph_metadata))
            # Match initial specialist competence across arms using calibration only.
            targets={role:min(max(byarm[arm][role]['calibration']) for arm in ARMS) for role in ('left','right')}
            chosen={}
            for arm in ARMS:
                chosen[arm]={}
                for role in ('left','right'):
                    scores=byarm[arm][role]['calibration'];index=min(range(len(scores)),key=lambda i:(abs(scores[i]-targets[role]),i))
                    chosen[arm][role]=dict(index=index,calibration=scores[index],target=targets[role],difference=scores[index]-targets[role],matched=abs(scores[index]-targets[role])<=.05)
            write_json(output/f'seed-{seed}'/'competence-matching.json',dict(targets=targets,chosen=chosen))
            for arm in ARMS:
                parents=[byarm[arm][role]['members'][chosen[arm][role]['index']] for role in ('left','right')]
                graph=substrate(bases['bridge'],arm,f'{seed}:bridge:control');graph_metadata.append(dict(seed=seed,role='bridge',**graph,statistics=graph_statistics(graph)))
                bridge_members,history=train_stage(output/f'seed-{seed}'/arm/'bridge',graph,seed,'bridge',settings,parents=parents)
                champion=bridge_members[0];relabel_check(champion)
                evaltasks=task_set(f'{seed}:final-unseen',evaluation_episodes,'bridge','assessment')
                candidate_results={}
                for name,model in [('left_specialist',parents[0]),('right_specialist',parents[1]),('combined',champion)]:
                    scores={'mixed':assess(model,evaltasks,f'{seed}:final-replay')}
                    for side in ('left','right'):
                        for span in ('short','long','all'):
                            ts=[t for t in evaltasks if (t[1]<t[0] if side=='left' else t[1]>t[0]) and (span=='all' or (abs(t[1]-t[0])<=12 if span=='short' else abs(t[1]-t[0])>12))]
                            scores[side+'_'+span]=assess(model,ts,f'{seed}:final:{side}:{span}')
                    candidate_results[name]=scores
                combined=candidate_results['combined']['mixed']['success'];best=max(candidate_results[x]['mixed']['success'] for x in ('left_specialist','right_specialist'))
                # Oracle reference uses observed final test-side proportions, not assumed50:50.
                nl=sum(g<s for s,g in evaltasks);nr=len(evaltasks)-nl
                oracle=(nl*candidate_results['left_specialist']['left_all']['success']+nr*candidate_results['right_specialist']['right_all']['success'])/len(evaltasks)
                row=dict(seed=seed,arm=arm,matching=chosen[arm],all_competence_matched=all(v['matched'] for v in chosen[arm].values()),scores=candidate_results,combined_success=combined,strongest_specialist_success=best,composition_gain=combined-best,directional_oracle_reference=oracle,oracle_fraction=combined/oracle if oracle else None,bridge_trainable_parameters=trainable_count(champion),specialist_trainable_parameters=[trainable_count(p) for p in parents],graph=graph_statistics(graph))
                results.append(row);write_json(output/'results.json',results);print('RESULT',seed,arm,combined,'gain',combined-best,flush=True)
                # Best specialist before competence matching is retained separately in stage checkpoints.
            write_json(output/'graphs.json',dict(base_lambda=bases,graphs=graph_metadata))
        write_json(output/'status.json',dict(status='completed',completed_cells=len(results),label_relabeling_passed=True))
    except BaseException as error:
        write_json(output/'status.json',dict(status='interrupted' if isinstance(error,KeyboardInterrupt) else 'failed',completed_cells=len(results),error=str(error)));raise
    return results

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path);p.add_argument('--seeds',type=int,nargs='+',default=[11,29,47]);p.add_argument('--population',type=int,default=32);p.add_argument('--generations',type=int,default=40);p.add_argument('--episodes',type=int,default=150);p.add_argument('--calibration-episodes',type=int,default=800);p.add_argument('--evaluation-episodes',type=int,default=2000);args=p.parse_args()
    output=args.output or Path('runs')/('coherence-fresh-mapping-pilot-'+datetime.now().strftime('%Y%m%d-%H%M%S'))
    print('OUTPUT',output,flush=True);run(output,seeds=args.seeds,population=args.population,generations=args.generations,episodes=args.episodes,calibration_episodes=args.calibration_episodes,evaluation_episodes=args.evaluation_episodes)
    from .report import generate
    generate(output)
if __name__=='__main__':main()

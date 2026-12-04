"""Competence-gated bridge-only structural comparison over common competent specialists.

This is v2, separate from the weak-specialist fresh-mapping pilot. It estimates
bridge-substrate effects, not whole-architecture acquisition or unique coherence.
"""
import argparse,hashlib,json,math,random,statistics,sys,os,subprocess
from pathlib import Path
from datetime import datetime
from concurrent.futures import ProcessPoolExecutor,as_completed
from .graphs import ARMS,lambda_graph,substrate,statistics as graph_statistics,fixed_logits
from .models import initialize,load,evaluate_frozen,trainable_count
from .run import train_stage,task_set,relabel_check
from static_agent_training.experimental.agent_z_experiment import read_z_artifact
from static_agent_training.experimental.agent_d_control import AgentDControl,AnonymousStates
from static_agent_training.experimental.agent_bridge import identity
from static_agent_training.experiment import write_json

PROTOCOL='coherence-qualified-composition-v2'
PARENT_RUNS=('ui-20261125-184013-Z-reflection-balanced-efficiency-left-only-0d09bd','ui-20261125-184013-Z-reflection-balanced-efficiency-right-only-b64e84')

def convert_parent(path):
    d=read_z_artifact(path);pairs=tuple(sorted(d['pairs']));index={q:i for i,q in enumerate(pairs)}
    graph=dict(nodes=len(pairs),edges=[index.get(d['successors'].get(q),-1) for q in pairs])
    states=AnonymousStates(tuple('d:'+f'{i:08d}' for i in range(len(pairs))))
    # Same fixed graph/parameter rows, common deterministic-transition runtime.
    return AgentDControl(states,d['embedding'],d['continuation'],fixed_logits(graph),action_logits=d['action_logits'],mode_logits=d['mode_logits'],regions=d['regions'],balanced_input=d.get('balanced_input',False))

def evaluate_grid(model,seed_count=10):
    full=[(s,g) for s in range(-20,21) for g in range(-20,21) if s!=g]
    scores={}
    for side in ('left','right'):
        for span in ('short','long'):
            tasks=[t for t in full if (t[1]<t[0] if side=='left' else t[1]>t[0]) and (abs(t[1]-t[0])<=12 if span=='short' else abs(t[1]-t[0])>12)]
            wins=actions=0
            for seed in range(81200,81200+seed_count):
                r=evaluate_frozen(model,tasks,seed);wins+=r['successes'];actions+=r['actions']
            scores[side+'_'+span]=dict(successes=wins,episodes=len(tasks)*seed_count,actions=actions)
    for name,keys in [('left',['left_short','left_long']),('right',['right_short','right_long']),('mixed',['left_short','left_long','right_short','right_long'])]:
        scores[name]={k:sum(scores[key][k] for key in keys) for k in ('successes','episodes','actions')}
    return {name:dict(r,success=r['successes']/r['episodes'],actions_per_episode=r['actions']/r['episodes']) for name,r in scores.items()}

def qualification(parent_scores,own=.60,long=.20,cross=.10):
    failures=[]
    for i,(side,other) in enumerate([('left','right'),('right','left')]):
        r=parent_scores[i]
        if r[side]['success']<own:failures.append(f'{side} specialist own-side success below {own}')
        if r[side+'_long']['success']<long:failures.append(f'{side} specialist long-range success below {long}')
        if r[other]['success']>cross:failures.append(f'{side} specialist cross-side success exceeds {cross}; not complementary')
    return failures

def final_metrics(scores,parent_scores):
    combined=scores['mixed']['success'];best=max(r['mixed']['success'] for r in parent_scores)
    oracle=(parent_scores[0]['left']['success']+parent_scores[1]['right']['success'])/2
    denominator=oracle-best
    retention={side:scores[side]['success']/parent_scores[i][side]['success'] for i,side in enumerate(['left','right'])}
    return dict(combined=combined,gain=combined-best,oracle_reference=oracle,available_gain=denominator,
                normalized_additional_gain=(combined-best)/denominator if denominator>0 else None,
                retention=retention,min_directional_retention=min(retention.values()),
                long_retention={side:scores[side+'_long']['success']/parent_scores[i][side+'_long']['success'] for i,side in enumerate(['left','right'])})

def intervention(model,kind):
    m=model.copy()
    if kind=='input_off':m.embedding=[[r[0]]+[0.]*(len(r)-1) for r in m.embedding]
    elif kind=='uniform_activation':m.predictions=[[[0.]*len(row) for row in rows] for rows in m.predictions]
    elif kind in ('no_left','no_right'):
        p=0 if kind=='no_left' else 1
        for rows in m.predictions:
            for i,(parent,q) in enumerate(m.targets):
                if parent==p:rows[0][i]=-1000.
    elif kind=='no_bridge_successors':
        n=len(m.ids);m.transitions=[[-1000.]*n+[1000.] for _ in m.ids]
    else:raise ValueError('Unknown intervention')
    return m

def job(output,seed,arm,settings,parent_payloads,parent_scores,final_replays):
    output=Path(output);path=output/f'seed-{seed}'/arm
    from .models import load
    parents=[load(d) for d in parent_payloads]
    # One independently developed bridge substrate per ancestry. This is never
    # chosen based on task performance or a preferred topology.
    base=lambda_graph(f'qualified:{seed}:bridge',initial_pairs=8)
    graph=substrate(base,arm,f'qualified:{seed}:control')
    path.mkdir(parents=True,exist_ok=True)
    write_json(path/'substrate.json',dict(base=base,graph=graph,statistics=graph_statistics(graph)))
    members,history=train_stage(path,graph,seed,'bridge',settings,parents=parents)
    # Members are ordered only by final-generation training fitness.
    champion=members[0];relabel_check(champion)
    before=[identity(p.to_data()) for p in champion.parents]
    scores=evaluate_grid(champion,final_replays)
    metrics=final_metrics(scores,parent_scores)
    # An explicitly unseen-to-the-bridge goal subset is also reported. Frozen
    # specialists had prior experience, so this is not a novel-world test.
    held=task_set('qualified:final-goals',4000,'bridge','assessment')
    held_result=evaluate_frozen(champion,held,'qualified:final-goals:replay')
    diagnostics={}
    for kind in ['input_off','uniform_activation','no_left','no_right','no_bridge_successors']:
        diagnostics[kind]=evaluate_grid(intervention(champion,kind),2)
    assert before==[identity(p.to_data()) for p in champion.parents]
    result=dict(seed=seed,arm=arm,scores=scores,metrics=metrics,held_out_goal_success=held_result['successes']/len(held),diagnostics=diagnostics,
                trainable_parameters=trainable_count(champion),graph=graph_statistics(graph),changed_edges=graph['changed_edges'],
                source_specialists_identical=True,checkpoint=str(path/'checkpoint.json.gz'))
    write_json(path/'FINAL.json',result)
    return result

def summarize(output):
    output=Path(output);config=json.loads((output/'config.json').read_text())
    rows=[]
    for seed in config['seeds']:
        for arm in ARMS:
            p=output/f'seed-{seed}'/arm/'FINAL.json'
            if p.exists():rows.append(json.loads(p.read_text()))
    write_json(output/'results.json',rows)
    contrasts={}
    lookup={(r['seed'],r['arm']):r for r in rows}
    for arm in ARMS[1:]:
        differences=[lookup[(seed,'lambda')]['metrics']['normalized_additional_gain']-lookup[(seed,arm)]['metrics']['normalized_additional_gain'] for seed in config['seeds'] if (seed,'lambda') in lookup and (seed,arm) in lookup]
        if differences:
            rng=random.Random(915);boots=sorted(statistics.mean(rng.choices(differences,k=len(differences))) for _ in range(10000))
            contrasts[arm]=dict(paired_seeds=len(differences),differences=differences,mean=statistics.mean(differences),bootstrap_95=[boots[249],boots[9749]],warning='Conditional on one shared specialist ancestry; very few bridge seeds')
    write_json(output/'paired-contrasts.json',contrasts)

    lines=['# Qualified composition: controlled bridge-substrate experiment','','## What this comparison isolates','','Every arm inherits exactly the same two competent, complementary frozen specialists. Only the newly initialized bridge substrate differs. Numerical mappings start fresh and paired by state index. No trained connector is rewired. All arms use deterministic transitions and identical trainable parameter counts; no stochastic-transition learning control is used.','', 'This isolates the effect of sampled bridge graph substrates conditional on this specialist pair. It does not test acquisition of specialist competence, independent specialist ancestries, full structural mutation, unfamiliar worlds, or unique necessity of lambda calculus.','',f"Budget per arm and seed: {config['settings']['population']} candidates ×{config['settings']['generations']} generations ×{config['settings']['episodes']} episodes. Seeds: {config['seeds']}. Native CPU; fixed graphs, numerical evolution only; top-half survival and Gaussian0.1 mutation, no crossover/lifetime learning. Bridge physical budgets and specialist local coactivation are shared across arms. Final champions are selected only by training fitness.",'', 'Primary: additional mixed-task success beyond the stronger standalone specialist, normalized by the gap to a task-side specialist-selection reference. Secondary: worst-direction retention, long-range retention, full-grid success, untouched bridge-goal assessment, and graph/input/specialist intervention dependence. Reference is not a hard upper bound.','', 'Specialist gates are fixed before training: at least60% success in its own direction,20% on long own-direction tasks, and at most10% on the opposite direction. Gate failure stops the experiment instead of matching everyone down to weak competence. Shared specialist identities eliminate between-arm competence matching and parent-selection confounds.','', 'Independent units are bridge substrate/mapping ancestry seeds. All share one specialist evolutionary ancestry; neither episodes nor repeated models constitute new specialist replications. Topology controls have the same unlabeled graph and are expected to be equivalent in distribution under exchangeable mappings. Pure consistent relabeling must be exactly invariant.','', '## Completed cells','','| Seed | Arm | Mixed success | Gain | Normalized additional gain | Worst-side retention |','|---:|---|---:|---:|---:|---:|']
    for r in rows:
        m=r['metrics'];lines.append(f"|{r['seed']}|{r['arm']}|{100*m['combined']:.2f}%|{100*m['gain']:+.2f}pp|{m['normalized_additional_gain']:.3f}|{m['min_directional_retention']:.3f}|")
    lines+=['','## Interpretation gates','','Do not call a low-skill null evidence against useful coherence. A composition interpretation requires combined success to exceed the common strongest-specialist reference and retain both directional skills. If no arm passes, the outcome is failure to establish useful composition under this bridge mechanism/budget. If lambda beats arbitrary graphs but not topology controls, attribute evidence to the sampled topology/generator bias, not hidden term semantics. A lambda-specific runtime effect cannot be distinguished from a consistently relabeled isomorphic graph. Interventions establish behavioral dependence, not the cause of differences between graph families.','',f"Completed cells: {len(rows)}/{len(config['seeds'])*len(ARMS)}. See status.json for execution status. All per-generation checkpoints and RNG states are retained. Final-test results never select champions or trigger hyperparameter changes. Budgets are fixed before execution; there is no hidden retry-until-success."]
    (output/'REPORT.md').write_text('\n'.join(lines)+'\n')
    return rows

def run(output,seeds=(101,211,307,401,503),population=256,generations=500,episodes=500,workers=2,final_replays=10):
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    settings=dict(population=population,generations=generations,episodes=episodes,mutation_std=.1)
    sources=[Path('runs')/r/'snapshots/01000.json.gz' for r in PARENT_RUNS]
    parents=[convert_parent(p) for p in sources]
    # Dedicated native kernels for standalone baseline assessments.
    from .models import SPECIALIST
    for p in parents:p.kernels=SPECIALIST
    config=dict(protocol=PROTOCOL,seeds=list(seeds),arms=list(ARMS),settings=settings,workers=workers,final_replays=final_replays,
                source_specialists=[str(p) for p in sources],source_hashes=[hashlib.sha256(p.read_bytes()).hexdigest() for p in sources],
                source_policy='same two frozen competent lambda-trained specialists in every arm; no pretrained bridge',
                qualification=dict(own=.60,long=.20,cross=.10),primary='normalized_additional_gain',lifetime_learning=False,backend='native')
    if (output/'config.json').exists() and json.loads((output/'config.json').read_text())!=config:raise ValueError('Experiment configuration changed')
    write_json(output/'config.json',config)
    snapshot=output/'source';snapshot.mkdir(exist_ok=True)
    files=list(Path('research/coherence_controls').glob('*.py'))+[Path('static_agent_training/native/evaluate_d_control.cpp'),Path('static_agent_training/native/evaluate_internal_bridge.cpp')]
    hashes={}
    for source in files:
        target=snapshot/source;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(source.read_bytes());hashes[str(source)]=hashlib.sha256(source.read_bytes()).hexdigest()
    write_json(output/'source-hashes.json',hashes)
    parent_scores=[evaluate_grid(p,10) for p in parents]
    failures=qualification(parent_scores)
    write_json(output/'specialist-qualification.json',dict(scores=parent_scores,failures=failures,passed=not failures,hashes=[identity(p.to_data()) for p in parents]))
    if failures:
        write_json(output/'status.json',dict(status='qualification_failed',failures=failures));raise ValueError('Specialist competence/complementarity gate failed')
    payloads=[p.to_data() for p in parents];write_json(output/'frozen-specialists.json.gz',payloads)
    write_json(output/'status.json',dict(status='running',completed=0,total=len(seeds)*len(ARMS),pid=os.getpid()))
    summarize(output)
    futures={}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for seed in seeds:
            for arm in ARMS:
                if (output/f'seed-{seed}'/arm/'FINAL.json').exists():continue
                future=pool.submit(job,str(output),seed,arm,settings,payloads,parent_scores,final_replays);futures[future]=(seed,arm)
        for future in as_completed(futures):
            seed,arm=futures[future]
            try:
                r=future.result();print('COMPLETED',seed,arm,r['metrics'],flush=True)
            except BaseException as error:
                write_json(output/'status.json',dict(status='failed',seed=seed,arm=arm,error=str(error),pid=os.getpid()));raise
            rows=summarize(output);write_json(output/'status.json',dict(status='running',completed=len(rows),total=len(seeds)*len(ARMS),pid=os.getpid()))
    rows=summarize(output);write_json(output/'status.json',dict(status='completed',completed=len(rows),total=len(seeds)*len(ARMS)))
    return rows

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);p.add_argument('--seeds',type=int,nargs='+',default=[101,211,307,401,503]);p.add_argument('--population',type=int,default=256);p.add_argument('--generations',type=int,default=500);p.add_argument('--episodes',type=int,default=500);p.add_argument('--workers',type=int,default=2);p.add_argument('--final-replays',type=int,default=10);a=p.parse_args();run(a.output,seeds=a.seeds,population=a.population,generations=a.generations,episodes=a.episodes,workers=a.workers,final_replays=a.final_replays)
if __name__=='__main__':main()

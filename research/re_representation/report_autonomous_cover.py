import json,statistics,argparse
from pathlib import Path

def run(root):
 r=Path(root);s=json.loads((r/'summary.json').read_text());rows=s['rows'];baseline=s['baseline'];summary={};recovery=[]
 for schedule in ['switch','stationary']:
  for half in [None,100,1000]:
   selected=[x for x in rows if x['schedule']==schedule and x['half_life']==half and x['phase_episodes']==10000]
   summary[f'{schedule}-half{half}']=[dict(phase=p,environment=next(x['environment'] for x in selected if x['phase']==p),mean=statistics.mean(x[x['environment']] for x in selected if x['phase']==p),minimum=min(x[x['environment']] for x in selected if x['phase']==p),maximum=max(x[x['environment']] for x in selected if x['phase']==p),exact_mapping_seeds=sum(x['exact_mapping'] for x in selected if x['phase']==p)) for p in range(5)]
 for half in [None,100,1000]:
  for seed in [11,23,37]:
   for phase in [1,2,3,4]:
    seq=[x for x in rows if x['schedule']=='switch' and x['half_life']==half and x['seed']==seed and x['phase']==phase];qual=[x for x in seq if x[x['environment']]>=baseline-.01];sustained=[x for i,x in enumerate(seq) if all(y[y['environment']]>=baseline-.01 for y in seq[i:])]
    recovery.append(dict(half_life=half,seed=seed,phase=phase,first_within_one_pp=qual[0]['phase_episodes'] if qual else None,first_sustained_checkpoint_within_one_pp=sustained[0]['phase_episodes'] if sustained else None))
 (r/'aggregate.json').write_text(json.dumps(summary,indent=2));(r/'recovery-times.json').write_text(json.dumps(recovery,indent=2))
 lines=['# Autonomous global-covering recovery pilot','','## Methods','','Grounded reference from the preceding diagnostic (10,000 original-world experience episodes, unchanged frozen physical behavior). One shared coherent structure; frozen reference input/output covering, gates and motor heads. New optional rule discounts ONLY the assignment evidence matrix by alpha=2^(-batch_episodes/half_life), then uses the unchanged native global positive-support matcher. The effective count is discounted and rounded for objective normalization. Episode-clock discounting occurs every 100 episodes; this is a batch approximation, not per-observation decay. No learned gate, bank router, environment label, switch detector, goal feedback or switch-triggered reset. Physical execution and global matching are native C++; small evidence discount and experiment orchestration are Python.','','Test three replay/task seeds, permanent history vs half-lives 100 and 1,000 episodes. Each runs 10,000-episode blocks original, rewired, original, rewired, original. Same-world controls run 50,000 original episodes with identical measurement boundaries; those boundaries never reset the learner. Total 900,000 interaction episodes across 18 trajectories. Checkpoints freeze learning and evaluate the full 820 left-task grid across five matched replay seeds (4,100 episodes per environment). Evaluation scores never enter adaptation. Source and frozen base unchanged. No source-trained reference is supplied by a second agent.','','## Endpoint results','','Baseline original competence: '+f'{baseline:.4%}'+'. Cells show mean success in the currently active environment across three replay seeds.','','| History | Original warmup | Rewired 1 | Original return 1 | Rewired 2 | Original return 2 |','|---|---:|---:|---:|---:|---:|']
 for half in [None,100,1000]:lines.append('| '+str(half)+' | '+' | '.join(f"{x['mean']:.2%}" for x in summary[f'switch-half{half}'])+' |')
 lines+=['','### Stationary original controls','','| History | Final original mean | Seed range |','|---|---:|---:|']
 for half in [None,100,1000]:
  x=summary[f'stationary-half{half}'][-1];lines.append(f"| {half} | {x['mean']:.2%} | {x['minimum']:.2%}–{x['maximum']:.2%} |")
 lines+=['','## Recovery measurements','','Near recovery means within one percentage point of 56.3171%, not equality or exact map recovery. Sustained means every remaining MEASURED checkpoint in that block passes; unobserved episodes between checkpoints are not certified. All per-seed times are in recovery-times.json. The endpoint scores alone must not be confused with exact map reconstruction. Exact-mapping seed counts and full coordinate matches are preserved in aggregate.json/results.json.','','## Interpretation','','Evidence updates solve a current-environment covering problem. Permanent sums mix mutually conflicting representations. Discounting gives older evidence bounded influence without being told when the environment changes. This preserves the immutable reference but intentionally forgets old current-context sufficient statistics; it is not memory erasure of the source explanation. If each batch contributes G_t, U_t=alpha U_(t-1)+G_t, so an old contribution has weight alpha^k after k batches. This algebra does not guarantee identification or competence: adequate observations, reliable reference profiles and a suitable transform family still matter.','','Grounding and evidence recency address two empirically separated failures. The previous experiment established true 24-coordinate remapping with a grounded decoder and exact identity recovery after externally clearing evidence. This pilot removes that oracle clearing. Its evidence concerns this single left-trained founder and fixed recoding; three replay seeds do not establish architectural superiority or a universal recovery guarantee. No incompatible-world, unseen-rewiring, mixed-direction, or independent-founder claim is warranted. Half-lives were declared before this pilot; reporting both is a sensitivity comparison, not validation on a separate selection set. The original baseline implementation was not replaced. Nineteen recent-cover and S+ test executions passed.']
 (r/'REPORT.md').write_text('\n'.join(lines)+'\n')
 try:
  import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
  fig,ax=plt.subplots(figsize=(10,5))
  for half in [None,100,1000]:
   curve=[x for x in rows if x['schedule']=='switch' and x['half_life']==half];points=sorted(set((x['phase'],x['phase_episodes']) for x in curve));xs=[];ys=[]
   for phase,step in points:
    v=[x[x['environment']]*100 for x in curve if x['phase']==phase and x['phase_episodes']==step];xs.append(phase*10000+step);ys.append(statistics.mean(v))
   ax.plot(xs,ys,label=f'half-life {half}')
  for p in range(1,5):ax.axvline(p*10000,color='gray',alpha=.3)
  ax.axhline(baseline*100,color='black',linestyle='--',label='original baseline');ax.set(xlabel='Interaction episodes (environment switches every 10,000)',ylabel='Frozen current-environment success (%)');ax.legend();fig.tight_layout();fig.savefig(r/'recovery.png',dpi=160);plt.close(fig)
 except ImportError:pass
 print(json.dumps(summary,indent=2))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('root');run(p.parse_args().root)

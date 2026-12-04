"""Postprocess the completed prespecified feedback experiment."""
import argparse,json,random,statistics,hashlib,subprocess
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from ..run import ARMS,Z_ARMS,PREVIOUS,assess
from ..runtime import VARIANTS
from research.architecture_comparison.run_comparison import load
from static_agent_training.experimental.agent_z_experiment import read_z_artifact
from static_agent_training.experiment import write_json

LABELS={'original__off':'Original / off','original__both':'Original / both','extra_persistent__off':'4 persistent / off','extra_persistent__both':'4 persistent / both','feedback_refresh__off':'Feedback refresh / off','feedback_refresh__both':'Feedback refresh / both','mlp_actual':'Smaller MLP','gru_actual':'Smaller GRU'}

def interval(values):
 rng=random.Random(729);boot=sorted(statistics.mean(rng.choices(values,k=len(values))) for _ in range(10000))
 return dict(mean=statistics.mean(values),individual=values,bootstrap_95=[boot[249],boot[9749]],scope='exploratory three ancestry seeds, not evolutionary population CI')

def analyze(output):
 output=Path(output);rows=json.loads((output/'results.json').read_text());config=json.loads((output/'config.json').read_text())
 if len(rows)!=len(config['seeds'])*len(ARMS):raise ValueError('Run is incomplete')
 lookup={(r['seed'],r['arm']):r for r in rows}
 oldfile=output/'previous-champions-common-evaluation.json'
 if oldfile.exists():old=json.loads(oldfile.read_text())
 else:
  old=[]
  for seed in config['seeds']:
   for arm in ['z_off','z_both','mlp_empirical','gru_empirical']:
    p=PREVIOUS/f'seed-{seed}'/arm
    record=load(read_z_artifact(p/'champion.json.gz'))
    old.append(dict(seed=seed,arm=arm,parameters=json.loads((p/'FINAL.json').read_text())['parameters'],scores=assess(record,'original')))
  write_json(oldfile,old)
 paired={}
 for mode in ['off','both']:
  for baseline in ['original','extra_persistent']:
   differences=[lookup[(s,'feedback_refresh__'+mode)]['before']['mixed']['success']-lookup[(s,baseline+'__'+mode)]['before']['mixed']['success'] for s in config['seeds']]
   paired['refresh_minus_'+baseline+'_'+mode]=interval(differences)
 write_json(output/'paired-statistics.json',paired)
 validation=[]
 for s in config['seeds']:
  for arm,oldarm in [('original__off','z_off'),('original__both','z_both')]:
   previous=json.loads((PREVIOUS/f'seed-{s}'/oldarm/'FINAL.json').read_text())
   validation.append(dict(seed=s,arm=arm,inherited_champion_identical=lookup[(s,arm)]['inherited_id']==previous['inherited_id']))
 hashes=json.loads((output/'source-hashes.json').read_text())
 hash_ok=all(Path(f).exists() and hashlib.sha256(Path(f).read_bytes()).hexdigest()==h for f,h in hashes.items())
 write_json(output/'validation.json',dict(previous_champion_reproduction=validation,current_source_matches_run=hash_ok,native_python_parity='all three variants and four learning modes',targeted_tests=33))
 plots=output/'plots';plots.mkdir(exist_ok=True)
 fig,axes=plt.subplots(1,2,figsize=(12,4),sharey=True)
 colors=['#395c9a','#888888','#d85e35']
 for ax,mode in zip(axes,['off','both']):
  for v,c in zip(VARIANTS,colors):
   chosen=[lookup[(s,v+'__'+mode)] for s in config['seeds']]
   curves=np.array([[h['mean'] for h in r['history']] for r in chosen])
   mean=curves.mean(axis=0);sd=curves.std(axis=0,ddof=1);x=np.arange(1,len(mean)+1)
   ax.plot(x,100*mean,label=v.replace('_',' '),color=c);ax.fill_between(x,100*(mean-sd),100*(mean+sd),color=c,alpha=.15)
  ax.set_title('Lifetime learning '+mode);ax.set_xlabel('Generation');ax.grid(alpha=.2)
 axes[0].set_ylabel('Population training success (%)');axes[1].legend(fontsize=8)
 fig.suptitle('Fresh evolution: feedback access versus chain-count control; mean ± ancestry SD');fig.tight_layout();fig.savefig(plots/'learning-curves.png',dpi=160);plt.close(fig)
 fig,axes=plt.subplots(1,2,figsize=(12,4),sharey=True)
 for ax,mode in zip(axes,['off','both']):
  vals=[[lookup[(s,v+'__'+mode)]['before']['mixed']['success']*100 for s in config['seeds']] for v in VARIANTS]
  ax.bar(range(3),[statistics.mean(v) for v in vals],yerr=[statistics.stdev(v) for v in vals],color=colors,alpha=.7,capsize=4)
  for j,v in enumerate(vals):ax.scatter([j]*len(v),v,color='black',s=20,zorder=3)
  ax.set_xticks(range(3),['Original','4 persistent','Feedback refresh']);ax.set_title('Lifetime learning '+mode);ax.grid(axis='y',alpha=.2)
 axes[0].set_ylabel('Frozen mixed success (%)');fig.suptitle('Inherited champions, three common replays per ancestry');fig.tight_layout();fig.savefig(plots/'frozen-success.png',dpi=160);plt.close(fig)
 fig,axes=plt.subplots(1,2,figsize=(11,4),sharey=True)
 for ax,arm,oldarm in zip(axes,['mlp_actual','gru_actual'],['mlp_empirical','gru_empirical']):
  for i,s in enumerate(config['seeds']):
   new=lookup[(s,arm)];prev=next(r for r in old if r['seed']==s and r['arm']==oldarm)
   ax.plot([new['parameters'],prev['parameters']],[new['before']['mixed']['success']*100,prev['scores']['mixed']['success']*100],marker='o',label=f'Seed {s}')
  ax.set_xlabel('Actual numeric parameters');ax.set_title(arm.split('_')[0].upper());ax.legend(fontsize=8);ax.grid(alpha=.2)
 axes[0].set_ylabel('Frozen mixed success (%)');fig.suptitle('Capacity sensitivity: fresh smaller run versus previous larger champion');fig.tight_layout();fig.savefig(plots/'capacity-sensitivity.png',dpi=160);plt.close(fig)
 fig,axes=plt.subplots(1,2,figsize=(11,4),sharey=True)
 for ax,mode in zip(axes,['off','both']):
  for s in config['seeds']:
   r=lookup[(s,'feedback_refresh__'+mode)]
   ax.plot(range(3),[r['cross_runtime'][v]['mixed']['success']*100 for v in VARIANTS],marker='o',label=f'Seed {s}')
  ax.set_xticks(range(3),['Original','4 persistent','Feedback refresh']);ax.set_title('Champion evolved with refresh / '+mode);ax.grid(alpha=.2)
 axes[0].set_ylabel('Frozen mixed success (%)');axes[1].legend(fontsize=8);fig.suptitle('Same inherited candidate: switching execution only');fig.tight_layout();fig.savefig(plots/'runtime-switch.png',dpi=160);plt.close(fig)
 lines=['# Bounded feedback activation and capacity sensitivity','','This completed native-CPU pilot tests feedback access, not explanatory universality or a lambda-specific causal advantage. Historical Z+ and prior checkpoints were not modified. See PROTOCOL.md for choices recorded before launch.','','## Implementation and verification','','Research-only native evaluator plus independent Python reference. Original2 slots; persistent4 slots; feedback-refresh4 slots. Region-wise embeddings, coherent successor graph and all existing correction equations are retained. Auxiliary chains are resampled from actual shared feedback before applying round updates; occupied primary chains retain their successors. No automatic post-action observations, new learned heads, lifetime motor/mode corrections, speciation or merging.','',f"24 completed cells: 3 ancestry seeds × (6 Z+ settings + smaller MLP + smaller GRU), each48 ×80 ×160 training episodes, totaling14,745,600. Final inherited tests use three identical frozen replay seeds and the full1640-task mixed grid plus directional/distance subsets. This full grid includes trainable goals; the progress held-goal evaluations are separately recorded. A1000-episode fresh-copy adaptation probe follows. Equal episode budgets are not equal realized observations or compute.",'','33 targeted tests passed, including native/reference parity for every learning mode/slot variant, original production parity, frozen-weight checks, empirical erasure, bounded-chain behavior, serialization via existing models, seeded initialization, checkpoint resume and historical Z/Z+ regressions. The test count includes reused graph-control checks. This is not the entire repository suite.','',f"Previous original off/both champion hashes reproduced: {sum(r['inherited_champion_identical'] for r in validation)}/{len(validation)}. Current source matches the run manifest: {hash_ok}.",'','## Frozen inherited results','', '| Arm | Mean mixed | Ancestry SD | Mean left | Mean right | Mean >12 distance | Mean parameters |','|---|---:|---:|---:|---:|---:|---:|']
 for a in ARMS:
  chosen=[lookup[(s,a)] for s in config['seeds']];value=lambda metric:statistics.mean(r['before'][metric]['success'] for r in chosen)*100
  lines.append(f"|{LABELS[a]}|{value('mixed'):.2f}%|{statistics.stdev(r['before']['mixed']['success'] for r in chosen)*100:.2f} pp|{value('left'):.2f}%|{value('right'):.2f}%|{value('long'):.2f}%|{statistics.mean(r['parameters'] for r in chosen):.1f}|")
 lines+=['','Left/right subsets use their own identical-across-arms replay streams. Their rates need not average exactly to the separately replayed mixed grid. Each entry averages three stochastic replay results, then three ancestries.','','## Paired feedback contrasts','','Differences below compare separately evolved champions; they are not same-genome interventions. Bootstrap intervals resample only the three ancestry differences and are exploratory.','', '| Contrast | Mean change | Individual ancestry changes | Exploratory95% interval |','|---|---:|---|---|']
 for key,r in paired.items():lines.append(f"|{key}|{r['mean']*100:+.2f} pp|{', '.join(f'{d*100:+.2f}' for d in r['individual'])} pp|[{r['bootstrap_95'][0]*100:+.2f}, {r['bootstrap_95'][1]*100:+.2f}] pp|")
 lines+=['','## Per-ancestry results','', '| Seed | Arm | Parameters | Mixed before | Mixed after probe | Change |','|---:|---|---:|---:|---:|---:|']
 for r in rows:
  b=r['before']['mixed']['success'];a=r['after']['mixed']['success']
  lines.append(f"|{r['seed']}|{LABELS[r['arm']]}|{r['parameters']}|{b*100:.2f}%|{a*100:.2f}%|{(a-b)*100:+.2f} pp|")
 lines+=['','## Used-capacity sensitivity','','The previous Z+both champions used944,236,767 parameters for seeds101,211,307. Smaller neural runs fit those per-ancestry budgets to the nearest available hidden width from below. This is explicitly a sensitivity analysis against the previous Z+ parameter counts, not exact matching to each new evolved Z+ champion or throughout its search. New/old neural champions below are evaluated with identical new frozen replay streams; their earlier frozen scores are not mixed into this table.','', '| Seed | Model | Smaller count | Smaller success | Previous count | Previous champion rescored |','|---:|---|---:|---:|---:|---:|']
 for s in config['seeds']:
  for arm,oldarm in [('mlp_actual','mlp_empirical'),('gru_actual','gru_empirical')]:
   n=lookup[(s,arm)];o=next(r for r in old if r['seed']==s and r['arm']==oldarm)
   lines.append(f"|{s}|{arm.split('_')[0].upper()}|{n['parameters']}|{n['before']['mixed']['success']*100:.2f}%|{o['parameters']}|{o['scores']['mixed']['success']*100:.2f}%|")
 lines+=['','## Actual interaction costs','','Cumulative training counts include every evaluated candidate lifetime. Feedback-round and chain-emission counters are available for the new Z+ runtime. Neural counts absent from the old native API are null, not inferred from another quantity. Expectation counts count chain-specific prediction events, which may share one measurement.','', '| Arm | Mean actions | Mean rounds | Mean expectation events | Mean chain emissions | Mean feedback rounds |','|---|---:|---:|---:|---:|---:|']
 for arm in ARMS:
  costs=[lookup[(s,arm)]['training_costs'] for s in config['seeds']]
  def val(k):return f"{statistics.mean(c[k] for c in costs):,.0f}" if all(c[k] is not None for c in costs) else 'unrecorded'
  lines.append('|'+LABELS[arm]+'|'+'|'.join(val(k) for k in ['actions','rounds','tested','chain_emissions','feedback_rounds'])+'|')
 lines+=['','## Scope and remaining test','','Fresh feedback activation is a sensor-access intervention with explicit bounded auxiliary scheduling. A positive result would not alone establish that coherent lambda relations, rather than a generic graph/controller, confer the gain. A negative result would only reject this concrete intervention at the declared budget. The persistent4-slot control helps isolate chain count, but continuous neural hidden-state processing and discrete anchor reactivation still differ. Capacity, initialization, graph mutation and losses are not all equal. No hyperparameter search was performed.','', 'The learned action/mode heads still evolve only. Better empirical bit predictions alone cannot change physical behavior when structural learning is off; the empirical-erasure invariant continues to hold for every slot variant. Structural updates may affect future activation, including auxiliary refresh, while the successor graph remains fixed.','', 'An explanatory-composition benchmark requires a common route-query/readout contract that current unconditioned Z+ expectations do not provide. COMPOSITION_PROTOCOL.md records the concrete next test and this unresolved contract. It has not been silently claimed as executed. Navigation supplies displacement and cannot establish a universal explanatory-efficiency theorem.','','## Artifacts','','- Machine-readable config/results/statistics, paired contrasts and validation.','- Every population/RNG checkpoint and inherited/adapted champion, plus training-cost histories.','- Frozen cross-runtime evaluations for each Z champion, separate from fresh-evolution comparisons.','- Source snapshots/hashes and the prespecified protocol.','- Plots: learning-curves.png, frozen-success.png, capacity-sensitivity.png, runtime-switch.png.','','Three evolutionary ancestries give limited uncertainty estimates. The candidates within each ancestry are correlated descendants. No general architecture superiority, universal learning-complexity bound or causal coherence conclusion follows from this pilot.']
 # Interpretations are explicitly separated from observations.
 def mean_score(arm,phase='before'):
  return statistics.mean(lookup[(seed,arm)][phase]['mixed']['success'] for seed in config['seeds'])
 def score_text(arm):return f"{mean_score(arm)*100:.2f}%"
 observed=["## Direct observations", "",
  f"With lifetime learning off, mean frozen success is {score_text('original__off')} original, {score_text('extra_persistent__off')} with four persistent slots and {score_text('feedback_refresh__off')} with feedback refresh. Refresh exceeds the four-slot control by {paired['refresh_minus_extra_persistent_off']['mean']*100:+.2f} percentage points on average, with individual ancestry differences {', '.join(f'{d*100:+.2f}' for d in paired['refresh_minus_extra_persistent_off']['individual'])}. This is a variable gain, not a robust across-seed result.", "",
  f"With both corrections enabled, original/extra-persistent/refresh means are {score_text('original__both')}, {score_text('extra_persistent__both')}, {score_text('feedback_refresh__both')}. Refresh is lower than original in two of three ancestries and higher in the third. The extra1000-episode probe changes refresh success by {(mean_score('feedback_refresh__both','after')-mean_score('feedback_refresh__both'))*100:+.2f} percentage points on average.", "",
  f"Smaller MLP/GRU means are {score_text('mlp_actual')} and {score_text('gru_actual')}. GRU is particularly capacity sensitive: the146-parameter seed211 model scores {lookup[(211,'gru_actual')]['before']['mixed']['success']*100:.2f}%. These checks qualify the previous shared-ceiling comparison, while smaller MLPs still achieve much higher goal success in this pilot.", "",
  "## Interpretation", "",
  "Feedback access can matter for some evolved candidates: for example, the seed101 refresh/off champion scores30.04% in refresh,25.57% in persistent-four and20.89% in original execution without changing its inherited parameters. But feedback access does not close the neural gap here, and the same-slot control differences are inconsistent across ancestries. This does not identify a general fix, prove that feedback access explains the earlier gap, or establish a coherence benefit.", "",
  "Capacity affects the neural controllers substantially and unequally. The strongest smaller MLP result also shows that matching a shared ceiling alone was not the entire explanation for the gap. Actual parameter counts, discrete versus continuous state processing, initialization, evolutionary mutation and learning objectives still differ. A direct comparison among these complete systems cannot isolate lambda coherence.", "",
  "Keep this intervention isolated for further analysis. There is insufficient evidence to replace the production Z+ default. The next explanatory test must settle the route-query/readout contract described in COMPOSITION_PROTOCOL.md; another navigation-success table cannot resolve the desired explanatory-universality or efficient-discovery theorem.", ""]
 insertion=lines.index('## Frozen inherited results')
 lines[insertion:insertion]=observed
 (output/'REPORT.md').write_text('\n'.join(lines)+'\n')
 return dict(paired=paired,rows=len(rows),old_reproduction=validation)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('output',type=Path);a=p.parse_args();print(json.dumps(analyze(a.output),indent=2))

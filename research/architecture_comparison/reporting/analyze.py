"""Completed-pilot reporting; never changes candidates or training code."""
import json,statistics,sys,platform,subprocess
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

NAMES={'z_off':'Z+ off','z_empirical':'Z+ empirical','z_both':'Z+ both','anonymous_both':'Anonymous both','mlp_empirical':'MLP empirical','gru_empirical':'GRU empirical'}
COLORS={'z_off':'#64748b','z_empirical':'#94a3b8','z_both':'#7c3aed','anonymous_both':'#ea580c','mlp_empirical':'#059669','gru_empirical':'#0284c7'}

def analyze(path):
 p=Path(path);config=json.loads((p/'config.json').read_text());rows=json.loads((p/'results.json').read_text());stat=json.loads((p/'statistics.json').read_text());arms=config['arms'];assert len(rows)==len(arms)*len(config['seeds'])
 groups={arm:[r for r in rows if r['arm']==arm] for arm in arms}
 plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
 plots=p/'plots';plots.mkdir(exist_ok=True)
 fig,axes=plt.subplots(1,2,figsize=(13,4.5))
 for arm in arms:
  g=groups[arm];h=np.array([[r['mean'] for r in row['history']] for row in g])*100;x=np.arange(1,h.shape[1]+1)
  axes[0].plot(x,h.mean(0),label=NAMES[arm],color=COLORS[arm],linestyle='--' if arm=='z_empirical' else '-')
  points=[i for i,h in enumerate(g[0]['history']) if 'held_out_frozen' in h];held=np.array([[r['history'][i]['held_out_frozen'] for i in points] for r in g])*100
  axes[1].plot([i+1 for i in points],held.mean(0),label=NAMES[arm],color=COLORS[arm],linestyle='--' if arm=='z_empirical' else '-')
  axes[1].fill_between([i+1 for i in points],held.mean(0)-held.std(0,ddof=1),held.mean(0)+held.std(0,ddof=1),alpha=.08,color=COLORS[arm])
 axes[0].set(title='Population training success',xlabel='Generation',ylabel='Goal success (%)',ylim=(0,100));axes[1].set(title='Frozen champion on held-goal progress tasks',xlabel='Generation',ylabel='Goal success (%)',ylim=(0,100));axes[1].legend(fontsize=8)
 fig.suptitle('Independent native pilot: 3 ancestry seeds; same experience budget');fig.tight_layout();fig.savefig(plots/'learning-curves.png',dpi=170);plt.close(fig)
 fig,axes=plt.subplots(1,2,figsize=(13,4.5));x=np.arange(len(arms))
 before=np.array([[r['before']['mixed']['success']*100 for r in groups[a]] for a in arms]);after=np.array([[r['after']['mixed']['success']*100 for r in groups[a]] for a in arms])
 axes[0].bar(x-.18,before.mean(1),.36,yerr=before.std(1,ddof=1),label='Inherited frozen');axes[0].bar(x+.18,after.mean(1),.36,yerr=after.std(1,ddof=1),label='After 1,000 adaptation episodes');axes[0].set(ylim=(0,100),ylabel='Goal success (%)',title='Full-grid mixed success: mean ± ancestry SD');axes[0].legend(fontsize=8)
 for i,side in enumerate(['left','right']):axes[1].bar(x+(i-.5)*.36,[statistics.mean(r['before'][side]['success'] for r in groups[a])*100 for a in arms],.36,label=side.capitalize())
 axes[1].set(ylim=(0,100),title='Inherited directional success (separate replay seeds)',ylabel='Goal success (%)');axes[1].legend()
 for ax in axes:ax.set_xticks(x,[NAMES[a] for a in arms],rotation=30,ha='right')
 fig.tight_layout();fig.savefig(plots/'frozen-and-adapted.png',dpi=170);plt.close(fig)
 fig,axes=plt.subplots(1,2,figsize=(13,4.5))
 for arm in arms:
  h=np.array([[r['mean_parameters'] for r in row['history']] for row in groups[arm]])
  axes[0].plot(np.arange(1,h.shape[1]+1),h.mean(0),label=NAMES[arm],color=COLORS[arm],linestyle='--' if arm=='z_empirical' else '-')
 axes[0].axhline(1888,color='#222',linestyle=':',label='Shared ceiling');axes[0].set(title='Actual mean numeric parameter usage',xlabel='Generation',ylabel='Parameters');axes[0].legend(fontsize=7)
 bitbefore=np.array([[r['before']['mixed']['bit_prediction_accuracy']*100 for r in groups[a]] for a in arms]);bitafter=np.array([[r['after']['mixed']['bit_prediction_accuracy']*100 for r in groups[a]] for a in arms])
 axes[1].bar(x-.18,bitbefore.mean(1),.36,label='Before adaptation');axes[1].bar(x+.18,bitafter.mean(1),.36,label='After adaptation');axes[1].set_xticks(x,[NAMES[a] for a in arms],rotation=30,ha='right');axes[1].set(ylim=(0,100),ylabel='Bit accuracy (%)',title='Conditional on actual prediction emissions');axes[1].legend(fontsize=8)
 fig.tight_layout();fig.savefig(plots/'capacity-and-prediction.png',dpi=170);plt.close(fig)
 summary={}
 for a in arms:
  g=groups[a];summary[a]={k:statistics.mean(r['before'][k]['success'] for r in g) for k in ['mixed','left','right','long']}
  summary[a].update(after=statistics.mean(r['after']['mixed']['success'] for r in g),mean_parameters=statistics.mean(r['parameters'] for r in g),bit_before=statistics.mean(r['before']['mixed']['bit_prediction_accuracy'] for r in g),bit_after=statistics.mean(r['after']['mixed']['bit_prediction_accuracy'] for r in g))
 (p/'final-summary.json').write_text(json.dumps(summary,indent=2)+'\n')
 report=(p/'REPORT.md').read_text();intro=['# Completed independent architecture comparison','', '**Result: this pilot does not establish a Z+ advantage.** The selected MLP and GRU systems substantially outperform Z+ on the supplied number-line interface under this declared experience/parameter-ceiling budget. This is a bounded full-system result, not a causal proof that lambda coherence is inferior.','', '| System | Frozen mixed mean ± SD | After adaptation | Mean used parameters |','|---|---:|---:|---:|']
 for a in arms:
  d=summary[a];s=stat['groups'][a];intro.append(f"|{NAMES[a]}|{100*d['mixed']:.2f}% ± {100*s['stdev']:.2f} pp|{100*d['after']:.2f}%|{d['mean_parameters']:.0f}|")
 intro+=['','## What is settled and what is not','','The independent controllers are implemented and the 18-cell pilot is complete. Neural forward/backward and environment lifetimes run in C++; finite-difference checks and Python/native parity pass. Z+ and anonymous controllers use the existing native local-learning kernels. All arms start from fresh genotypes.','', 'The desired general positive architecture-separation theorem is NOT proved. The pilot cannot supply that theorem, and its direction does not support claiming a Z+ advantage. The exact fixed-graph neural equivalence argument still holds: supplying a neural controller the same developed graph eliminates a runtime/parameter-sharing distinction. The unresolved research claim is efficient DISCOVERY of useful explanation structure and interpretation.','', '## New exact operational result','','In evolved-mode Z+, empirical-only lifetime learning cannot change its physical trajectory relative to off when structure/theta/action/gate and RNG are matched. Prediction bits do not control emission type, motor choice, fixed successors or actual-feedback reactivation. The source-level induction is in research/coherence_proof/ZPLUS_EMPIRICAL_INVARIANCE.md. Lean verifies the generic factorized-state erasure invariant; the entire floating-point production implementation is not fully verified in Lean.','', 'All THREE paired evolutionary ancestries empirically satisfy the predicted corollary: inherited champions, goal curves and frozen scores are identical between Z+ off and empirical-only. Learned prediction heads differ. This is a nontrivial prediction about the ACTUAL model, not a new assumption of efficient learning.','', '## Learning versus task performance','','Additional 1,000-episode adaptation improves conditional bit-prediction accuracy in the enabled systems but does not improve mean mixed goal success: Z+ both changes by -0.26 pp, anonymous by -0.51 pp, MLP by -0.08 pp and GRU by -2.34 pp. Empirical-only Z+ changes goal success by exactly zero. Thus even the neural navigation advantage must not be advertised as evidence that its lifetime prediction objective discovers explanatory laws. Its high frozen inherited success arises from the combined architecture/evolution/training process on an informative input interface.','', '## Why this is not an architecture-wide causal verdict','','Important limits: only three evolutionary ancestries and one environment; 80 generations; global selection rather than the historical speciated campaigns; different structural mutation operators; parameter CEILINGS matched but actual Z+ usage lower; continuous neural versus discrete Z+ state; different initialization scaling; conventional online truncated-BPTT length one, not a broad neural optimizer search. The supplied displacement feature makes the number line relatively directly actionable by a feedforward model. These are documented design choices, not post-hoc exceptions.','', 'The full-grid descriptive test includes training-goal states and is NOT wholly held out. Held-goal progress tests are separate. Left/right/long subsets use their own fixed replay seeds and therefore do not sum exactly to the stochastic mixed replay score. Prediction accuracy is conditional on policy-selected observation contexts and emission coverage.','', '## Statistical reporting','','statistics.json records all paired Z+both-minus-baseline differences and exploratory candidate-ancestry bootstrap intervals. Three seeds are too few for a broad architecture claim; repeated episodes are not independent evolutionary replications. Per-seed results, all histories and source/candidate hashes remain available.','', '## Plots','','![Training and held-goal progress](plots/learning-curves.png)','','![Frozen/adapted and directional success](plots/frozen-and-adapted.png)','','![Parameter use and prediction accuracy](plots/capacity-and-prediction.png)','','## Detailed methods and individual results','']
 (p/'REPORT.md').write_text('\n'.join(intro)+'\n\n'+report)
 metadata=dict(python=platform.python_version(),numpy=np.__version__,platform=platform.platform(),compiler=subprocess.check_output(['g++','--version'],text=True).splitlines()[0],concurrent_existing_experiment=True,isolated_runtime_benchmark=False,observed_wall_seconds=(p/'status.json').stat().st_mtime-(p/'config.json').stat().st_mtime,training_episodes=config['settings']['population']*config['settings']['generations']*config['settings']['episodes']*len(rows))
 (p/'reproducibility.json').write_text(json.dumps(metadata,indent=2)+'\n')
 print(json.dumps(dict(summary=summary,metadata=metadata),indent=2))

if __name__=='__main__':analyze(sys.argv[1])

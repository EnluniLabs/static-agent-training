"""Regenerate paper figures exclusively from the frozen paper data snapshot."""
from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
root=Path(__file__).resolve().parent
D=json.loads((root/'data/directional/summary.json').read_text());W=json.loads((root/'data/rewired/history.json').read_text());directional=D['results'][0]['history'];stationary=D['results'][1]['history'];baseline=100*D['grounded_baseline']['left']
fig,axs=plt.subplots(1,2,figsize=(11,4.2),dpi=180,sharey=True)
for ax,h,label in [(axs[0],directional,'Right-only exposure'),(axs[1],W,'Rewired-left exposure')]:
 x=[(v['phase']*100000+v['episodes'])/1000 for v in h];y=[100*v['scores'].get('left',v['scores'].get('original')) for v in h];ax.plot(x,y,'o-',color='#2563eb',ms=3,lw=1.6,label='Original-left success')
 if label.startswith('Rewired'):ax.plot(x,[100*v['scores']['rewired'] for v in h],'s-',color='#d97706',ms=2.7,lw=1.3,label='Rewired-left success')
 else:ax.plot([(v['phase']*100000+v['episodes'])/1000 for v in stationary],[100*v['scores']['left'] for v in stationary],color='#64748b',linestyle=':',label='Left-only control')
 ax.axvline(100,color='#444',ls='--',lw=.8);ax.axhline(baseline,color='#16a34a',ls='--',lw=.8,label='Grounded baseline');ax.set_title(label);ax.set_xlabel('Learning episodes (thousands)');ax.set_ylim(0,100);ax.grid(alpha=.15);ax.legend(fontsize=8,loc='lower left')
axs[0].set_ylabel('Frozen goal success (%)');fig.tight_layout()
for ext in ['png','pdf']:fig.savefig(root/f'figures/exposure-and-return.{ext}')
plt.close(fig)
fig,ax=plt.subplots(figsize=(8,4.2),dpi=180)
for h,label,c in [(directional,'After right-only exposure','#2563eb'),(W,'After rewired-left exposure','#d97706')]:
 rows=[v for v in h if v['phase']==1];ax.plot([v['episodes'] for v in rows],[100*v['scores'].get('left',v['scores'].get('original')) for v in rows],'o-',ms=4,lw=1.7,label=label,color=c)
ax.axhline(baseline,color='#16a34a',ls='--',lw=1,label='Grounded baseline (81.17%)');ax.axhspan(baseline-1,baseline,color='#16a34a',alpha=.12,label='Within 1 percentage point');ax.set_xscale('symlog',linthresh=100);ax.set(xlabel='Original-left return episodes (symmetric log scale)',ylabel='Frozen original-left success (%)',ylim=(20,90),xlim=(0,105000));ax.grid(alpha=.15);ax.legend(fontsize=8,loc='lower right');fig.tight_layout()
for ext in ['png','pdf']:fig.savefig(root/f'figures/recovery-latency.{ext}')
plt.close(fig)

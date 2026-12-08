"""Verify paper structure, citation keys, artifact hashes and primary result claims."""
from pathlib import Path
import hashlib,json,re,math
root=Path(__file__).resolve().parent
md=(root/'manuscript.md').read_text();tex=(root/'main.tex').read_text();draft=(root/'draft.md').read_text()
heads=re.findall(r'^## (\d+)\. (.+)$',md,re.M);assert [int(n) for n,t in heads]==list(range(1,10));assert tex.count('\\section{')==9
keys={x['key'] for x in json.loads((root/'references.json').read_text())};cited={v.strip().lstrip('@') for group in re.findall(r'\[(@[^\]]+)\]',md) for v in group.split(';')};assert cited<=keys;assert '[@' not in draft;assert 'ZZTOKEN' not in tex
for label,path in re.findall(r'!\[(.*?)\]\((.*?)\)',md):assert (root/path).exists();assert (root/path.replace('.png','.pdf')).exists()
manifest=json.loads((root/'data/MANIFEST.json').read_text())
for item in manifest['artifacts']:assert hashlib.sha256((root/item['path']).read_bytes()).hexdigest()==item['sha256'],item['path']
d=json.loads((root/'data/directional/summary.json').read_text());w=json.loads((root/'data/rewired/summary.json').read_text());primary=json.loads((root/'data/primary-results.json').read_text());b=d['grounded_baseline']['left'];assert b==w['baseline']['original']
for row,after,final in [(primary[0],d['results'][0]['after_exposure']['left'],d['results'][0]['final']['left']),(primary[1],w['after_rewiring']['original'],w['after_return']['original'])]:
 assert row['after_exposure']==after and row['after_recovery']==final
 assert math.isclose(row['relative_degradation_pct'],100*(b-after)/b)
 assert f"{row['relative_degradation_pct']:.2f}%" in md
 assert math.isclose(row['lost_performance_recovered_pct'],100*(final-after)/(b-after))
histories=[(d['results'][0]['history'],'left'),(json.loads((root/'data/rewired/history.json').read_text()),'original')]
for row,(history,metric) in zip(primary,histories):
 returns=[x for x in history if x['phase']==1]
 assert row['recovery_within_one_pp']==next(x['episodes'] for x in returns if x['scores'][metric]>=b-.01)
 assert row['first_baseline_match']==next(x['episodes'] for x in returns if x['scores'][metric]>=b)
print('PASS: nine sections, citation keys, figure files, frozen artifact hashes, result calculations and sampled recovery latencies')

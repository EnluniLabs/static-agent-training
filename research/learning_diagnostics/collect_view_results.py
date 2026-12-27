import json,statistics
from pathlib import Path
from oriented_goal_audit import audit
pilot='splus-view-ranking-pilot-20261220'
base='splus-oriented-light-local-views-20261220'
results={}
for name in (base,pilot):
    h=json.loads((Path('runs')/name/'history.json').read_text())
    print(name,h[79].keys(),flush=True)
    results[name]={k:statistics.mean(row[k] for row in h[60:80]) for k in h[79] if type(h[79][k]) in (int,float) and all(type(row.get(k)) in (int,float) for row in h[60:80])}
    print(results[name],flush=True)
for axis in ['horizontal','vertical','mixed']:
    runs = [(f'splus-oriented-light-{axis}-20261220',1000)] if axis!='mixed' else [
        ('splus-oriented-light-merged-20261220',1000),(base,890),(base,80),(pilot,80)]
    result=results[axis]=audit(axis,runs)
    print(axis,result['blind_all'],result['blind_plan'],flush=True)
    for k,m in result['models'].items():
        print(k,m['real'],m['independent_goal'],m['mean_ranking'],flush=True)
    (Path('runs')/pilot/'goal-audit.json').write_text(json.dumps(results,indent=2))

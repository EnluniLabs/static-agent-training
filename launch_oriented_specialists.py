"""Sequential oriented-light specialists and direct merge experiment."""
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT=Path('/home/enluni/projects/static-agent-training')
RUNS=ROOT/'runs'
CURRENT=RUNS/'splus-oriented-light-local-views-20261220'
HORIZONTAL=RUNS/'splus-oriented-light-horizontal-20261220'
VERTICAL=RUNS/'splus-oriented-light-vertical-20261220'
MERGED=RUNS/'splus-oriented-light-merged-20261220'
SEED_POP=MERGED/'seed-population.json.gz'
TEMPLATE=ROOT/'apps/buddy-monitor/light_grid_dashboard.html'
POINTER=RUNS/'SPLUS_RGB332_CURRENT_RUN.txt'
PYTHON=sys.executable

def log(msg):
    print(msg,flush=True)

def report(path):
    f=path/'report.json'
    return json.loads(f.read_text()) if f.exists() else None

def wait_for_current():
    while True:
        r=report(CURRENT)
        if r and r['status']=='completed':
            log('Initial mixed run completed at '+str(r['config']['generations']))
            return
        if r and r['status'] in ('failed','stopped'):
            raise RuntimeError('Initial mixed run did not complete: '+r['status'])
        time.sleep(10)

def dashboard(path,title):
    for _ in range(120):
        if (path/'random-baseline.json').exists() and (path/'report.json').exists():
            break
        time.sleep(1)
    b=json.loads((path/'random-baseline.json').read_text())['success']
    html=TEMPLATE.read_text()
    html=html.replace('S+ Light Grid · Live',title+' · Live')
    html=html.replace('<h1>S+ Light Grid</h1>','<h1>'+title+'</h1>')
    html=html.replace('9×9 mixed goals','9×9 oriented sensory goals')
    html=html.replace('22.3%',f'{b:.1%}')
    html=html.replace('0.22332495647726422',repr(b))
    html=html.replace('.223/ceiling',f'{b}/ceiling')
    html=html.replace("(s.config.freeze_goal_cover?'goal covering fixed':'full covering')","'within-region covering'")
    (path/'index.html').write_text(html)
    POINTER.write_text(str(path.relative_to(ROOT))+'\n')

def train(path,axis,initial=None):
    path.mkdir(exist_ok=True)
    r=report(path)
    if r and r['status']=='completed' and len(json.loads((path/'history.json').read_text()))>=1000:
        log(path.name+' already completed')
        return
    cmd=[PYTHON,'-u','-m','static_agent_training.experimental.agent_s_plus_training',
         '--resume' if (path/'checkpoint.json.gz').exists() else '--workspace-directory',str(path),
         '--environment','light-grid-oriented','--backend','gpu','--learning','global',
         '--evidence-clock','local','--population','128','--generations','1000',
         '--episodes','500','--sensory-regions','4','--chains-per-region','4',
         '--seed','11','--direction',axis,'--structure-preset','baseline',
         '--feedback-half-life','10000','--speciation']
    if initial is not None and not (path/'checkpoint.json.gz').exists():
        cmd+=['--initial-population',str(initial)]
    log('Starting '+path.name)
    with (path/'train.log').open('a') as out:
        proc=subprocess.Popen(cmd,cwd=ROOT,stdout=out,stderr=subprocess.STDOUT)
        dashboard(path,'S+ Oriented '+axis.title())
        code=proc.wait()
    if code:
        raise RuntimeError(f'{path.name} exited {code}; inspect train.log')
    r=report(path)
    if not r or r['status']!='completed':
        raise RuntimeError(f'{path.name} ended without completion: {r}')
    log(path.name+' completed')

def merge():
    MERGED.mkdir(exist_ok=True)
    if SEED_POP.exists():
        log('Merged seed population already exists')
        return
    first=HORIZONTAL/'adapted-champions/01000.json.gz'
    second=VERTICAL/'adapted-champions/01000.json.gz'
    if not first.exists() or not second.exists():
        raise FileNotFoundError('Missing final adapted specialist champion')
    cmd=[PYTHON,'-m','static_agent_training.experimental.agent_s_plus_merge',
         str(first),str(second),'--output',str(SEED_POP),'--copies','128']
    subprocess.run(cmd,cwd=ROOT,check=True)
    log('Merged final adapted specialists into '+str(SEED_POP))

def main():
    r=report(CURRENT)
    if not r or r['status']!='stopped':
        raise RuntimeError('Mixed run must be checkpoint-stopped before specialists begin')
    train(HORIZONTAL,'horizontal')
    train(VERTICAL,'vertical')
    merge()
    train(MERGED,'mixed',SEED_POP)
    log('Sequential specialist and merge experiment completed')

if __name__=='__main__':
    main()

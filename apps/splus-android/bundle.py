"""Create the offline app assets and native model tables from a saved S+ agent."""
import hashlib
import json
import random
import re
import sys
from pathlib import Path

from static_agent_training.experimental.agent_s_kernels import model_buffers
from static_agent_training.experimental.agent_s_plus import AgentSPlus
from static_agent_training.experimental.agent_z_experiment import read_z_artifact
from static_agent_training.experimental.grid_2d_environment import Grid2D

source, target = map(Path, sys.argv[1:])
target.mkdir(parents=True, exist_ok=True)
model = AgentSPlus.from_data(read_z_artifact(source))
base = model.base
if (base.width, base.regions) != (24,4):
    raise ValueError('Expected the 24-bit, four-region S+ grid agent')
nodes, ast, roots, pairs, states = model_buffers(base)
world = Grid2D()
generation = int(source.name.split('.')[0])
def flat(rows):
    return (value for row in rows for value in row)
def table(kind, name, data):
    values = list(data)
    blocks = [','.join(repr(v) for v in values[i:i+16]) for i in range(0,len(values),16)]
    return f'constexpr {kind} {name}[]={{\n'+',\n'.join(blocks)+'\n};\n'
constants = dict(nodes=nodes, terms=len(base.term_ids), pairs=len(base.ids),
    regions=base.regions, reduction_budget=base.reduction_budget,
    max_nodes=base.max_nodes, generation=generation, initial_count=model.evidence_count)
header = '#pragma once\n'+''.join(f'constexpr int {k}={v};\n' for k,v in constants.items())
for item in [
    ('int','ast',ast), ('int','roots',roots), ('int','pair_terms',pairs),
    ('unsigned','reduction_states',states), ('unsigned','random_state',random.Random(11).getstate()[1]),
    ('int','motors',(world.actions[a] for a in sorted(world.actions))),
    ('int','initial_permutation',model.permutation), ('double','initial_evidence',flat(model.evidence)),
    ('double','input_rows',flat(base.embedding)), ('double','output_rows',flat(base.expectations)),
    ('double','mode_rows',flat(base.mode_logits)), ('double','action_rows',flat(base.action_logits)),
]:
    header += table(*item)
(target/'champion.hpp').write_text(header)

html = Path('static_agent_training/experimental/agent_s_grid_playground.html').read_text()
html = re.sub(r'async function post\(path,data=\{\}\).*?\n',
'''function post(path,data={}) {
 try {
  const value=data.cell ?? data.speed ?? Number(data.running ?? 0);
  render(JSON.parse(AnimalNative.send(path,value)));
 } catch(e) { $('error').textContent=e.message; }
}
''', html, count=1)
html = html.replace('Bridge routes','Pooled arrivals').replace('Input corrections','Covering updates')
html = html.replace('Input embeddings learn from tested expectations at rate 0.05. Lambda structures and output heads stay fixed. Moving a goal keeps the agent’s chains and learning.',
    'Tested expectations update the shared sensory mapping. Lambda structures and motor weights stay fixed. Moving a goal preserves active chains and learning.')
html = re.sub(r'<a class="button" href="/api/export".*?</a>','',html,count=1)
html = html.replace('Load latest champion · reset learning','Reload bundled champion')
html = html.replace("d.bridge_pairs+' pairs · banks '+d.bank_pairs.join(' + ')", "d.pairs+' pairs · 4 regions × 4 chain slots'")
html = html.replace("+' · bridge '+d.pairs", "+' · '+d.pairs")
html = re.sub(r'async function poll\(\)\{.*?poll\(\);', '''let lastTick=performance.now();
function poll(){
 const now=performance.now();
 if(!state||state.running&&now-lastTick>=1000/state.speed){
  lastTick=now;
  post(state?'tick':'state');
 }
 setTimeout(poll,25);
}
poll();''',html,count=1)
assert 'fetch(' not in html and 'bank_pairs.join' not in html
html = html.replace('This dashboard', 'This playground')
html = html.replace('Waiting for a decision…','Native S+ is ready.')
(target/'playground.html').write_text(html)
(target/'champion.json').write_text(json.dumps(dict(generation=generation,pairs=len(base.ids),
    sha256=hashlib.sha256(source.read_bytes()).hexdigest())))

import hashlib
import json
import random
from datetime import datetime, timezone
from pathlib import Path

from static_agent_training.experimental.agent_s_bridge import AgentSBridge
from static_agent_training.experimental.agent_s_plus_learning_light_bridge_gpu import scores, scores_initial
from static_agent_training.experimental.agent_z_experiment import read_z_artifact
from static_agent_training.experimental.light_sensor_grid import eligible_tasks, task_split
from static_agent_training.experiment import write_json

source = Path('runs/splus-global-light-bridge-learning-20261219-142246/best-population.json.gz')
population = read_z_artifact(source)
models = [AgentSBridge.from_data(population['members'][i]['individual']) for i in range(2)]
assert all(m.parent_ids == models[0].parent_ids for m in models)
split = task_split(11)
eligible = eligible_tasks(tuple(split['assessment']))
groups = {
    'horizontal': [task for task in eligible if task[0] // 9 == task[1] // 9],
    'vertical': [task for task in eligible if task[0] % 9 == task[1] % 9],
    'diagonal': [task for task in eligible if task[0] // 9 != task[1] // 9 and task[0] % 9 != task[1] % 9],
}
tasks = {k: random.Random(f'direct-banks:{k}:held').choices(v, k=2000) for k, v in groups.items()}

# The controller is present only as a GPU packing scaffold. Different controllers
# must give the same outcome when the direct-bank switch disables their execution.
probe = tasks['diagonal'][:16]
rows = scores_initial(models, probe, seed='direct-banks:probe', bridge_learning=False,
                      specialist_learning=False, direct_banks=True)
assert all(row['internal_emissions'] == 0 and row['cover_updates'] == 0 for row in rows)
assert all(rows[0][key] == rows[1][key] for key in ('successes', 'actions', 'tested', 'bank_tested'))

model = models[0]
baseline = {}
for name, task_set in tasks.items():
    row = scores_initial([model], task_set, seed=f'direct-banks:{name}:frozen',
                         bridge_learning=False, specialist_learning=False, direct_banks=True)[0]
    baseline[name] = {key: row[key] for key in ('successes', 'episodes', 'actions', 'tested', 'correct',
                                                 'bank_tested', 'internal_emissions', 'cover_updates')}
adaptation = random.Random('direct-banks:adapt').choices(eligible_tasks(tuple(split['training'])), k=500)
learned = scores_initial([model], adaptation, seed='direct-banks:adapt:seed',
                         bridge_learning=False, specialist_learning=True, direct_banks=True)[0]
assert learned['internal_emissions'] == 0 and learned['cover_updates'] == 0
after = {}
for name, task_set in tasks.items():
    row = scores([learned['state']], task_set, seed=f'direct-banks:{name}:frozen',
                 bridge_learning=False, specialist_learning=False, direct_banks=True)[0]
    after[name] = {key: row[key] for key in ('successes', 'episodes', 'actions', 'tested', 'correct',
                                              'bank_tested', 'internal_emissions', 'cover_updates')}
directory = Path('runs') / ('splus-direct-two-bank-test-' + datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S'))
directory.mkdir()
manifest = {'protocol': 'splus-direct-two-bank-v1', 'source_bridge_container': str(source),
            'source_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
            'specialist_ids': list(model.parent_ids), 'controller_executed': False,
            'separate_coverings': True, 'cross_bank_feedback_coactivation': True,
            'world': 'light-grid-9x9', 'action_budget': 12, 'source_regions': [p.regions for p in model.parents],
            'held_tasks_per_group': 2000, 'adaptation_episodes': 500,
            'task_split_seed': 11, 'held_groups': {key: len(value) for key, value in groups.items()}}
result = {'manifest': manifest, 'baseline': baseline,
          'adaptation': {key: learned[key] for key in ('successes', 'episodes', 'actions', 'tested', 'correct',
                                                       'bank_tested', 'bank_cover_updates', 'internal_emissions')},
          'after': after}
write_json(directory / 'results.json', result)
write_json(directory / 'adapted-state.json.gz', learned['state'])
print(json.dumps({'directory': str(directory), 'baseline': baseline,
                  'adaptation': result['adaptation'], 'after': after}, indent=2), flush=True)

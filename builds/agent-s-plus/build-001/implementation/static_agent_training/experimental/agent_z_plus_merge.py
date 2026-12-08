"""Package two sets of Agent Z+ champions without training."""
import argparse
from itertools import product
from pathlib import Path

from ..experiment import write_json
from .agent_z import Structure
from .agent_z_experiment import read_z_artifact
from .agent_z_plus import AgentZPlus


POPULATION_SCHEMA = 'crt-agent-z-plus-population-v1'


def merge_agents(first, second):
    if (first.balanced_input != second.balanced_input
            or (first.mode_logits is None) != (second.mode_logits is None)
            or (first.action_logits is None) != (second.action_logits is None)
            or (first.width, first.regions) != (second.width, second.regions)):
        raise ValueError('Parents must use the same signal width and sensory regions')
    pairs = dict(first.structure.pairs) | dict(second.structure.pairs)
    successors = dict(first.structure.successors)
    for source, target in second.structure.successors.items():
        if source in successors and successors[source] != target:
            raise ValueError(f'Conflicting fixed successors for pair {source}')
        successors[source] = target
    structure = Structure(pairs, successors)

    def merge_rows(name):
        rows = []
        for pair in structure.pairs:
            values = [getattr(parent, name)[parent.index[pair]]
                      for parent in (first, second) if pair in parent.index]
            rows.append(values[0] if len(values) == 1 else
                        [a * .5 + b * .5 for a, b in zip(*values)])
        return rows

    return AgentZPlus(structure, merge_rows('embedding'), merge_rows('continuation'),
                      regions=first.regions,
                      action_logits=merge_rows('action_logits') if first.action_logits is not None else None,
                      mode_logits=merge_rows('mode_logits') if first.mode_logits is not None else None,
                      balanced_input=first.balanced_input)


def merge_sets(first, second):
    def load(data):
        if data.get('schema_version') != POPULATION_SCHEMA or not data.get('members'):
            raise ValueError('Expected a nonempty Agent Z+ candidate set')
        return [(i, member, AgentZPlus.from_data(member['individual']))
                for i, member in enumerate(data['members'], 1)]

    left, right = load(first), load(second)
    members = []
    for (i, a, parent_a), (j, b, parent_b) in product(left, right):
        merged = merge_agents(parent_a, parent_b)
        members.append(dict(
            individual=merged.to_data(),
            parents=[dict(index=i, generation=a.get('generation')),
                     dict(index=j, generation=b.get('generation'))],
            shared_pairs=len(set(parent_a.ids) & set(parent_b.ids))))
    return dict(schema_version=POPULATION_SCHEMA, name='Merged Agent Z+ candidates',
                config=dict(model='agent-z-plus', environment='original',
                            sensory_partitions=left[0][2].regions),
                source_type='ordered_pair_merge', members=members)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('first', type=Path)
    parser.add_argument('second', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Choose an output that does not already exist')
    try:
        result = merge_sets(read_z_artifact(args.first), read_z_artifact(args.second))
        result['source_sets'] = [str(args.first), str(args.second)]
        write_json(args.output, result)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.error(str(error))
    print(f"Saved {len(result['members'])} merged candidates to {args.output}")


if __name__ == '__main__':
    main()

"""Atomic NEO checkpoints with individually addressable float64 genomes."""
from array import array
import json
import os
from pathlib import Path
import sys
from zipfile import ZipFile


FILENAME = 'checkpoint.neo'
FORMAT = 'crt-neo-binary-v1'


def write(path, metadata, agents):
    path = Path(path)
    temporary = path.with_suffix('.neo.tmp')
    with ZipFile(temporary, 'w') as archive:
        archive.writestr('manifest.json', json.dumps(metadata | dict(format=FORMAT, count=len(agents)),
                                                     separators=(',', ':')))
        for i, (agent, seeds, budgets, stops) in enumerate(agents):
            shape = dict(schema_version=agent.schema, regions=agent.regions, alphabet=agent.alphabet, spatial=agent.spatial, adaptive_emission=agent.adaptive_emission,
                         pairs=dict(agent.structure.pairs), successors=dict(agent.structure.successors))
            archive.writestr(f'{i}.json', json.dumps(
                dict(individual=shape, seeds=seeds, budgets=budgets, stops=stops),
                separators=(',', ':')))
            values = array('d')
            for table in (agent.embedding, agent.continuation):
                for row in table:
                    values.extend(row)
            if sys.byteorder != 'little':
                values.byteswap()
            archive.writestr(f'{i}.f64', values.tobytes())
    with temporary.open('rb') as handle:
        os.fsync(handle.fileno())
    os.replace(temporary, path)
    fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def manifest(archive):
    data = json.loads(archive.read('manifest.json'))
    if data.pop('format', None) != FORMAT:
        raise ValueError('Unsupported NEO checkpoint format')
    return data


def member(archive, index):
    row = json.loads(archive.read(f'{index}.json'))
    agent = row['individual']
    pairs = len(agent['pairs'])
    symbols = len(agent['alphabet'])
    columns = 33 if agent.get('spatial', False) else agent['regions'] * symbols
    values = array('d')
    values.frombytes(archive.read(f'{index}.f64'))
    if sys.byteorder != 'little':
        values.byteswap()
    stride = symbols + int(agent.get('adaptive_emission', False))
    boundary = pairs * columns
    if len(values) != boundary + pairs * stride:
        raise ValueError('Invalid NEO checkpoint weight count')
    agent['embedding'] = [values[i:i + columns].tolist() for i in range(0, boundary, columns)]
    agent['continuation'] = [values[i:i + stride].tolist() for i in range(boundary, len(values), stride)]
    return row


def read(path, *, metadata_only=False):
    with ZipFile(path) as archive:
        data = manifest(archive)
        if not metadata_only:
            data['population'] = [member(archive, i) for i in range(data['count'])]
    return data


def candidates(path, count):
    with ZipFile(path) as archive:
        data = manifest(archive)
        ranks = data.get('ranks')
        if not ranks:
            return None
        settings = data['settings']
        rows = []
        for i in ranks[:count]:
            row = member(archive, i)
            row.update(generation=data['history'][-1]['generation'] - 1,
                       training_success=data['scores'][i])
            if 'merge_births' in data:
                birth = data['merge_births'][i]
                row['merged'] = None if birth is None else birth > 0
            rows.append(row)
        return dict(schema_version='crt-agent-neo-population-v1', source_type='generation',
                    config=dict(model='agent-neo', environment=settings.get('environment', 'original'),
                                sensory_interface=('combined-spatial' if rows[0]['individual'].get('spatial') else 'opaque-symbol'), sensory_partitions=settings['regions'],
                                action_policy=settings.get('action_policy', 'batch')),
                    members=rows)

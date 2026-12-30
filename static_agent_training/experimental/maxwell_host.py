"""Exact dense S+ rows and atomic, pickle-free checkpoints for the Maxwell GPU trainer."""
from __future__ import annotations

import ctypes as c
from functools import lru_cache
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile
from zipfile import ZIP_STORED, ZipFile

import numpy as np

from .. import serialization
from ..experiment import write_json
from .agent_s import AgentS
from .agent_z_experiment import read_z_artifact


@lru_cache(maxsize=1)
def _normal_pairs():
    source = Path(__file__).resolve().parents[1] / "native/maxwell_gauss.cpp"
    with tempfile.TemporaryDirectory() as tmp:
        binary = Path(tmp)/"gauss.so"
        subprocess.run(["g++", "-std=c++17", "-shared", "-fPIC", "-O3",
                        "-ffp-contract=off", "-fno-builtin-sin", "-fno-builtin-cos",
                        str(source), "-o", str(binary)], check=True)
        f = c.CDLL(str(binary)).maxwell_gauss
    f.argtypes = [c.c_char_p, c.c_void_p, c.c_size_t]
    f.restype = None
    # Host libm and interpreter versions can differ. Check against the active
    # CPython implementation before drawing anything from the training RNG.
    check = random.Random(37)
    probe = np.empty(512)
    f(check.randbytes(8*len(probe)), probe.ctypes.data, len(probe)//2)
    reference = random.Random(37)
    if probe.tobytes() != np.array([reference.gauss(0, 1) for _ in probe]).tobytes():
        return None
    return f


def draw_weights(rng, width, sigma, parent=None):
    """Vectorized CPython gauss, including a cached draw crossing a row boundary."""
    normal = (_normal_pairs() if type(rng) is random.Random and sys.byteorder == "little"
              and sys.implementation.name == "cpython" else None)
    if normal is None:
        values = np.asarray([rng.gauss(0, sigma) for _ in range(width)])
    else:
        spare = rng.gauss_next
        offset = int(spare is not None)
        pairs = (width - offset + 1)//2
        values = np.empty(offset + 2*pairs, dtype=np.float64)
        if offset:
            values[0] = spare
        if pairs:
            normal(rng.randbytes(16*pairs), values[offset:].ctypes.data, pairs)
        rng.gauss_next = float(values[-1]) if len(values) > width else None
        values = values[:width]
        values *= sigma
        values += 0.0
    if parent is not None:
        values += parent
    return values


class DenseAgentS(AgentS):
    """Same model, contiguous float64 arrays for loading, mutation, GPU upload and saving."""

    @staticmethod
    def _table(name, rows, count, columns):
        array = np.array(rows, dtype=np.float64, order="C", copy=True)
        if array.shape != (count, columns) or not np.isfinite(array).all():
            raise ValueError("Invalid " + name)
        return array

    def to_data(self):
        data = self._metadata()
        data.update((key, getattr(self, key).tolist()) for key in TABLES)
        return data


TABLES = ("embedding", "expectations", "action_logits", "mode_logits")
VERSION = "maxwell-dense-f64-v1"
FILENAME = "checkpoint.zip"


def save(directory, state, members, wiring):
    """One atomically replaced file, explicitly little endian, CRC checked on load."""
    path = Path(directory)/FILENAME
    with tempfile.NamedTemporaryFile(dir=directory, prefix=".maxwell-", delete=False) as tmp:
        temporary = Path(tmp.name)
    try:
        with temporary.open("wb") as f:
            with ZipFile(f, "w", compression=ZIP_STORED) as archive:
                population = []
                for i, (model, seeds, budgets, stops) in enumerate(members):
                    row = dict(individual=model._metadata(), seeds=seeds, budgets=budgets, stops=stops)
                    population.append(row)
                    for key in TABLES:
                        values = np.asarray(getattr(model, key), dtype="<f8", order="C")
                        archive.writestr(f"{i}/{key}", memoryview(values).cast("B"))
                    if wiring is not None:
                        wire = np.asarray(wiring[i], dtype="<i4", order="C")
                        if wire.shape != (model.width,):
                            raise ValueError("Invalid wiring shape")
                        archive.writestr(f"{i}/wiring", memoryview(wire).cast("B"))
                if len(population) != state["settings"]["population"]:
                    raise ValueError("Incomplete checkpoint")
                metadata = dict(version=VERSION, wired=wiring is not None, state=dict(state, population=population))
                archive.writestr("metadata.json", serialization.dumps(metadata, separators=(",", ":")))
            f.flush()
            os.fsync(f.fileno())
        os.replace(temporary, path)
        fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    finally:
        temporary.unlink(missing_ok=True)


def load(directory):
    """Read either the latest dense state or a pre-optimization gzip seed."""
    path = Path(directory)/FILENAME
    if not path.exists():
        return read_z_artifact(path.with_name("checkpoint.json.gz"))
    with ZipFile(path) as archive:
        meta = serialization.loads(archive.read("metadata.json"))
        if meta["version"] != VERSION:
            raise ValueError("Unsupported Maxwell checkpoint")
        state = meta["state"]
        if len(state["population"]) != state["settings"]["population"]:
            raise ValueError("Incomplete Maxwell checkpoint")
        for i, row in enumerate(state["population"]):
            model = row["individual"]
            width = model["width"]
            n, t = len(model["pairs"]), len(model["terms"])
            shapes = [(n, width + 1), (t, width), (t, model.get("action_count", 9)), (t, 1)]
            for key, shape in zip(TABLES, shapes):
                model[key] = np.frombuffer(archive.read(f"{i}/{key}"), dtype="<f8").reshape(shape)
            if meta["wired"]:
                row["wiring"] = np.frombuffer(archive.read(f"{i}/wiring"), dtype="<i4").reshape(width).tolist()
    return state


def export(directory, destination):
    """Write a legacy checkpoint in a separate directory for old trainers and archives."""
    destination = Path(destination)
    if destination.resolve() == Path(directory).resolve():
        raise ValueError("Choose a separate export directory")
    state = load(directory)
    population = state.pop("population")
    def rows():
        for row in population:
            data = row["individual"]
            for key in TABLES:
                if isinstance(data[key], np.ndarray):
                    data[key] = data[key].tolist()
            yield row
    write_json(destination/"checkpoint.json.gz", state, population=rows(), fast=True)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=export.__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("destination", type=Path)
    export(**vars(parser.parse_args()))

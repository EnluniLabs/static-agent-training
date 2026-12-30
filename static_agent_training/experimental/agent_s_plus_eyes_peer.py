"""Trusted SSH transport for a deterministic Maxwell evaluation replica."""
import hashlib
import json
import os
import select
import subprocess
import sys

import numpy as np


def send(stream, message):
    stream.write(json.dumps(message, separators=(",", ":"), allow_nan=False) + "\n")
    stream.flush()


def fingerprint(members, wiring, settings, tasks, seed, generation, assignments):
    """Fail closed if the machines did not independently build the same inputs."""
    digest = hashlib.sha256()
    digest.update(json.dumps([generation, seed, settings, assignments],
                             sort_keys=True, separators=(",", ":")).encode())
    digest.update(np.asarray(tasks, dtype="<i4").tobytes())
    for (model, seeds, budgets, stops), wire in zip(members, wiring):
        digest.update(json.dumps(
            [model.ids, model.term_ids, model.pair_terms, model.regions, model.width,
             model.reduction_budget, model.reduction_seed, model.max_nodes, seeds, budgets, stops],
            separators=(",", ":"), sort_keys=True).encode())
        digest.update(np.asarray(wire, dtype="<i4").tobytes())
        for table in (model.embedding, model.expectations, model.mode_logits, model.action_logits):
            digest.update(np.asarray(table, dtype="<f8").tobytes())
    return digest.hexdigest()


class Peer:
    def __init__(self, command, replica):
        self.process = None
        self.buffer = bytearray()
        if replica:
            self.reader, self.writer = sys.stdin, sys.stdout
        elif command:
            self.process = subprocess.Popen([command], stdin=subprocess.PIPE,
                                            stdout=subprocess.PIPE, text=True, bufsize=1)
            self.reader, self.writer = self.process.stdout, self.process.stdin

    def send(self, message):
        send(self.writer, message)

    def receive(self):
        fd = self.reader.fileno()
        while b"\n" not in self.buffer:
            if not select.select([fd], [], [], 180)[0]:
                raise RuntimeError("Timed out waiting for the other Maxwell GPU")
            block = os.read(fd, 65536)
            if not block:
                raise RuntimeError("Remote Maxwell evaluator disconnected")
            self.buffer.extend(block)
            if len(self.buffer) > 2_000_000:
                raise ValueError("Oversized GPU peer frame")
        line, _, self.buffer = self.buffer.partition(b"\n")
        return json.loads(line)

    def close(self):
        if self.process:
            try:
                self.send(dict(op="stop"))
            except BrokenPipeError:
                pass
            try:
                self.writer.close()
            except BrokenPipeError:
                pass
            try:
                self.process.wait(timeout=8)
            except subprocess.TimeoutExpired:
                self.process.terminate()

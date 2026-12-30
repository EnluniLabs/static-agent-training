"""Compare all frozen population and held scores with original Maxwell CUDA."""
import argparse
import os
import random
import time
from pathlib import Path

import cupy as cp
import numpy as np

from static_agent_training.experimental.agent_s_plus_maxwell import (
    AgentS, read_z_artifact, score_layouts, scores, wire_scene, world,
)
from static_agent_training.experimental.agent_s_plus_eyes_fast import fast


def timed(label, call):
    cp.cuda.get_current_stream().synchronize()
    start = time.perf_counter()
    value = call()
    cp.cuda.get_current_stream().synchronize()
    print(f"{label} {time.perf_counter() - start:.3f}s", flush=True)
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("views", type=Path)
    args = parser.parse_args()
    saved = read_z_artifact(args.checkpoint)
    models = [AgentS.from_data(r["individual"]) for r in saved["population"]]
    wires = [r["wiring"] for r in saved["population"]]
    settings = saved["settings"]
    generation = len(saved["history"])
    del saved
    if settings["direction"] != "horizontal" or not settings["same_heading"]:
        raise ValueError("Expected a horizontal same-heading Maxwell checkpoint")
    seed, cap = settings["seed"], settings["move_cap"]
    scene, _, train, held = world(seed, True, args.views)
    train = [(s, g) for s, g in train if s // 9 == g // 9]
    held = [(s, g) for s, g in held.tolist() if s // 9 == g // 9]
    train_rng = random.Random(f"s:{seed}:train:{generation}")
    field = cp.asarray(train_rng.choices(train, k=settings["episodes"]), dtype=cp.int32), scene
    replay = f"s:{seed}:replay:{generation}"
    os.environ["MAXWELL_FAST_FROZEN"] = "0"
    os.environ["MAXWELL_SPLIT_COVER"] = "1"

    def original():
        return score_layouts(models, wires, field, replay, cap, lambda *_: None, learning=False)[0]

    expected = timed("original population", original)
    for _ in range(2):
        actual = timed("fast population", lambda: fast(models, wires, field, replay, cap))
        np.testing.assert_array_equal(actual, expected)
    rng = random.Random(f"s:{seed}:held")
    test = cp.asarray(rng.sample(held, settings["held_episodes"]), dtype=cp.int32)
    winner = int(expected[:, 0].argmax())
    champs = [models[winner]] * 2
    hf = test, wire_scene(scene, [wires[winner]] * 2)
    perm = cp.asarray([list(range(9600)), rng.sample(range(9600), 9600)], dtype=cp.int32)
    pair = perm, cp.zeros((2, 9600*800), dtype=cp.float64), cp.zeros(2, dtype=cp.int32)
    replay = f"s:{seed}:held:replay"
    expected = timed("original held", lambda: scores(
        champs, hf, replay, learning=False, eyes=True, move_cap=cap, covering=pair,
    ))
    for _ in range(2):
        actual = timed("fast held", lambda: fast(champs, None, hf, replay, cap, perm))
        np.testing.assert_array_equal(actual, expected)
    print("All population and held score fields match")


if __name__ == "__main__":
    main()

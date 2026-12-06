"""Matched two-coordinate S+ evidence-clock simulation (not native agent execution).

Run: python research/re_representation/local_clock_simulation.py
Uses the exact positive-support assignment score contrast for source p=(.9,.1),
two admissible permutations, and independent synthetic feedback bits.
"""
import json
import math

N = 1000
HALF_LIFE = 100
ALPHA = 2 ** (-1 / HALF_LIFE)
L = 2 * math.log(1.8)
MODES = ("permanent", "global", "local")


def run():
    out = {}
    for scenario in ("null", "opposite"):
        stats = {m: dict(warmWrong=0, everFlip=0, endWrong=0,
                         returnTimes=[], genuineTimes=[]) for m in MODES}
        for seed in range(1, N + 1):
            state = seed

            def rand():
                nonlocal state
                state = (1664525 * state + 1013904223) & 0xffffffff
                return state / 2**32

            def draw(p, q):
                return L * (int(rand() < p) - int(rand() < q))

            warm = [draw(.9, .1) for _ in range(1000)]
            leak = [draw(.5, .5) if scenario == "null" else draw(.1, .9)
                    for _ in range(50)]
            back = [draw(.9, .1) for _ in range(200)]
            new = [draw(.1, .9) for _ in range(2000)]
            for mode in MODES:
                d = 0.0

                def step(v):
                    nonlocal d
                    d = (d if mode == "permanent" else ALPHA * d) + v

                for v in warm:
                    step(v)
                s = stats[mode]
                s["warmWrong"] += d <= 0
                if mode == "global":
                    d *= ALPHA**1000
                flipped = False
                for v in leak:
                    step(v)
                    flipped |= d < 0
                s["everFlip"] += flipped
                s["endWrong"] += d < 0
                rt = 0 if d > 0 else None
                for i, v in enumerate(back, 1):
                    step(v)
                    if rt is None and d > 0:
                        rt = i
                s["returnTimes"].append(rt)
                gt = None
                for i, v in enumerate(new, 1):
                    step(v)
                    if gt is None and d < 0:
                        gt = i
                s["genuineTimes"].append(gt)

        def summary(values):
            b = sorted(x for x in values if x is not None)
            return dict(median=b[len(b)//2] if b else None,
                        notRecovered=len(values)-len(b),
                        p90=b[int(.9*len(b))] if b else None)

        out[scenario] = {
            m: dict(warmWrong=s["warmWrong"], everFlip=s["everFlip"],
                    endWrong=s["endWrong"], return_time=summary(s["returnTimes"]),
                    genuine_time=summary(s["genuineTimes"]))
            for m, s in stats.items()
        }
    return out


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))

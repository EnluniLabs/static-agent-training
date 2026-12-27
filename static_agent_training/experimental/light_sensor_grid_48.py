"""Four 6-bit attenuated-light sensors on the 9x9 navigation grid."""
import random
from functools import lru_cache

from .light_sensor_grid import SIZE, SENSORS, brightness

BITS_PER_SENSOR = 6
SCALE = 16


def current_signal(position, lamps=None, size=SIZE):
    if not 0 <= position < size * size:
        raise ValueError("Position outside grid")
    lamps = brightness(size=size) if lamps is None else lamps
    if len(lamps) != size * size:
        raise ValueError("Incorrect light field size")
    x, y = position % size, position // size
    signal = 0
    for ox, oy in SENSORS:
        sx, sy = x + ox, y + oy
        intensity = sum(lamps[yy * size + xx] /
                        (1 + 2 * ((xx - sx) ** 2 + (yy - sy) ** 2))
                        for yy in range(size) for xx in range(size))
        signal = (signal << BITS_PER_SENSOR) | min(63, round(intensity / SCALE))
    return signal


def measurements(lamps=None, size=SIZE):
    lamps = brightness(size=size) if lamps is None else lamps
    return tuple(current_signal(p, lamps, size) for p in range(size * size))


def observation(position, goal, signals):
    return (signals[position] << 24) | signals[goal]


def task_split(seed=11, size=SIZE):
    signals = measurements(size=size)
    unique = [i for i, v in enumerate(signals) if signals.count(v) == 1]
    rng = random.Random(f"light-grid-48:{seed}:split")
    rng.shuffle(unique)
    cut = max(1, len(unique) // 5)
    return dict(training=sorted(unique[cut:]), assessment=sorted(unique[:cut]))


@lru_cache(maxsize=32)
def eligible_tasks(goals, size=SIZE, axis="mixed"):
    if axis not in ("mixed", "horizontal", "vertical"):
        raise ValueError("Unknown goal axis")
    signals = measurements(size=size)
    lamps = brightness(size=size)

    def observable(start, target):
        x, y = start % size, start // size
        gx, gy = target % size, target // size
        for ox, oy in SENSORS:
            sx, sy = x + ox, y + oy
            intensity = sum(lamps[yy * size + xx] /
                            (1 + 2 * ((xx - sx) ** 2 + (yy - sy) ** 2))
                            for yy in range(size) for xx in range(size))
            contribution = lamps[target] / (1 + 2 * ((gx - sx) ** 2 + (gy - sy) ** 2))
            if round(intensity / SCALE) != round((intensity - contribution) / SCALE):
                return True
        return False

    allowed = [(p, g) for g in goals for p in range(size * size)
               if p != g and signals[p] != signals[g]
               and (axis == "mixed" or (p // size == g // size
                    if axis == "horizontal" else p % size == g % size))
               and observable(p, g)]
    if not allowed:
        raise ValueError("No distinguishable light-sensor tasks")
    return tuple(allowed)


def sample_tasks(seed, count, goals, size=SIZE, axis="mixed"):
    return random.Random(seed).choices(eligible_tasks(tuple(goals), size, axis), k=count)

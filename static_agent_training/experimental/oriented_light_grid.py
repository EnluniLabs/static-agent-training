"""Oriented four-cone light world for 24-bit Agent S+ sensory goals."""
from functools import lru_cache
from math import cos, sin, radians, hypot
import random


SIZE = 9
ORIENTATIONS = 4  # north, east, south, west; environment-only coordinates
STATE_COUNT = SIZE * SIZE * ORIENTATIONS
SENSOR_ANGLES = (-60, -20, 20, 60)
HALF_FOV = 35
SCALE = 24
MOVE_STEPS = (1, 3, 5)
ACTION_COUNT = 12
LAMP_PAIRED = 'light-grid-reflected-lamps-paired'
LAMP_PIXEL = 'light-grid-reflected-lamps'
LAMP_ACTIONS = (0, 1, 2, 5)
HORIZONTAL_PIXEL = 'light-grid-horizontal-pixel-evolved'
PIXEL_EVOLVED = 'light-grid-oriented-pixel-evolved'
PIXEL_PAIRS = 'light-grid-oriented-pixel-pairs'
PIXEL_CONTRAST = 'light-grid-oriented-pixel-contrast'
PIXEL_REGION_WORLDS = ('light-grid-oriented-pixel-regions', PIXEL_CONTRAST, PIXEL_PAIRS, PIXEL_EVOLVED, HORIZONTAL_PIXEL, LAMP_PIXEL, LAMP_PAIRED)


def pixel_contrast_signal(current, desired):
    """Six interleaved four-bit regions, from two packed 18-bit eye views.

    Each pair of bits is positive/negative, with both clear at zero.
    First pair: requested change in intensity. Second pair: whether that
    change agrees or disagrees with the pixel's contrast to the view mean.
    No previous frame, pose, action, or world-specific constants are used.
    """
    total = sum((current >> shift) & 7 for shift in range(0, 18, 3))
    signal = 0
    for i, shift in enumerate(range(15, -1, -3)):
        here = (current >> shift) & 7
        error = ((desired >> shift) & 7) - here
        product = error * (6 * here - total)
        for plane, flag in enumerate((error > 0, error < 0, product > 0, product < 0)):
            signal |= int(flag) << (23 - 6 * plane - i)
    return signal


def state(cell, heading):
    if not 0 <= cell < SIZE * SIZE or not 0 <= heading < ORIENTATIONS:
        raise ValueError('Invalid light-world state')
    return heading * SIZE * SIZE + cell


def parts(value):
    if not 0 <= value < STATE_COUNT:
        raise ValueError('Invalid light-world state')
    return value % (SIZE * SIZE), value // (SIZE * SIZE)


def transition(value, action):
    """Environment-only motor law: turns, forward/back, then lateral motion."""
    cell, heading = parts(value)
    if not 0 <= action < ACTION_COUNT:
        raise ValueError('Invalid oriented action')
    if action < 2:
        return state(cell, (heading + (-1 if action == 0 else 1)) % 4)
    forward = ((0, -1), (1, 0), (0, 1), (-1, 0))[heading]
    right = (-forward[1], forward[0])
    if action < 5:
        dx, dy = forward
        step = MOVE_STEPS[action - 2]
    elif action < 8:
        dx, dy = -forward[0], -forward[1]
        step = MOVE_STEPS[action - 5]
    elif action < 10:
        dx, dy = -right[0], -right[1]
        step = MOVE_STEPS[action - 8]
    else:
        dx, dy = right
        step = MOVE_STEPS[action - 10]
    x = min(SIZE - 1, max(0, cell % SIZE + step * dx))
    y = min(SIZE - 1, max(0, cell // SIZE + step * dy))
    return state(y * SIZE + x, heading)


def landscape_brightness():
    """Smooth brightness gradient with a broad curved band across the grid."""
    return tuple(
        round(72 + 12 * x + 8 * y + 22 * cos((x - y) * 0.55))
        for y in range(SIZE)
        for x in range(SIZE)
    )


@lru_cache(maxsize=1)
def measurements():
    lamps = landscape_brightness()
    centers = ((0, -1), (1, 0), (0, 1), (-1, 0))
    result = []
    floor = cos(radians(HALF_FOV))
    for value in range(STATE_COUNT):
        cell, heading = parts(value)
        x, y = cell % SIZE, cell // SIZE
        fx, fy = centers[heading]
        rx, ry = -fy, fx
        packed = 0
        for angle in SENSOR_ANGLES:
            ca, sa = cos(radians(angle)), sin(radians(angle))
            sx, sy = ca * fx + sa * rx, ca * fy + sa * ry
            intensity = 0.0
            for source, lamp in enumerate(lamps):
                ox, oy = source % SIZE - x, source // SIZE - y
                distance = hypot(ox, oy)
                if distance == 0:
                    continue
                cosine = (ox * sx + oy * sy) / distance
                if cosine > floor:
                    angular = (cosine - floor) / (1 - floor)
                    intensity += lamp * angular / (1 + 2 * distance * distance)
            packed = (packed << 3) | min(7, round(intensity / SCALE))
        result.append(packed)
    return tuple(result)


def difference_signal(current, desired):
    value = 0
    for shift in (9, 6, 3, 0):
        value = (value << 6) | ((((desired >> shift) & 7) - ((current >> shift) & 7)) & 63)
    return value


@lru_cache(maxsize=1)
def tuned_eye_measurements():
    """Two forward-facing eyes, each sampling two overlapping cones."""
    lamps = landscape_brightness()
    forward = ((0, -1), (1, 0), (0, 1), (-1, 0))
    floor = cos(radians(22))
    result = []
    for pose in range(STATE_COUNT):
        cell, heading = parts(pose)
        x, y = cell % SIZE, cell // SIZE
        fx, fy = forward[heading]
        rx, ry = -fy, fx
        packed = 0
        for angle in (-60, -16, 16, 60):
            eye_offset = -0.25 if angle < 0 else 0.25
            ca, sa = cos(radians(angle)), sin(radians(angle))
            sx, sy = ca * fx + sa * rx, ca * fy + sa * ry
            brightness = 0.0
            for source, lamp in enumerate(lamps):
                dx = source % SIZE - x - eye_offset * rx
                dy = source // SIZE - y - eye_offset * ry
                distance = hypot(dx, dy)
                if distance == 0:
                    continue
                alignment = (dx * sx + dy * sy) / distance
                if alignment > floor:
                    brightness += lamp * (alignment - floor) / (
                        (1 - floor) * (1 + 2 * distance * distance)
                    )
            packed = (packed << 3) | min(7, round(brightness / 9))
        result.append(packed)
    return tuple(result)


@lru_cache(maxsize=1)
def pixel_eye_measurements():
    """Three angular pixels per forward-facing eye, three bits per pixel."""
    return _render_pixels(landscape_brightness())


@lru_cache(maxsize=1)
def reflected_pixel_measurements():
    """Four overhead lamps illuminate a uniformly diffuse floor. Only the floor is visible."""
    lamps = ((1, 1, 936), (7, 2, 1456), (2, 6, 1222), (6, 7, 715))
    height = 1.6
    floor = tuple(
        0.65 * sum(power * height / ((x-lx)**2 + (y-ly)**2 + height**2)**1.5
                   for lx, ly, power in lamps)
        for y in range(SIZE) for x in range(SIZE)
    )
    return _render_pixels(floor)


def _render_pixels(lamps):
    centers = ((0, -1), (1, 0), (0, 1), (-1, 0))
    cutoff = cos(radians(24))
    packed_views = []
    for pose in range(STATE_COUNT):
        cell, heading = parts(pose)
        fx, fy = centers[heading]
        rx, ry = -fy, fx
        packed = 0
        for offset in (-0.25, 0.25):
            x = cell % SIZE + offset * rx
            y = cell // SIZE + offset * ry
            for angle in (-44, 0, 44):
                ca, sa = cos(radians(angle)), sin(radians(angle))
                sx, sy = ca * fx + sa * rx, ca * fy + sa * ry
                brightness = 0.0
                for source, lamp in enumerate(lamps):
                    dx, dy = source % SIZE - x, source // SIZE - y
                    distance = hypot(dx, dy)
                    alignment = (dx * sx + dy * sy) / distance
                    if alignment > cutoff:
                        brightness += lamp * (alignment - cutoff) / (
                            (1 - cutoff) * (1 + 2 * distance * distance)
                        )
                packed = (packed << 3) | min(7, round(brightness / 13))
        packed_views.append(packed)
    return tuple(packed_views)


def _layout_views(tuned):
    if tuned == 'lamps':
        return reflected_pixel_measurements()
    if tuned == 'pixels':
        return pixel_eye_measurements()
    return tuned_eye_measurements() if tuned else measurements()


def paired_observation(position, goal):
    """Pack current and desired four-sensor views without subtracting them."""
    values = measurements()
    return (values[position] << 12) | values[goal]


def observation(position, goal):
    values = measurements()
    return difference_signal(values[position], values[goal])


def task_split(seed=11, *, tuned=False):
    groups = {}
    for value, signal in enumerate(_layout_views(tuned)):
        groups.setdefault(signal, []).append(value)
    signals = sorted(groups)
    random.Random(f'oriented-light:{seed}:split').shuffle(signals)
    cut = max(1, len(signals) // 5)
    return {'training': sorted(signals[cut:]), 'assessment': sorted(signals[:cut])}


@lru_cache(maxsize=8)
def eligible_tasks(goals, axis="mixed", *, tuned=False):
    """Goal views reached by <=3 actions and <=3 cells from the start."""
    if axis not in ("mixed", "horizontal", "vertical"):
        raise ValueError("Unknown oriented goal axis")
    allowed = set(goals)
    signals = _layout_views(tuned)
    rows = []
    for start in range(STATE_COUNT):
        seen = {start}
        frontier = {start}
        for _ in range(3):
            nxt = {transition(v, a) for v in frontier for a in range(ACTION_COUNT)} - seen
            seen.update(nxt)
            frontier = nxt
        sx, sy = start % (SIZE * SIZE) % SIZE, start % (SIZE * SIZE) // SIZE
        for goal in seen - {start}:
            gx, gy = goal % (SIZE * SIZE) % SIZE, goal % (SIZE * SIZE) // SIZE
            if (abs(sx - gx) + abs(sy - gy) <= 3
                    and (axis == "mixed" or (sy == gy and sx != gx if axis == "horizontal" else sx == gx and sy != gy))
                    and signals[goal] in allowed
                    and signals[start] != signals[goal]):
                rows.append((start, goal))
    if not rows:
        raise ValueError('No distinct locally reachable views')
    return tuple(sorted(rows))


def sample_tasks(seed, count, goals, axis="mixed", *, tuned=False):
    return random.Random(seed).choices(eligible_tasks(tuple(goals), axis, tuned=tuned), k=count)


def lamp_split(seed):
    # The Android game uses the original seed-11 horizontal held-out pose pairs.
    original = task_split(seed, tuned='pixels')
    views = reflected_pixel_measurements()
    held = {views[g] for _,g in eligible_tasks(tuple(original['assessment']), 'horizontal', tuned='pixels')}
    return dict(assessment=sorted(held), training=sorted(set(views)-held))


@lru_cache(maxsize=8)
def lamp_tasks(goals):
    allowed = set(goals)
    views = reflected_pixel_measurements()
    original = task_split(11, tuned='pixels')
    group = 'assessment' if allowed == set(lamp_split(11)['assessment']) else 'training'
    pairs = eligible_tasks(tuple(original[group]), 'horizontal', tuned='pixels')
    return tuple((a,b) for a,b in pairs if views[b] in allowed and views[a]!=views[b])


def sample_lamp_tasks(seed, count, goals, axis='horizontal'):
    if axis != 'horizontal':
        raise ValueError('This lamp experiment uses horizontal goals')
    return random.Random(seed).choices(lamp_tasks(tuple(goals)), k=count)


def horizontal_split(seed):
    signals = sorted(set(pixel_eye_measurements()[:81]))
    random.Random(f'horizontal:{seed}').shuffle(signals)
    cut = len(signals)//5
    return dict(training=sorted(signals[cut:]), assessment=sorted(signals[:cut]))


def horizontal_tasks(seed, count, goals, axis="horizontal"):
    views = pixel_eye_measurements()
    choices = [(s,g) for s in range(81) for g in range(81)
               if s//9 == g//9 and 1 <= abs(s-g) <= 3
               and views[g] in goals and views[s] != views[g]]
    return random.Random(seed).choices(choices,k=count)


def random_success(tasks, steps=12, *, tuned=False, actions=range(ACTION_COUNT)):
    """Exact independent uniform-action hitting probability on task views."""
    from collections import defaultdict
    signals = _layout_views(tuned)
    transitions = tuple(tuple(transition(s, a) for a in actions) for s in range(STATE_COUNT))
    values = []
    for start, goal in tasks:
        target = signals[goal]
        pending = {start: 1.0}
        hit = 0.0
        for _ in range(steps):
            later = defaultdict(float)
            for source, probability in pending.items():
                for after in transitions[source]:
                    share = probability / len(actions)
                    if signals[after] == target:
                        hit += share
                    else:
                        later[after] += share
            pending = later
        values.append(hit)
    return sum(values) / len(values)

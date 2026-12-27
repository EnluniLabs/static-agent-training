"""Physical grid and object-independent RGB332 measurements for S+."""
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
import random

from .grid_2d_environment import Grid2D, VECTORS

SIZE = 7
FIELD = 5
BACKGROUND = 0


def gradient_terrain(size=SIZE):
    """A static surface with smoothly increasing red and green reflectance."""
    levels = [i if size <= 8 else round(7*i/(size-1)) for i in range(size)]
    return bytes((x << 5) | (y << 2) | 1 for y in levels for x in levels)



def banded_gradient_terrain():
    """Red and green ramps under a four-phase diagonal blue band pattern."""
    return bytes(
        (x << 5) | (y << 2) | ((x + y + 1) % 4)
        for y in range(SIZE)
        for x in range(SIZE)
    )


def rgb444_gradient(size):
    return rgb_gradient(size,4)


def rgb_gradient(size,channel_bits):
    """A smooth surface with evenly quantized red and green ramps."""
    maximum=(1 << channel_bits)-1
    levels=[round(maximum*i/(size-1)) for i in range(size)]
    return tuple((x << (2*channel_bits)) | (y << channel_bits) | (1 << (channel_bits-2))
                 for y in levels for x in levels)


def rgb444_measurement(ground, size, field, position):
    return rgb_measurement(ground,size,field,position,4)


def rgb_measurement(ground,size,field,position,channel_bits):
    """Measure colour with opacity 1/(1 + distance), against black."""
    channel_mask=(1 << channel_bits)-1
    x, y = position % size, position // size
    radius = field // 2
    values = []
    for dy in range(-radius, radius+1):
        for dx in range(-radius, radius+1):
            a, b = x+dx, y+dy
            if not (0 <= a < size and 0 <= b < size):
                values.append(0)
                continue
            colour = ground[b*size+a]
            opacity = 1 / (1 + (dx*dx+dy*dy)**0.5)
            values.append(sum(round(((colour >> shift) & channel_mask)*opacity) << shift
                              for shift in (2*channel_bits,channel_bits,0)))
    return tuple(values)


@lru_cache(maxsize=None)
def visibility_rays(field=FIELD):
    """Intermediate cells hit by a ray from centre to target centre.

    A cell touched only at a corner has zero intersection length and does
    not obstruct the ray. Precompute the short rays once per field size.
    """
    rays = []
    for y in range(-(field//2), field//2+1):
        for x in range(-(field//2), field//2+1):
            points = []
            for dy in range(-(field//2), field//2+1):
                for dx in range(-(field//2), field//2+1):
                    if (dx, dy) in ((0, 0), (x, y)):
                        continue
                    start, end = Fraction(0), Fraction(1)
                    for p, direction in ((dx, x), (dy, y)):
                        if direction == 0:
                            if p:
                                start = end
                        else:
                            a, b = sorted((Fraction(2*p-1, 2*direction),
                                           Fraction(2*p+1, 2*direction)))
                            start, end = max(start, a), min(end, b)
                    if start < end:
                        points.append((dx, dy))
            rays.append(((x, y), tuple(points)))
    return tuple(rays)



@dataclass(frozen=True)
class Body:
    cells: tuple[int, ...]
    colour: int
    opaque: bool = False
    solid: bool = False
    nutrition: int = 0

    def __post_init__(self):
        if not self.cells or len(set(self.cells)) != len(self.cells):
            raise ValueError('Bodies need distinct occupied cells')
        if any(cell < 0 for cell in self.cells):
            raise ValueError('Occupied cell outside the grid')
        if not 0 <= self.colour <= 255 or self.nutrition < 0:
            raise ValueError('Invalid colour or nutrition')


class Scene:
    """Packed colours and an opacity bitmask indexed by physical cell."""

    def __init__(self, bodies=(), *, ground=None, size=SIZE, field=FIELD):
        if size < 1 or field < 1 or field % 2 == 0:
            raise ValueError('Grid size and odd field size must be positive')
        self.size = size
        self.viewpoints = viewpoints(size, field)
        self.ground = bytes(size*size) if ground is None else bytes(ground)
        if len(self.ground) != size*size:
            raise ValueError('Ground must have one RGB332 colour per cell')
        self.cells = {}
        self.colours = bytearray(self.ground)
        self.opacity = 0
        for body in bodies:
            self.add(body)

    def add(self, body):
        if any(cell >= self.size*self.size for cell in body.cells):
            raise ValueError('Occupied cell outside the grid')
        if any(cell in self.cells for cell in body.cells):
            raise ValueError('Bodies may not overlap')
        for cell in body.cells:
            self.cells[cell] = body
            self.colours[cell] = body.colour
            if body.opaque:
                self.opacity |= 1 << cell

    def remove(self, body):
        if any(self.cells.get(cell) is not body for cell in body.cells):
            raise ValueError('Body is not present in this scene')
        for cell in body.cells:
            del self.cells[cell]
            self.colours[cell] = self.ground[cell]
            self.opacity &= ~(1 << cell)

    def measurement(self, position):
        if not 0 <= position < self.size*self.size:
            raise ValueError('Observer outside the grid')
        return self.measurements(position)

    def measurements(self, position):
        # Each entry contains a destination index and a mask of all
        # intermediate occluders, compiled for every viewpoint.
        colours, opaque = self.colours, self.opacity
        return bytes(colours[cell] if cell >= 0 and not (opaque & blockers)
                     else BACKGROUND for cell, blockers in self.viewpoints[position])

    def position_targets(self):
        """Index actual obtainable observations, including aliases."""
        groups = {}
        for cell in range(self.size*self.size):
            groups.setdefault(self.measurements(cell), []).append(cell)
        return {sample: tuple(cells) for sample, cells in groups.items()}


@lru_cache(maxsize=None)
def viewpoints(size=SIZE, field=FIELD):
    fields = []
    for cell in range(size*size):
        x, y = cell%size, cell//size
        entries = []
        for (dx, dy), ray in visibility_rays(field):
            a, b = x+dx, y+dy
            if not (0 <= a < size and 0 <= b < size):
                entries.append((-1, 0))
                continue
            blocked = sum(1 << ((y+ry)*size+x+rx) for rx, ry in ray)
            entries.append((b*size+a, blocked))
        fields.append(tuple(entries))
    return tuple(fields)


class FoodGrid:
    """Same move wires and rotating batch order as the existing grid.

    Energy is internal state. No energy, nutrition, coordinate or object IDs
    are appended to the external 200-bit measurement.
    """
    def __init__(self, seed, *, initial_energy=18, capacity=48, food_sources=4):
        if not 1 <= initial_energy <= capacity or not 1 <= food_sources < SIZE*SIZE:
            raise ValueError('Invalid energy or food count')
        self.rng = random.Random(seed)
        self.position = self.rng.randrange(SIZE*SIZE)
        self.energy = initial_energy
        self.capacity = capacity
        self.scene = Scene()
        self.actions = Grid2D().actions
        self.tick = self.food_eaten = self.actions_taken = 0
        for _ in range(food_sources):
            self.spawn_food()

    def spawn_food(self):
        free = [cell for cell in range(SIZE*SIZE)
                if cell != self.position and cell not in self.scene.cells]
        if free:
            cell = self.rng.choice(free)
            nutrition = 8 + 4*self.rng.randrange(6)
            # Colour is a physical property independent of nutrition.
            self.scene.add(Body((cell,), colour=0b00011100, nutrition=nutrition))

    def measurement(self):
        return self.scene.measurement(self.position)

    def step(self, proposals):
        """Advance a tick. Slots without a physical emission are None."""
        proposals = tuple(proposals)
        if self.energy <= 0:
            raise RuntimeError('Lifetime has ended')
        if any(wire is not None and wire not in self.actions for wire in proposals):
            raise ValueError('Invalid physical action wire')
        acted = False
        for i in range(len(proposals)):
            wire = proposals[(self.tick+i) % len(proposals)]
            if wire is None:
                continue
            acted = True
            self.energy -= 1
            self.actions_taken += 1
            dx, dy = VECTORS[self.actions[wire]]
            x = min(6, max(0, self.position%SIZE+dx))
            y = min(6, max(0, self.position//SIZE+dy))
            target = y*SIZE+x
            body = self.scene.cells.get(target)
            if body is None or not body.solid:
                self.position = target
                if body is not None and body.nutrition:
                    self.energy = min(self.capacity, self.energy+body.nutrition)
                    self.scene.remove(body)
                    self.food_eaten += 1
                    self.spawn_food()
            if self.energy <= 0:
                break
        if not acted:
            self.energy -= 1
        self.tick += 1
        return self.measurement()

    def goal_reached(self, desired):
        if not isinstance(desired, bytes) or len(desired) != 25:
            raise ValueError('A desired measurement must contain 25 RGB332 bytes')
        return self.measurement() == desired

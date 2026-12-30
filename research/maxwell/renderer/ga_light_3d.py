"""Three-dimensional Cl(3,0) Maxwell field for the playable optics test."""

import numpy as np

from ga_light import geometric_product
from geometry import LAMP_X, LAMP_Y, OBJECT_HEIGHT, OBJECTS, footprint

VECTORS = (1, 2, 4)
BIVECTORS = (6, 5, 3)
DT = 0.54  # Unit grid spacing and wave speed, below the 3D CFL limit.


def derivative_terms(sources, targets):
    for axis, direction in enumerate(VECTORS):
        for source in sources:
            target, sign = geometric_product(direction, source)
            if target in targets:
                yield axis, source, target, sign


def difference(out, field, axis, forward):
    """Same periodic stencil as roll, with one reusable workspace."""
    interior = [slice(None)] * 3
    neighbor = interior.copy()
    boundary = interior.copy()
    opposite = interior.copy()
    if forward:
        interior[axis], neighbor[axis], boundary[axis], opposite[axis] = slice(1,None), slice(-1), -1, 0
        np.subtract(field[tuple(interior)], field[tuple(neighbor)], out=out[tuple(neighbor)])
        np.subtract(field[tuple(opposite)], field[tuple(boundary)], out=out[tuple(boundary)])
    else:
        interior[axis], neighbor[axis], boundary[axis], opposite[axis] = slice(1,None), slice(-1), 0, -1
        np.subtract(field[tuple(interior)], field[tuple(neighbor)], out=out[tuple(interior)])
        np.subtract(field[tuple(boundary)], field[tuple(opposite)], out=out[tuple(boundary)])


def propagate(steps=540, materials=True):
    x, y, z = np.ogrid[:89, :89, :45]
    edge = np.minimum(np.minimum(np.minimum(x, 88-x), np.minimum(y, 88-y)),
                      np.minimum(z, 44-z))
    damping = np.exp(-.28 * (np.maximum(0, 9-edge)/9)**2).astype(np.float32)
    # Dielectric interfaces scatter the Maxwell field. Loss inside the
    # materials absorbs some energy and limits reflection from the grid edge.
    epsilon = np.ones(damping.shape, np.float32)
    if materials:
        floor = np.broadcast_to(z < 13, damping.shape)
        epsilon[floor] = 4
        damping[floor] *= .98
        for i, (ox, oy, shape) in enumerate(OBJECTS):
            mask = (footprint(shape, (x-12)/8-ox, (y-12)/8-oy)
                    & (z>=13) & (z<=13+round(8*OBJECT_HEIGHT)))
            epsilon[mask] = 5 + i
            damping[mask] *= .99
    electric_step = DT / epsilon
    field = {i: np.zeros(damping.shape, np.float32) for i in VECTORS+BIVECTORS}
    flux = np.zeros((3, *damping.shape), np.float32)
    magnetic = tuple(derivative_terms(VECTORS, BIVECTORS))
    electric = tuple(derivative_terms(BIVECTORS, VECTORS))
    delta = np.empty_like(damping)
    electric_steps = {1: electric_step, -1: -electric_step}
    for step in range(steps):
        for axis, source, target, sign in magnetic:
            difference(delta, field[source], axis, forward=True)
            delta *= DT*sign
            field[target] -= delta
        for blade in BIVECTORS:
            field[blade] *= damping
        sample = step >= steps-144 and step % 3 == 0
        before = [field[b].copy() for b in VECTORS] if sample else None
        for axis, source, target, sign in electric:
            difference(delta, field[source], axis, forward=False)
            delta *= electric_steps[sign]
            field[target] -= delta
        field[4][12+8*LAMP_X,12+8*LAMP_Y,34] += .12*np.sin(2*np.pi*step*DT/9)
        for axis, blade in enumerate(VECTORS):
            f = field[blade]
            f *= damping
            if sample:
                centered = (f+before[axis])*.5
                before[axis] = (centered+np.roll(centered,1,axis))*.5
        if sample:
            b = []
            for axis, blade in enumerate(BIVECTORS):
                f = field[blade] * (-1 if axis == 1 else 1)
                for offset in range(3):
                    if offset != axis:
                        f = (f+np.roll(f,1,offset))*.5
                b.append(f)
            for a in range(3):
                i, j = (a+1)%3, (a+2)%3
                flux[a] += before[i]*b[j]-before[j]*b[i]
    if not np.isfinite(flux).all():
        raise RuntimeError("Non-finite Maxwell field")
    return flux


def sensor_views(flux):
    pose = np.arange(648)[:,None,None,None]
    yaw = np.deg2rad(-90 + 45*(pose//81) +
                     np.array([-35,35])[None,:,None,None] + np.linspace(-39,39,18))
    pitch = np.deg2rad(np.linspace(37,-37,12))[None,None,:,None]
    dx, dy, dz = np.broadcast_arrays(np.cos(yaw)*np.cos(pitch),
                                    np.sin(yaw)*np.cos(pitch), np.sin(pitch))
    # Fractional detector coordinates give each elevation its own sample.
    locations = np.stack((12+8*(pose%9)+9*dx, 12+8*(pose%81//9)+9*dy, 22+9*dz))
    base = np.floor(locations).astype(int)
    frac = locations-base
    vector = np.zeros((3,*dx.shape),np.float32)
    for corner in np.ndindex(2,2,2):
        index = tuple(base[a]+corner[a] for a in range(3))
        weight = np.prod([frac[a] if corner[a] else 1-frac[a] for a in range(3)],axis=0)
        vector += flux[(slice(None),*index)]*weight
    incoming = np.maximum(0, -(vector[0]*dx+vector[1]*dy+vector[2]*dz))
    full_scale = np.percentile(incoming[incoming>0], 99)
    # Compand before the 4-bit ADC so faint diffracted light survives quantization.
    return np.rint(15*np.sqrt(np.clip(incoming/full_scale,0,1))).astype(np.uint8)

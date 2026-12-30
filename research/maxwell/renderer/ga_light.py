"""2D Maxwell optics test in Cl(3,0), with c = epsilon0 = mu0 = 1.

F = E + I B. The source-free update is d_t F = -(e_x d_x + e_y d_y) F.
The invariant polarization subspace uses e_z, e_yz, and e_xz.
Magnetic coefficients live on staggered edges and half time steps.
"""

import json
from pathlib import Path

import numpy as np


E_Z, E_YZ, E_XZ = 4, 6, 5
BASIS = (E_Z, E_YZ, E_XZ)


def geometric_product(left, right):
    """Multiply orthonormal Euclidean basis blades encoded as bit masks."""
    swaps = sum((right & (bit - 1)).bit_count() for bit in (1, 2, 4) if left & bit)
    return left ^ right, (-1) ** swaps


def propagate(wall):
    size, steps, dt = 160, 850, 0.65
    y, x = np.indices((size, size))
    edge = np.minimum.reduce((x, y, size - 1 - x, size - 1 - y))
    damping = np.exp(-0.23 * np.maximum(0, 20 - edge)**2 / 400)
    solid = (x >= 78) & (x <= 81) & (abs(y - 80) >= 7) if wall else None
    field = {blade: np.zeros_like(x, dtype=float) for blade in BASIS}
    intensity = np.zeros_like(field[E_Z])
    flux_x, flux_y = intensity.copy(), intensity.copy()
    for step in range(steps):
        # First update the magnetic half-step from the electric coefficient.
        for axis, direction in ((1, 1), (0, 2)):
            target, sign = geometric_product(direction, E_Z)
            field[target] -= dt * sign * (np.roll(field[E_Z], -1, axis) - field[E_Z])
            field[target] *= damping
        # Then update the electric coefficient from the magnetic half-step.
        for axis, direction in ((1, 1), (0, 2)):
            source, _ = geometric_product(direction, E_Z)
            _, sign = geometric_product(direction, source)
            field[E_Z] -= dt * sign * (field[source] - np.roll(field[source], 1, axis))
        field[E_Z][80, 38] += 0.08 * np.sin(2 * np.pi * step * dt / 12)
        field[E_Z] *= damping
        if solid is not None:
            field[E_Z][solid] = 0
        if step >= 500:
            electric = field[E_Z]
            intensity += electric**2
            # E cross B. The e_xz coefficient is -B_y.
            flux_x += electric * (field[E_XZ] + np.roll(field[E_XZ], 1, 1)) / 2
            flux_y += electric * (field[E_YZ] + np.roll(field[E_YZ], 1, 0)) / 2
    return [value / (steps - 500) for value in (intensity, flux_x, flux_y)]


def sensor_bins(flux_x, flux_y):
    """Two 18-bin detector arcs facing left, with overlapping fields of view."""
    angles = np.deg2rad(180 + np.array([-30, 30])[:, None] + np.linspace(-39, 39, 18))
    dx, dy = np.cos(angles), np.sin(angles)
    x = np.rint(111 + 20 * dx).astype(int)
    y = np.rint(80 + 20 * dy).astype(int)
    return np.maximum(0, -flux_x[y, x] * dx - flux_y[y, x] * dy)


def main():
    results = [propagate(False), propagate(True)]
    sensors = [sensor_bins(fx, fy) for _, fx, fy in results]
    assert all(np.isfinite(a).all() for result in results for a in result)
    assert not np.allclose(sensors[0], sensors[1])
    full_scale = max(a.max() for a in sensors)
    limit = max(np.percentile(a, 99.5) for a, *_ in results)
    frames = [np.rint(255 * np.sqrt(np.clip(a / limit, 0, 1))).astype(int).ravel().tolist()
              for a, *_ in results]
    bins = [np.rint(15 * a / full_scale).astype(int).tolist() for a in sensors]
    template = Path(__file__).with_name("ga_light.html")
    output = template.with_name("Maxwell-Eyes.html")
    output.write_text(template.read_text(encoding="utf-8").replace(
        "GA_RESULTS", json.dumps({"frames": frames, "bins": bins}, separators=(",", ":"))),
        encoding="utf-8")
    print("4-bit detector readings on a shared scale", bins)


if __name__ == "__main__":
    main()

"""24-bit goal-minus-current light measurements for the 9x9 S+ world."""
from .light_sensor_grid import SIZE, measurements, task_split, sample_tasks, eligible_tasks


def difference_signal(current, desired):
    """Four oriented 3-bit sensor differences, signed in 6-bit two's complement."""
    if not all(type(value) is int and 0 <= value < 1 << 12 for value in (current, desired)):
        raise ValueError("Expected two 12-bit four-sensor measurements")
    signal = 0
    for shift in (9, 6, 3, 0):
        delta = ((desired >> shift) & 7) - ((current >> shift) & 7)
        signal = (signal << 6) | (delta & 63)
    return signal


def observation(position, goal, signals=None):
    values = measurements() if signals is None else signals
    if not all(type(cell) is int and 0 <= cell < len(values) for cell in (position, goal)):
        raise ValueError("Positions must be cells in the light grid")
    return difference_signal(values[position], values[goal])

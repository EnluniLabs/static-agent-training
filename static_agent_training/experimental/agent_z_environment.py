"""Agent Z environment adapter for signed relative-position measurements."""
import random
from types import MappingProxyType

from ..environment import MOVES
from .agent_z import Feedback


class NumberLine:
    """Map exact byte patterns to actions, then measure once after the action batch."""

    def __init__(self, *, encoding_seed=0, action_limit=12, action_policy="batch"):
        if action_limit < 1:
            raise ValueError('action limit must be positive')
        moves = list(MOVES)
        random.Random(f'moves:{encoding_seed}').shuffle(moves)
        self.actions = MappingProxyType({bytes([0x70 + i]): move for i, move in enumerate(moves)})
        if action_policy not in ("batch", "vote"):
            raise ValueError("expected batch or vote action policy")
        self.action_policy = action_policy
        self.action_limit = action_limit
        self.done = True

    def measurement(self):
        return (self.goal - self.position).to_bytes(1, 'big', signed=True)

    def reset(self, task):
        start, goal = task
        if any(type(value) is not int or not -20 <= value <= 20 for value in task):
            raise ValueError('expected integer start and goal between -20 and 20')
        self.position, self.goal, self.remaining = start, goal, self.action_limit
        self.done = start == goal
        return self.measurement()

    def _action_wire(self, signal):
        return signal

    def _advance(self, move):
        self.position = max(-20, min(20, self.position + move))

    def interpret(self, signals, *, action_mask=None):
        if self.done:
            raise RuntimeError('reset required')
        signals = tuple(self._action_wire(signal) for signal in signals)
        if action_mask is not None and len(action_mask) != len(signals):
            raise ValueError("Emission mode count mismatch")
        recipients = frozenset(i for i, signal in enumerate(signals)
                               if not (action_mask[i] if action_mask is not None else signal in self.actions))
        # Order by wire pattern, retaining duplicates. Stop applying actions at
        # the first terminal state, then measure that state if any chain expects it.
        actions = sorted(signal for i, signal in enumerate(signals) if i not in recipients)
        if self.action_policy == "vote" and actions:
            from .signals import Action, resolve_actions
            alphabet = tuple(self.actions)
            result = resolve_actions((Action(alphabet.index(signal)) for signal in actions),
                                     policy="vote", action_count=len(alphabet))
            actions = [alphabet[result.action.index]] if isinstance(result.action, Action) else []
        for signal in actions:
            self._advance(self.actions[signal])
            self.remaining -= 1
            self.done = self.position == self.goal or self.remaining == 0
            if self.done:
                break
        return Feedback(self.measurement() if recipients else None, recipients, self.done,
                        self.position == self.goal)

class LightsOut(NumberLine):
    """Lossless two-byte board observation with a low-byte motor alphabet."""

    def __init__(self, *, action_policy="batch", environment="lights-out"):
        from ..lights_out import StimulusLightsOut

        super().__init__(action_policy=action_policy)
        self.environment = environment
        self.actions = MappingProxyType({bytes([0x70 + i]): mask
                                        for i, mask in enumerate(StimulusLightsOut(environment=environment).moves)})

    def reset(self, task):
        from ..lights_out import solutions

        start, goal = task
        if type(start) is not int or start == 0 or start not in solutions(self.environment) or goal != 0:
            raise ValueError("Expected a solvable nonzero Lights Out board and goal 0")
        self.position, self.goal, self.remaining, self.done = start, 0, self.action_limit, False
        return self.measurement()

    def measurement(self):
        return self.position.to_bytes(2, "big")

    def _action_wire(self, signal):
        return signal[-1:]

    def _advance(self, move):
        self.position ^= move


class NeighborNumberLine(NumberLine):
    """One 24-bit observation containing position, displacement, and local cells."""

    def measurement(self):
        cells = 0
        for offset in (-2, -1, 1, 2):
            point = self.position + offset
            value = 2 if not -20 <= point <= 20 else int(point == self.goal)
            cells = (cells << 2) | value
        return bytes((self.position & 255, (self.goal-self.position) & 255, cells))

    def _action_wire(self, signal):
        # Motor decoding uses one fixed byte independently of observation width.
        return signal[-1:]


def balanced_signed(value):
    """Reflection swaps two sign channels; magnitude channels are unchanged."""
    magnitude = abs(value)
    return ((magnitude & 32) << 1) | (magnitude & 31) | (128 if value > 0 else 32 if value < 0 else 0)


class BalancedNeighborNumberLine(NeighborNumberLine):
    def measurement(self):
        cells = super().measurement()[-1]
        return bytes((balanced_signed(self.position),
                      balanced_signed(self.goal-self.position), cells))

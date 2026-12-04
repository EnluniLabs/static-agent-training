"""Agent Z with regional chain reactivation from actual feedback."""
from .agent_z import AgentZ, Chain, Structure, bits
from math import exp, isfinite
from .agent_z_kernels import sigmoid
from .agent_z import signal_from_bits


class AgentZPlus(AgentZ):
    schema = 'crt-agent-z-plus-function-first-v1'

    categorical_schema = 'crt-agent-z-plus-categorical-actions-v2'
    mode_schema = 'crt-agent-z-plus-evolved-mode-v3'
    balanced_schema = 'crt-agent-z-plus-balanced-v4'

    def __init__(self, structure, embedding, continuation, *, regions=2, kernels=None,
                 action_logits=None, mode_logits=None, balanced_input=False):
        super().__init__(structure, embedding, continuation, regions=regions, kernels=kernels)
        self.balanced_input = balanced_input
        self.mode_logits = None if mode_logits is None else [list(row) for row in mode_logits]
        self._emission_modes = []
        self.action_logits = None if action_logits is None else [list(row) for row in action_logits]
        if self.action_logits is not None:
            if len(self.action_logits) != len(self.ids) or any(
                    len(row) != 9 or not all(map(isfinite, row)) for row in self.action_logits):
                raise ValueError('Expected nine finite categorical action logits per pair')
            self.schema = self.categorical_schema

        if self.mode_logits is not None:
            if self.action_logits is None or len(self.mode_logits) != len(self.ids) or any(
                    len(row) != 1 or not isfinite(row[0]) for row in self.mode_logits):
                raise ValueError('Expected one finite evolved mode logit per pair and an action head')
            self.schema = self.mode_schema

        if balanced_input:
            if self.width != 24 or self.mode_logits is None:
                raise ValueError("Balanced input requires 24-bit observations and an evolved gate")
            self.schema = self.balanced_schema

    def to_data(self):
        data = super().to_data()
        if self.action_logits is not None:
            data['action_logits'] = [row[:] for row in self.action_logits]
        if self.mode_logits is not None:
            data['mode_logits'] = [row[:] for row in self.mode_logits]
        if self.balanced_input:
            data["balanced_input"] = True
        return data

    @classmethod
    def from_data(cls, data, *, kernels=None):
        if data.get('schema_version') not in (cls.schema, cls.categorical_schema, cls.mode_schema, cls.balanced_schema):
            raise ValueError('Expected Agent Z+ data')
        if data.get('schema_version') == cls.mode_schema and ('mode_logits' not in data or 'action_logits' not in data):
            raise ValueError('Evolved mode and action parameters are missing')
        if data.get('schema_version') == cls.categorical_schema and 'action_logits' not in data:
            raise ValueError('Categorical action parameters are missing')
        return cls(Structure(data['pairs'], data['successors']), data['embedding'],
                   data['continuation'], regions=data['regions'], kernels=kernels,
                   action_logits=data.get('action_logits'), mode_logits=data.get('mode_logits'), balanced_input=data.get('balanced_input',False))

    def _sample_signal(self, distribution, rng, adapter, pair_index):
        if self.mode_logits is not None:
            action = rng.random() < sigmoid(self.mode_logits[pair_index][0])
            self._emission_modes.append(action)
            if not action:
                return signal_from_bits(tuple(int(rng.random() < p) for p in distribution))
            logits = self.action_logits[pair_index]
            peak = max(logits)
            signal = rng.choices(sorted(adapter.actions), weights=[exp(v-peak) for v in logits])[0]
            return bytes(self.width//8-len(signal)) + signal
        signal = super()._sample_signal(distribution, rng, adapter, pair_index)
        if self.action_logits is None or adapter._action_wire(signal) not in adapter.actions:
            return signal
        alphabet = sorted(adapter.actions)
        if len(alphabet) != 9:
            raise ValueError('Categorical action head requires nine physical transformations')
        logits = self.action_logits[pair_index]
        peak = max(logits)
        selected = rng.choices(alphabet, weights=[exp(v-peak) for v in logits])[0]
        return signal[:-len(selected)] + selected

    def step(self, chains, adapter, rng, **kwargs):
        self._emission_modes = []
        return super().step(chains, adapter, rng, **kwargs)

    def _interpret_signals(self, sampled, adapter):
        if self.mode_logits is not None:
            return adapter.interpret(tuple(sampled), action_mask=self._emission_modes)
        return super()._interpret_signals(sampled, adapter)

    def _next_chains(self, successors, feedback, rng):
        if feedback.done or feedback.observation is None:
            return tuple(successors)
        occupied = {chain.region: chain for chain in successors}
        observation = bits(feedback.observation, self.width)
        for region in range(self.regions):
            if region not in occupied:
                pair = rng.choices(self.ids, weights=self._embedding(observation, region))[0]
                occupied[region] = Chain(region, pair)
        return tuple(occupied[region] for region in sorted(occupied))

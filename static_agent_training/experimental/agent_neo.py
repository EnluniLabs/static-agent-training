"""NEO operates on an alphabet of opaque symbols and fixed lambda successors."""
from collections import Counter, defaultdict
from itertools import accumulate
from math import exp, fsum, isfinite
import random

from .agent_z import Chain, Feedback, Structure
from .agent_z_kernels import sigmoid


ALPHABET = tuple(f"symbol-{i}" for i in range(512))
MODES = {"off": (0., 0.), "empirical": (.05, 0.),
         "structural": (0., .05), "both": (.05, .05)}


def weights(logits):
    peak = max(logits)
    return [exp(value - peak) for value in logits]


class AgentNEO:
    schema = "crt-agent-neo-opaque-v1"

    def __init__(self, structure, embedding, continuation, *, regions=2, alphabet=ALPHABET, spatial=False, adaptive_emission=False):
        self.adaptive_emission = adaptive_emission
        if adaptive_emission and not spatial:
            raise ValueError("Adaptive emission requires the spatial interface")
        self.spatial = spatial
        self.schema = "crt-agent-neo-spatial-v2" if spatial else type(self).schema
        if adaptive_emission:
            self.schema = "crt-agent-neo-emission-v3"
        self.structure = structure
        self.ids = tuple(structure.pairs)
        self.index = {pair: i for i, pair in enumerate(self.ids)}
        self.alphabet = tuple(alphabet)
        self.regions = regions
        if spatial and (len(self.alphabet) != 2048 or not 1 <= regions <= 8):
            raise ValueError("Spatial NEO requires 2048 symbols and 1–8 partitions")
        if (not self.alphabet or any(not isinstance(s, str) for s in self.alphabet)
                or len(set(self.alphabet)) != len(self.alphabet)
                or type(regions) is not int or regions < 1):
            raise ValueError("Expected unique string symbols and a positive chain-slot count")
        self.symbol_index = {s: i for i, s in enumerate(self.alphabet)}
        self.embedding = [list(row) for row in embedding]
        self.continuation = [list(row) for row in continuation]
        for rows, size in ((self.embedding, 33 if spatial else regions * len(self.alphabet)),
                           (self.continuation, len(self.alphabet) + int(adaptive_emission))):
            if len(rows) != len(self.ids) or any(len(row) != size or not all(map(isfinite, row))
                                                 for row in rows):
                raise ValueError("Invalid NEO parameter table")

    def to_data(self):
        return dict(schema_version=self.schema, pairs=dict(self.structure.pairs),
                    successors=dict(self.structure.successors), regions=self.regions,
                    alphabet=list(self.alphabet), spatial=self.spatial, adaptive_emission=self.adaptive_emission, embedding=[row[:] for row in self.embedding],
                    continuation=[row[:] for row in self.continuation])

    @classmethod
    def from_data(cls, data, *, kernels=None):
        if data.get("schema_version") not in (cls.schema, "crt-agent-neo-spatial-v2", "crt-agent-neo-emission-v3"):
            raise ValueError("Expected a NEO artifact")
        return cls(Structure(data["pairs"], data["successors"]), data["embedding"],
                   data["continuation"], regions=data["regions"], alphabet=data["alphabet"], spatial=data.get("spatial", False), adaptive_emission=data.get("adaptive_emission", False))

    def _features(self, symbol, region):
        value = self.symbol_index[symbol]
        payload = spatial_payload(value) if self.spatial else 0
        return [0, *(j + 1 for j in range(32) if j % self.regions == region and (payload >> (31-j)) & 1)]

    def _column(self, symbol, region):
        return region * len(self.alphabet) + self.symbol_index[symbol]

    def _activate(self, symbol, region, rng, cache=None):
        col = self._column(symbol, region)
        cumulative = cache.get(col) if cache is not None else None
        if cumulative is None:
            columns = self._features(symbol, region) if self.spatial else [col]
            cumulative = list(accumulate(weights([sum(row[j] for j in columns) for row in self.embedding])))
            if cache is not None:
                cache[col] = cumulative
        return Chain(region, rng.choices(self.ids, cum_weights=cumulative)[0])

    def activate(self, symbol, rng, cache=None):
        return tuple(self._activate(symbol, i, rng, cache) for i in range(self.regions))

    def emission_distribution(self, row, action_indices):
        """Joint emission probabilities; action conditionals are lifetime-frozen."""
        logits = self.continuation[row]
        if not self.adaptive_emission:
            return weights(logits)
        probability = sigmoid(logits[-1])
        result = [0.] * len(self.alphabet)
        for is_action, mass in ((True, 1-probability), (False, probability)):
            indices = [j for j in range(len(self.alphabet)) if (j in action_indices) == is_action]
            values = weights([logits[j] for j in indices])
            total = sum(values)
            for j, value in zip(indices, values):
                result[j] = mass * value / total
        return result

    def step(self, chains, world, rng, *, round_index=0, learning="both", frozen_tables=None):
        empirical_rate, structural_rate = MODES[learning]
        action_indices = {self.symbol_index[s] for s in world.actions}
        samples, distributions, successors = [], [], []
        for chain in chains:
            row = self.index[chain.pair]
            if frozen_tables is None:
                distribution = self.emission_distribution(row, action_indices)
                distributions.append(distribution)
                samples.append(rng.choices(self.alphabet, weights=distribution)[0])
            else:
                distributions.append(None)
                samples.append(rng.choices(self.alphabet, cum_weights=frozen_tables[0][row])[0])
            if target := self.structure.successors.get(chain.pair):
                successors.append(Chain(chain.region, target))
        feedback = world.interpret(tuple(samples), round_index=round_index)
        empirical, structural = defaultdict(list), defaultdict(list)
        events = []
        for i, (chain, sample, distribution) in enumerate(zip(chains, samples, distributions)):
            target_pair = self.structure.successors.get(chain.pair)
            successor = Chain(chain.region, target_pair) if target_pair else None
            observed = feedback.observation if i in feedback.recipients else None
            events.append(dict(region=chain.region, pair=chain.pair, signal=sample,
                               successor=successor.pair if successor else None, observation=observed))
            if observed is None:
                continue
            if empirical_rate:
                row = self.index[chain.pair]
                target = self.symbol_index[observed]
                if self.adaptive_emission:
                    indices = [j for j in range(len(self.alphabet)) if j not in action_indices]
                    values = weights([self.continuation[row][j] for j in indices])
                    total = sum(values)
                    for j, value in zip(indices, values):
                        empirical[row, j].append(empirical_rate * ((j == target) - value / total))
                    gate = len(self.alphabet)
                    empirical[row, gate].append(empirical_rate * (1-sigmoid(self.continuation[row][gate])))
                else:
                    total = sum(distribution)
                    for j, value in enumerate(distribution):
                        empirical[row, j].append(empirical_rate * ((j == target) - value / total))
            if structural_rate and successor:
                col = self._column(sample, chain.region)
                columns = self._features(sample, chain.region) if self.spatial else [col]
                probs = weights([sum(row[j] for j in columns) for row in self.embedding])
                total = sum(probs)
                target = self.index[successor.pair]
                events[-1]['compatibility'] = probs[target] / total
                if events[-1]['compatibility'] < .1:
                    for j, value in enumerate(probs):
                        for column in columns:
                            structural[j, column].append(structural_rate * ((j == target) - value / total))
        if feedback.observation is not None and not feedback.done:
            for region in range(self.regions):
                if not any(c.region == region for c in successors):
                    successors.append(self._activate(feedback.observation, region, rng,
                                                    None if frozen_tables is None else frozen_tables[1]))
        for table, updates in ((self.continuation, empirical), (self.embedding, structural)):
            for (row, col), values in updates.items():
                table[row][col] += fsum(values)
        if self.spatial:
            successors = sorted(set(successors), key=lambda c: (c.region, self.index[c.pair]))
        return tuple(successors), feedback, events


def merge(first, second):
    """Union ordered lambda pairs and average only shared parameter rows."""
    if first.alphabet != second.alphabet or first.regions != second.regions or first.spatial != second.spatial or first.adaptive_emission != second.adaptive_emission:
        raise ValueError("NEO parents must use the same alphabet and chain slots")
    successors = dict(first.structure.successors)
    for source, target in second.structure.successors.items():
        if source in successors and successors[source] != target:
            raise ValueError("NEO parents have conflicting fixed successors")
        successors[source] = target
    graph = Structure(dict(first.structure.pairs) | dict(second.structure.pairs), successors)

    def rows(name):
        left, right = getattr(first, name), getattr(second, name)
        result = []
        for pair in graph.pairs:
            i, j = first.index.get(pair), second.index.get(pair)
            if i is None:
                result.append(right[j])
            elif j is None:
                result.append(left[i])
            else:
                result.append([a * .5 + b * .5 for a, b in zip(left[i], right[j])])
        return result

    return AgentNEO(graph, rows("embedding"), rows("continuation"),
                    alphabet=first.alphabet, regions=first.regions, spatial=first.spatial, adaptive_emission=first.adaptive_emission)


class SymbolWorld:
    """Adapter for the existing number line and Lights Out environments."""

    def __init__(self, world, alphabet=ALPHABET, *, action_policy="batch", spatial=False):
        self.spatial = spatial
        if action_policy not in ("batch", "vote"):
            raise ValueError("Expected batch or vote action policy")
        self.action_policy = action_policy
        self.world = world
        self.alphabet = tuple(alphabet)
        self.actions = {self.alphabet[int.from_bytes(wire, "big")]: transform
                        for wire, transform in world.actions.items()}

    def reset(self, task):
        return self._symbol(self.world.reset(task))

    def _symbol(self, measurement):
        if self.spatial:
            return self.alphabet[256 + (self.world.position + 20) * 41 + self.world.goal + 20]
        return self.alphabet[int.from_bytes(measurement, "big")]

    def interpret(self, emissions, *, round_index):
        world = self.world
        recipients = frozenset(i for i, signal in enumerate(emissions) if signal not in self.actions)
        # Rotate the emitting slots. Signal labels never determine priority.
        offset = round_index % len(emissions) if emissions else 0
        actions = emissions[offset:] + emissions[:offset]
        if self.action_policy == "vote":
            counts = Counter(signal for signal in emissions if signal in self.actions)
            winners = [signal for signal, count in counts.items()
                       if count == max(counts.values())]
            actions = winners if len(winners) == 1 else ()
        for signal in actions:
            if world.done:
                break
            if signal in self.actions:
                world._advance(self.actions[signal])
                world.remaining -= 1
                world.done = world.position == world.goal or world.remaining == 0
        return Feedback(self._symbol(world.measurement()) if recipients else None,
                        recipients, world.done, world.position == world.goal)


def make_world(agent, environment, action_policy="batch"):
    from .agent_z_environment import LightsOut, NumberLine

    required = {"original": 256, "lights-out": 512, "lights-out-2x2": 121}
    if environment not in required or len(agent.alphabet) < required[environment]:
        raise ValueError("The alphabet does not cover the selected environment")
    if agent.spatial and environment != "original":
        raise ValueError("Spatial NEO currently requires the number-line environment")
    adapter = NumberLine() if environment == "original" else LightsOut(environment=environment)
    return SymbolWorld(adapter, agent.alphabet, action_policy=action_policy, spatial=agent.spatial)


def evaluate(agent, tasks, *, seed, environment="original", learning="both", round_limit=64,
             trace=False, return_weights=False, action_policy="batch"):
    world = make_world(agent, environment, action_policy)
    adapter = world.world
    model = (agent if learning == "off" and not return_weights else
             AgentNEO(agent.structure, agent.embedding, agent.continuation,
                      regions=agent.regions, alphabet=agent.alphabet, spatial=agent.spatial, adaptive_emission=agent.adaptive_emission))
    action_indices = {model.symbol_index[s] for s in world.actions}
    frozen = ([list(accumulate(model.emission_distribution(i, action_indices))) for i in range(len(model.ids))], {}) if learning == "off" else None
    rng = random.Random(seed)
    successes = rounds = episodes = actions = tested = correct = 0
    records = []
    for task in tasks:
        chains = model.activate(world.reset(task), rng, None if frozen is None else frozen[1])
        episode_trace = []
        for r in range(round_limit):
            if not chains or adapter.done:
                break
            chains, _, events = model.step(chains, world, rng, round_index=r, learning=learning, frozen_tables=frozen)
            rounds += 1
            for event in events:
                if event["observation"] is not None:
                    tested += 1
                    correct += event["signal"] == event["observation"]
            if trace:
                episode_trace.append(dict(position=adapter.position, actions=12 - adapter.remaining,
                                          emissions=events))
        actions += 12 - adapter.remaining
        episodes += 1
        successes += adapter.position == adapter.goal
        if trace:
            records.append(episode_trace)
    result = dict(successes=successes, episodes=episodes, rounds=rounds, actions=actions, tested=tested, correct=correct)
    if trace:
        result["trace"] = records
    if return_weights:
        result.update(embedding=model.embedding, continuation=model.continuation)
    return result


SPATIAL_ALPHABET = tuple(f"symbol-{i}" for i in range(2048))


def spatial_payload(symbol):
    """One 32-bit observation: signed position, signed displacement, eight cells."""
    if not 256 <= symbol < 1937:
        return 0
    position, goal = divmod(symbol - 256, 41)
    position -= 20
    goal -= 20
    neighborhood = 0
    for offset in (-4, -3, -2, -1, 1, 2, 3, 4):
        point = position + offset
        cell = (2 if point < -20 or point > 20 else int(point == goal)) if abs(offset) <= 2 else 0
        neighborhood = (neighborhood << 2) | cell
    return ((position & 255) << 24) | (((goal-position) & 255) << 16) | neighborhood

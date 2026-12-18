#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

extern "C" void z_probabilities(int count, const double* logits, double* output) {
    for (int i = 0; i < count; ++i) {
        const double z = std::exp(-std::abs(logits[i]));
        output[i] = logits[i] >= 0 ? 1.0 / (1.0 + z) : z / (1.0 + z);
    }
}

extern "C" void z_embedding(int count, int bits, int region, int regions,
                           const double* weights, const double* signal, double* output) {
    double peak = -std::numeric_limits<double>::infinity();
    for (int i = 0; i < count; ++i) {
        const double* row = weights + i * (bits + 1);
        double input = 0;
        for (int bit = region; bit < bits; bit += regions) {
            if (signal[bit]) input += row[bit + 1];
        }
        output[i] = row[0] + input;
        peak = std::max(peak, output[i]);
    }
    double total = 0;
    for (int i = 0; i < count; ++i) {
        output[i] = std::exp(output[i] - peak);
        total += output[i];
    }
    for (int i = 0; i < count; ++i) output[i] /= total;
}

extern "C" void z_gradient(int count, const double* probabilities, const double* targets,
                          double rate, double* output) {
    for (int i = 0; i < count; ++i) output[i] = rate * (targets[i] - probabilities[i]);
}


namespace {
constexpr int width = 8;
constexpr int maximum_regions = 8;
constexpr int action_base = 0x70;
constexpr int action_count = 9;

class Random {
    std::array<std::uint32_t, 624> state;
    int index;

    std::uint32_t next() {
        if (index == 624) {
            for (int i = 0; i < 624; ++i) {
                const auto combined = (state[i] & 0x80000000u) |
                                      (state[(i + 1) % 624] & 0x7fffffffu);
                state[i] = state[(i + 397) % 624] ^ (combined >> 1) ^
                           ((combined & 1) ? 0x9908b0dfu : 0u);
            }
            index = 0;
        }
        auto value = state[index++];
        value ^= value >> 11;
        value ^= (value << 7) & 0x9d2c5680u;
        value ^= (value << 15) & 0xefc60000u;
        return value ^ (value >> 18);
    }

public:
    explicit Random(const std::uint32_t* initial) : index(static_cast<int>(initial[624])) {
        std::copy_n(initial, 624, state.begin());
    }

    void save(std::uint32_t* output) const {
        std::copy(state.begin(), state.end(), output);
        output[624] = static_cast<std::uint32_t>(index);
    }

    double uniform() {
        const auto high = next() >> 5;
        const auto low = next() >> 6;
        return (high * 67108864.0 + low) / 9007199254740992.0;
    }
};

template<int bits = width>
std::array<double, bits> signal_bits(int signal) {
    std::array<double, bits> result{};
    for (int bit = 0; bit < bits; ++bit) result[bit] = (signal >> (bits - 1 - bit)) & 1;
    return result;
}

template<int bits>
struct ZEmission {
    int pair;
    int signal;
    bool chosen_action = false;
    std::array<double, bits> probabilities;
};

template<int bits, bool puzzle, bool balanced = false, int slots = maximum_regions>
class ZAdapter {
    int position;
    const int goal;
    const int* moves;
    int remaining = 12;

    static bool is_action(int signal) {
        return signal >= action_base && signal < action_base + action_count;
    }

public:
    ZAdapter(int start, int goal, const int* moves)
        : position(start), goal(goal), moves(moves) {}

    int location() const { return position; }
    int actions_taken() const { return 12 - remaining; }
    bool success() const { return position == goal; }
    bool done() const { return !remaining || success(); }
    int measurement() const {
        if constexpr (bits == 24 && !puzzle) {
            int cells = 0;
            for (int offset : {-2,-1,1,2}) {
                int point = position + offset;
                int value = (point < -20 || point > 20) ? 2 : int(point == goal);
                cells = (cells << 2) | value;
            }
            if constexpr (balanced) {
                const auto encode = [](int value) {
                    int magnitude = std::abs(value);
                    return ((magnitude & 32) << 1) | (magnitude & 31) |
                           (value > 0 ? 128 : value < 0 ? 32 : 0);
                };
                return (encode(position)<<16) | (encode(goal-position)<<8) | cells;
            }
            return ((position & 255) << 16) | (((goal-position) & 255) << 8) | cells;
        }
        return puzzle ? position : ((goal - position) & 255);
    }

    struct Feedback {
        int observation = -1;
        std::array<bool, slots> recipients{};
    };

    Feedback interpret(const std::array<ZEmission<bits>, slots>& emitted, int regions, bool vote, bool explicit_modes = false) {
        Feedback feedback;
        bool has_expectation = false;
        std::array<int, action_count> actions{};
        for (int region = 0; region < regions; ++region) {
            const auto& event = emitted[region];
            if (event.pair < 0) continue;
            const int wire = (puzzle || bits == 24) ? event.signal & 255 : event.signal;
            if (explicit_modes ? event.chosen_action : is_action(wire)) {
                ++actions[wire - action_base];
            } else {
                feedback.recipients[region] = true;
                has_expectation = true;
            }
        }
        if (vote) {
            int most = 0, winner = -1;
            for (int code = 0; code < action_count; ++code) {
                if (actions[code] > most) {
                    most = actions[code];
                    winner = code;
                } else if (actions[code] == most) {
                    winner = -1;
                }
            }
            actions.fill(0);
            if (winner >= 0) actions[winner] = 1;
        }
        for (int code = 0; code < action_count; ++code) {
            for (int i = 0; i < actions[code] && !done(); ++i) {
                if (puzzle) position ^= moves[code];
                else position = std::clamp(position + moves[code], -20, 20);
                --remaining;
            }
        }
        if (has_expectation) feedback.observation = measurement();
        return feedback;
    }
};

// A parameter has at most one contribution per region. Sort by numerical
// value, sum an error-free expansion, then round once as in the reference.
struct Contributions {
    std::array<double, maximum_regions> values{};
    int count = 0;

    void add(double value) { values[count++] = value; }

    double sum() {
        std::sort(values.begin(), values.begin() + count);
        std::array<double, maximum_regions> partials{};
        int size = 0;
        for (int i = 0; i < count; ++i) {
            double current = values[i];
            int written = 0;
            for (int j = 0; j < size; ++j) {
                double part = partials[j];
                if (std::abs(current) < std::abs(part)) std::swap(current, part);
                const double high = current + part;
                const double low = part - (high - current);
                if (low) partials[written++] = low;
                current = high;
            }
            size = written;
            if (current) partials[size++] = current;
        }
        double high = size ? partials[--size] : 0;
        double low = 0;
        while (size) {
            const double current = high;
            const double part = partials[--size];
            high = current + part;
            low = part - (high - current);
            if (low) break;
        }
        if (size && ((low < 0 && partials[size - 1] < 0) ||
                     (low > 0 && partials[size - 1] > 0))) {
            const double twice = low * 2;
            const double rounded = high + twice;
            if (rounded - high == twice) high = rounded;
        }
        count = 0;
        return high;
    }
};
}

extern "C" {
struct ZTrace {
    int round;
    int region;
    int pair;
    int successor;
    int signal;
    int observation;
    int mismatches;
    int position;
    int actions;
    double compatibility;
};

}

template<int bits = width, bool puzzle = false, bool balanced = false>
static int evaluate_z(int pairs, int regions, int episodes, int round_limit,
               const int* successors, const int* tasks, const int* moves,
               const std::uint32_t* state, double* embedding, double* continuation,
               double empirical_rate, double structural_rate, double threshold,
               int* stats, ZTrace* trace, const int* stream, bool reactivate, bool vote, const double* action_logits = nullptr, const double* mode_logits = nullptr) {
    try {
        Random rng(state);
        std::vector<double> embedded(pairs);
        std::vector<Contributions> empirical(pairs * bits);
        std::vector<Contributions> structural(pairs * (bits + 1));
        int successes = 0, rounds = 0, traces = 0, actions = 0, tested = 0, correct = 0, successful_actions = 0;
        for (int episode = 0; episode < episodes; ++episode) {
            ZAdapter<bits, puzzle, balanced> world(tasks[2 * episode], tasks[2 * episode + 1], moves);
            std::array<int, maximum_regions> active;
            const auto initial = signal_bits<bits>(stream ? stream[episode] : world.measurement());
            const auto activate = [&](int region, const auto& observation) {
                z_embedding(pairs, bits, region, regions, embedding, observation.data(), embedded.data());
                for (int i = 1; i < pairs; ++i) embedded[i] += embedded[i - 1];
                const double draw = rng.uniform() * embedded.back();
                return static_cast<int>(
                    std::upper_bound(embedded.begin(), embedded.end() - 1, draw) - embedded.begin());
            };
            for (int region = 0; region < regions; ++region)
                active[region] = activate(region, initial);

            for (int iteration = 0; iteration < round_limit && (stream || !world.done()); ++iteration) {
                std::array<ZEmission<bits>, maximum_regions> emitted{};
                bool any = false;
                for (int region = 0; region < regions; ++region) {
                    const int pair = active[region];
                    auto& event = emitted[region];
                    event.pair = pair;
                    if (pair < 0) continue;
                    any = true;
                    z_probabilities(bits, continuation + pair * bits, event.probabilities.data());
                    if (mode_logits) {
                        double mode_probability;
                        z_probabilities(1,mode_logits+pair,&mode_probability);
                        event.chosen_action = rng.uniform() < mode_probability;
                    }
                    if (!mode_logits || !event.chosen_action)
                    for (const double probability : event.probabilities)
                        event.signal = (event.signal << 1) | (rng.uniform() < probability);
                    const int wire = (puzzle || bits == 24) ? event.signal & 255 : event.signal;
                    if (action_logits && (mode_logits ? event.chosen_action : wire >= action_base && wire < action_base+action_count)) {
                        const double* row = action_logits + pair*action_count;
                        double peak = *std::max_element(row,row+action_count);
                        std::array<double, action_count> cumulative;
                        double total = 0.;
                        for (int j=0; j<action_count; ++j) {
                            total += std::exp(row[j]-peak);
                            cumulative[j] = total;
                        }
                        double draw = rng.uniform()*total;
                        int selected = std::upper_bound(cumulative.begin(),cumulative.end()-1,draw)-cumulative.begin();
                        event.signal = (event.signal & ~255) | (action_base+selected);
                    }
                    active[region] = successors[pair];
                }
                if (!any) break;

                const auto feedback = stream ? typename ZAdapter<bits, puzzle, balanced>::Feedback{} : world.interpret(emitted, regions, vote, mode_logits != nullptr);
                const auto measured = feedback.observation < 0
                    ? std::array<double, bits>{} : signal_bits<bits>(feedback.observation);
                for (int region = 0; region < regions; ++region) {
                    const auto& event = emitted[region];
                    const int pair = event.pair;
                    if (pair < 0) continue;
                    const int successor = active[region];
                    ZTrace record{rounds, region, pair, successor, event.signal, -1, -1,
                                  world.location(), world.actions_taken(), -1};
                    if (feedback.recipients[region]) {
                        record.observation = feedback.observation;
                        const auto expected = signal_bits<bits>(event.signal);
                        record.mismatches = 0;
                        for (int bit = 0; bit < bits; ++bit)
                            record.mismatches += expected[bit] != measured[bit];
                        ++tested;
                        correct += record.mismatches == 0;
                        if (empirical_rate) {
                            for (int bit = 0; bit < bits; ++bit)
                                empirical[pair * bits + bit].add(
                                    empirical_rate * (measured[bit] - event.probabilities[bit]));
                        }
                        if (successor >= 0 && (structural_rate || trace)) {
                            z_embedding(pairs, bits, region, regions, embedding, expected.data(), embedded.data());
                            record.compatibility = embedded[successor];
                            if (structural_rate && record.compatibility < threshold) {
                                for (int row = 0; row < pairs; ++row) {
                                    const double delta = structural_rate * ((row == successor) - embedded[row]);
                                    const int base = row * (bits + 1);
                                    structural[base].add(delta);
                                    for (int bit = region; bit < bits; bit += regions)
                                        if (expected[bit]) structural[base + bit + 1].add(delta);
                                }
                            }
                        }
                    }
                    if (trace) trace[traces++] = record;
                }

                if (reactivate && feedback.observation >= 0 && !world.done()) {
                    for (int region = 0; region < regions; ++region)
                        if (active[region] < 0) active[region] = activate(region, measured);
                }

                for (std::size_t i = 0; i < empirical.size(); ++i)
                    if (empirical[i].count) continuation[i] += empirical[i].sum();
                for (std::size_t i = 0; i < structural.size(); ++i)
                    if (structural[i].count) embedding[i] += structural[i].sum();
                ++rounds;
            }
            if (!stream && world.success()) successful_actions += world.actions_taken();
            successes += !stream && world.success();
            actions += world.actions_taken();
        }
        stats[0] = successes;
        stats[1] = rounds;
        stats[2] = traces;
        stats[3] = actions;
        stats[4] = tested;
        stats[5] = correct;
        stats[6] = successful_actions;
        return 0;
    } catch (...) {
        return 1;
    }
}
extern "C" {

int z_evaluate(int pairs, int regions, int episodes, int round_limit,
               const int* successors, const int* tasks, const int* moves,
               const std::uint32_t* state, double* embedding, double* continuation,
               double empirical_rate, double structural_rate, double threshold,
               int* stats, ZTrace* trace, const int* stream) {
    return evaluate_z(pairs, regions, episodes, round_limit, successors, tasks, moves,
                      state, embedding, continuation, empirical_rate, structural_rate,
                      threshold, stats, trace, stream, false, false);
}

int z_plus_evaluate(int pairs, int regions, int episodes, int round_limit,
               const int* successors, const int* tasks, const int* moves,
               const std::uint32_t* state, double* embedding, double* continuation,
               double empirical_rate, double structural_rate, double threshold,
               int* stats, ZTrace* trace, const int* stream) {
    return evaluate_z(pairs, regions, episodes, round_limit, successors, tasks, moves,
                      state, embedding, continuation, empirical_rate, structural_rate,
                      threshold, stats, trace, stream, true, false);
}

int z_plus_vote_evaluate(int pairs, int regions, int episodes, int round_limit,
               const int* successors, const int* tasks, const int* moves,
               const std::uint32_t* state, double* embedding, double* continuation,
               double empirical_rate, double structural_rate, double threshold,
               int* stats, ZTrace* trace, const int* stream) {
    return evaluate_z(pairs, regions, episodes, round_limit, successors, tasks, moves,
                      state, embedding, continuation, empirical_rate, structural_rate,
                      threshold, stats, trace, stream, true, true);
}


int z_plus_neighbor_vote_evaluate(int pairs, int regions, int episodes, int round_limit,
               const int* successors, const int* tasks, const int* moves,
               const std::uint32_t* state, double* embedding, double* continuation,
               double empirical_rate, double structural_rate, double threshold,
               int* stats, ZTrace* trace, const int* stream) {
    return evaluate_z<24, false>(pairs, regions, episodes, round_limit, successors, tasks, moves,
                      state, embedding, continuation, empirical_rate, structural_rate,
                      threshold, stats, trace, stream, true, true);
}


int z_plus_neighbor_evaluate(int pairs, int regions, int episodes, int round_limit,
               const int* successors, const int* tasks, const int* moves,
               const std::uint32_t* state, double* embedding, double* continuation,
               double empirical_rate, double structural_rate, double threshold,
               int* stats, ZTrace* trace, const int* stream) {
    return evaluate_z<24, false>(pairs, regions, episodes, round_limit, successors, tasks, moves,
                      state, embedding, continuation, empirical_rate, structural_rate,
                      threshold, stats, trace, stream, true, false);
}
int z_plus_categorical_evaluate(int pairs, int regions, int episodes, int round_limit,
               const int* successors, const int* tasks, const int* moves,
               const std::uint32_t* state, double* embedding, double* continuation,
               double empirical_rate, double structural_rate, double threshold,
               int* stats, ZTrace* trace, const int* stream, const double* action_logits) {
    return evaluate_z<24, false>(pairs, regions, episodes, round_limit, successors, tasks, moves,
                      state, embedding, continuation, empirical_rate, structural_rate,
                      threshold, stats, trace, stream, true, false, action_logits);
}
int z_plus_categorical_vote_evaluate(int pairs, int regions, int episodes, int round_limit,
               const int* successors, const int* tasks, const int* moves,
               const std::uint32_t* state, double* embedding, double* continuation,
               double empirical_rate, double structural_rate, double threshold,
               int* stats, ZTrace* trace, const int* stream, const double* action_logits) {
    return evaluate_z<24, false>(pairs, regions, episodes, round_limit, successors, tasks, moves,
                      state, embedding, continuation, empirical_rate, structural_rate,
                      threshold, stats, trace, stream, true, true, action_logits);
}
int z_plus_byte_categorical_evaluate(int pairs, int regions, int episodes, int round_limit,
               const int* successors, const int* tasks, const int* moves,
               const std::uint32_t* state, double* embedding, double* continuation,
               double empirical_rate, double structural_rate, double threshold,
               int* stats, ZTrace* trace, const int* stream, const double* action_logits) {
    return evaluate_z<8, false>(pairs, regions, episodes, round_limit, successors, tasks, moves,
                      state, embedding, continuation, empirical_rate, structural_rate,
                      threshold, stats, trace, stream, true, false, action_logits);
}
int z_plus_byte_categorical_vote_evaluate(int pairs, int regions, int episodes, int round_limit,
               const int* successors, const int* tasks, const int* moves,
               const std::uint32_t* state, double* embedding, double* continuation,
               double empirical_rate, double structural_rate, double threshold,
               int* stats, ZTrace* trace, const int* stream, const double* action_logits) {
    return evaluate_z<8, false>(pairs, regions, episodes, round_limit, successors, tasks, moves,
                      state, embedding, continuation, empirical_rate, structural_rate,
                      threshold, stats, trace, stream, true, true, action_logits);
}


int z_plus_puzzle_evaluate(int pairs, int regions, int episodes, int round_limit,
               const int* successors, const int* tasks, const int* moves,
               const std::uint32_t* state, double* embedding, double* continuation,
               double empirical_rate, double structural_rate, double threshold,
               int* stats, ZTrace* trace, const int* stream) {
    return evaluate_z<16, true>(pairs, regions, episodes, round_limit, successors, tasks, moves,
                      state, embedding, continuation, empirical_rate, structural_rate,
                      threshold, stats, trace, stream, true, false);
}
int z_plus_mode_evaluate(int pairs, int regions, int episodes, int round_limit,
               const int* successors, const int* tasks, const int* moves,
               const std::uint32_t* state, double* embedding, double* continuation,
               double empirical_rate, double structural_rate, double threshold,
               int* stats, ZTrace* trace, const int* stream, const double* action_logits, const double* mode_logits) {
    return evaluate_z<24, false>(pairs, regions, episodes, round_limit, successors, tasks, moves,
                      state, embedding, continuation, empirical_rate, structural_rate,
                      threshold, stats, trace, stream, true, false, action_logits, mode_logits);
}
int z_plus_mode_vote_evaluate(int pairs, int regions, int episodes, int round_limit,
               const int* successors, const int* tasks, const int* moves,
               const std::uint32_t* state, double* embedding, double* continuation,
               double empirical_rate, double structural_rate, double threshold,
               int* stats, ZTrace* trace, const int* stream, const double* action_logits, const double* mode_logits) {
    return evaluate_z<24, false>(pairs, regions, episodes, round_limit, successors, tasks, moves,
                      state, embedding, continuation, empirical_rate, structural_rate,
                      threshold, stats, trace, stream, true, true, action_logits, mode_logits);
}
int z_plus_byte_mode_evaluate(int pairs, int regions, int episodes, int round_limit,
               const int* successors, const int* tasks, const int* moves,
               const std::uint32_t* state, double* embedding, double* continuation,
               double empirical_rate, double structural_rate, double threshold,
               int* stats, ZTrace* trace, const int* stream, const double* action_logits, const double* mode_logits) {
    return evaluate_z<8, false>(pairs, regions, episodes, round_limit, successors, tasks, moves,
                      state, embedding, continuation, empirical_rate, structural_rate,
                      threshold, stats, trace, stream, true, false, action_logits, mode_logits);
}
int z_plus_byte_mode_vote_evaluate(int pairs, int regions, int episodes, int round_limit,
               const int* successors, const int* tasks, const int* moves,
               const std::uint32_t* state, double* embedding, double* continuation,
               double empirical_rate, double structural_rate, double threshold,
               int* stats, ZTrace* trace, const int* stream, const double* action_logits, const double* mode_logits) {
    return evaluate_z<8, false>(pairs, regions, episodes, round_limit, successors, tasks, moves,
                      state, embedding, continuation, empirical_rate, structural_rate,
                      threshold, stats, trace, stream, true, true, action_logits, mode_logits);
}
int z_plus_balanced_mode_evaluate(int pairs, int regions, int episodes, int round_limit,
               const int* successors, const int* tasks, const int* moves,
               const std::uint32_t* state, double* embedding, double* continuation,
               double empirical_rate, double structural_rate, double threshold,
               int* stats, ZTrace* trace, const int* stream, const double* action_logits, const double* mode_logits) {
    return evaluate_z<24, false, true>(pairs, regions, episodes, round_limit, successors, tasks, moves,
                      state, embedding, continuation, empirical_rate, structural_rate,
                      threshold, stats, trace, stream, true, false, action_logits, mode_logits);
}
int z_plus_balanced_mode_vote_evaluate(int pairs, int regions, int episodes, int round_limit,
               const int* successors, const int* tasks, const int* moves,
               const std::uint32_t* state, double* embedding, double* continuation,
               double empirical_rate, double structural_rate, double threshold,
               int* stats, ZTrace* trace, const int* stream, const double* action_logits, const double* mode_logits) {
    return evaluate_z<24, false, true>(pairs, regions, episodes, round_limit, successors, tasks, moves,
                      state, embedding, continuation, empirical_rate, structural_rate,
                      threshold, stats, trace, stream, true, true, action_logits, mode_logits);
}
}

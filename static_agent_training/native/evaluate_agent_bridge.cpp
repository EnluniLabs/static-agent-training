// Agent Bridge: exact relational prediction and frozen expert execution.
// The existing Z implementation supplies the seeded RNG and environment protocol.
#include "evaluate_agent_z.cpp"

extern "C" {
struct BridgeParent {
    int pairs, regions;
    const int* successors;
    const double* embedding;
    const double* continuation;
    const double* actions;  // nullable: categorical action logits
    const double* modes;    // nullable: evolved mode logits
    const double* transitions; // nullable: anonymous stochastic D control, rows pairs+1
};

struct BridgeTrace {
    int episode, round, source, successor, action, parent, region, parent_pair;
    int signal, sample_a, sample_b, observation, position, actions;
    double empirical_error, structural_error, compatibility;
    double policy[10];
};
}

namespace {
constexpr int bridge_actions = 10;

void bridge_softmax(const double* logits, int count, std::vector<double>& probabilities,
                    std::vector<double>& logs) {
    probabilities.resize(count);
    logs.resize(count);
    double peak = *std::max_element(logits, logits + count);
    double total = 0.;
    for (int i = 0; i < count; ++i) {
        logs[i] = logits[i] - peak;
        probabilities[i] = std::exp(logs[i]);
        total += probabilities[i];
    }
    const double log_total = std::log(total);
    for (int i = 0; i < count; ++i) {
        logs[i] -= log_total;
        probabilities[i] = std::exp(logs[i]);
    }
}

int bridge_sample(const std::vector<double>& probabilities, Random& rng) {
    // Same cumulative summation and upper-bound convention as random.choices.
    std::vector<double> cumulative(probabilities);
    for (std::size_t i = 1; i < cumulative.size(); ++i) cumulative[i] += cumulative[i-1];
    const double draw = rng.uniform() * cumulative.back();
    return static_cast<int>(std::upper_bound(cumulative.begin(), cumulative.end()-1, draw)-cumulative.begin());
}

void bridge_embed(int count, int features, const double* weights,
                  const std::vector<double>& input, std::vector<double>& probabilities,
                  std::vector<double>& logs) {
    std::vector<double> logits(count);
    for (int q = 0; q < count; ++q) {
        const double* row = weights + q * (features + 1);
        double dot = 0.;
        for (int i = 0; i < features; ++i) dot += row[i+1] * input[i];
        logits[q] = row[0] + dot;
    }
    bridge_softmax(logits.data(), count, probabilities, logs);
}

// Exactly the generic dot product for a two-hot relational signal: zeros add
// nothing, and A's nonzero coordinate precedes B's in the concatenated vector.
void bridge_embed_pair(int count, int features, int na, const double* weights,
                       int sample_a, int sample_b, std::vector<double>& probabilities,
                       std::vector<double>& logs) {
    std::vector<double> logits(count);
    for (int q = 0; q < count; ++q) {
        const double* row = weights + q*(features+1);
        logits[q] = row[0] + (row[1+sample_a] + row[1+na+sample_b]);
    }
    bridge_softmax(logits.data(), count, probabilities, logs);
}

struct BridgeProposal { int parent, region, pair, signal, action; };

template<int bits, bool balanced>
int bridge_lifetime(int count, int episodes, int round_limit, const BridgeParent* parents,
                    const int* successors, const int* tasks, const int* moves,
                    const std::uint32_t* state, double* embedding, double* predictions,
                    double exploration, double empirical_rate, double structural_rate,
                    int* stats, double* totals, BridgeTrace* trace, double* trace_beliefs) {
    const int na = parents[0].pairs, nb = parents[1].pairs, features = na + nb;
    Random rng(state);
    std::array<std::vector<int>, 2> active;
    std::vector<double> parent_probability, parent_logs;
    std::vector<double> input(features), observed(features), onehot(features);
    std::vector<double> bridge_probability, bridge_logs;
    std::vector<double> p_a, log_a, p_b, log_b;
    std::vector<double> structural_probability, structural_logs;
    std::vector<double> compatibility(na * nb);
    std::array<std::vector<double>, bridge_actions> outcome_a, outcome_b;
    int successes = 0, rounds = 0, actions = 0, correct = 0, structural_checks = 0;
    double empirical_total = 0., structural_total = 0., compatibility_total = 0.;

    const auto beliefs = [&](int observation, std::vector<double>& out) {
        const auto values = signal_bits<bits>(observation);
        std::fill(out.begin(), out.end(), 0.);
        int offset = 0;
        for (int expert = 0; expert < 2; ++expert) {
            const auto& parent = parents[expert];
            parent_probability.resize(parent.pairs);
            for (int region = 0; region < parent.regions; ++region) {
                z_embedding(parent.pairs, bits, region, parent.regions, parent.embedding,
                            values.data(), parent_probability.data());
                for (int i = 0; i < parent.pairs; ++i) out[offset+i] += parent_probability[i];
            }
            for (int i = 0; i < parent.pairs; ++i) out[offset+i] /= parent.regions;
            offset += parent.pairs;
        }
    };
    const auto activate_parent = [&](int expert, int observation, bool vacancies_only) {
        const auto& parent = parents[expert];
        const auto values = signal_bits<bits>(observation);
        parent_probability.resize(parent.pairs);
        if (!vacancies_only) active[expert].assign(parent.regions, -1);
        for (int region = 0; region < parent.regions; ++region) {
            if (vacancies_only && active[expert][region] >= 0) continue;
            z_embedding(parent.pairs, bits, region, parent.regions, parent.embedding,
                        values.data(), parent_probability.data());
            active[expert][region] = bridge_sample(parent_probability, rng);
        }
    };

    for (int episode = 0; episode < episodes; ++episode) {
        ZAdapter<bits, false, balanced> world(tasks[2*episode], tasks[2*episode+1], moves);
        int observation = world.measurement();
        activate_parent(0, observation, false);
        activate_parent(1, observation, false);
        beliefs(observation, input);
        bridge_embed(count, features, embedding, input, bridge_probability, bridge_logs);
        int source = bridge_sample(bridge_probability, rng);
        for (int iteration = 0; iteration < round_limit && !world.done(); ++iteration) {
            bool any = false;
            for (const auto& rows : active) for (int q : rows) any = any || q >= 0;
            if (!any) {
                activate_parent(0, observation, false);
                activate_parent(1, observation, false);
            }
            if (source < 0) {
                beliefs(observation, input);
                bridge_embed(count, features, embedding, input, bridge_probability, bridge_logs);
                source = bridge_sample(bridge_probability, rng);
            }
            std::vector<BridgeProposal> proposals;
            std::array<bool, bridge_actions> offered{};
            for (int expert = 0; expert < 2; ++expert) {
                const auto& parent = parents[expert];
                for (int region = 0; region < parent.regions; ++region) {
                    const int pair = active[expert][region];
                    if (pair < 0) continue;
                    std::array<double, bits> bit_probability;
                    z_probabilities(bits, parent.continuation + pair*bits, bit_probability.data());
                    bool is_action = false;
                    if (parent.modes) {
                        double mode;
                        z_probabilities(1, parent.modes + pair, &mode);
                        is_action = rng.uniform() < mode;
                    }
                    int signal = 0;
                    if (!parent.modes || !is_action)
                        for (double value : bit_probability) signal = (signal << 1) | (rng.uniform() < value);
                    const int wire = signal & 255;
                    if (!parent.modes) is_action = wire >= action_base && wire < action_base+action_count;
                    if (parent.actions && is_action) {
                        const double* logits = parent.actions + pair*action_count;
                        const double peak = *std::max_element(logits, logits+action_count);
                        parent_probability.resize(action_count);
                        for (int i = 0; i < action_count; ++i) parent_probability[i] = std::exp(logits[i]-peak);
                        const int action = bridge_sample(parent_probability, rng);
                        signal = (signal & ~255) | (action_base+action);
                    }
                    const int action = is_action ? (signal & 255)-action_base : 9;
                    proposals.push_back({expert, region, pair, signal, action});
                    offered[action] = true;
                }
            }
            std::vector<int> available;
            for (int action = 0; action < bridge_actions; ++action) if (offered[action]) available.push_back(action);
            if (available.empty()) break;
            const int successor = successors[source];
            if (successor >= 0) {
                std::fill(onehot.begin(), onehot.end(), 0.);
                for (int i = 0; i < na; ++i) {
                    onehot[i] = 1.;
                    for (int j = 0; j < nb; ++j) {
                        onehot[na+j] = 1.;
                        bridge_embed_pair(count, features, na, embedding, i, j, bridge_probability, bridge_logs);
                        compatibility[i*nb+j] = bridge_probability[successor];
                        onehot[na+j] = 0.;
                    }
                    onehot[i] = 0.;
                }
            }
            std::array<double, bridge_actions> k{}, policy{};
            for (int action = 0; action < bridge_actions; ++action) {
                const double* row = predictions + (source*bridge_actions+action)*features;
                bridge_softmax(row, na, outcome_a[action], log_a);
                bridge_softmax(row+na, nb, outcome_b[action], log_b);
                if (successor >= 0)
                    for (int i = 0; i < na; ++i)
                        for (int j = 0; j < nb; ++j)
                            k[action] += outcome_a[action][i] * outcome_b[action][j] * compatibility[i*nb+j];
            }
            double total = 0.;
            for (int action : available) total += k[action];
            std::vector<double> selection;
            for (int action : available) {
                policy[action] = successor < 0 || total <= 0. ? 1. / available.size()
                    : (1.-exploration)*k[action]/total + exploration/available.size();
                selection.push_back(policy[action]);
            }
            const int action = available[bridge_sample(selection, rng)];
            std::vector<int> matching;
            for (int i = 0; i < static_cast<int>(proposals.size()); ++i)
                if (proposals[i].action == action) matching.push_back(i);
            // Always consume a draw, including a singleton set.
            const int origin = matching[std::min(static_cast<int>(rng.uniform()*matching.size()), static_cast<int>(matching.size())-1)];
            const auto proposal = proposals[origin];
            const int sample_a = bridge_sample(outcome_a[action], rng);
            const int sample_b = bridge_sample(outcome_b[action], rng);
            const double* prediction = predictions + (source*bridge_actions+action)*features;
            bridge_softmax(prediction, na, p_a, log_a);
            bridge_softmax(prediction+na, nb, p_b, log_b);

            std::array<ZEmission<bits>, maximum_regions> emitted{};
            emitted[0].pair = 0;
            emitted[0].signal = proposal.signal;
            emitted[0].chosen_action = action < 9;
            world.interpret(emitted, 1, false, true);
            observation = world.measurement();
            actions += action < 9;
            beliefs(observation, observed);
            double empirical_error = 0.;
            for (int i = 0; i < na; ++i) empirical_error -= observed[i]*log_a[i];
            for (int j = 0; j < nb; ++j) empirical_error -= observed[na+j]*log_b[j];
            const int actual_a = static_cast<int>(std::max_element(observed.begin(), observed.begin()+na)-observed.begin());
            const int actual_b = static_cast<int>(std::max_element(observed.begin()+na, observed.end())-(observed.begin()+na));
            correct += sample_a == actual_a && sample_b == actual_b;
            double structural_error = -1., score = -1.;
            if (successor >= 0) {
                std::fill(onehot.begin(), onehot.end(), 0.);
                onehot[sample_a] = onehot[na+sample_b] = 1.;
                bridge_embed_pair(count, features, na, embedding, sample_a, sample_b, structural_probability, structural_logs);
                score = structural_probability[successor];
                structural_error = -structural_logs[successor];
                ++structural_checks;
                structural_total += structural_error;
                compatibility_total += score;
            }
            active[proposal.parent][proposal.region] = parents[proposal.parent].successors[proposal.pair];
            if (action == 9 && !world.done()) {
                activate_parent(0, observation, true);
                activate_parent(1, observation, true);
            }
            if (empirical_rate) {
                double* row = predictions + (source*bridge_actions+action)*features;
                for (int i = 0; i < na; ++i) row[i] += empirical_rate*(observed[i]-p_a[i]);
                for (int j = 0; j < nb; ++j) row[na+j] += empirical_rate*(observed[na+j]-p_b[j]);
            }
            if (structural_rate && successor >= 0) {
                for (int q = 0; q < count; ++q) {
                    const double delta = structural_rate*((q == successor)-structural_probability[q]);
                    double* row = embedding + q*(features+1);
                    row[0] += delta;
                    row[sample_a+1] += delta;
                    row[na+sample_b+1] += delta;
                }
            }
            if (trace) {
                auto& record = trace[rounds];
                record = {episode, rounds, source, successor, action, proposal.parent, proposal.region,
                          proposal.pair, proposal.signal, sample_a, sample_b, observation,
                          world.location(), world.actions_taken(), empirical_error, structural_error, score, {}};
                std::copy(policy.begin(), policy.end(), record.policy);
                if (trace_beliefs) std::copy(observed.begin(), observed.end(), trace_beliefs+rounds*features);
            }
            empirical_total += empirical_error;
            ++rounds;
            source = successor;
        }
        successes += world.success();
    }
    stats[0] = successes; stats[1] = rounds; stats[2] = actions; stats[3] = correct; stats[4] = structural_checks;
    totals[0] = empirical_total; totals[1] = structural_total; totals[2] = compatibility_total;
    return 0;
}
}

extern "C" int bridge_evaluate(int count, int bits, int balanced, int episodes, int round_limit,
                 const BridgeParent* parents, const int* successors, const int* tasks, const int* moves,
                 const std::uint32_t* state, double* embedding, double* predictions,
                 double exploration, double empirical_rate, double structural_rate,
                 int* stats, double* totals, BridgeTrace* trace, double* trace_beliefs) {
    if (count < 1 || episodes < 0 || round_limit < 1 || (bits != 8 && bits != 24) ||
        (balanced && bits != 24) || !std::isfinite(exploration) || exploration < 0 || exploration > 1 ||
        !std::isfinite(empirical_rate) || empirical_rate < 0 || !std::isfinite(structural_rate) || structural_rate < 0)
        return 2;
    for (int i = 0; i < 2; ++i) {
        if (parents[i].pairs < 1 || parents[i].regions < 1 || parents[i].regions > maximum_regions ||
            (parents[i].modes && !parents[i].actions)) return 2;
        for (int q = 0; q < parents[i].pairs; ++q)
            if (parents[i].successors[q] < -1 || parents[i].successors[q] >= parents[i].pairs) return 2;
    }
    for (int q = 0; q < count; ++q) if (successors[q] < -1 || successors[q] >= count) return 2;
    try {
        if (bits == 8) return bridge_lifetime<8, false>(count, episodes, round_limit, parents, successors, tasks, moves,
            state, embedding, predictions, exploration, empirical_rate, structural_rate, stats, totals, trace, trace_beliefs);
        if (balanced) return bridge_lifetime<24, true>(count, episodes, round_limit, parents, successors, tasks, moves,
            state, embedding, predictions, exploration, empirical_rate, structural_rate, stats, totals, trace, trace_beliefs);
        return bridge_lifetime<24, false>(count, episodes, round_limit, parents, successors, tasks, moves,
            state, embedding, predictions, exploration, empirical_rate, structural_rate, stats, totals, trace, trace_beliefs);
    } catch (...) { return 1; }
}

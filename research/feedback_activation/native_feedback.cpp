// Research-only bounded feedback activation. Production source is included
// for exact Random, adapter, embedding and stable-gradient aggregation.
// Variant 0: original; 1: extra persistent slot/region; 2: feedback-refresh slot/region.
#include "../../static_agent_training/native/evaluate_agent_z.cpp"
template<int bits = width, bool puzzle = false, bool balanced = false>
static int evaluate_feedback(int pairs, int regions, int episodes, int round_limit,
               const int* successors, const int* tasks, const int* moves,
               const std::uint32_t* state, double* embedding, double* continuation,
               double empirical_rate, double structural_rate, double threshold,
               int* stats, ZTrace* trace, const int* stream, bool reactivate, bool vote, const double* action_logits = nullptr, const double* mode_logits = nullptr, int variant = 0, int* diagnostics = nullptr) {
    try {
        Random rng(state);
        const int slots = regions * (variant ? 2 : 1);
        int feedback_rounds = 0, feedback_activations = 0, emissions_count = 0, peak_active = 0;
        std::vector<double> embedded(pairs);
        std::vector<Contributions> empirical(pairs * bits);
        std::vector<Contributions> structural(pairs * (bits + 1));
        int successes = 0, rounds = 0, traces = 0, actions = 0, tested = 0, correct = 0, successful_actions = 0;
        for (int episode = 0; episode < episodes; ++episode) {
            ZAdapter<bits, puzzle, balanced> world(tasks[2 * episode], tasks[2 * episode + 1], moves);
            std::array<int, maximum_regions> active;
            const auto initial = signal_bits<bits>(stream ? stream[episode] : world.measurement());
            const auto activate = [&](int region, const auto& observation) {
                z_embedding(pairs, bits, region % regions, regions, embedding, observation.data(), embedded.data());
                for (int i = 1; i < pairs; ++i) embedded[i] += embedded[i - 1];
                const double draw = rng.uniform() * embedded.back();
                return static_cast<int>(
                    std::upper_bound(embedded.begin(), embedded.end() - 1, draw) - embedded.begin());
            };
            for (int region = 0; region < slots; ++region)
                active[region] = activate(region, initial);

            for (int iteration = 0; iteration < round_limit && (stream || !world.done()); ++iteration) {
                std::array<ZEmission<bits>, maximum_regions> emitted{};
                bool any = false;
                int occupied = 0;
                for (int region = 0; region < slots; ++region) {
                    const int pair = active[region];
                    auto& event = emitted[region];
                    event.pair = pair;
                    if (pair < 0) continue;
                    any = true;
                    ++occupied;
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
                emissions_count += occupied;
                peak_active = std::max(peak_active, occupied);

                const auto feedback = stream ? typename ZAdapter<bits, puzzle, balanced>::Feedback{} : world.interpret(emitted, slots, vote, mode_logits != nullptr);
                const auto measured = feedback.observation < 0
                    ? std::array<double, bits>{} : signal_bits<bits>(feedback.observation);
                for (int region = 0; region < slots; ++region) {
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
                            z_embedding(pairs, bits, region % regions, regions, embedding, expected.data(), embedded.data());
                            record.compatibility = embedded[successor];
                            if (structural_rate && record.compatibility < threshold) {
                                for (int row = 0; row < pairs; ++row) {
                                    const double delta = structural_rate * ((row == successor) - embedded[row]);
                                    const int base = row * (bits + 1);
                                    structural[base].add(delta);
                                    for (int bit = region % regions; bit < bits; bit += regions)
                                        if (expected[bit]) structural[base + bit + 1].add(delta);
                                }
                            }
                        }
                    }
                    if (trace) trace[traces++] = record;
                }

                if (reactivate && feedback.observation >= 0 && !world.done()) {
                    ++feedback_rounds;
                    for (int region = 0; region < slots; ++region) {
                        if (active[region] < 0 || (variant == 2 && region >= regions)) {
                            active[region] = activate(region, measured);
                            ++feedback_activations;
                        }
                    }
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
        if (diagnostics) {
            diagnostics[0] = feedback_rounds;
            diagnostics[1] = feedback_activations;
            diagnostics[2] = emissions_count;
            diagnostics[3] = peak_active;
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
extern "C" int feedback_evaluate(int pairs, int regions, int episodes, int round_limit,
 const int* successors, const int* tasks, const int* moves, const std::uint32_t* state,
 double* embedding, double* continuation, double empirical_rate, double structural_rate,
 int* stats, ZTrace* trace, const double* action_logits, const double* mode_logits,
 int variant, int* diagnostics) {
 if (pairs < 1 || regions < 1 || regions > 4 || variant < 0 || variant > 2) return 1;
 return evaluate_feedback<24, false, true>(pairs, regions, episodes, round_limit,
 successors, tasks, moves, state, embedding, continuation, empirical_rate, structural_rate,
 .1, stats, trace, nullptr, true, false, action_logits, mode_logits, variant, diagnostics);
}

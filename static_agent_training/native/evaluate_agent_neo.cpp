// NEO lifetime evaluator for the bundled physical environments.
#include "evaluate_agent_z.cpp"
#include <map>

namespace {
struct NeoContributions {
    std::vector<double> values;
    int count = 0;

    void add(double value) { values.push_back(value); ++count; }

    double sum() {
        std::sort(values.begin(), values.begin() + count);
        std::vector<double> partials(values.size());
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
template<typename Get>
void neo_distribution(std::vector<double>& result, Get logit) {
    double peak = logit(0);
    for (int i = 1; i < static_cast<int>(result.size()); ++i)
        peak = std::max(peak, logit(i));
    for (int i = 0; i < static_cast<int>(result.size()); ++i)
        result[i] = std::exp(logit(i) - peak);
}

int neo_draw(const std::vector<double>& cumulative, Random& rng) {
    const double draw = rng.uniform() * cumulative.back();
    return static_cast<int>(std::upper_bound(cumulative.begin(), cumulative.end() - 1, draw)
                            - cumulative.begin());
}

void neo_accumulate(std::vector<double>& values) {
    for (std::size_t i = 1; i < values.size(); ++i) values[i] += values[i - 1];
}
}

extern "C" {
struct NeoTrace {
    int episode, round, region, pair, successor, symbol, observation, position, actions;
    double compatibility;
};

int neo_evaluate(int pairs, int symbols, int regions, int episodes, int round_limit, int puzzle, int vote, int spatial, int adaptive,
                 const int* successors, const int* tasks, const int* moves, const std::uint32_t* state,
                 double* embedding, double* continuation, double empirical_rate, double structural_rate,
                 int* stats, NeoTrace* trace) {
    try {
        Random rng(state);
        const int columns = spatial ? 33 : symbols * regions;
        const int stride = symbols + adaptive;
        const auto expectation_probability = [&](int pair) {
            double g = continuation[pair*stride+symbols];
            double z = std::exp(-std::abs(g));
            return g >= 0 ? 1/(1+z) : z/(1+z);
        };
        const auto conditional = [&](int pair, bool action, std::vector<double>& result) {
            double peak = -std::numeric_limits<double>::infinity();
            for (int j=0; j<symbols; ++j)
                if ((moves[j] != 999) == action) peak = std::max(peak, continuation[pair*stride+j]);
            double total = 0.;
            for (int j=0; j<symbols; ++j) {
                result[j] = (moves[j] != 999) == action ? std::exp(continuation[pair*stride+j]-peak) : 0.;
                total += result[j];
            }
            for (double& value : result) value /= total;
        };
        const auto features = [&](int symbol, int region) {
            std::vector<int> result;
            if (!spatial) { result.push_back(region * symbols + symbol); return result; }
            result.push_back(0);
            std::uint32_t payload = 0;
            if (symbol >= 256 && symbol < 1937) {
                int position = (symbol-256)/41-20, goal = (symbol-256)%41-20;
                unsigned neighbors = 0;
                for (int offset : {-4,-3,-2,-1,1,2,3,4}) {
                    int point = position + offset;
                    neighbors = (neighbors << 2) | (std::abs(offset) <= 2 ? ((point < -20 || point > 20) ? 2 : int(point == goal)) : 0);
                }
                payload = (std::uint32_t(position & 255) << 24) | (unsigned((goal-position)&255) << 16) | neighbors;
            }
            for (int j=0; j<32; ++j) if (j%regions == region && ((payload >> (31-j)) & 1)) result.push_back(j+1);
            return result;
        };
        std::vector<std::vector<double>> output(pairs, std::vector<double>(symbols));
        std::vector<std::vector<double>> inputs(symbols * regions);
        std::vector<double> probabilities(pairs);
        const auto refresh_output = [&](int pair) {
            if (adaptive) {
                std::vector<double> action(symbols), expectation(symbols);
                conditional(pair, true, action);
                conditional(pair, false, expectation);
                const double probability = expectation_probability(pair);
                for (int j=0; j<symbols; ++j)
                    output[pair][j] = (1-probability)*action[j] + probability*expectation[j];
            } else {
                neo_distribution(output[pair], [&](int i) {return continuation[pair * stride + i];});
            }
            neo_accumulate(output[pair]);
        };
        for (int pair = 0; pair < pairs; ++pair) refresh_output(pair);
        const auto activate = [&](int region, int observation) {
            const int col = region * symbols + observation;
            auto& cdf = inputs[col];
            if (cdf.empty() || structural_rate) {
                cdf.resize(pairs);
                auto selected = features(observation, region);
                neo_distribution(cdf, [&](int i) { double value=0.; for (int j : selected) value += embedding[i * columns+j]; return value; });
                neo_accumulate(cdf);
            }
            return neo_draw(cdf, rng);
        };
        int successes = 0, rounds = 0, actions = 0, tested = 0, correct = 0, traces = 0;
        for (int episode = 0; episode < episodes; ++episode) {
            int position = tasks[2 * episode], remaining = 12;
            const int goal = tasks[2 * episode + 1];
            const auto measure = [&]() {return spatial ? 256+(position+20)*41+goal+20 : (puzzle ? position : ((goal - position) & 255));};
            std::vector<std::pair<int,int>> active;
            for (int r = 0; r < regions; ++r) active.emplace_back(r, activate(r, measure()));
            for (int round = 0; round < round_limit && remaining && position != goal; ++round) {
                struct Emission { int region, pair, symbol; };
                std::vector<Emission> emissions;
                int count = 0;
                std::vector<std::pair<int,int>> next;
                for (auto [r,pair] : active) {
                    emissions.push_back({r,pair,neo_draw(output[pair],rng)});
                    ++count;
                    if (successors[pair] >= 0) next.emplace_back(r,successors[pair]);
                }
                if (!count) break;
                ++rounds;
                bool measured = false;
                for (int i = 0; i < count; ++i) measured |= moves[emissions[i].symbol] == 999;
                int winner = -1;
                if (vote) {
                    int highest = 0;
                    for (int i = 0; i < count; ++i) {
                        const int symbol = emissions[i].symbol;
                        if (moves[symbol] == 999) continue;
                        int votes = 1;
                        bool counted = false;
                        for (int j = 0; j < i; ++j) counted |= emissions[j].symbol == symbol;
                        if (counted) continue;
                        for (int j = i + 1; j < count; ++j) votes += emissions[j].symbol == symbol;
                        if (votes > highest) {
                            highest = votes;
                            winner = symbol;
                        } else if (votes == highest) winner = -1;
                    }
                }
                const int slots = vote ? (winner >= 0) : count;
                for (int i = 0; i < slots && remaining && position != goal; ++i) {
                    const int move = moves[vote ? winner : emissions[(round + i) % count].symbol];
                    if (move == 999) continue;
                    position = puzzle ? position ^ move : std::clamp(position + move, -20, 20);
                    --remaining;
                    ++actions;
                }
                const int observation = measure();
                std::vector<int> updated(count);
                int used = 0;
                std::map<int, NeoContributions> empirical, structural;
                std::vector<double> emitted_probs;
                if (empirical_rate) emitted_probs.resize(symbols);
                for (int i = 0; i < count; ++i) {
                    const auto [region, pair, symbol] = emissions[i];
                    const int successor = successors[pair];
                    const bool receives = moves[symbol] == 999;
                    double compatibility = -1;
                    if (receives) {
                        ++tested;
                        correct += symbol == observation;
                        if (empirical_rate) {
                            const int base = pair * stride;
                            if (adaptive) conditional(pair, false, emitted_probs);
                            else neo_distribution(emitted_probs, [&](int j) {return continuation[base + j];});
                            double sum = 0.;
                            for (double value : emitted_probs) sum += value;
                            for (int j = 0; j < symbols; ++j)
                                if (!adaptive || moves[j] == 999) empirical[base + j].add(empirical_rate * ((j == observation) - emitted_probs[j] / sum));
                            if (adaptive) empirical[base+symbols].add(empirical_rate*(1-expectation_probability(pair)));
                            if (std::find(updated.begin(), updated.begin() + used, pair) == updated.begin() + used)
                                updated[used++] = pair;
                        }
                        if (structural_rate && successor >= 0) {
                            const int col = region * symbols + symbol;
                            auto selected = features(symbol, region);
                            neo_distribution(probabilities, [&](int j) { double value=0.; for (int k : selected) value += embedding[j * columns+k]; return value; });
                            double sum = 0.;
                            for (double value : probabilities) sum += value;
                            compatibility = probabilities[successor] / sum;
                            if (compatibility < .1)
                                for (int j = 0; j < pairs; ++j)
                                    for (int column : selected) structural[j * columns + column].add(structural_rate *
                                          ((j == successor) - probabilities[j] / sum));
                        }
                    }
                    if (trace) trace[traces++] = {episode, round, region, pair, successor, symbol,
                                                 receives ? observation : -1, position, 12 - remaining, compatibility};
                }
                if (measured && remaining && position != goal)
                    for (int r = 0; r < regions; ++r)
                        if (std::none_of(next.begin(),next.end(),[&](auto item){return item.first == r;}))
                            next.emplace_back(r, activate(r, observation));
                if (spatial) {
                    std::sort(next.begin(),next.end());
                    next.erase(std::unique(next.begin(),next.end()),next.end());
                }
                active = std::move(next);
                for (auto& [i, contributions] : empirical) continuation[i] += contributions.sum();
                for (auto& [i, contributions] : structural) embedding[i] += contributions.sum();
                for (int i = 0; i < used; ++i) refresh_output(updated[i]);
            }
            successes += position == goal;
        }
        const int result[] = {successes, rounds, actions, tested, correct, traces};
        std::copy_n(result, 6, stats);
        return 0;
    } catch (...) { return 1; }
}
}

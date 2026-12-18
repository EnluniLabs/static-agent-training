// S+ bridge-only global input covering. All specialist parameters remain immutable.
#include "evaluate_agent_s_plus.cpp"
#include "agent_s_plus_input_cover.hpp"
#define SB_PREINCLUDED_S
#define SB_INPUT_COVER_START(bits, controller) input_cover::start(bits,controller.pairs,controller.embedding,controller.regions)
#define SB_INPUT_COVER_OBSERVE(logits, observed) input_cover::observe(logits,observed)
#define SB_INPUT_COVER_APPLY() input_cover::apply()
#define SB_INPUT_COVER_END() input_cover::state.count=input_cover::state.cover->count
#include "evaluate_agent_s_bridge.cpp"

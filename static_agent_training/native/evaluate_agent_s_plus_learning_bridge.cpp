// Full S+ package: input-only bridge covering and independent bank-local coverings.
#include "evaluate_agent_s_plus.cpp"
#include "agent_s_plus_input_cover.hpp"
#define SB_PREINCLUDED_PLUS
#define SB_INPUT_COVER_START(bits, controller) input_cover::start(bits,controller.pairs,controller.embedding,controller.regions)
#define SB_INPUT_COVER_OBSERVE(logits, observed) input_cover::observe(logits,observed)
#define SB_INPUT_COVER_APPLY() input_cover::apply()
#define SB_INPUT_COVER_END() input_cover::state.count=input_cover::state.cover->count
#include "evaluate_agent_s_plus_bank_bridge.cpp"

extern "C" void sbl_support(int n,const double* logits,double* support){for(int i=0;i<n;++i)for(int y=0;y<2;++y)support[i*2+y]=std::max(0.,std::log(2.)-agent_s::empirical_loss(logits[i],y));}

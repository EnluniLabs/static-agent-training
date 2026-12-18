#pragma once
#include <memory>
namespace input_cover {
struct State {int width=0,count=0,tested=0,updates=0;int* permutation=nullptr;double* evidence=nullptr;const double* original=nullptr;double half=10000.;bool learn=false;std::unique_ptr<agent_s_plus::Cover> cover;int pairs=0;double* input=nullptr;};
thread_local State state;
void materialize(){auto& s=state;for(int q=0;q<s.pairs;++q){s.input[q*(s.width+1)]=s.original[q*(s.width+1)];for(int j=0;j<s.width;++j)s.input[q*(s.width+1)+j+1]=s.original[q*(s.width+1)+s.permutation[j]+1];}}
void start(int width,int pairs,double* input,int regions=1){auto& s=state;s.pairs=pairs;s.input=input;s.cover=std::make_unique<agent_s_plus::Cover>(width,regions,s.permutation,s.evidence,s.count,true);materialize();}
void observe(const double* logits,const double* observed){auto& s=state;++s.tested;if(!s.learn)return;double f=std::exp2(-1./s.half);for(int k=0;k<s.width*s.width;++k)s.evidence[k]*=f;s.cover->count=s.cover->count?std::max(1,int(std::round(s.cover->count*f))):0;s.cover->observe(logits,observed);}
void apply(){auto& s=state;if(s.learn&&s.cover->pending){s.cover->solve();materialize();++s.updates;}}
}
extern "C" void sbi_setup(int width,int* permutation,double* evidence,int count,const double* original,double half,int learn){input_cover::state=input_cover::State{};auto& s=input_cover::state;s.width=width;s.permutation=permutation;s.evidence=evidence;s.count=count;s.original=original;s.half=half;s.learn=learn;}
extern "C" void sbi_stats(int* count,int* tested,int* updates){auto& s=input_cover::state;*count=s.count;*tested=s.tested;*updates=s.updates;}

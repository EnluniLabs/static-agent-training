#include "evaluate_agent_bridge.cpp"
extern "C" {struct DTrace {int episode,region,source,successor,signal,action,position,actions;};}
template<int bits,bool balanced> int d_run(int n,int regions,int episodes,int limit,const int* tasks,const int* moves,const uint32_t* state,const double* embedding,const double* continuation,const double* action,const double* mode,const double* transition,int* stats,DTrace* trace){
 Random rng(state);int wins=0,rounds=0,actions=0,successful_actions=0;std::vector<double> prob,logs;std::array<int,maximum_regions> active;
 auto activate=[&](int r,int obs){auto values=signal_bits<bits>(obs);prob.resize(n);z_embedding(n,bits,r,regions,embedding,values.data(),prob.data());return bridge_sample(prob,rng);};
 for(int episode=0;episode<episodes;++episode){ZAdapter<bits,false,balanced> world(tasks[2*episode],tasks[2*episode+1],moves);for(int r=0;r<regions;++r)active[r]=activate(r,world.measurement());
 for(int iteration=0;iteration<limit&&!world.done();++iteration){bool any=false;std::array<ZEmission<bits>,maximum_regions> emitted{};for(auto& e:emitted)e.pair=-1;
 if(trace)for(int r=0;r<regions;++r)trace[rounds*regions+r]={episode,r,-1,-1,-1,0,0,0};
 for(int r=0;r<regions;++r){int q=active[r];if(q<0)continue;any=true;auto& e=emitted[r];e.pair=q;e.signal=0;z_probabilities(bits,continuation+q*bits,e.probabilities.data());double gate;z_probabilities(1,mode+q,&gate);e.chosen_action=rng.uniform()<gate;
 if(e.chosen_action){bridge_softmax(action+q*9,9,prob,logs);e.signal=action_base+bridge_sample(prob,rng);}else for(double v:e.probabilities)e.signal=(e.signal<<1)|(rng.uniform()<v);
 bridge_softmax(transition+q*(n+1),n+1,prob,logs);int next=bridge_sample(prob,rng);active[r]=next==n?-1:next;
 if(trace)trace[rounds*regions+r]={episode,r,q,active[r],e.signal,int(e.chosen_action),0,0};}
 if(!any)break;auto feedback=world.interpret(emitted,regions,false,true);if(feedback.observation>=0&&!world.done())for(int r=0;r<regions;++r)if(active[r]<0)active[r]=activate(r,feedback.observation);
 if(trace)for(int r=0;r<regions;++r){trace[rounds*regions+r].position=world.location();trace[rounds*regions+r].actions=world.actions_taken();}++rounds;
 }wins+=world.success();actions+=world.actions_taken();if(world.success())successful_actions+=world.actions_taken();}stats[0]=wins;stats[1]=rounds;stats[2]=actions;stats[3]=successful_actions;return 0;}
extern "C" int d_control_evaluate(int width,int balanced,int n,int regions,int episodes,int limit,const int* tasks,const int* moves,const uint32_t* state,const double* embedding,const double* continuation,const double* action,const double* mode,const double* transition,int* stats,DTrace* trace){try{if(n<1||regions<1||regions>8)return 2;if(width==8)return d_run<8,false>(n,regions,episodes,limit,tasks,moves,state,embedding,continuation,action,mode,transition,stats,trace);if(width==24&&balanced)return d_run<24,true>(n,regions,episodes,limit,tasks,moves,state,embedding,continuation,action,mode,transition,stats,trace);if(width==24)return d_run<24,false>(n,regions,episodes,limit,tasks,moves,state,embedding,continuation,action,mode,transition,stats,trace);return 2;}catch(...){return 1;}}

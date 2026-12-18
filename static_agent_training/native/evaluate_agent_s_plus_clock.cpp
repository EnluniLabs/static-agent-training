// Agent S+: one shared, bijective, region-preserving coordinate covering.
// Original S implementation and its learning rule are included unchanged.
#include "evaluate_agent_s.cpp"
#include <type_traits>
#include "agent_s_grid_2d.hpp"
namespace agent_s_plus {
thread_local int chains_per_region=1;
constexpr int maximum_chain_slots=16;
// Per-call diagnostics only; never used by action selection or learning.
thread_local double prediction_nll=0.;
thread_local int prediction_episodes=0;

struct Cover {
 int width,regions,count;int* permutation;double* costs;bool pending=false,positive=false;
 Cover(int w,int r,int* p,double* c,int n,bool use_support=false):width(w),regions(r),count(n),permutation(p),costs(c),positive(use_support){}
 void materialize(int pairs,int terms,const double* original_input,const double* original_output,double* input,double* output){
  for(int q=0;q<pairs;++q){input[q*(width+1)]=original_input[q*(width+1)];for(int j=0;j<width;++j)input[q*(width+1)+j+1]=original_input[q*(width+1)+permutation[j]+1];}
  for(int c=0;c<terms;++c)for(int j=0;j<width;++j)output[c*width+j]=original_output[c*width+permutation[j]];
 }
 void observe(const double* old_logits,const double* observation){
  bool supported=false;
  for(int i=0;i<width;++i)for(int j=i%regions;j<width;j+=regions){double loss=agent_s::empirical_loss(old_logits[i],observation[j]);double value=positive?std::max(0.0,std::log(2.0)-loss):loss;costs[i*width+j]+=value;supported|=value>0;}
  if(!positive||supported){++count;pending=true;}
 }
 void solve(){
  // Exact minimum-cost bipartite matching per sensory region (Hungarian).
  for(int region=0;region<regions;++region){
   std::vector<int> features;for(int j=region;j<width;j+=regions)features.push_back(j);int n=int(features.size());
   std::vector<double> u(n+1),v(n+1);std::vector<int> p(n+1),way(n+1);
   for(int i=1;i<=n;++i){p[0]=i;int j0=0;std::vector<double> minv(n+1,std::numeric_limits<double>::infinity());std::vector<bool> used(n+1,false);
    do{used[j0]=true;int i0=p[j0],j1=0;double delta=std::numeric_limits<double>::infinity();
     for(int j=1;j<=n;++j)if(!used[j]){double current=(positive?-1.:1.)*costs[features[i0-1]*width+features[j-1]]/std::max(count,1)+(permutation[features[j-1]]==features[i0-1]?0.:1e-12)-u[i0]-v[j];if(current<minv[j]){minv[j]=current;way[j]=j0;}if(minv[j]<delta){delta=minv[j];j1=j;}}
     for(int j=0;j<=n;++j)if(used[j]){u[p[j]]+=delta;v[j]-=delta;}else minv[j]-=delta;j0=j1;
    }while(p[j0]!=0);
    do{int j1=way[j0];p[j0]=p[j1];j0=j1;}while(j0);
   }
   for(int j=1;j<=n;++j)permutation[features[j-1]]=features[p[j]-1];
  }
  pending=false;
 }
};
template<int bits,bool balanced,bool puzzle=false,bool grid=false>class RepresentationWorld {
 std::conditional_t<grid,SGrid2D<bits,maximum_chain_slots>,ZAdapter<bits,puzzle,balanced,maximum_chain_slots>> world;const int* map;
 int represent(int signal)const{int result=0;for(int j=0;j<bits;++j)result=(result<<1)|((signal>>(bits-map[j]-1))&1);return result;}
 public:
 RepresentationWorld(int start,int goal,const int* moves,const int* mapping):world(start,goal,moves),map(mapping){}
 int measurement()const{return represent(world.measurement());}
 int location()const{return world.location();}int actions_taken()const{return world.actions_taken();}bool success()const{return world.success();}bool done()const{return world.done();}
 auto interpret(const std::array<ZEmission<bits>,agent_s_plus::maximum_chain_slots>& events,int regions,bool vote,bool explicit_modes){auto feedback=world.interpret(events,regions,vote,explicit_modes);if(feedback.observation>=0)feedback.observation=represent(feedback.observation);return feedback;}
};
}
namespace directional_clock {thread_local int mode=0,ticks=0;thread_local double global_half=1000,local_half=10000;void decay(agent_s_plus::Cover& c,double half){double f=std::exp2(-1./half);for(int i=0;i<c.width*c.width;++i)c.costs[i]*=f;c.count=c.count?std::max(1,int(std::round(c.count*f))):0;}}
extern "C" void spc_setup(int mode,double global_half,double local_half){directional_clock::mode=mode;directional_clock::global_half=global_half;directional_clock::local_half=local_half;directional_clock::ticks=0;}
extern "C" int sp_cover_fit(int width,int regions,int samples,int objective,const double* predicted_logits,const int* observations,int* covering,double* evidence,int* evidence_count){try{
 if(width<1||width>24||regions<1||regions>width||samples<0||objective<0||objective>1)return 2;
 agent_s_plus::Cover cover(width,regions,covering,evidence,*evidence_count,objective==1);
 for(int n=0;n<samples;++n){std::vector<double> target(width);for(int j=0;j<width;++j)target[j]=(observations[n]>>(width-j-1))&1;cover.observe(predicted_logits+n*width,target.data());}
 if(cover.pending)cover.solve();*evidence_count=cover.count;return 0;
}catch(...){return 1;}}
template<int bits,bool balanced,bool puzzle=false,bool grid=false>
int sp_run(int nodes,int terms,int pairs,int regions,int episodes,int limit,int budget,int max_nodes,const int* ast,const int* roots,const int* pair_terms,const uint32_t* reduction_states,const int* tasks,const int* moves,const uint32_t* state,double* embedding,double* expectations,const double* gates,const double* motor,double rate,int learning_mode,const int* environment_map,int* covering,double* evidence,int* evidence_count,int* assignment_updates,const double* base_embedding,const double* base_expectations,int* stats,STrace* trace){
 using namespace agent_s;using namespace agent_s_plus;
 const int slots=regions*chains_per_region;
 if(slots>maximum_chain_slots)return 2;
 prediction_nll=0.;prediction_episodes=0;
 Cover transform(bits,regions,covering,evidence,*evidence_count,learning_mode==3);
 if(learning_mode==2||learning_mode==3)transform.materialize(pairs,terms,base_embedding,base_expectations,embedding,expectations);
 std::map<std::pair<int,int>,std::array<int,4>> reductions;Random rng(state);std::vector<double> embedded(pairs);std::vector<Contributions> delta(terms*bits);InputLearning input;input.evidence_only=learning_mode==4;input.add_table(pairs,bits,regions,embedding);
 int wins=0,rounds=0,count=0,actions=0,tested=0,correct=0,successful_actions=0,failed_budget=0,failed_size=0,unmapped=0,beta=0,pooled=0;
 for(int episode=0;episode<episodes;++episode){
  bool episode_predicted=false; if(learning_mode==3&&directional_clock::mode==1)directional_clock::decay(transform,directional_clock::global_half);
  RepresentationWorld<bits,balanced,puzzle,grid> world(tasks[2*episode],tasks[2*episode+1],moves,environment_map);std::array<int,maximum_chain_slots> active{},budgets{};active.fill(-1);budgets.fill(budget);input.episode();std::array<std::vector<int>,maximum_chain_slots> lineage;
  auto activate=[&](int slot,int r,const auto& observation){z_embedding(pairs,bits,r,regions,embedding,observation.data(),embedded.data());int q=sample(embedded,rng),signal=0;for(double v:observation)signal=(signal<<1)|int(v);lineage[slot]=input.capture(0,r,signal,q,embedded,rate);return q;};
  auto initial=signal_bits<bits>(world.measurement());for(int r=0;r<regions;++r)active[r]=activate(r,r,initial);
  for(int iteration=0;iteration<limit&&!world.done();++iteration){
   std::array<int,maximum_chain_slots> multiplicity{};multiplicity.fill(1);
   std::map<int,int> owners;
   for(int r=0;r<slots;++r)if(active[r]>=0){auto found=owners.find(active[r]);if(found==owners.end())owners[active[r]]=r;else{int owner=found->second;budgets[owner]+=budgets[r];pool_credit(lineage[owner],lineage[r]);lineage[r].clear();budgets[r]=0;active[r]=-1;++multiplicity[owner];++pooled;}}
   std::array<ZEmission<bits>,maximum_chain_slots> emitted{};for(auto& e:emitted)e.pair=-1;
   std::array<STrace,maximum_chain_slots> records{};std::array<bool,maximum_chain_slots> present{};bool any=false;
   for(int r=0;r<slots;++r){int q=active[r];if(q<0)continue;any=true;present[r]=true;int before=budgets[r];auto lookup=std::make_pair(q,before);auto found=reductions.find(lookup);
    if(found==reductions.end()){auto p=prepare(nodes,terms,pairs,ast,roots,pair_terms,reduction_states,before,max_nodes,q);found=reductions.emplace(lookup,std::array<int,4>{p.result[q],p.next[q],p.status[q],p.cost[q]}).first;}
    auto transition=found->second;int c=transition[0],next=transition[1],status=transition[2],cost=transition[3];beta+=cost;active[r]=next;budgets[r]=next>=0&&status==0?before-cost:0;
    records[r]={episode,rounds,r%regions,q,c,next,status,-1,-1,-1,0,0,-1,cost,before,before-cost,multiplicity[r]};
    if(status){failed_budget+=status==1;failed_size+=status==2;unmapped+=status==3;continue;}
    auto& e=emitted[r];e.pair=q;z_probabilities(bits,expectations+c*bits,e.probabilities.data());double gate;z_probabilities(1,gates+c,&gate);e.chosen_action=rng.uniform()<gate;
    if(e.chosen_action){std::vector<double> p(9);const double* row=motor+c*9;double peak=*std::max_element(row,row+9);for(int a=0;a<9;++a)p[a]=std::exp(row[a]-peak);e.signal=action_base+sample(p,rng);}
    else for(double p:e.probabilities)e.signal=(e.signal<<1)|(rng.uniform()<p);
    records[r].signal=e.signal;records[r].mode=int(e.chosen_action);
   }
   if(!any)break;
   auto feedback=world.interpret(emitted,slots,false,true);auto measured=feedback.observation<0?std::array<double,bits>{}:signal_bits<bits>(feedback.observation);
   for(int r=0;r<slots;++r){if(!present[r])continue;auto& rec=records[r];const auto& e=emitted[r];
    if(feedback.recipients[r]){rec.observation=feedback.observation;auto expected=signal_bits<bits>(e.signal);rec.mismatches=0;for(int j=0;j<bits;++j)rec.mismatches+=expected[j]!=measured[j];++tested;correct+=rec.mismatches==0;episode_predicted=true;
     for(int j=0;j<bits;++j)prediction_nll+=empirical_loss(expectations[rec.result*bits+j],measured[j]);
     if(rate){double loss=0;for(int j=0;j<bits;++j){loss+=empirical_loss(expectations[rec.result*bits+j],measured[j]);if(learning_mode==1)delta[rec.result*bits+j].add(rate*(measured[j]-e.probabilities[j]));}input.correct(lineage[r],loss/bits,rate);}
     if(learning_mode==2||learning_mode==3){if(directional_clock::mode==2)directional_clock::decay(transform,directional_clock::local_half);transform.observe(base_expectations+rec.result*bits,measured.data());++directional_clock::ticks;}
    }
    rec.position=world.location();rec.actions=world.actions_taken();if(trace)trace[count]=rec;++count;
   }
   if(feedback.observation>=0&&!world.done()){
    // Each region can launch once per measurement, into its first free slot.
    // New arrivals join the next tick, after old chains have advanced.
    for(int region=0;region<regions;++region){
     for(int slot=region;slot<slots;slot+=regions){
      if(active[slot]>=0)continue;
      active[slot]=activate(slot,region,measured);
      budgets[slot]=budget;
      break;
     }
    }
   }
   input.apply();
   if((learning_mode==2||learning_mode==3)&&transform.pending){transform.solve();transform.materialize(pairs,terms,base_embedding,base_expectations,embedding,expectations);++*assignment_updates;}
   for(size_t j=0;j<delta.size();++j)if(delta[j].count)expectations[j]+=delta[j].sum();
   ++rounds;
  }
  prediction_episodes+=episode_predicted;wins+=world.success();actions+=world.actions_taken();if(world.success())successful_actions+=world.actions_taken();
 }
 int values[]={wins,rounds,count,actions,tested,correct,successful_actions,failed_budget,failed_size,unmapped,beta,pooled,input.corrections};std::copy_n(values,13,stats);*evidence_count=transform.count;return 0;
}
extern "C" int sp_evaluate(int width,int balanced,int nodes,int terms,int pairs,int regions,int episodes,int limit,int budget,int max_nodes,const int* ast,const int* roots,const int* pair_terms,const uint32_t* reduction_states,const int* tasks,const int* moves,const uint32_t* state,double* embedding,double* expectations,const double* gates,const double* motor,double rate,int learning_mode,int environment,const int* environment_map,int* covering,double* evidence,int* evidence_count,int* assignment_updates,const double* base_embedding,const double* base_expectations,int* stats,STrace* trace){try{
 if(regions<1||regions>8||learning_mode<0||learning_mode>4)return 2;
 if(environment==2&&width==24)return sp_run<24,false,false,true>(nodes,terms,pairs,regions,episodes,limit,budget,max_nodes,ast,roots,pair_terms,reduction_states,tasks,moves,state,embedding,expectations,gates,motor,rate,learning_mode,environment_map,covering,evidence,evidence_count,assignment_updates,base_embedding,base_expectations,stats,trace);
 if(environment==1&&width==24)return sp_run<24,false,true>(nodes,terms,pairs,regions,episodes,limit,budget,max_nodes,ast,roots,pair_terms,reduction_states,tasks,moves,state,embedding,expectations,gates,motor,rate,learning_mode,environment_map,covering,evidence,evidence_count,assignment_updates,base_embedding,base_expectations,stats,trace);
 if(environment!=0)return 2;
 if(width==24&&balanced)return sp_run<24,true>(nodes,terms,pairs,regions,episodes,limit,budget,max_nodes,ast,roots,pair_terms,reduction_states,tasks,moves,state,embedding,expectations,gates,motor,rate,learning_mode,environment_map,covering,evidence,evidence_count,assignment_updates,base_embedding,base_expectations,stats,trace);
 if(width==24)return sp_run<24,false>(nodes,terms,pairs,regions,episodes,limit,budget,max_nodes,ast,roots,pair_terms,reduction_states,tasks,moves,state,embedding,expectations,gates,motor,rate,learning_mode,environment_map,covering,evidence,evidence_count,assignment_updates,base_embedding,base_expectations,stats,trace);
 if(width==8&&!balanced)return sp_run<8,false>(nodes,terms,pairs,regions,episodes,limit,budget,max_nodes,ast,roots,pair_terms,reduction_states,tasks,moves,state,embedding,expectations,gates,motor,rate,learning_mode,environment_map,covering,evidence,evidence_count,assignment_updates,base_embedding,base_expectations,stats,trace);
 return 2;
}catch(...){return 1;}}

extern "C" void sp_prediction_stats(double* nll,int* covered){*nll=agent_s_plus::prediction_nll;*covered=agent_s_plus::prediction_episodes;}

extern "C" int sp_set_chains_per_region(int capacity){
 if(capacity<1||capacity>agent_s_plus::maximum_chain_slots)return 0;
 int previous=agent_s_plus::chains_per_region;
 agent_s_plus::chains_per_region=capacity;
 return previous;
}

#include "evaluate_agent_s_plus.cpp"
#include <memory>
namespace expectation_cover {
struct State {int width=0,pairs=0,terms=0,count=0,tested=0,correct=0,updates=0;int* permutation=nullptr;double* evidence=nullptr;const double* original_input=nullptr;const double* original_output=nullptr;double* input=nullptr;double* output=nullptr;double half=10000.;bool learn=false;std::unique_ptr<agent_s_plus::Cover> cover;};
thread_local State state;
void start(int pairs,int terms,double* input,double* output,int regions){auto& s=state;s.pairs=pairs;s.terms=terms;s.input=input;s.output=output;s.cover=std::make_unique<agent_s_plus::Cover>(s.width,regions,s.permutation,s.evidence,s.count,true);s.cover->materialize(pairs,terms,s.original_input,s.original_output,input,output);}
void observe(int term,const double* observation,bool correct){auto& s=state;++s.tested;s.correct+=correct;if(!s.learn)return;double f=std::exp2(-1./s.half);for(int k=0;k<s.width*s.width;++k)s.evidence[k]*=f;s.cover->count=s.cover->count?std::max(1,int(std::round(s.cover->count*f))):0;s.cover->observe(s.original_output+term*s.width,observation);}
void apply(){auto& s=state;if(s.learn&&s.cover->pending){s.cover->solve();s.cover->materialize(s.pairs,s.terms,s.original_input,s.original_output,s.input,s.output);++s.updates;}}
}
extern "C" void seb_setup(int width,int* permutation,double* evidence,int count,const double* input,const double* output,double half,int learn){expectation_cover::state=expectation_cover::State{};auto& s=expectation_cover::state;s.width=width;s.permutation=permutation;s.evidence=evidence;s.count=count;s.original_input=input;s.original_output=output;s.half=half;s.learn=learn;}
extern "C" void seb_stats(int* count,int* tested,int* correct,int* updates){auto& s=expectation_cover::state;*count=s.cover->count;*tested=s.tested;*correct=s.correct;*updates=s.updates;}
extern "C" void sbl_support(int n,const double* logits,double* support){for(int i=0;i<n;++i)for(int y=0;y<2;++y)support[i*2+y]=std::max(0.,std::log(2.)-agent_s::empirical_loss(logits[i],y));}
#include <type_traits>
#include "agent_s_grid_2d.hpp"
extern "C" {
struct SBank {int nodes,terms,pairs,regions,budget,max_nodes;const int *ast,*roots,*pair_terms;const uint32_t* reduction_states;double *embedding,*expectations;const double *gates,*motor;};
struct SBTrace {int episode,round,bank,region,pair,result,next,status,signal,mode,target,beta,before,after,pooled,position,actions,observation,mismatches;};
}
namespace bank_cover {
struct State {int clock=0,banks=0;double half=1000;std::vector<agent_s_plus::Cover> covers;std::vector<const double*> inputs,outputs;std::vector<double> local_half;std::vector<int> tested,updates;};
thread_local State state;
void decay(int p,double half){auto& c=state.covers[p];double f=std::exp2(-1./half);for(int i=0;i<c.width*c.width;++i)c.costs[i]*=f;c.count=c.count?std::max(1,int(std::round(c.count*f))):0;}
}
extern "C" void sbc_setup(int banks,int clock,double half){bank_cover::state=bank_cover::State{};auto& s=bank_cover::state;s.banks=banks;s.clock=clock;s.half=half;s.tested.assign(banks,0);s.updates.assign(banks,0);}
extern "C" void sbc_bank(int width,int regions,int* permutation,double* evidence,int count,const double* input,const double* output,double local_half){auto& s=bank_cover::state;s.covers.emplace_back(width,regions,permutation,evidence,count,true);s.inputs.push_back(input);s.outputs.push_back(output);s.local_half.push_back(local_half);}
extern "C" void sbc_stats(int* count,int* tested,int* updates){auto& s=bank_cover::state;for(int p=0;p<s.banks;++p){count[p]=s.covers[p].count;tested[p]=s.tested[p];updates[p]=s.updates[p];}}

namespace s_bridge {
struct Runtime {
 const SBank& bank;std::map<std::pair<int,int>,std::array<int,4>> cache;
 explicit Runtime(const SBank& b):bank(b){}
 std::array<int,4> reduce(int q,int budget){auto k=std::make_pair(q,budget);auto it=cache.find(k);if(it==cache.end()){auto p=agent_s::prepare(bank.nodes,bank.terms,bank.pairs,bank.ast,bank.roots,bank.pair_terms,bank.reduction_states,budget,bank.max_nodes,q);it=cache.emplace(k,std::array<int,4>{p.result[q],p.next[q],p.status[q],p.cost[q]}).first;}return it->second;}
};
template<int bits,bool puzzle,bool balanced,bool grid=false>class ObservationWorld {
 std::conditional_t<grid,SGrid2D<bits>,ZAdapter<bits,puzzle,balanced>> world;const int* mapping;
 int encode(int signal)const{if(!mapping)return signal;int result=0;for(int j=0;j<bits;++j)result=(result<<1)|((signal>>(bits-mapping[j]-1))&1);return result;}
 public:
 ObservationWorld(int start,int goal,const int* moves,const int* map):world(start,goal,moves),mapping(map){}
 int measurement()const{return encode(world.measurement());}
 int location()const{return world.location();}int actions_taken()const{return world.actions_taken();}bool done()const{return world.done();}bool success()const{return world.success();}
 auto interpret(const std::array<ZEmission<bits>,maximum_regions>& events,int regions,bool vote,bool explicit_modes){auto feedback=world.interpret(events,regions,vote,explicit_modes);if(feedback.observation>=0)feedback.observation=encode(feedback.observation);return feedback;}
};
void softmax(const double* row,int n,std::vector<double>& p){p.resize(n);double peak=*std::max_element(row,row+n);for(int i=0;i<n;++i)p[i]=std::exp(row[i]-peak);}
}
template<int bits,bool balanced,bool puzzle=false,bool grid=false>
int sb_run(int banks,const SBank* ps,const SBank& controller,int episodes,int limit,const int* tasks,const int* moves,const uint32_t* state,const double* routing,double rate,double output_rate,int input_rule,const int* observation_map,int* stats,SBTrace* trace){
 using namespace agent_s;using namespace s_bridge;
 Random rng(state);std::vector<Runtime> runtime;for(int p=0;p<banks;++p)runtime.emplace_back(ps[p]);Runtime bridge(controller);
 int total=controller.pairs;for(int p=0;p<banks;++p)total+=ps[p].pairs;
 int wins=0,actions=0,rounds=0,records=0,pooled=0,beta=0,failed_budget=0,failed_size=0,unmapped=0,tested=0,correct=0,internal=0;
 std::vector<double> prob;std::vector<std::vector<int>> active(banks),capacity(banks);InputLearning input;input.evidence_only=input_rule==1;std::vector<std::vector<Contributions>> delta;for(int p=0;p<banks;++p){input.add_table(ps[p].pairs,bits,ps[p].regions,ps[p].embedding);delta.emplace_back(ps[p].terms*bits);}input.add_table(controller.pairs,bits,controller.regions,controller.embedding);std::vector<std::vector<std::vector<int>>> lineage(banks);int bit_correct=0; expectation_cover::start(controller.pairs,controller.terms,controller.embedding,controller.expectations,controller.regions);
 auto activate=[&](int bankid,int r,int obs,std::vector<int>& origin){const auto& bank=bankid==banks?controller:ps[bankid];auto values=signal_bits<bits>(obs);prob.resize(bank.pairs);z_embedding(bank.pairs,bits,r,bank.regions,bank.embedding,values.data(),prob.data());int q=sample(prob,rng);origin=input.capture(bankid,r,obs,q,prob,rate);return q;};
 for(int episode=0;episode<episodes;++episode){
  ObservationWorld<bits,puzzle,balanced,grid> world(tasks[episode*2],tasks[episode*2+1],moves,observation_map);int obs=world.measurement();input.episode();
#ifdef SPLUS_RECORD_SENSOR
  empirical::recorder.begin(obs);
#endif

  for(int p=0;p<banks;++p){active[p].assign(ps[p].regions,-1);capacity[p].assign(ps[p].regions,0);lineage[p].assign(ps[p].regions,{});}
  std::vector<int> controller_credit;int current=-1,bridge_budget=controller.budget;
  std::vector<int> bridge_active(controller.regions,-1),bridge_capacity(controller.regions,controller.budget);std::vector<std::vector<int>> bridge_credit(controller.regions);
  if(controller.regions==1)current=activate(banks,0,obs,controller_credit);
  else for(int r=0;r<controller.regions;++r)bridge_active[r]=activate(banks,r,obs,bridge_credit[r]);
  for(int iteration=0;iteration<limit&&!world.done();++iteration){
   int first_record=records,pending=-1,bridge_term=-1,bridge_record=-1;ZEmission<bits> bridge_emission{};bridge_emission.pair=-1;int bridge_mode=-1;
   std::vector<ZEmission<bits>> bridge_events(controller.regions);for(auto& e:bridge_events)e.pair=-1;std::vector<int> bridge_terms(controller.regions,-1),bridge_records(controller.regions,-1);
   auto record=[&](SBTrace e){e.observation=-1;e.mismatches=-1;if(trace)trace[records]=e;++records;};
   if(current>=0){int q=current,before=bridge_budget;auto t=bridge.reduce(q,before);beta+=t[3];bridge_budget=before-t[3];current=t[1];int target=-1;
    if(t[2]){failed_budget+=t[2]==1;failed_size+=t[2]==2;unmapped+=t[2]==3;current=-1;bridge_budget=0;}
    else{double gate;z_probabilities(1,controller.gates+t[0],&gate);bridge_mode=rng.uniform()<gate?2:0;if(bridge_mode==2){softmax(routing+t[0]*total,total,prob);target=sample(prob,rng);++internal;int offset=0;
     for(int p=0;p<banks;++p){if(target>=offset&&target<offset+ps[p].pairs){int next=target-offset;if(active[p][0]==next){capacity[p][0]+=ps[p].budget;pool_credit(lineage[p][0],controller_credit);++pooled;}else{active[p][0]=next;capacity[p][0]=ps[p].budget;lineage[p][0]=controller_credit;}break;}offset+=ps[p].pairs;}
     if(target>=total-controller.pairs)pending=target-(total-controller.pairs);
    }else{bridge_term=t[0];bridge_emission.pair=q;z_probabilities(bits,controller.expectations+t[0]*bits,bridge_emission.probabilities.data());for(double v:bridge_emission.probabilities)bridge_emission.signal=(bridge_emission.signal<<1)|(rng.uniform()<v);}}
    bridge_record=records;record({episode,rounds,-1,0,q,t[0],t[1],t[2],bridge_emission.pair>=0?bridge_emission.signal:-1,bridge_mode,target,t[3],before,before-t[3],1,0,0});
   }
   if(controller.regions>1){
    std::vector<int> multiplicity(controller.regions,1);std::map<int,int> owners;
    for(int r=0;r<controller.regions;++r)if(bridge_active[r]>=0){auto it=owners.find(bridge_active[r]);if(it==owners.end())owners[bridge_active[r]]=r;else{int owner=it->second;bridge_capacity[owner]+=bridge_capacity[r];pool_credit(bridge_credit[owner],bridge_credit[r]);bridge_credit[r].clear();bridge_capacity[r]=0;bridge_active[r]=-1;++multiplicity[owner];++pooled;}}
    std::vector<std::pair<int,std::vector<int>>> arrivals;
    for(int r=0;r<controller.regions;++r){int q=bridge_active[r];if(q<0)continue;int before=bridge_capacity[r];auto t=bridge.reduce(q,before);beta+=t[3];bridge_active[r]=t[1];bridge_capacity[r]=t[1]>=0&&t[2]==0?before-t[3]:0;int target=-1,mode=-1;
     if(t[2]){failed_budget+=t[2]==1;failed_size+=t[2]==2;unmapped+=t[2]==3;}
     else{double gate;z_probabilities(1,controller.gates+t[0],&gate);mode=rng.uniform()<gate?2:0;if(mode==2){softmax(routing+t[0]*total,total,prob);target=sample(prob,rng);++internal;int offset=0;
      for(int p=0;p<banks;++p){if(target>=offset&&target<offset+ps[p].pairs){int next=target-offset;if(active[p][0]==next){capacity[p][0]+=ps[p].budget;pool_credit(lineage[p][0],bridge_credit[r]);++pooled;}else{active[p][0]=next;capacity[p][0]=ps[p].budget;lineage[p][0]=bridge_credit[r];}break;}offset+=ps[p].pairs;}
      if(target>=total-controller.pairs)arrivals.emplace_back(target-(total-controller.pairs),bridge_credit[r]);
      }else{auto& e=bridge_events[r];e.pair=q;bridge_terms[r]=t[0];z_probabilities(bits,controller.expectations+t[0]*bits,e.probabilities.data());for(double v:e.probabilities)e.signal=(e.signal<<1)|(rng.uniform()<v);}
     }
     bridge_records[r]=records;record({episode,rounds,-1,r,q,t[0],t[1],t[2],bridge_events[r].pair>=0?bridge_events[r].signal:-1,mode,target,t[3],before,before-t[3],multiplicity[r],0,0});
    }
    // Internal arrivals cannot replace a running chain. Equal junctions pool.
    for(const auto& arrival:arrivals){int slot=-1;for(int r=0;r<controller.regions;++r)if(bridge_active[r]==arrival.first){slot=r;break;}
     if(slot>=0){bridge_capacity[slot]+=controller.budget;pool_credit(bridge_credit[slot],arrival.second);++pooled;}
     else{for(int r=0;r<controller.regions;++r)if(bridge_active[r]<0){slot=r;break;}if(slot>=0){bridge_active[slot]=arrival.first;bridge_capacity[slot]=controller.budget;bridge_credit[slot]=arrival.second;}}
    }
   }
   std::array<ZEmission<bits>,maximum_regions> emitted{};for(auto& e:emitted)e.pair=-1;
   int slot=0;std::array<std::vector<int>,maximum_regions> emission_credit;std::array<int,maximum_regions> emission_term{};std::array<int,maximum_regions> emitted_record{};emitted_record.fill(-1);
   for(int p=0;p<banks;++p){const auto& bank=ps[p];std::map<int,int> owners;std::vector<int> multiplicity(bank.regions,1);
    for(int r=0;r<bank.regions;++r)if(active[p][r]>=0){auto it=owners.find(active[p][r]);if(it==owners.end())owners[active[p][r]]=r;else{int owner=it->second;capacity[p][owner]+=capacity[p][r];pool_credit(lineage[p][owner],lineage[p][r]);lineage[p][r].clear();capacity[p][r]=0;active[p][r]=-1;++multiplicity[owner];++pooled;}}
    for(int r=0;r<bank.regions;++r,++slot){int q=active[p][r];if(q<0)continue;int before=capacity[p][r];auto t=runtime[p].reduce(q,before);beta+=t[3];active[p][r]=t[1];capacity[p][r]=t[1]>=0&&t[2]==0?before-t[3]:0;
     SBTrace rec={episode,rounds,p,r,q,t[0],t[1],t[2],-1,-1,-1,t[3],before,before-t[3],multiplicity[r],0,0};
     if(t[2]){failed_budget+=t[2]==1;failed_size+=t[2]==2;unmapped+=t[2]==3;record(rec);continue;}
     auto& e=emitted[slot];e.pair=q;z_probabilities(bits,bank.expectations+t[0]*bits,e.probabilities.data());double gate;z_probabilities(1,bank.gates+t[0],&gate);e.chosen_action=rng.uniform()<gate;
     if(e.chosen_action){softmax(bank.motor+t[0]*9,9,prob);e.signal=action_base+sample(prob,rng);}else for(double v:e.probabilities)e.signal=(e.signal<<1)|(rng.uniform()<v);
     emission_credit[slot]=lineage[p][r];emission_term[slot]=t[0];rec.signal=e.signal;rec.mode=int(e.chosen_action);emitted_record[slot]=records;record(rec);
    }
   }
   auto feedback=world.interpret(emitted,slot,false,true);bool bridge_expects=bridge_emission.pair>=0;for(const auto& e:bridge_events)bridge_expects|=e.pair>=0;if(bridge_expects&&feedback.observation<0)feedback.observation=world.measurement();
#ifdef SPLUS_RECORD_SENSOR
   empirical::recorder.feedback(emitted,slot,feedback.observation);
#endif
   int offset_feedback=0;auto observed=signal_bits<bits>(feedback.observation<0?0:feedback.observation);
   for(int p=0;p<banks;++p)for(int r=0;r<ps[p].regions;++r,++offset_feedback)if(feedback.recipients[offset_feedback]){
    int c=emission_term[offset_feedback],mismatch=0;auto expected=signal_bits<bits>(emitted[offset_feedback].signal);double loss=0;
    for(int j=0;j<bits;++j){mismatch+=expected[j]!=observed[j];loss+=empirical_loss(ps[p].expectations[c*bits+j],observed[j]);if(output_rate)delta[p][c*bits+j].add(output_rate*(observed[j]-emitted[offset_feedback].probabilities[j]));}

    if(bank_cover::state.clock>=0){auto& cs=bank_cover::state;bank_cover::decay(p,cs.local_half[p]);cs.covers[p].observe(cs.outputs[p]+c*bits,observed.data());}++bank_cover::state.tested[p];
    ++tested;correct+=mismatch==0;bit_correct+=bits-mismatch;input.correct(emission_credit[offset_feedback],loss/bits,rate);
    if(trace){auto& rec=trace[emitted_record[offset_feedback]];rec.observation=feedback.observation;rec.mismatches=mismatch;}
   }
   if(bridge_emission.pair>=0){auto expected=signal_bits<bits>(bridge_emission.signal);int mismatch=0;for(int j=0;j<bits;++j)mismatch+=expected[j]!=observed[j];++tested;correct+=mismatch==0;bit_correct+=bits-mismatch;expectation_cover::observe(bridge_term,observed.data(),mismatch==0);if(trace){trace[bridge_record].observation=feedback.observation;trace[bridge_record].mismatches=mismatch;}}
   for(int r=0;r<controller.regions;++r)if(bridge_events[r].pair>=0){auto expected=signal_bits<bits>(bridge_events[r].signal);int mismatch=0;for(int j=0;j<bits;++j)mismatch+=expected[j]!=observed[j];++tested;correct+=mismatch==0;bit_correct+=bits-mismatch;expectation_cover::observe(bridge_terms[r],observed.data(),mismatch==0);if(trace){trace[bridge_records[r]].observation=feedback.observation;trace[bridge_records[r]].mismatches=mismatch;}}
   if(feedback.observation>=0&&!world.done()){
    obs=feedback.observation;int offset=0;
    for(int p=0;p<banks;++p){bool local=false;for(int r=0;r<ps[p].regions;++r)local|=feedback.recipients[offset+r];offset+=ps[p].regions;
     if(local)for(int r=0;r<ps[p].regions;++r)if(active[p][r]<0){active[p][r]=activate(p,r,obs,lineage[p][r]);capacity[p][r]=ps[p].budget;}
    }
    if(controller.regions==1&&current<0&&pending<0){current=activate(banks,0,obs,controller_credit);bridge_budget=controller.budget;}
    if(controller.regions>1)for(int r=0;r<controller.regions;++r)if(bridge_active[r]<0){bridge_active[r]=activate(banks,r,obs,bridge_credit[r]);bridge_capacity[r]=controller.budget;}
   }
   if(pending>=0)current=pending;
   bool any=false;for(const auto& bank:active)for(int q:bank)any|=q>=0;
   if(controller.regions==1&&current<0&&!any&&!world.done()){obs=world.measurement();current=activate(banks,0,obs,controller_credit);bridge_budget=controller.budget;}
   if(controller.regions>1&&!any&&!world.done()){bool bridge_any=false;for(int q:bridge_active)bridge_any|=q>=0;if(!bridge_any){obs=world.measurement();for(int r=0;r<controller.regions;++r){bridge_active[r]=activate(banks,r,obs,bridge_credit[r]);bridge_capacity[r]=controller.budget;}}}
   input.apply();expectation_cover::apply();
   if(bank_cover::state.clock>=0)for(int p=0;p<banks;++p){auto& cs=bank_cover::state;auto& cover=cs.covers[p];if(cover.pending){cover.solve();cover.materialize(ps[p].pairs,ps[p].terms,cs.inputs[p],cs.outputs[p],ps[p].embedding,ps[p].expectations);++cs.updates[p];}}
for(int p=0;p<banks;++p)for(size_t j=0;j<delta[p].size();++j)if(delta[p][j].count)ps[p].expectations[j]+=delta[p][j].sum();
   if(trace)for(int i=first_record;i<records;++i){trace[i].position=world.location();trace[i].actions=world.actions_taken();}
   ++rounds;
  }
  wins+=world.success();actions+=world.actions_taken();
 }

 int values[]={wins,rounds,actions,records,pooled,beta,failed_budget,failed_size,unmapped,tested,correct,internal,input.corrections,bit_correct};std::copy_n(values,14,stats);return 0;
}
extern "C" int sb_evaluate(int width,int balanced,int banks,const SBank* parents,const SBank* controller,int episodes,int limit,const int* tasks,const int* moves,const uint32_t* state,const double* routing,int environment,double rate,double output_rate,int input_rule,const int* observation_map,int* stats,SBTrace* trace){try{
 if(banks<2||banks>4)return 2;int regions=0;for(int p=0;p<banks;++p)regions+=parents[p].regions;if(regions>8)return 2;
 if(environment==2&&width==24)return sb_run<24,false,false,true>(banks,parents,*controller,episodes,limit,tasks,moves,state,routing,rate,output_rate,input_rule,observation_map,stats,trace);
 if(environment==1&&width==24)return sb_run<24,false,true>(banks,parents,*controller,episodes,limit,tasks,moves,state,routing,rate,output_rate,input_rule,observation_map,stats,trace);
 if(environment==1&&width==8)return sb_run<8,false,true>(banks,parents,*controller,episodes,limit,tasks,moves,state,routing,rate,output_rate,input_rule,observation_map,stats,trace);
 if(environment!=0)return 2;
 if(width==24&&balanced)return sb_run<24,true>(banks,parents,*controller,episodes,limit,tasks,moves,state,routing,rate,output_rate,input_rule,observation_map,stats,trace);
 if(width==24)return sb_run<24,false>(banks,parents,*controller,episodes,limit,tasks,moves,state,routing,rate,output_rate,input_rule,observation_map,stats,trace);
 if(width==8&&!balanced)return sb_run<8,false>(banks,parents,*controller,episodes,limit,tasks,moves,state,routing,rate,output_rate,input_rule,observation_map,stats,trace);
 return 2;
}catch(...){return 1;}}

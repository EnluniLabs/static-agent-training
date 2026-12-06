// Persistent native bridge session. Round body follows sb_run exactly.
#include "evaluate_agent_s_bridge.cpp"
using namespace agent_s;using namespace s_bridge;
class GridLive {
 public:
 int banks;const SBank* ps;const SBank& controller;const double* routing;Random rng;std::vector<Runtime> runtime;Runtime bridge;
 int total=0,wins=0,actions=0,rounds=0,records=0,pooled=0,beta=0,failed_budget=0,failed_size=0,unmapped=0,tested=0,correct=0,internal=0,bit_correct=0,total_records=0,goal_rounds=0;
 std::vector<double> prob;std::vector<std::vector<int>> active,capacity;InputLearning input;std::vector<std::vector<Contributions>> delta;std::vector<std::vector<std::vector<int>>> lineage;
 SGrid2D<24> world;std::vector<int> controller_credit;int current=-1,bridge_budget=0,obs=0;double rate;bool continuous;const double output_rate=0;static constexpr int bits=24;
 GridLive(int n,const SBank* parents,const SBank& core,const double* routes,const uint32_t* state,const int* moves,int start,int goal,double lr,bool unbounded):banks(n),ps(parents),controller(core),routing(routes),rng(state),bridge(core),active(n),capacity(n),world(start,goal,moves),rate(lr),continuous(unbounded){
  world.live_mode(continuous);
  total=controller.pairs;input.evidence_only=true;
  for(int p=0;p<banks;++p){runtime.emplace_back(ps[p]);total+=ps[p].pairs;input.add_table(ps[p].pairs,bits,ps[p].regions,ps[p].embedding);delta.emplace_back(ps[p].terms*bits);}
  input.add_table(controller.pairs,bits,1,controller.embedding);lineage.resize(banks);restart_chains();
 }
 int activate(int bankid,int r,int observation,std::vector<int>& origin){const auto& bank=bankid==banks?controller:ps[bankid];auto values=signal_bits<bits>(observation);prob.resize(bank.pairs);z_embedding(bank.pairs,bits,r,bank.regions,bank.embedding,values.data(),prob.data());int q=sample(prob,rng);origin=input.capture(bankid,r,observation,q,prob,rate);return q;}
 void restart_chains(){input.episode();for(int p=0;p<banks;++p){active[p].assign(ps[p].regions,-1);capacity[p].assign(ps[p].regions,0);lineage[p].assign(ps[p].regions,{});}controller_credit.clear();obs=world.measurement();current=activate(banks,0,obs,controller_credit);bridge_budget=controller.budget;goal_rounds=0;}
 void set_goal(int goal){world.live_goal(goal);goal_rounds=0;}
 int step(SBTrace* trace){
  if(world.done()||(!continuous&&goal_rounds>=64))return 0;
  int episode=0;
   records=0;int first_record=0,pending=-1;
   auto record=[&](SBTrace e){e.observation=-1;e.mismatches=-1;if(trace)trace[records]=e;++records;};
   if(current>=0){int q=current,before=bridge_budget;auto t=bridge.reduce(q,before);beta+=t[3];bridge_budget=before-t[3];current=t[1];int target=-1;
    if(t[2]){failed_budget+=t[2]==1;failed_size+=t[2]==2;unmapped+=t[2]==3;current=-1;bridge_budget=0;}
    else{softmax(routing+t[0]*total,total,prob);target=sample(prob,rng);++internal;int offset=0;
     for(int p=0;p<banks;++p){if(target>=offset&&target<offset+ps[p].pairs){int next=target-offset;if(active[p][0]==next){capacity[p][0]+=ps[p].budget;pool_credit(lineage[p][0],controller_credit);++pooled;}else{active[p][0]=next;capacity[p][0]=ps[p].budget;lineage[p][0]=controller_credit;}break;}offset+=ps[p].pairs;}
     if(target>=total-controller.pairs)pending=target-(total-controller.pairs);
    }
    record({episode,rounds,-1,0,q,t[0],t[1],t[2],-1,-1,target,t[3],before,before-t[3],1,0,0});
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
   auto feedback=world.interpret(emitted,slot,false,true);
   int offset_feedback=0;auto observed=signal_bits<bits>(feedback.observation<0?0:feedback.observation);
   for(int p=0;p<banks;++p)for(int r=0;r<ps[p].regions;++r,++offset_feedback)if(feedback.recipients[offset_feedback]){
    int c=emission_term[offset_feedback],mismatch=0;auto expected=signal_bits<bits>(emitted[offset_feedback].signal);double loss=0;
    for(int j=0;j<bits;++j){mismatch+=expected[j]!=observed[j];loss+=empirical_loss(ps[p].expectations[c*bits+j],observed[j]);if(output_rate)delta[p][c*bits+j].add(output_rate*(observed[j]-emitted[offset_feedback].probabilities[j]));}
    ++tested;correct+=mismatch==0;bit_correct+=bits-mismatch;input.correct(emission_credit[offset_feedback],loss/bits,rate);
    if(trace){auto& rec=trace[emitted_record[offset_feedback]];rec.observation=feedback.observation;rec.mismatches=mismatch;}
   }
   if(feedback.observation>=0&&!world.done()){
    obs=feedback.observation;int offset=0;
    for(int p=0;p<banks;++p){bool local=false;for(int r=0;r<ps[p].regions;++r)local|=feedback.recipients[offset+r];offset+=ps[p].regions;
     if(local)for(int r=0;r<ps[p].regions;++r)if(active[p][r]<0){active[p][r]=activate(p,r,obs,lineage[p][r]);capacity[p][r]=ps[p].budget;}
    }
    if(current<0&&pending<0){current=activate(banks,0,obs,controller_credit);bridge_budget=controller.budget;}
   }
   if(pending>=0)current=pending;
   bool any=false;for(const auto& bank:active)for(int q:bank)any|=q>=0;
   if(current<0&&!any&&!world.done()){obs=world.measurement();current=activate(banks,0,obs,controller_credit);bridge_budget=controller.budget;}
   input.apply();for(int p=0;p<banks;++p)for(size_t j=0;j<delta[p].size();++j)if(delta[p][j].count)ps[p].expectations[j]+=delta[p][j].sum();
   if(trace)for(int i=first_record;i<records;++i){trace[i].position=world.location();trace[i].actions=world.actions_taken();}
   ++rounds;
  ++goal_rounds;total_records+=records;
  if(rounds%128==0){
   std::set<int> used(controller_credit.begin(),controller_credit.end());for(auto& bank:lineage)for(auto& chain:bank)used.insert(chain.begin(),chain.end());
   std::vector<int> remap(input.origins.size(),-1);std::vector<InputLearning::Origin> compact;
   for(int id:used){remap.at(id)=int(compact.size());compact.push_back(std::move(input.origins.at(id)));}
   auto fix=[&](std::vector<int>& ids){for(int& id:ids)id=remap.at(id);};fix(controller_credit);for(auto& bank:lineage)for(auto& chain:bank)fix(chain);input.origins=std::move(compact);
  }
  return records;
 }
 void state(int* out){int a[]={world.location(),world.actions_taken(),int(world.done()),int(world.success()),rounds,goal_rounds,beta,pooled,tested,correct,input.corrections,internal,total_records,failed_budget,failed_size};std::copy_n(a,15,out);}
};
extern "C" void* sgl_create(int banks,const SBank* parents,const SBank* controller,const double* routing,const uint32_t* rng,const int* moves,int start,int goal,double rate,int continuous){try{if(banks<2||banks>4||start<0||start>=49||goal< -1||goal>=49||!std::isfinite(rate)||rate<0)return nullptr;int regions=0;for(int p=0;p<banks;++p)regions+=parents[p].regions;if(regions>8)return nullptr;return new GridLive(banks,parents,*controller,routing,rng,moves,start,goal,rate,continuous!=0);}catch(...){return nullptr;}}
extern "C" int sgl_step(void* p,SBTrace* trace){try{return static_cast<GridLive*>(p)->step(trace);}catch(...){return -1;}}
extern "C" int sgl_goal(void* p,int goal){if(goal< -1||goal>=49)return 1;static_cast<GridLive*>(p)->set_goal(goal);return 0;}
extern "C" int sgl_position(void* p,int start){if(start<0||start>=49)return 1;auto* s=static_cast<GridLive*>(p);s->world.live_position(start);s->restart_chains();return 0;}
extern "C" void sgl_state(void* p,int* out){static_cast<GridLive*>(p)->state(out);}
extern "C" void sgl_destroy(void* p){delete static_cast<GridLive*>(p);}

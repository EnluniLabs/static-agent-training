#include <jni.h>
#include <sstream>
#include "evaluate_agent_s_plus.cpp"
#include "champion.hpp"

namespace {
using agent_s::prepare;
using agent_s_plus::Cover;
constexpr int sensor_width=24, slots=regions*4;

struct Session {
 SGrid2D<sensor_width,slots> world{24,-1,motors};
 std::vector<double> evidence{std::begin(initial_evidence),std::end(initial_evidence)};
 std::vector<double> embedding=std::vector<double>(pairs*(sensor_width+1));
 std::vector<double> expectations=std::vector<double>(terms*sensor_width);
 std::vector<double> probabilities=std::vector<double>(pairs);
 std::array<int,sensor_width> permutation{};
 std::array<int,slots> active{},budget{};
 std::map<std::pair<int,int>,std::array<int,4>> plans;
 Random rng{random_state};
 int goal=-1, rounds=0, goal_rounds=0, actions=0, tests=0, updates=0, pooled=0;
 bool running=true;
 double speed=2;
 Cover cover{sensor_width,regions,permutation.data(),evidence.data(),initial_count,true};

 Session(){
  std::copy_n(initial_permutation,sensor_width,permutation.begin());
  world.live_mode(true);
  materialize();
  activate_all();
 }
 void materialize(){
  cover.materialize(pairs,terms,input_rows,output_rows,embedding.data(),expectations.data());
 }
 int activate(int region,const std::array<double,sensor_width>& obs){
  z_embedding(pairs,sensor_width,region,regions,embedding.data(),obs.data(),probabilities.data());
  return agent_s::sample(probabilities,rng);
 }
 void activate_all(){
  active.fill(-1);
  budget.fill(0);
  auto obs=signal_bits<sensor_width>(world.measurement());
  for(int region=0;region<regions;++region){
   active[region]=activate(region,obs);
   budget[region]=reduction_budget;
  }
 }
 void set_goal(int cell){
  if(cell<-1||cell>=49)return;
  goal=cell;
  goal_rounds=0;
  world.live_goal(cell);
 }
 void set_position(int cell){
  if(cell<0||cell>=49)return;
  world.live_position(cell);
  goal_rounds=0;
  activate_all();
 }
 void tick(){
  if(world.done())return;
  for(int i=0;i<slots;++i){
   if(active[i]<0)continue;
   for(int j=0;j<i;++j)if(active[i]==active[j]){
    budget[j]+=budget[i];
    budget[i]=0;
    active[i]=-1;
    ++pooled;
    break;
   }
  }
  std::array<ZEmission<sensor_width>,slots> emitted{};
  std::array<int,slots> results{};
  bool any=false;
  for(int i=0;i<slots;++i){
   emitted[i].pair=-1;
   int q=active[i];
   if(q<0)continue;
   any=true;
   auto key=std::make_pair(q,budget[i]);
   auto it=plans.find(key);
   if(it==plans.end()){
    auto p=prepare(nodes,terms,pairs,ast,roots,pair_terms,reduction_states,budget[i],max_nodes,q);
    it=plans.emplace(key,std::array<int,4>{p.result[q],p.next[q],p.status[q],p.cost[q]}).first;
   }
   auto [result,next,status,cost]=it->second;
   active[i]=next;
   budget[i]=next>=0&&status==0?budget[i]-cost:0;
   if(status)continue;
   results[i]=result;
   auto& event=emitted[i];
   event.pair=q;
   double gate;
   z_probabilities(1,mode_rows+result,&gate);
   event.chosen_action=rng.uniform()<gate;
   if(event.chosen_action){
    std::vector<double> weights(9);
    const double* row=action_rows+9*result;
    double peak=*std::max_element(row,row+9);
    for(int a=0;a<9;++a)weights[a]=std::exp(row[a]-peak);
    event.signal=0x70+agent_s::sample(weights,rng);
   }else{
    z_probabilities(sensor_width,expectations.data()+sensor_width*result,event.probabilities.data());
    for(double p:event.probabilities)event.signal=(event.signal<<1)|(rng.uniform()<p);
   }
  }
  ++rounds;
  ++goal_rounds;
  if(!any){activate_all();return;}
  int before=world.actions_taken();
  auto feedback=world.interpret(emitted,slots,false,true);
  actions+=world.actions_taken()-before;
  if(feedback.observation<0)return;
  auto obs=signal_bits<sensor_width>(feedback.observation);
  for(int i=0;i<slots;++i)if(feedback.recipients[i]){
   ++tests;
   constexpr double half_life=10000.;
   double decay=std::exp2(-1./half_life);
   for(double& v:evidence)v*=decay;
   if(cover.count)cover.count=std::max(1,int(std::round(cover.count*decay)));
   cover.observe(output_rows+sensor_width*results[i],obs.data());
  }
  if(!world.done())for(int region=0;region<regions;++region){
   for(int i=region;i<slots;i+=regions)if(active[i]<0){
    active[i]=activate(region,obs);
    budget[i]=reduction_budget;
    break;
   }
  }
  if(cover.pending){
   cover.solve();
   materialize();
   ++updates;
  }
 }
 std::string state()const{
  int p=world.location();
  std::ostringstream s;
  s<<"{\"position\":"<<p<<",\"point\":["<<p%7-3<<','<<p/7-3<<"],\"goal\":";
  if(goal<0)s<<"null,\"goal_point\":null";
  else s<<goal<<",\"goal_point\":["<<goal%7-3<<','<<goal/7-3<<']';
  s<<",\"running\":"<<(running?"true":"false")<<",\"success\":"<<(world.success()?"true":"false")
   <<",\"speed\":"<<speed<<",\"generation\":"<<generation<<",\"pairs\":"<<pairs
   <<",\"actions\":"<<actions<<",\"goal_rounds\":"<<goal_rounds
   <<",\"expectations\":"<<tests<<",\"input_corrections\":"<<updates
   <<",\"internal_routes\":"<<pooled<<",\"events\":[]}";
  return s.str();
 }
};
std::unique_ptr<Session> session;
}

extern "C" JNIEXPORT jstring JNICALL Java_org_enlunilabs_littlesplus_Playground_command(
 JNIEnv* env,jobject,jstring command,jdouble value){
 try{
  const char* raw=env->GetStringUTFChars(command,nullptr);
  if(!raw)return nullptr;
  std::string op(raw);
  env->ReleaseStringUTFChars(command,raw);
  if(!session||op=="reload")session=std::make_unique<Session>();
  if(op=="goal")session->set_goal(int(value));
  if(op=="remove-goal")session->set_goal(-1);
  if(op=="position")session->set_position(int(value));
  if(op=="retry"){session->set_position(24);session->running=true;}
  if(op=="play")session->running=value!=0;
  if(op=="speed")session->speed=std::clamp(double(value),1.,20.);
  if(op=="tick"&&session->running)session->tick();
  if(op=="step"){session->running=false;session->tick();}
  return env->NewStringUTF(session->state().c_str());
 }catch(const std::exception& e){
  auto cls=env->FindClass("java/lang/IllegalStateException");
  env->ThrowNew(cls,e.what());
  return nullptr;
 }
}

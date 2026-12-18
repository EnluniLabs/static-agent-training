// Endogenous goals on the existing 7x7 grid.
#include <numeric>
#include "evaluate_agent_s_plus.cpp"

namespace buddy {
constexpr int width=24, slots=16, regions=4;

struct Bank {
 int pairs,terms,budget;
 const int* plan; // Result, successor, status and logical cost for each pair.
 const double *embedding,*expectations,*mode,*motor;
};

struct FoodWorld {
 Random rng;
 int position, energy, capacity, consumed=0, actions=0;
 std::array<int,49> food{};
 FoodWorld(const uint32_t* state,int initial_energy,int max_energy,int count)
     :rng(state),position(int(rng.uniform()*49)),energy(initial_energy),capacity(max_energy){
  for(int i=0;i<count;++i)spawn();
 }
 void spawn(){
  std::array<int,49> free{};
  int n=0;
  for(int i=0;i<49;++i)if(i!=position&&!food[i])free[n++]=i;
  if(n)food[free[int(rng.uniform()*n)]]=8+4*int(rng.uniform()*6);
 }
 int sense_food()const{
  const int dx[]={0,-1,1,0,0},dy[]={0,0,0,-1,1};
  int bits=std::clamp(energy*15/capacity,0,15);
  for(int i=0;i<5;++i){
   int x=position%7+dx[i],y=position/7+dy[i];
   int value=(x<0||x>=7||y<0||y>=7)?15:food[y*7+x]/4-1;
   bits=(bits<<4)|std::max(0,value);
  }
  return bits;
 }
 void move(int code){
  int x=std::clamp(position%7+code/3-1,0,6);
  int y=std::clamp(position/7+code%3-1,0,6);
  position=y*7+x;
  ++actions;
  if(food[position]){
   energy=std::min(capacity,energy+food[position]);
   food[position]=0;
   ++consumed;
   spawn();
  }
 }
};

int decode_component(int v){
 int magnitude=(v&31)|((v&64)>>1);
 int sign=v&160;
 if(v==0)return 0;
 if(magnitude<1||magnitude>6||(sign!=32&&sign!=128))return 99;
 return sign==32?-magnitude:magnitude;
}
int encode_component(int v){return v<0?32-v:v>0?128+v:0;}

struct Desired {
 int code=0,target=-1;
 void set(int signal,int position){
  code=signal;
  int x=position%7+decode_component(signal>>8);
  int y=position/7+decode_component(signal&255);
  target=x>=0&&x<7&&y>=0&&y<7?y*7+x:-1;
 }
 int observation(int position)const{
  int x=position%7,y=position/7;
  int goal=target<0?code:(encode_component(target%7-x)<<8)|encode_component(target/7-y);
  int neighbors=0;
  const int dx[]={-1,1,0,0},dy[]={0,0,-1,1};
  for(int i=0;i<4;++i){
   int xx=x+dx[i],yy=y+dy[i];
   int value=(xx<0||xx>=7||yy<0||yy>=7)?2:int(yy*7+xx==target);
   neighbors=(neighbors<<2)|value;
  }
  return (goal<<8)|neighbors;
 }
};

int activate(const Bank& bank,const double* weights,int region,int regions_count,
             int observation,Random& rng,std::vector<double>& probabilities){
 auto bits=signal_bits<width>(observation);
 z_embedding(bank.pairs,width,region,regions_count,weights,bits.data(),probabilities.data());
 return agent_s::sample(probabilities,rng);
}

struct Event {
 int tick,position,energy,food_eaten,goal_signal,goal_target,food_sensor,overlay_result,actions,goal_draw;
};

void lifetime(const Bank& nav,const Bank* overlay,const double* goal_actions,const int* moves,
              const uint32_t* world_seed,const uint32_t* policy_seed,int maximum,int initial_energy,
              int capacity,int foods,const int* original_map,const double* original_evidence,
              int evidence_count,int* totals,Event* trace){
 FoodWorld world(world_seed,initial_energy,capacity,foods);
 Random rng(policy_seed);
 Desired desired;
 std::array<int,width> map{};
 std::copy_n(original_map,width,map.begin());
 std::vector<double> evidence(original_evidence,original_evidence+width*width);
 std::vector<double> input(nav.pairs*(width+1)),output(nav.terms*width),prob(nav.pairs);
 agent_s_plus::Cover cover(width,regions,map.data(),evidence.data(),evidence_count,true);
 cover.materialize(nav.pairs,nav.terms,nav.embedding,nav.expectations,input.data(),output.data());
 std::array<int,slots> active{},budget{};
 active.fill(-1);
 int total_ticks=0,updates=0,draws=0,arrivals=0;
 std::array<int,slots> extra_active{},extra_budget{};
 extra_active.fill(-1);
 std::array<int,width> extra_map{};
 std::iota(extra_map.begin(),extra_map.end(),0);
 std::array<double,width*width> extra_evidence{};
 agent_s_plus::Cover extra_cover(width,regions,extra_map.data(),extra_evidence.data(),0,true);
 std::vector<double> extra_input(overlay?overlay->pairs*(width+1):0);
 std::vector<double> extra_output(overlay?overlay->terms*width:0);
 std::vector<double> overlay_prob(overlay?overlay->pairs:0);
 if(overlay)extra_cover.materialize(overlay->pairs,overlay->terms,overlay->embedding,
                                    overlay->expectations,extra_input.data(),extra_output.data());
 const double decay=std::exp2(-1./10000.);
 for(int tick=0;tick<maximum&&world.energy>0;++tick){
  int food_sensor=world.sense_food();
  int context=-1;
  desired=Desired{};
  std::array<int,49> votes{};
  auto energy_signal=[&](){
   return int((int64_t(world.energy)*0xffffff)/world.capacity);
  };
  auto launch=[&](const Bank& bank,const double* weights,int signal,auto& chains,
                  auto& budgets,std::vector<double>& probabilities){
   for(int region=0;region<regions;++region){
    for(int slot=region;slot<slots;slot+=regions)if(chains[slot]<0){
     chains[slot]=activate(bank,weights,region,regions,signal,rng,probabilities);
     budgets[slot]=bank.budget;
     break;
    }
   }
  };
  if(overlay)
   launch(*overlay,extra_input.data(),energy_signal(),extra_active,extra_budget,overlay_prob);
  std::array<int,2*slots> motors{},expected{};
  motors.fill(-1);
  expected.fill(-1);
  auto advance=[&](const Bank& bank,auto& chains,auto& budgets,int offset){
   for(int i=0;i<slots;++i)if(chains[i]>=0){
    for(int j=0;j<i;++j)if(chains[i]==chains[j]){
     budgets[j]+=budgets[i];chains[i]=-1;budgets[i]=0;++arrivals;break;
    }
   }
   for(int slot=0;slot<slots;++slot){
    if(chains[slot]<0)continue;
    const int* p=bank.plan+chains[slot]*4;
    if(p[2]||budgets[slot]<p[3]){chains[slot]=-1;continue;}
    const int result=p[0];
    if(offset&&context<0)context=result;
    chains[slot]=p[1];budgets[slot]-=p[3];
    double gate;
    z_probabilities(1,bank.mode+result,&gate);
    if(rng.uniform()<gate){
     if(offset){
      const double* row=goal_actions+49*result;
      const double peak=*std::max_element(row,row+49);
      std::vector<double> weights(49);
      for(int i=0;i<49;++i)weights[i]=std::exp(row[i]-peak);
      ++votes[agent_s::sample(weights,rng)];
     }else{
      std::vector<double> weights(9);
      const double* row=bank.motor+9*result;
      const double peak=*std::max_element(row,row+9);
      for(int i=0;i<9;++i)weights[i]=std::exp(row[i]-peak);
      motors[slot]=moves[agent_s::sample(weights,rng)];
     }
    }else{
     // Covering uses the generating logits and actual measured feedback.
     for(int bit=0;bit<width;++bit)rng.uniform();
     expected[offset+slot]=result;
    }
   }
  };
  if(overlay)advance(*overlay,extra_active,extra_budget,slots);
  int winner=-1,best=0;
  for(int cell=0;cell<49;++cell){
   if(votes[cell]>best){best=votes[cell];winner=cell;}
   else if(votes[cell]==best)winner=-1;
  }
  const bool draw=winner>=0;
  if(draw){
   const int dx=winner%7-world.position%7,dy=winner/7-world.position/7;
   desired.set((encode_component(dx)<<8)|encode_component(dy),world.position);
   ++draws;
  }
  const int observation=desired.observation(world.position);
  auto external_activation=[&](int signal){
   launch(nav,input.data(),signal,active,budget,prob);
   if(overlay)launch(*overlay,extra_input.data(),signal,extra_active,extra_budget,overlay_prob);
  };
  if(draw||std::all_of(active.begin(),active.end(),[](int pair){return pair<0;}))
   external_activation(observation);
  advance(nav,active,budget,0);
  const int total_slots=slots;
  bool acted=false;
  for(int k=0;k<total_slots&&world.energy>0;++k){
   int slot=(tick+k)%total_slots;
   if(motors[slot]<0)continue;
   --world.energy;
   world.move(motors[slot]);
   acted=true;
  }
  if(!acted)--world.energy;
  const bool nav_feedback=std::any_of(expected.begin(),expected.begin()+slots,[](int p){return p>=0;});
  const bool goal_feedback=std::any_of(expected.begin()+slots,expected.end(),[](int p){return p>=0;});
  const bool feedback=nav_feedback||goal_feedback;
  if(feedback&&world.energy>0){
   auto correct=[&](const Bank& bank,agent_s_plus::Cover& mapping,auto& counts,
                    auto& inputs,auto& outputs,auto& chains,auto& budgets,
                    std::vector<double>& probabilities,int offset,int signal){
    auto observation_bits=signal_bits<width>(signal);
    for(int slot=offset;slot<offset+slots;++slot)if(expected[slot]>=0){
     for(double& value:counts)value*=decay;
     if(mapping.count)mapping.count=std::max(1,int(std::round(mapping.count*decay)));
     mapping.observe(bank.expectations+width*expected[slot],observation_bits.data());
    }

    if(mapping.pending){
     mapping.solve();
     mapping.materialize(bank.pairs,bank.terms,bank.embedding,bank.expectations,
                         inputs.data(),outputs.data());
     ++updates;
    }
   };
   if(nav_feedback){
    int observed=desired.observation(world.position);
    external_activation(observed);
    external_activation(world.sense_food());
    correct(nav,cover,evidence,input,output,active,budget,prob,0,observed);
   }
   if(goal_feedback)correct(*overlay,extra_cover,extra_evidence,extra_input,extra_output,
                            extra_active,extra_budget,overlay_prob,slots,energy_signal());
  }
  ++total_ticks;
  if(trace)trace[tick]={tick+1,world.position,world.energy,world.consumed,(draw?desired.code:-1),
                        desired.target,food_sensor,context,world.actions,int(draw)};
 }
 totals[0]=total_ticks;totals[1]=world.consumed;totals[2]=world.energy;
 totals[3]=draws;totals[4]=updates;totals[5]=world.actions;totals[6]=arrivals;
 std::copy(map.begin(),map.end(),totals+7);
}
}

extern "C" int splus_buddy_lifetime(const buddy::Bank* nav,const buddy::Bank* overlay,
 const double* goal_actions,const int* moves,const uint32_t* world_seed,const uint32_t* policy_seed,
 int maximum,int initial_energy,int capacity,int foods,const int* original_map,
 const double* original_evidence,int evidence_count,int* totals,buddy::Event* trace){
 try{
  buddy::lifetime(*nav,overlay,goal_actions,moves,world_seed,policy_seed,maximum,initial_energy,
                  capacity,foods,original_map,original_evidence,evidence_count,totals,trace);
  return 0;
 }catch(...){return 1;}
}

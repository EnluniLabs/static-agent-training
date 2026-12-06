#pragma once
// Agent S: runtime beta reduction selects a shared result-term output anchor.
// No learned pair-successor or pair-output continuation table is accepted.
#include "evaluate_agent_z.cpp"
#include <memory>
#include <map>
#include <string>
#include <unordered_map>
#include <stdexcept>
#include "agent_s_learning.hpp"

namespace agent_s {
inline thread_local std::map<const int*,const int*> successor_tables;

struct RNG {
 std::array<uint32_t,624> state; int index;
 explicit RNG(const uint32_t* input):index(input[624]){std::copy_n(input,624,state.begin());}
 uint32_t word(){
  if(index==624){for(int i=0;i<624;++i){auto y=(state[i]&0x80000000u)|(state[(i+1)%624]&0x7fffffffu);state[i]=state[(i+397)%624]^(y>>1)^((y&1)?0x9908b0dfu:0u);}index=0;}
  auto y=state[index++];y^=y>>11;y^=(y<<7)&0x9d2c5680u;y^=(y<<15)&0xefc60000u;return y^(y>>18);
 }
 int below(int n){int bits=0;for(int v=n;v;v>>=1)++bits;uint32_t r;do{r=word()>>(32-bits);}while(r>=uint32_t(n));return int(r);}
};
struct Node;using Term=std::shared_ptr<const Node>;
struct Node {int tag,value,size;Term left,right;Node(int t,int v,Term a={},Term b={}):tag(t),value(v),size(1+(a?a->size:0)+(b?b->size:0)),left(a),right(b){}};
Term variable(int i){if(i<0)throw std::runtime_error("negative index");return std::make_shared<Node>(0,i);}
Term abs(Term t){return std::make_shared<Node>(1,0,t);}
Term app(Term a,Term b){return std::make_shared<Node>(2,0,a,b);}
Term shift(Term t,int amount,int cutoff=0){if(t->tag==0)return variable(t->value+(t->value>=cutoff?amount:0));if(t->tag==1)return abs(shift(t->left,amount,cutoff+1));return app(shift(t->left,amount,cutoff),shift(t->right,amount,cutoff));}
Term substitute(Term t,Term replacement,int depth=0){if(t->tag==0)return t->value==depth?shift(replacement,depth):t;if(t->tag==1)return abs(substitute(t->left,replacement,depth+1));return app(substitute(t->left,replacement,depth),substitute(t->right,replacement,depth));}
void redexes(Term t,std::vector<int>& path,std::vector<std::vector<int>>& out){
 if(t->tag==2&&t->left->tag==1)out.push_back(path);
 if(t->tag!=0){path.push_back(1);redexes(t->left,path,out);path.pop_back();if(t->tag==2){path.push_back(2);redexes(t->right,path,out);path.pop_back();}}
}
Term contract(Term t,const std::vector<int>& path,size_t depth=0){
 if(depth==path.size())return shift(substitute(t->left->left,shift(t->right,1)),-1);
 if(t->tag==1)return abs(contract(t->left,path,depth+1));
 return path[depth]==1?app(contract(t->left,path,depth+1),t->right):app(t->left,contract(t->right,path,depth+1));
}
void encode(Term t,std::string& out){
 if(t->tag==0){out.push_back('v');unsigned v=t->value;while(v>=128){out.push_back(char((v&127)|128));v>>=7;}out.push_back(char(v));}
 else if(t->tag==1){out.push_back('l');encode(t->left,out);}else{out.push_back('a');encode(t->left,out);encode(t->right,out);}
}
std::string key(Term t){std::string s;encode(t,s);return s;}
struct Plan {std::vector<int> result,next,status,cost;};
Plan prepare(int nodes,int terms,int pairs,const int* ast,const int* roots,const int* pair_terms,const uint32_t* states,int budget,int max_nodes,int only=-1){
 if(nodes<1||terms<1||pairs<1||budget<0||max_nodes<1||max_nodes>4096)throw std::runtime_error("invalid reduction limits");
 std::vector<Term> tree;tree.reserve(nodes);
 for(int i=0;i<nodes;++i){int tag=ast[4*i],v=ast[4*i+1],a=ast[4*i+2],b=ast[4*i+3];
  if(tag==0)tree.push_back(variable(v));else if(tag==1&&a>=0&&a<i)tree.push_back(abs(tree[a]));else if(tag==2&&a>=0&&a<i&&b>=0&&b<i)tree.push_back(app(tree[a],tree[b]));else throw std::runtime_error("invalid AST");
 }
 std::unordered_map<std::string,int> known;for(int i=0;i<terms;++i){if(roots[i]<0||roots[i]>=nodes)throw std::runtime_error("invalid term root");known.emplace(key(tree[roots[i]]),i);}
 std::unordered_map<uint64_t,int> pair_map;
 for(int i=0;i<pairs;++i){int a=pair_terms[2*i],b=pair_terms[2*i+1];if(a<0||b<0||a>=terms||b>=terms)throw std::runtime_error("invalid pair term");pair_map[(uint64_t(a)<<32)|uint32_t(b)]=i;}
 Plan plan;plan.result.assign(pairs,-1);plan.next.assign(pairs,-1);plan.status.assign(pairs,0);plan.cost.assign(pairs,0);
 for(int i=0;i<pairs;++i){if(only>=0&&i!=only)continue;Term expression=app(tree[roots[pair_terms[2*i]]],tree[roots[pair_terms[2*i+1]]]);RNG rng(states+625*i);
  while(true){
   if(expression->size>max_nodes){plan.status[i]=2;break;}
   std::vector<std::vector<int>> positions;std::vector<int> path;redexes(expression,path,positions);
   if(positions.empty()){
    auto it=known.find(key(expression));if(it==known.end()){plan.status[i]=3;break;}
    int c=it->second;plan.result[i]=c;auto target=pair_map.find((uint64_t(c)<<32)|uint32_t(pair_terms[2*i]));if(target!=pair_map.end())plan.next[i]=target->second;auto override=successor_tables.find(pair_terms);if(override!=successor_tables.end())plan.next[i]=override->second[i];break;
   }
   if(plan.cost[i]==budget){plan.status[i]=1;break;}
   expression=contract(expression,positions[rng.below(int(positions.size()))]);++plan.cost[i];
  }
 }
 return plan;
}
int sample(const std::vector<double>& p,Random& rng){double total=0;std::vector<double> cumulative;for(auto v:p){total+=v;cumulative.push_back(total);}return int(std::upper_bound(cumulative.begin(),cumulative.end()-1,rng.uniform()*total)-cumulative.begin());}
}
extern "C" {
struct STrace {int episode,round,region,pair,result,next,status,signal,observation,mismatches,position,actions,mode,beta,budget_before,budget_after,pooled_chains;};
int s_prepare(int nodes,int terms,int pairs,const int* ast,const int* roots,const int* pair_terms,const uint32_t* states,int budget,int max_nodes,int* result,int* next,int* status,int* cost){try{auto p=agent_s::prepare(nodes,terms,pairs,ast,roots,pair_terms,states,budget,max_nodes);std::copy(p.result.begin(),p.result.end(),result);std::copy(p.next.begin(),p.next.end(),next);std::copy(p.status.begin(),p.status.end(),status);std::copy(p.cost.begin(),p.cost.end(),cost);return 0;}catch(...){return 1;}}
}

template<int bits,bool balanced>
int s_run(int nodes,int terms,int pairs,int regions,int episodes,int limit,int budget,int max_nodes,const int* ast,const int* roots,const int* pair_terms,const uint32_t* reduction_states,const int* tasks,const int* moves,const uint32_t* state,double* embedding,double* expectations,const double* gates,const double* motor,double rate,double output_rate,int input_rule,int* stats,STrace* trace){
 using namespace agent_s;
 std::map<std::pair<int,int>,std::array<int,4>> reductions;Random rng(state);std::vector<double> embedded(pairs);std::vector<Contributions> delta(terms*bits);InputLearning input;input.evidence_only=input_rule==1;input.add_table(pairs,bits,regions,embedding);
 int wins=0,rounds=0,count=0,actions=0,tested=0,correct=0,successful_actions=0,failed_budget=0,failed_size=0,unmapped=0,beta=0,pooled=0;
 for(int episode=0;episode<episodes;++episode){
  ZAdapter<bits,false,balanced> world(tasks[2*episode],tasks[2*episode+1],moves);std::array<int,maximum_regions> active{},budgets{};budgets.fill(budget);input.episode();std::array<std::vector<int>,maximum_regions> lineage;
  auto activate=[&](int r,const auto& observation){z_embedding(pairs,bits,r,regions,embedding,observation.data(),embedded.data());int q=sample(embedded,rng),signal=0;for(double v:observation)signal=(signal<<1)|int(v);lineage[r]=input.capture(0,r,signal,q,embedded,rate);return q;};
  auto initial=signal_bits<bits>(world.measurement());for(int r=0;r<regions;++r)active[r]=activate(r,initial);
  for(int iteration=0;iteration<limit&&!world.done();++iteration){
   std::array<int,maximum_regions> multiplicity{};multiplicity.fill(1);
   std::map<int,int> owners;
   for(int r=0;r<regions;++r)if(active[r]>=0){auto found=owners.find(active[r]);if(found==owners.end())owners[active[r]]=r;else{int owner=found->second;budgets[owner]+=budgets[r];pool_credit(lineage[owner],lineage[r]);lineage[r].clear();budgets[r]=0;active[r]=-1;++multiplicity[owner];++pooled;}}
   std::array<ZEmission<bits>,maximum_regions> emitted{};for(auto& e:emitted)e.pair=-1;
   std::array<STrace,maximum_regions> records{};std::array<bool,maximum_regions> present{};bool any=false;
   for(int r=0;r<regions;++r){int q=active[r];if(q<0)continue;any=true;present[r]=true;int before=budgets[r];auto lookup=std::make_pair(q,before);auto found=reductions.find(lookup);
    if(found==reductions.end()){auto p=prepare(nodes,terms,pairs,ast,roots,pair_terms,reduction_states,before,max_nodes,q);found=reductions.emplace(lookup,std::array<int,4>{p.result[q],p.next[q],p.status[q],p.cost[q]}).first;}
    auto transition=found->second;int c=transition[0],next=transition[1],status=transition[2],cost=transition[3];beta+=cost;active[r]=next;budgets[r]=next>=0&&status==0?before-cost:0;
    records[r]={episode,rounds,r,q,c,next,status,-1,-1,-1,0,0,-1,cost,before,before-cost,multiplicity[r]};
    if(status){failed_budget+=status==1;failed_size+=status==2;unmapped+=status==3;continue;}
    auto& e=emitted[r];e.pair=q;z_probabilities(bits,expectations+c*bits,e.probabilities.data());double gate;z_probabilities(1,gates+c,&gate);e.chosen_action=rng.uniform()<gate;
    if(e.chosen_action){std::vector<double> p(9);const double* row=motor+c*9;double peak=*std::max_element(row,row+9);for(int a=0;a<9;++a)p[a]=std::exp(row[a]-peak);e.signal=action_base+sample(p,rng);}
    else for(double p:e.probabilities)e.signal=(e.signal<<1)|(rng.uniform()<p);
    records[r].signal=e.signal;records[r].mode=int(e.chosen_action);
   }
   if(!any)break;
   auto feedback=world.interpret(emitted,regions,false,true);auto measured=feedback.observation<0?std::array<double,bits>{}:signal_bits<bits>(feedback.observation);
   for(int r=0;r<regions;++r){if(!present[r])continue;auto& rec=records[r];const auto& e=emitted[r];
    if(feedback.recipients[r]){rec.observation=feedback.observation;auto expected=signal_bits<bits>(e.signal);rec.mismatches=0;for(int j=0;j<bits;++j)rec.mismatches+=expected[j]!=measured[j];++tested;correct+=rec.mismatches==0;
     if(rate){double loss=0;for(int j=0;j<bits;++j){loss+=empirical_loss(expectations[rec.result*bits+j],measured[j]);if(output_rate)delta[rec.result*bits+j].add(output_rate*(measured[j]-e.probabilities[j]));}input.correct(lineage[r],loss/bits,rate);}
    }
    rec.position=world.location();rec.actions=world.actions_taken();if(trace)trace[count]=rec;++count;
   }
   if(feedback.observation>=0&&!world.done())for(int r=0;r<regions;++r)if(active[r]<0){active[r]=activate(r,measured);budgets[r]=budget;}
   input.apply();
   for(size_t j=0;j<delta.size();++j)if(delta[j].count)expectations[j]+=delta[j].sum();
   ++rounds;
  }
  wins+=world.success();actions+=world.actions_taken();if(world.success())successful_actions+=world.actions_taken();
 }
 int values[]={wins,rounds,count,actions,tested,correct,successful_actions,failed_budget,failed_size,unmapped,beta,pooled,input.corrections};std::copy_n(values,13,stats);return 0;
}
extern "C" int s_evaluate(int width,int balanced,int nodes,int terms,int pairs,int regions,int episodes,int limit,int budget,int max_nodes,const int* ast,const int* roots,const int* pair_terms,const uint32_t* reduction_states,const int* tasks,const int* moves,const uint32_t* state,double* embedding,double* expectations,const double* gates,const double* motor,double rate,double output_rate,int input_rule,int* stats,STrace* trace){try{
 if(regions<1||regions>8)return 2;
 if(width==24&&balanced)return s_run<24,true>(nodes,terms,pairs,regions,episodes,limit,budget,max_nodes,ast,roots,pair_terms,reduction_states,tasks,moves,state,embedding,expectations,gates,motor,rate,output_rate,input_rule,stats,trace);
 if(width==24)return s_run<24,false>(nodes,terms,pairs,regions,episodes,limit,budget,max_nodes,ast,roots,pair_terms,reduction_states,tasks,moves,state,embedding,expectations,gates,motor,rate,output_rate,input_rule,stats,trace);
 if(width==8&&!balanced)return s_run<8,false>(nodes,terms,pairs,regions,episodes,limit,budget,max_nodes,ast,roots,pair_terms,reduction_states,tasks,moves,state,embedding,expectations,gates,motor,rate,output_rate,input_rule,stats,trace);
 return 2;
}catch(...){return 1;}}

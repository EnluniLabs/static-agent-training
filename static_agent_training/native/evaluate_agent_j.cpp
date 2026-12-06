// J uses the same native execution, with explicit inherited successor tables.
#include "evaluate_agent_s_plus.cpp"
#include "evaluate_agent_s_bridge.cpp"
namespace agent_s {
Plan discover(int nodes,int terms,int pairs,const int* ast,const int* roots,const int* pair_terms,const uint32_t* states,int budget,int max_nodes,std::vector<std::string>& forms){
 if(nodes<1||terms<1||pairs<1||budget<0||max_nodes<1||max_nodes>4096)throw std::runtime_error("invalid reduction limits");
 std::vector<Term> tree;tree.reserve(nodes);
 for(int i=0;i<nodes;++i){int tag=ast[4*i],v=ast[4*i+1],a=ast[4*i+2],b=ast[4*i+3];
  if(tag==0)tree.push_back(variable(v));else if(tag==1&&a>=0&&a<i)tree.push_back(abs(tree[a]));else if(tag==2&&a>=0&&a<i&&b>=0&&b<i)tree.push_back(app(tree[a],tree[b]));else throw std::runtime_error("invalid AST");
 }
 std::unordered_map<std::string,int> known;for(int i=0;i<terms;++i){if(roots[i]<0||roots[i]>=nodes)throw std::runtime_error("invalid term root");known.emplace(key(tree[roots[i]]),i);}
 std::unordered_map<uint64_t,int> pair_map;
 for(int i=0;i<pairs;++i){int a=pair_terms[2*i],b=pair_terms[2*i+1];if(a<0||b<0||a>=terms||b>=terms)throw std::runtime_error("invalid pair term");pair_map[(uint64_t(a)<<32)|uint32_t(b)]=i;}
 Plan plan;plan.result.assign(pairs,-1);plan.next.assign(pairs,-1);plan.status.assign(pairs,0);plan.cost.assign(pairs,0);
 forms.resize(pairs);for(int i=0;i<pairs;++i){Term expression=app(tree[roots[pair_terms[2*i]]],tree[roots[pair_terms[2*i+1]]]);RNG rng(states+625*i);
  while(true){
   if(expression->size>max_nodes){plan.status[i]=2;break;}
   std::vector<std::vector<int>> positions;std::vector<int> path;redexes(expression,path,positions);
   if(positions.empty()){
    forms[i]=key(expression);break;
   }
   if(plan.cost[i]==budget){plan.status[i]=1;break;}
   expression=contract(expression,positions[rng.below(int(positions.size()))]);++plan.cost[i];
  }
 }
 return plan;
}

}
extern "C" void j_links(const int* pairs,const int* links){agent_s::successor_tables[pairs]=links;}
extern "C" void j_clear_links(){agent_s::successor_tables.clear();}
extern "C" int j_normal_forms(int nodes,int terms,int pairs,const int* ast,const int* roots,const int* pair_terms,const uint32_t* states,int budget,int max_nodes,char* output,int capacity,int* offsets,int* lengths,int* status){try{
 std::vector<std::string> forms;auto p=agent_s::discover(nodes,terms,pairs,ast,roots,pair_terms,states,budget,max_nodes,forms);int used=0;
 for(int i=0;i<pairs;++i){int n=int(forms[i].size());if(used+n>capacity)return 2;offsets[i]=used;lengths[i]=n;status[i]=p.status[i];std::copy(forms[i].begin(),forms[i].end(),output+used);used+=n;}return 0;
}catch(...){return 1;}}

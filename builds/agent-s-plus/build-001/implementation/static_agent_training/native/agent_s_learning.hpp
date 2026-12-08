// Actual-activation empirical credit. No counterfactual pair predictions.
#pragma once
#include <set>
namespace agent_s {
inline double empirical_loss(double logit,double observed){return std::max(logit,0.0)-logit*observed+std::log1p(std::exp(-std::abs(logit)));}
inline double accurate_sum(std::vector<double>& values){
 std::sort(values.begin(),values.end());std::vector<double> partials;
 for(double current:values){size_t written=0;for(double part:partials){if(std::abs(current)<std::abs(part))std::swap(current,part);double high=current+part;double low=part-(high-current);if(low)partials[written++]=low;current=high;}partials.resize(written);if(current)partials.push_back(current);}
 double high=partials.empty()?0:partials.back(),low=0;if(!partials.empty())partials.pop_back();
 while(!partials.empty()){double current=high,part=partials.back();partials.pop_back();high=current+part;low=part-(high-current);if(low)break;}
 if(!partials.empty()&&((low<0&&partials.back()<0)||(low>0&&partials.back()>0))){double twice=low*2,rounded=high+twice;if(rounded-high==twice)high=rounded;}
 values.clear();return high;
}
inline void pool_credit(std::vector<int>& a,const std::vector<int>& b){a.insert(a.end(),b.begin(),b.end());std::sort(a.begin(),a.end());a.erase(std::unique(a.begin(),a.end()),a.end());}
struct InputLearning {
 struct Table {int pairs,bits,regions;double* weights;std::vector<std::vector<double>> updates;};
 struct Origin {int table,region,observation,selected;std::vector<double> probability;};
 std::vector<Table> tables;std::vector<Origin> origins;int corrections=0;bool evidence_only=false;
 void add_table(int pairs,int bits,int regions,double* weights){tables.push_back({pairs,bits,regions,weights,std::vector<std::vector<double>>(pairs*(bits+1))});}
 void episode(){origins.clear();}
 std::vector<int> capture(int table,int region,int observation,int selected,const std::vector<double>& p,double rate){if(!rate)return {};int id=int(origins.size());origins.push_back({table,region,observation,selected,p});return {id};}
 void correct(const std::vector<int>& lineage,double loss,double rate){
  if(!rate)return;
  double support=evidence_only?std::max(0.0,std::log(2.0)-loss):0.0;
  if(evidence_only&&support==0)return;
  for(int id:lineage){const auto& origin=origins.at(id);auto& table=tables[origin.table];++corrections;
   std::vector<double> current;
   if(evidence_only){std::vector<double> signal(table.bits);for(int j=0;j<table.bits;++j)signal[j]=(origin.observation>>(table.bits-j-1))&1;current.resize(table.pairs);z_embedding(table.pairs,table.bits,origin.region,table.regions,table.weights,signal.data(),current.data());}
   const auto& probability=evidence_only?current:origin.probability;
   for(int q=0;q<table.pairs;++q){double weight=evidence_only?rate*support:-rate*loss;double delta=weight*((q==origin.selected?1.:0.)-probability[q]);int row=q*(table.bits+1);table.updates[row].push_back(delta);
    for(int j=origin.region;j<table.bits;j+=table.regions)if((origin.observation>>(table.bits-j-1))&1)table.updates[row+j+1].push_back(delta);
   }
  }
 }
 void apply(){for(auto& table:tables)for(size_t i=0;i<table.updates.size();++i)if(!table.updates[i].empty())table.weights[i]+=accurate_sum(table.updates[i]);}
};
}

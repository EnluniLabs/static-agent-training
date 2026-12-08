#include <cmath>
extern "C" {
// Episode-level exploratory gate. Random variate supplied by seeded host RNG.
int spr_pick(const double* loss,double temperature,double epsilon,double u){
 double z=(loss[1]-loss[0])/temperature;
 double p=epsilon/2+(1-epsilon)/(1+std::exp(-z));
 return u<p?0:1;
}
void spr_update(double* loss,int chosen,double nll,int count,double rate){
 if(count>0)loss[chosen]+=rate*(nll-loss[chosen]);
}
}

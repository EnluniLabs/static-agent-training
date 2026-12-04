// Full native CPU feedforward/Elman recurrent lifetime evaluators.
// Reuse the exact Z+ environment, random generator and action ordering.
#include "../../static_agent_training/native/evaluate_agent_z.cpp"

namespace {
constexpr int AC_R=2, AC_W=24, AC_O=34;
static double ac_sigmoid(double z) {
    double e=std::exp(-std::abs(z));return z>=0 ? 1./(1.+e) : e/(1.+e);
}
static int ac_output_offset(int h, int recurrent) {int gates=recurrent==2?3:1;return gates*(h*25+(recurrent?h*h:0));}
static int ac_parameters(int h,int recurrent) {return ac_output_offset(h,recurrent)+34*(h+1);}
static void ac_gru(int h,const double* w,const double* x,const double* prior,double* z,double* reset,double* candidate) {
    int rec=3*h*25;
    for(int gate=0;gate<2;++gate)for(int i=0;i<h;++i) {
        double a=0.;for(int j=0;j<25;++j)a+=w[(gate*h+i)*25+j]*x[j];
        for(int j=0;j<h;++j)a+=w[rec+(gate*h+i)*h+j]*prior[j];
        (gate==0?z:reset)[i]=ac_sigmoid(a);
    }
    for(int i=0;i<h;++i) {
        double a=0.;for(int j=0;j<25;++j)a+=w[(2*h+i)*25+j]*x[j];
        for(int j=0;j<h;++j)a+=w[rec+(2*h+i)*h+j]*reset[j]*prior[j];
        candidate[i]=std::tanh(a);
    }
}
static void ac_forward(int h,int recurrent,const double* weights,const double* input,
                       const double* prior,double* hidden,double* logits) {
    const int off=ac_output_offset(h,recurrent);
    for (int r=0;r<AC_R;++r) {
        if(recurrent==2) {
            std::vector<double> z(h),reset(h),candidate(h);
            ac_gru(h,weights,input+r*25,prior+r*h,z.data(),reset.data(),candidate.data());
            for(int i=0;i<h;++i)hidden[r*h+i]=(1.-z[i])*prior[r*h+i]+z[i]*candidate[i];
        } else for (int i=0;i<h;++i) {
            double z=0.;
            for(int j=0;j<25;++j)z+=weights[i*25+j]*input[r*25+j];
            if(recurrent)for(int j=0;j<h;++j)z+=weights[h*25+i*h+j]*prior[r*h+j];
            hidden[r*h+i]=std::tanh(z);
        }
        for(int k=0;k<AC_O;++k) {
            const double* row=weights+off+k*(h+1);double z=row[0];
            for(int i=0;i<h;++i)z+=row[i+1]*hidden[r*h+i];
            logits[r*AC_O+k]=z;
        }
    }
}
static void ac_update(int h,int recurrent,double* weights,const double* input,
        const double* prior,const double* hidden,const double* logits,
        const double* targets,const int* recipients,double head_rate,double hidden_rate) {
    const int off=ac_output_offset(h,recurrent);
    std::vector<double> delta(ac_parameters(h,recurrent),0.);
    for(int r=0;r<AC_R;++r)if(recipients[r]) {
        std::vector<double> dh(h,0.);
        for(int k=0;k<24;++k) {
            double error=targets[k]-ac_sigmoid(logits[r*AC_O+k]);
            const double* row=weights+off+k*(h+1);
            delta[off+k*(h+1)]+=head_rate*error;
            for(int i=0;i<h;++i) {
                delta[off+k*(h+1)+i+1]+=head_rate*error*hidden[r*h+i];
                dh[i]+=error*row[i+1];
            }
        }
        // Online truncated BPTT, horizon one; mean-bit encoder gradient.
        // Motor/mode output rows are evolution-only, like Z+.
        if(recurrent==2) {
            std::vector<double> z(h),reset(h),candidate(h),dc(h),dz(h),dr(h,0.);
            ac_gru(h,weights,input+r*25,prior+r*h,z.data(),reset.data(),candidate.data());
            int rec=3*h*25;
            for(int i=0;i<h;++i) {
                double g=hidden_rate*dh[i]/24.;
                dc[i]=g*z[i]*(1.-candidate[i]*candidate[i]);
                dz[i]=g*(candidate[i]-prior[r*h+i])*z[i]*(1.-z[i]);
            }
            for(int j=0;j<h;++j) {
                double g=0.;for(int i=0;i<h;++i)g+=weights[rec+(2*h+i)*h+j]*dc[i];
                dr[j]=g*prior[r*h+j]*reset[j]*(1.-reset[j]);
            }
            for(int gate=0;gate<3;++gate)for(int i=0;i<h;++i) {
                double d=gate==0?dz[i]:gate==1?dr[i]:dc[i];
                for(int j=0;j<25;++j)delta[(gate*h+i)*25+j]+=d*input[r*25+j];
                for(int j=0;j<h;++j)delta[rec+(gate*h+i)*h+j]+=d*prior[r*h+j]*(gate==2?reset[j]:1.);
            }
        } else for(int i=0;i<h;++i) {
            double d=hidden_rate*(dh[i]/24.)*(1.-hidden[r*h+i]*hidden[r*h+i]);
            for(int j=0;j<25;++j)delta[i*25+j]+=d*input[r*25+j];
            if(recurrent)for(int j=0;j<h;++j)delta[h*25+i*h+j]+=d*prior[r*h+j];
        }
    }
    for(std::size_t i=0;i<delta.size();++i)weights[i]+=delta[i];
}
}
extern "C" {
void ac_nn_forward(int h,int recurrent,const double* weights,const double* input,
                   const double* prior,double* hidden,double* logits) {
 ac_forward(h,recurrent,weights,input,prior,hidden,logits);
}
void ac_nn_update(int h,int recurrent,double* weights,const double* input,
 const double* prior,const double* hidden,const double* logits,const double* targets,
 const int* recipients,double head_rate,double hidden_rate) {
 ac_update(h,recurrent,weights,input,prior,hidden,logits,targets,recipients,head_rate,hidden_rate);
}
int ac_nn_evaluate(int h,int recurrent,int episodes,int round_limit,double* weights,
 const int* tasks,const int* moves,std::uint32_t* state,double head_rate,double hidden_rate,
 int* stats,ZTrace* trace) {
 try {
  Random rng(state);int successes=0,rounds=0,traces=0,actions=0,tested=0,correct=0,successful_actions=0;
  for(int episode=0;episode<episodes;++episode) {
   ZAdapter<24,false,true> world(tasks[2*episode],tasks[2*episode+1],moves);
   int last=world.measurement();std::vector<double> current(2*h,0.);
   for(int t=0;t<round_limit && !world.done();++t) {
    std::vector<double> prior=current,logits(2*34,0.);std::array<double,50> input{};
    const auto previous_bits=signal_bits<24>(last);
    for(int r=0;r<2;++r) {input[r*25]=1.;for(int j=r;j<24;j+=2)input[r*25+j+1]=previous_bits[j];}
    ac_forward(h,recurrent,weights,input.data(),prior.data(),current.data(),logits.data());
    std::array<ZEmission<24>,maximum_regions> emitted{};
    for(int r=0;r<maximum_regions;++r)emitted[r].pair=-1;
    for(int r=0;r<2;++r) {
     auto& e=emitted[r];e.pair=r;
     e.chosen_action=rng.uniform()<ac_sigmoid(logits[r*34+33]);e.signal=0;
     if(e.chosen_action) {
      const double* row=logits.data()+r*34+24;double peak=*std::max_element(row,row+9),total=0.;
      std::array<double,9> cumulative{};
      for(int j=0;j<9;++j){total+=std::exp(row[j]-peak);cumulative[j]=total;}
      double draw=rng.uniform()*total;
      int k=std::upper_bound(cumulative.begin(),cumulative.end()-1,draw)-cumulative.begin();
      e.signal=0x70+k;
     } else for(int j=0;j<24;++j)e.signal=(e.signal<<1)|(rng.uniform()<ac_sigmoid(logits[r*34+j]));
    }
    auto feedback=world.interpret(emitted,2,false,true);
    std::array<double,24> target{};int mask[2]={0,0};
    if(feedback.observation>=0) {last=feedback.observation;target=signal_bits<24>(last);}
    for(int r=0;r<2;++r) {
     ZTrace record{rounds,r,-1,-1,emitted[r].signal,-1,-1,world.location(),world.actions_taken(),-1.};
     if(feedback.recipients[r]) {
      mask[r]=1;record.observation=feedback.observation;record.mismatches=0;
      const auto expected=signal_bits<24>(emitted[r].signal);
      for(int j=0;j<24;++j)record.mismatches+=expected[j]!=target[j];
      ++tested;correct+=record.mismatches==0;
     }
     if(trace)trace[traces]=record;
     ++traces;
    }
    if(head_rate || hidden_rate)ac_update(h,recurrent,weights,input.data(),prior.data(),current.data(),logits.data(),target.data(),mask,head_rate,hidden_rate);
    ++rounds;
   }
   successes+=world.success();actions+=world.actions_taken();
   if(world.success())successful_actions+=world.actions_taken();
  }
  stats[0]=successes;stats[1]=rounds;stats[2]=traces;stats[3]=actions;
  stats[4]=tested;stats[5]=correct;stats[6]=successful_actions;rng.save(state);return 0;
 }catch(...){return 1;}
}
}

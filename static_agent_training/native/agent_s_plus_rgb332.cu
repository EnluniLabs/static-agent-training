// Native CUDA S+ navigator on packed 200-bit measurement fields.
// Entire frozen S lifetime is resident on CUDA; CPU prepares exact reduction prefixes.
// Defines QMAX, REGMAX, TRACE at compilation. No policy/learning approximation.
#ifndef CHAINS_PER_REGION
#define CHAINS_PER_REGION 1
#endif
struct RNG {unsigned* state;int stride,index,job;__device__ RNG(unsigned*s,int n,int j):state(s),stride(n),index(s[624*n+j]),job(j){}
 __device__ unsigned word(){if(index==624){for(int i=0;i<624;++i){unsigned y=(state[i*stride+job]&0x80000000u)|(state[((i+1)%624)*stride+job]&0x7fffffffu);state[i*stride+job]=state[((i+397)%624)*stride+job]^(y>>1)^((y&1)?0x9908b0dfu:0u);}index=0;}unsigned y=state[index++*stride+job];y^=y>>11;y^=(y<<7)&0x9d2c5680u;y^=(y<<15)&0xefc60000u;return y^(y>>18);}
 __device__ double uniform(){double value=0.;if(threadIdx.x==0){unsigned a=word()>>5,b=word()>>6;value=(a*67108864.0+b)/9007199254740992.0;}return __shfl_sync(0xffffffffu,value,0);}
};
__device__ int sample(const double*p,int n,RNG&rng){double total=0.;for(int i=0;i<n;++i)total+=p[i];double u=rng.uniform()*total,s=0.;for(int i=0;i<n-1;++i){s+=p[i];if(u<s)return i;}return n-1;}
constexpr int WIDTH=200, WORDS=7, COLS=50;
struct Signal {
 unsigned word[WORDS];
 __device__ int bit(int j) const {return (word[j/32]>>(j%32))&1;}
 __device__ void set(int j){word[j/32]|=1u<<(j%32);}
 __device__ bool operator==(const Signal& other)const{
  for(int i=0;i<WORDS;++i)if(word[i]!=other.word[i])return false;
  return true;
 }
};
__device__ Signal view(const unsigned* scene,int position){
 Signal signal{};
 for(int j=0;j<WORDS;++j)signal.word[j]=scene[position*WORDS+j];
 return signal;
}
__device__ int activate(Signal obs,int region,int regions,int pairs,const double*w,const int*perm,RNG&rng){double p[QMAX],peak=-1.7976931348623157e308;for(int q=0;q<pairs;++q){const double*row=w+q*(WIDTH+1);double v=0.;for(int j=region;j<WIDTH;j+=regions)if(obs.bit(j))v+=row[perm[j]+1];v+=row[0];p[q]=v;if(v>peak)peak=v;}double total=0.;for(int q=0;q<pairs;++q){p[q]=exp(p[q]-peak);total+=p[q];}for(int q=0;q<pairs;++q)p[q]/=total;return sample(p,pairs,rng);}

__device__ double sigmoid_cover(double x){double z=exp(-fabs(x));return x>=0?1./(1.+z):z/(1.+z);}

struct Coop {int command,region,regions,n,count,i0,j0;Signal measured;double factor,delta;double*e;const double*support;int*perm;int features[COLS],p[COLS+1],way[COLS+1];double costs[COLS*COLS],u[COLS+1],v[COLS+1],minv[COLS+1];bool used[COLS+1],supported[32];};
__device__ void work(Coop& s,int lane){
 if(s.command==1){
  bool supported=false;
  for(int k=lane;k<WIDTH*COLS;k+=32){
   int i=k/COLS,j=i%s.regions+(k%COLS)*s.regions;
   double value=s.support[i*2+s.measured.bit(j)];
   s.e[k]=s.e[k]*s.factor+value;
   supported|=value>0.;
  }
  s.supported[lane]=supported;
 }
 if(s.command==2)for(int k=lane;k<s.n*s.n;k+=32){
  int a=k/s.n,b=k%s.n;
  s.costs[k]=-s.e[s.features[a]*COLS+b]/double(s.count>1?s.count:1)
           +(s.perm[s.features[b]]==s.features[a]?0.:1e-12);
 }
 if(s.command==3)for(int j=lane+1;j<=s.n;j+=32)if(!s.used[j]){
  double cur=s.costs[(s.i0-1)*s.n+j-1]-s.u[s.i0]-s.v[j];
  if(cur<s.minv[j]){s.minv[j]=cur;s.way[j]=s.j0;}
 }
 if(s.command==4)for(int j=lane;j<=s.n;j+=32){
  if(s.used[j]){s.u[s.p[j]]+=s.delta;s.v[j]-=s.delta;}
  else s.minv[j]-=s.delta;
 }
}
__device__ void dispatch(Coop& s,int command){if(threadIdx.x==0)s.command=command;__syncthreads();work(s,threadIdx.x);__syncthreads();}
__device__ bool cover_observe(Coop& s,double*ev,const double*support,Signal measured,int regions,double factor){if(threadIdx.x==0){s.e=ev;s.support=support;s.measured=measured;s.regions=regions;s.factor=factor;}dispatch(s,1);bool result=false;for(int j=0;j<32;++j)result|=s.supported[j];return result;}
__device__ void cover_solve(double*e,int*perm,int count,int regions,Coop& s){
 if(threadIdx.x==0){s.e=e;s.perm=perm;s.count=count;}
 for(int region=0;region<regions;++region){if(threadIdx.x==0){s.n=0;for(int j=region;j<WIDTH;j+=regions)s.features[s.n++]=j;}dispatch(s,2);int n=s.n;
 if(threadIdx.x==0)for(int j=0;j<=COLS;++j){s.u[j]=0;s.v[j]=0;s.p[j]=0;s.way[j]=0;}__syncthreads();
 for(int i=1;i<=n;++i){if(threadIdx.x==0){s.p[0]=i;for(int j=0;j<=n;++j){s.minv[j]=1.7976931348623157e308;s.used[j]=false;}}__syncthreads();int j0=0;
 do{if(threadIdx.x==0){s.used[j0]=true;s.i0=s.p[j0];s.j0=j0;}dispatch(s,3);int j1=0;double delta=1.7976931348623157e308;
 for(int j=1;j<=n;++j)if(!s.used[j]&&s.minv[j]<delta){delta=s.minv[j];j1=j;}
 if(threadIdx.x==0)s.delta=delta;dispatch(s,4);j0=j1;
 }while(s.p[j0]!=0);
 if(threadIdx.x==0){int at=j0;do{int j1=s.way[at];s.p[at]=s.p[j1];at=j1;}while(at);}__syncthreads();
 }
 if(threadIdx.x==0)for(int j=1;j<=n;++j)perm[s.features[j-1]]=s.features[s.p[j]-1];__syncthreads();
 }
}
__device__ void learning_agent(int n,const int*tasks,const unsigned* scenes,int episodes,unsigned*states,const int*pairs,const int*regions,const int*budgets,const int*plans,const double*weights,const double*expectations,const double*gates,const double*motor,const int*moves,int terms_stride,int limit,int*stats,const double*logits,int*permutations,double*evidence,int*evidence_counts,int*cover_updates,double feedback_half_life,int learning,const double*support,Coop& sh){
 int job=blockIdx.x;if(job>=n)return;
 int mi=job,nr=regions[mi],slots=nr*CHAINS_PER_REGION,nq=pairs[mi],initial_budget=budgets[mi];
 const double* emb=weights+mi*QMAX*(WIDTH+1);
 const double* out=expectations+mi*terms_stride*WIDTH;
 const double* gate=gates+mi*terms_stride;
 const double* act=motor+mi*terms_stride*9;
 RNG rng(states,n,job);
 int* perm=permutations+job*WIDTH;
 double* ev=evidence+job*WIDTH*COLS;
 int ec=evidence_counts[job],totalstats[13]={0},updates=0;
 const double decay_factor=exp2(-1./feedback_half_life);
 for(int episode=0;episode<episodes;++episode){
 int position=tasks[episode*2],target=tasks[episode*2+1],remaining=12;
 const unsigned* scene=scenes+episode*49*WORDS;
 const Signal desired=view(scene,target);
 Signal actual=view(scene,position);
 bool success=actual==desired;
 int counts[13]={0},active[REGMAX],budget[REGMAX];
 for(int slot=0;slot<slots;++slot)active[slot]=-1;
 for(int r=0;r<nr;++r){active[r]=activate(desired,r,nr,nq,emb,perm,rng);budget[r]=initial_budget;}
 for(int r=0;r<nr;++r){active[r+nr]=activate(actual,r,nr,nq,emb,perm,rng);budget[r+nr]=initial_budget;}

 for(int iteration=0;iteration<limit&&remaining&&!success;++iteration){
  int multiplicity[REGMAX],qold[REGMAX],result[REGMAX],next[REGMAX],status[REGMAX],cost[REGMAX],before[REGMAX],signals[REGMAX],modes[REGMAX];Signal predictions[REGMAX]{};bool present[REGMAX];for(int r=0;r<slots;++r){multiplicity[r]=1;present[r]=false;signals[r]=-1;modes[r]=-1;}
  for(int r=0;r<slots;++r)if(active[r]>=0)for(int previous=0;previous<r;++previous)if(active[previous]==active[r]){budget[previous]+=budget[r];budget[r]=0;active[r]=-1;++multiplicity[previous];++counts[11];break;}
  bool any=false;
  for(int r=0;r<slots;++r){int q=active[r];if(q<0)continue;any=true;present[r]=true;qold[r]=q;before[r]=budget[r];const int*t=plans+(mi*QMAX+q)*4;int c=t[0],target=t[1],s=t[2],used=t[3];if(s==1||before[r]<used){c=-1;target=-1;s=1;used=before[r];}result[r]=c;next[r]=target;status[r]=s;cost[r]=used;counts[10]+=used;active[r]=target;budget[r]=target>=0&&s==0?before[r]-used:0;
   if(s){counts[7]+=s==1;counts[8]+=s==2;counts[9]+=s==3;continue;}
   bool action=rng.uniform()<gate[c];modes[r]=action;int signal=0;if(action)signal=112+sample(act+c*9,9,rng);else for(int j=0;j<WIDTH;++j)if(rng.uniform()<out[c*WIDTH+perm[j]])predictions[r].set(j);signals[r]=signal;
  }
  if(!any)break;
  int action_counts[9]={0};bool expects=false;
  for(int r=0;r<slots;++r)if(present[r]&&status[r]==0){if(modes[r])++action_counts[signals[r]-112];else expects=true;}
  int offset=iteration%slots;
  for(int k=0;k<slots&&remaining&&!success;++k){
   int slot=(offset+k)%slots;
   if(!present[slot]||status[slot]!=0||modes[slot]!=1)continue;
   int code=moves[signals[slot]-112],x=position%7+code/3-1,y=position/7+code%3-1;
   x=x<0?0:x>6?6:x;y=y<0?0:y>6?6:y;position=y*7+x;
   actual=view(scene,position);
   success=actual==desired;
   --remaining;
  }
  Signal measured=actual;
  bool pending=false;
  for(int r=0;r<slots;++r)if(present[r]){
   if(status[r]==0&&modes[r]==0){++counts[4];counts[5]+=predictions[r]==measured;
    if(learning){
    bool supported=cover_observe(sh,ev,support+(mi*terms_stride+result[r])*(2*WIDTH),measured,nr,decay_factor);ec=ec?max(1,int(round(ec*decay_factor))):0;
    if(supported){++ec;pending=true;}}
   }
   ++counts[2];
  }
  if(expects&&remaining&&!success){
   for(int region=0;region<nr;++region){
    for(int slot=region;slot<slots;slot+=nr){
     if(active[slot]>=0)continue;
     active[slot]=activate(measured,region,nr,nq,emb,perm,rng);
     budget[slot]=initial_budget;
     break;
    }
   }
  }
  if(pending){cover_solve(ev,perm,ec,nr,sh);++updates;}
  ++counts[1];
 }
 counts[0]=success;counts[3]=12-remaining;counts[6]=counts[0]?counts[3]:0;for(int j=0;j<13;++j)totalstats[j]+=counts[j];
 }
 if(threadIdx.x==0){for(int j=0;j<13;++j)stats[job*13+j]=totalstats[j];evidence_counts[job]=ec;cover_updates[job]=updates;states[624*n+job]=rng.index;}
}

extern "C" __global__ void prepare_support(int n,const double* logits,double*support){int k=blockIdx.x*blockDim.x+threadIdx.x;if(k>=n)return;double z=logits[k];for(int y=0;y<2;++y){double loss=fmax(z,0.)-z*y+log1p(exp(-fabs(z)));support[k*2+y]=fmax(0.,log(2.)-loss);}}

extern "C" __global__ void learning_population(int n,const int*tasks,const unsigned* scenes,int episodes,unsigned*states,const int*pairs,const int*regions,const int*budgets,const int*plans,const double*weights,const double*expectations,const double*gates,const double*motor,const int*moves,int terms_stride,int limit,int*stats,const double*logits,int*permutations,double*evidence,int*evidence_counts,int*cover_updates,double feedback_half_life,int learning,const double*support){__shared__ Coop sh;learning_agent(n,tasks,scenes,episodes,states,pairs,regions,budgets,plans,weights,expectations,gates,motor,moves,terms_stride,limit,stats,logits,permutations,evidence,evidence_counts,cover_updates,feedback_half_life,learning,support,sh);}

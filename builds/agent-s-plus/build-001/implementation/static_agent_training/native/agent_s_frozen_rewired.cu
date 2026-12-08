// Entire frozen S lifetime is resident on CUDA; CPU prepares exact reduction prefixes.
// Defines QMAX, REGMAX, TRACE at compilation. No policy/learning approximation.
struct RNG {unsigned* state;int stride,index,job;__device__ RNG(unsigned*s,int n,int j):state(s),stride(n),index(s[624*n+j]),job(j){}
 __device__ unsigned word(){if(index==624){for(int i=0;i<624;++i){unsigned y=(state[i*stride+job]&0x80000000u)|(state[((i+1)%624)*stride+job]&0x7fffffffu);state[i*stride+job]=state[((i+397)%624)*stride+job]^(y>>1)^((y&1)?0x9908b0dfu:0u);}index=0;}unsigned y=state[index++*stride+job];y^=y>>11;y^=(y<<7)&0x9d2c5680u;y^=(y<<15)&0xefc60000u;return y^(y>>18);}
 __device__ double uniform(){unsigned a=word()>>5,b=word()>>6;return (a*67108864.0+b)/9007199254740992.0;}
};
__device__ int sample(const double*p,int n,RNG&rng){double total=0.;for(int i=0;i<n;++i)total+=p[i];double u=rng.uniform()*total,s=0.;for(int i=0;i<n-1;++i){s+=p[i];if(u<s)return i;}return n-1;}
__device__ int balanced(int v){int a=v<0?-v:v;return ((a&32)<<1)|(a&31)|(v>0?128:v<0?32:0);}
__device__ int observation_raw(int x,int goal){int cells=0;const int offsets[]={-2,-1,1,2};for(int i=0;i<4;++i){int p=x+offsets[i];cells=(cells<<2)|((p< -20||p>20)?2:int(p==goal));}return (balanced(x)<<16)|(balanced(goal-x)<<8)|cells;}
__device__ int observation(int x,int goal){int signal=observation_raw(x,goal),result=0;const int map[24]={ENV_PERM};for(int j=0;j<24;++j)result=(result<<1)|((signal>>(23-map[j]))&1);return result;}
__device__ int activate(int obs,int region,int regions,int pairs,const double*w,RNG&rng){double p[QMAX],peak=-1.7976931348623157e308;for(int q=0;q<pairs;++q){const double*row=w+q*25;double v=0.;for(int j=region;j<24;j+=regions)if((obs>>(23-j))&1)v+=row[j+1];v+=row[0];p[q]=v;if(v>peak)peak=v;}double total=0.;for(int q=0;q<pairs;++q){p[q]=exp(p[q]-peak);total+=p[q];}for(int q=0;q<pairs;++q)p[q]/=total;return sample(p,pairs,rng);}
extern "C" __global__ void lifetime(int n,const int*model_index,const int*tasks,unsigned*states,const int*pairs,const int*regions,const int*budgets,const int*plans,const double*weights,const double*expectations,const double*gates,const double*motor,const int*moves,int terms_stride,int limit,int*stats,int*traces,int*trace_count,const double*logits,double*losses,int scoring){
 int job=blockIdx.x*blockDim.x+threadIdx.x;if(job>=n)return;int mi=model_index[job],nr=regions[mi],nq=pairs[mi],initial_budget=budgets[mi];const double*emb=weights+mi*QMAX*25;const double*out=expectations+mi*terms_stride*24;const double*gate=gates+mi*terms_stride;const double*act=motor+mi*terms_stride*9;RNG rng(states,n,job);
 int position=tasks[job*2],goal=tasks[job*2+1],remaining=12,counts[13]={0},active[REGMAX],budget[REGMAX];double nll=0.;int obs=observation(position,goal),records=0;
 for(int r=0;r<nr;++r){active[r]=activate(obs,r,nr,nq,emb,rng);budget[r]=initial_budget;}
 for(int iteration=0;iteration<limit&&remaining&&position!=goal;++iteration){
  int multiplicity[REGMAX],qold[REGMAX],result[REGMAX],next[REGMAX],status[REGMAX],cost[REGMAX],before[REGMAX],signals[REGMAX],modes[REGMAX];bool present[REGMAX];for(int r=0;r<nr;++r){multiplicity[r]=1;present[r]=false;signals[r]=-1;modes[r]=-1;}
  for(int r=0;r<nr;++r)if(active[r]>=0)for(int previous=0;previous<r;++previous)if(active[previous]==active[r]){budget[previous]+=budget[r];budget[r]=0;active[r]=-1;++multiplicity[previous];++counts[11];break;}
  bool any=false;
  for(int r=0;r<nr;++r){int q=active[r];if(q<0)continue;any=true;present[r]=true;qold[r]=q;before[r]=budget[r];const int*t=plans+(mi*QMAX+q)*4;int c=t[0],target=t[1],s=t[2],used=t[3];if(s==1||before[r]<used){c=-1;target=-1;s=1;used=before[r];}result[r]=c;next[r]=target;status[r]=s;cost[r]=used;counts[10]+=used;active[r]=target;budget[r]=target>=0&&s==0?before[r]-used:0;
   if(s){counts[7]+=s==1;counts[8]+=s==2;counts[9]+=s==3;continue;}
   bool action=rng.uniform()<gate[c];modes[r]=action;int signal=0;if(action)signal=112+sample(act+c*9,9,rng);else for(int j=0;j<24;++j)signal=(signal<<1)|(rng.uniform()<out[c*24+j]);signals[r]=signal;
  }
  if(!any)break;
  int action_counts[9]={0};bool expects=false;
  for(int r=0;r<nr;++r)if(present[r]&&status[r]==0){if(modes[r])++action_counts[signals[r]-112];else expects=true;}
  for(int a=0;a<9;++a)for(int k=0;k<action_counts[a]&&remaining&&position!=goal;++k){position+=moves[a];position=position< -20?-20:position>20?20:position;--remaining;}
  int measured=expects?observation(position,goal):-1;
  for(int r=0;r<nr;++r)if(present[r]){int mismatch=-1,received=-1;if(status[r]==0&&modes[r]==0){mismatch=__popc(unsigned(signals[r]^measured));received=measured;++counts[4];counts[5]+=mismatch==0;if(scoring){for(int bit=0;bit<24;++bit){double z=logits[(mi*terms_stride+result[r])*24+bit],y=(measured>>(23-bit))&1;nll+=fmax(z,0.)-z*y+log1p(exp(-fabs(z)));}}}++counts[2];
#if TRACE
   int*record=traces+((job*limit*REGMAX)+records)*17;int v[]={0,iteration,r,qold[r],result[r],next[r],status[r],signals[r],received,mismatch,position,12-remaining,modes[r],cost[r],before[r],before[r]-cost[r],multiplicity[r]};for(int j=0;j<17;++j)record[j]=v[j];++records;
#endif
  }
  if(measured>=0&&remaining&&position!=goal)for(int r=0;r<nr;++r)if(active[r]<0){active[r]=activate(measured,r,nr,nq,emb,rng);budget[r]=initial_budget;}
  ++counts[1];
 }
 counts[0]=position==goal;counts[3]=12-remaining;counts[6]=counts[0]?counts[3]:0;for(int j=0;j<13;++j)stats[job*13+j]=counts[j];trace_count[job]=records;losses[job]=nll;states[624*n+job]=rng.index;
}

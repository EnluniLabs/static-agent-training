// Native CUDA S+ covering learning. One sequential lifetime per model, exact 24-bit assignment.
// Entire frozen S lifetime is resident on CUDA; CPU prepares exact reduction prefixes.
// Defines QMAX, REGMAX, TRACE at compilation. No policy/learning approximation.
struct RNG {unsigned* state;int stride,index,job;__device__ RNG(unsigned*s,int n,int j):state(s),stride(n),index(s[624*n+j]),job(j){}
 __device__ unsigned word(){if(index==624){for(int i=0;i<624;++i){unsigned y=(state[i*stride+job]&0x80000000u)|(state[((i+1)%624)*stride+job]&0x7fffffffu);state[i*stride+job]=state[((i+397)%624)*stride+job]^(y>>1)^((y&1)?0x9908b0dfu:0u);}index=0;}unsigned y=state[index++*stride+job];y^=y>>11;y^=(y<<7)&0x9d2c5680u;y^=(y<<15)&0xefc60000u;return y^(y>>18);}
 __device__ double uniform(){unsigned a=word()>>5,b=word()>>6;return (a*67108864.0+b)/9007199254740992.0;}
};
__device__ int sample(const double*p,int n,RNG&rng){double total=0.;for(int i=0;i<n;++i)total+=p[i];double u=rng.uniform()*total,s=0.;for(int i=0;i<n-1;++i){s+=p[i];if(u<s)return i;}return n-1;}
__device__ int balanced(int v){int a=v<0?-v:v;return ((a&32)<<1)|(a&31)|(v>0?128:v<0?32:0);}
__device__ int observation(int x,int goal){int cells=0;const int offsets[]={-2,-1,1,2};for(int i=0;i<4;++i){int p=x+offsets[i];cells=(cells<<2)|((p< -20||p>20)?2:int(p==goal));}return (balanced(x)<<16)|(balanced(goal-x)<<8)|cells;}
__device__ int activate(int obs,int region,int regions,int pairs,const double*w,const int*perm,RNG&rng){double p[QMAX],peak=-1.7976931348623157e308;for(int q=0;q<pairs;++q){const double*row=w+q*25;double v=0.;for(int j=region;j<24;j+=regions)if((obs>>(23-j))&1)v+=row[perm[j]+1];v+=row[0];p[q]=v;if(v>peak)peak=v;}double total=0.;for(int q=0;q<pairs;++q){p[q]=exp(p[q]-peak);total+=p[q];}for(int q=0;q<pairs;++q)p[q]/=total;return sample(p,pairs,rng);}

__device__ double sigmoid_cover(double x){double z=exp(-fabs(x));return x>=0?1./(1.+z):z/(1.+z);}
__device__ void cover_solve(double*e,int*perm,int count,int regions){
 for(int region=0;region<regions;++region){int features[24],n=0;for(int j=region;j<24;j+=regions)features[n++]=j;
 double costs[576];for(int a=0;a<n;++a)for(int b=0;b<n;++b)costs[a*n+b]=-e[features[a]*24+features[b]]/double(count>1?count:1)+(perm[features[b]]==features[a]?0.:1e-12);
 double u[25]={0},v[25]={0};int p[25]={0},way[25]={0};
 for(int i=1;i<=n;++i){p[0]=i;int j0=0;double minv[25];bool used[25]={false};for(int j=0;j<=n;++j)minv[j]=1.7976931348623157e308;
 do{used[j0]=true;int i0=p[j0],j1=0;double delta=1.7976931348623157e308;
 for(int j=1;j<=n;++j)if(!used[j]){double cur=costs[(i0-1)*n+j-1]-u[i0]-v[j];if(cur<minv[j]){minv[j]=cur;way[j]=j0;}if(minv[j]<delta){delta=minv[j];j1=j;}}
 for(int j=0;j<=n;++j)if(used[j]){u[p[j]]+=delta;v[j]-=delta;}else minv[j]-=delta;j0=j1;
 }while(p[j0]!=0);
 do{int j1=way[j0];p[j0]=p[j1];j0=j1;}while(j0);
 }
 for(int j=1;j<=n;++j)perm[features[j-1]]=features[p[j]-1];
 }
}
extern "C" __global__ void learning_population(int n,const int*tasks,int episodes,unsigned*states,const int*pairs,const int*regions,const int*budgets,const int*plans,const double*weights,const double*expectations,const double*gates,const double*motor,const int*moves,int terms_stride,int limit,int*stats,const double*logits,int*permutations,double*evidence,int*evidence_counts,int*cover_updates,double feedback_half_life,const double*support){
 int job=blockIdx.x*blockDim.x+threadIdx.x;if(job>=n)return;int mi=job,nr=regions[mi],nq=pairs[mi],initial_budget=budgets[mi];const double*emb=weights+mi*QMAX*25;const double*out=expectations+mi*terms_stride*24;const double*gate=gates+mi*terms_stride;const double*act=motor+mi*terms_stride*9;RNG rng(states,n,job);
 int*perm=permutations+job*24;double*ev=evidence+job*576;int ec=evidence_counts[job],totalstats[13]={0},updates=0;const double decay_factor=exp2(-1./feedback_half_life);
 for(int episode=0;episode<episodes;++episode){
 int position=tasks[episode*2],goal=tasks[episode*2+1],remaining=12,counts[13]={0},active[REGMAX],budget[REGMAX];double nll=0.;int obs=observation(position,goal),records=0;
 for(int r=0;r<nr;++r){active[r]=activate(obs,r,nr,nq,emb,perm,rng);budget[r]=initial_budget;}
 for(int iteration=0;iteration<limit&&remaining&&position!=goal;++iteration){
  int multiplicity[REGMAX],qold[REGMAX],result[REGMAX],next[REGMAX],status[REGMAX],cost[REGMAX],before[REGMAX],signals[REGMAX],modes[REGMAX];bool present[REGMAX];for(int r=0;r<nr;++r){multiplicity[r]=1;present[r]=false;signals[r]=-1;modes[r]=-1;}
  for(int r=0;r<nr;++r)if(active[r]>=0)for(int previous=0;previous<r;++previous)if(active[previous]==active[r]){budget[previous]+=budget[r];budget[r]=0;active[r]=-1;++multiplicity[previous];++counts[11];break;}
  bool any=false;
  for(int r=0;r<nr;++r){int q=active[r];if(q<0)continue;any=true;present[r]=true;qold[r]=q;before[r]=budget[r];const int*t=plans+(mi*QMAX+q)*4;int c=t[0],target=t[1],s=t[2],used=t[3];if(s==1||before[r]<used){c=-1;target=-1;s=1;used=before[r];}result[r]=c;next[r]=target;status[r]=s;cost[r]=used;counts[10]+=used;active[r]=target;budget[r]=target>=0&&s==0?before[r]-used:0;
   if(s){counts[7]+=s==1;counts[8]+=s==2;counts[9]+=s==3;continue;}
   bool action=rng.uniform()<gate[c];modes[r]=action;int signal=0;if(action)signal=112+sample(act+c*9,9,rng);else for(int j=0;j<24;++j)signal=(signal<<1)|(rng.uniform()<out[c*24+perm[j]]);signals[r]=signal;
  }
  if(!any)break;
  int action_counts[9]={0};bool expects=false;
  for(int r=0;r<nr;++r)if(present[r]&&status[r]==0){if(modes[r])++action_counts[signals[r]-112];else expects=true;}
  for(int a=0;a<9;++a)for(int k=0;k<action_counts[a]&&remaining&&position!=goal;++k){position+=moves[a];position=position< -20?-20:position>20?20:position;--remaining;}
  int measured=expects?observation(position,goal):-1;
  bool pending=false;
  for(int r=0;r<nr;++r)if(present[r]){
   if(status[r]==0&&modes[r]==0){++counts[4];counts[5]+=__popc(unsigned(signals[r]^measured))==0;
    for(int k=0;k<576;++k)ev[k]*=decay_factor;ec=ec?max(1,int(round(ec*decay_factor))):0;
    bool supported=false;for(int i=0;i<24;++i)for(int j=i%nr;j<24;j+=nr){int y=(measured>>(23-j))&1;double value=support[((mi*terms_stride+result[r])*24+i)*2+y];ev[i*24+j]+=value;supported|=value>0.;}
    if(supported){++ec;pending=true;}
   }
   ++counts[2];
  }
  if(measured>=0&&remaining&&position!=goal)for(int r=0;r<nr;++r)if(active[r]<0){active[r]=activate(measured,r,nr,nq,emb,perm,rng);budget[r]=initial_budget;}
  if(pending){cover_solve(ev,perm,ec,nr);++updates;}
  ++counts[1];
 }
 counts[0]=position==goal;counts[3]=12-remaining;counts[6]=counts[0]?counts[3]:0;for(int j=0;j<13;++j)totalstats[j]+=counts[j];
 }
 for(int j=0;j<13;++j)stats[job*13+j]=totalstats[j];evidence_counts[job]=ec;cover_updates[job]=updates;states[624*n+job]=rng.index;
}

extern "C" __global__ void prepare_support(int n,const double* logits,double*support){int k=blockIdx.x*blockDim.x+threadIdx.x;if(k>=n)return;double z=logits[k];for(int y=0;y<2;++y){double loss=fmax(z,0.)-z*y+log1p(exp(-fabs(z)));support[k*2+y]=fmax(0.,log(2.)-loss);}}

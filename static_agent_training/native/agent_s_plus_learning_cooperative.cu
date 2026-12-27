// Native CUDA S+ covering learning. One sequential lifetime per model, exact 24-bit assignment.
// Entire frozen S lifetime is resident on CUDA; CPU prepares exact reduction prefixes.
// Defines QMAX, REGMAX, TRACE at compilation. No policy/learning approximation.
#ifndef SIGNAL_WIDTH
#define SIGNAL_WIDTH 24
#endif
#ifdef SPLUS_PAIRED_VIEWS
using Signal = long long;
#else
using Signal = int;
#endif
#ifndef MOVE_CAP
#define MOVE_CAP 12
#endif
#ifndef CHAINS_PER_REGION
#define CHAINS_PER_REGION 1
#endif
struct RNG {unsigned* state;int stride,index,job;__device__ RNG(unsigned*s,int n,int j):state(s),stride(n),index(s[624*n+j]),job(j){}
 __device__ unsigned word(){if(index==624){for(int i=0;i<624;++i){unsigned y=(state[i*stride+job]&0x80000000u)|(state[((i+1)%624)*stride+job]&0x7fffffffu);state[i*stride+job]=state[((i+397)%624)*stride+job]^(y>>1)^((y&1)?0x9908b0dfu:0u);}index=0;}unsigned y=state[index++*stride+job];y^=y>>11;y^=(y<<7)&0x9d2c5680u;y^=(y<<15)&0xefc60000u;return y^(y>>18);}
 __device__ double uniform(){double value=0.;if(threadIdx.x==0){unsigned a=word()>>5,b=word()>>6;value=(a*67108864.0+b)/9007199254740992.0;}return __shfl_sync(0xffffffffu,value,0);}
};
__device__ int sample(const double*p,int n,RNG&rng){double total=0.;for(int i=0;i<n;++i)total+=p[i];double u=rng.uniform()*total,s=0.;for(int i=0;i<n-1;++i){s+=p[i];if(u<s)return i;}return n-1;}
__device__ int balanced(int v){int a=v<0?-v:v;return ((a&32)<<1)|(a&31)|(v>0?128:v<0?32:0);}
__device__ int observation_raw(int x,int goal){int cells=0;const int offsets[]={-2,-1,1,2};for(int i=0;i<4;++i){int p=x+offsets[i];cells=(cells<<2)|((p< -20||p>20)?2:int(p==goal));}return (balanced(x)<<16)|(balanced(goal-x)<<8)|cells;}
#ifdef SPLUS_LIGHT_GRID
#ifdef SPLUS_LIGHT_ORIENTED
__device__ __constant__ int light_signals[324]={LIGHT_VALUES};
#else
__device__ __constant__ int light_signals[81]={LIGHT_VALUES};
#endif
#endif
__device__ Signal observation(int x,int goal){
#ifdef SPLUS_PAIRED_VIEWS
 return (Signal(light_signals[x]) << 18) | light_signals[goal];
#else
#if defined(SPLUS_LIGHT_GRID)
#ifdef SPLUS_LIGHT_DELTA
 int current=light_signals[x],desired=light_signals[goal],signal=0;
#ifdef SPLUS_LIGHT_PIXELS
#ifdef SPLUS_PIXEL_CONTRAST
 int total=0;
 #pragma unroll
 for(int shift=0;shift<18;shift+=3)total+=(current>>shift)&7;
#endif
 for(int shift=15;shift>=0;shift-=3){
  int delta=((desired>>shift)&7)-((current>>shift)&7);
#ifdef SPLUS_LIGHT_PIXEL_REGIONS
  // Activation regions read every sixth bit. Keep one whole pixel per region.
  int pixel=(15-shift)/3;
#ifdef SPLUS_PIXEL_CONTRAST
  // Compare the requested change with the current pixel's signed contrast.
  // Match pixel_contrast_signal. Original eye views still define success.
  int product=delta*(6*((current>>shift)&7)-total);
  delta=((delta>0)<<3)|((delta<0)<<2)|((product>0)<<1)|(product<0);
#endif
  for(int bit=0;bit<4;++bit)
#ifdef SPLUS_PIXEL_PAIRS
   signal|=((delta&15)>>(3-bit)&1)<<(23-3*(bit+4*(pixel>=3))-(pixel<3?pixel:5-pixel));
#else
   signal|=((delta&15)>>(3-bit)&1)<<(23-6*bit-pixel);
#endif
#else
  signal=(signal<<4)|(delta&15);
#endif
 }
#else
 for(int shift=9;shift>=0;shift-=3){int delta=((desired>>shift)&7)-((current>>shift)&7);signal=(signal<<6)|(delta&63);}
#endif
#else
 int signal=(light_signals[x]<<12)|light_signals[goal];
#endif
#elif defined(SPLUS_GRID_2D)
 int px=x%7-3,py=x/7-3,gx=goal%7-3,gy=goal/7-3,cells=0;
 const int dx[]={-1,1,0,0},dy[]={0,0,-1,1};
 for(int i=0;i<4;++i){
  int xx=px+dx[i],yy=py+dy[i];
  cells=(cells<<2)|((xx< -3||xx>3||yy< -3||yy>3)?2:int(xx==gx&&yy==gy));
 }
 int signal=(balanced(gx-px)<<16)|(balanced(gy-py)<<8)|cells;
#elif defined(SPLUS_LIGHTS_OUT)
 int signal=x;
#else
 int signal=observation_raw(x,goal);
#endif
#ifdef ENV_PERM
 const int map[24]={ENV_PERM};
 int result=0;
 for(int j=0;j<24;++j)result=(result<<1)|((signal>>(23-map[j]))&1);
 return result;
#else
 return signal;
#endif
#endif
}
#ifdef SPLUS_EVOLVED_WIRING
__device__ Signal wire_observation(Signal signal, const int* wiring) {
 Signal result=0;
 for(int i=0;i<SIGNAL_WIDTH;++i)result=(result<<1)|((signal>>((SIGNAL_WIDTH-1)-wiring[i]))&1);
 return result;
}
#endif
__device__ bool reached(int x,int goal){
#ifdef SPLUS_LIGHT_ORIENTED
 return light_signals[x]==light_signals[goal];
#else
 return x==goal;
#endif
}
__device__ int activate(Signal obs,int region,int regions,int pairs,const double*w,const int*perm,RNG&rng){double p[QMAX],peak=-1.7976931348623157e308;for(int q=0;q<pairs;++q){const double*row=w+q*(SIGNAL_WIDTH+1);double v=0.;for(int j=region;j<SIGNAL_WIDTH;j+=regions)if((obs>>((SIGNAL_WIDTH-1)-j))&1)v+=row[perm[j]+1];v+=row[0];p[q]=v;if(v>peak)peak=v;}double total=0.;for(int q=0;q<pairs;++q){p[q]=exp(p[q]-peak);total+=p[q];}for(int q=0;q<pairs;++q)p[q]/=total;return sample(p,pairs,rng);}

__device__ double sigmoid_cover(double x){double z=exp(-fabs(x));return x>=0?1./(1.+z):z/(1.+z);}

struct Coop {int command,region,regions,n,count,i0,j0;Signal measured;double factor,delta;double*e;const double*support;int*perm;int features[SIGNAL_WIDTH],p[(SIGNAL_WIDTH+1)],way[(SIGNAL_WIDTH+1)];double costs[(SIGNAL_WIDTH*SIGNAL_WIDTH)],u[(SIGNAL_WIDTH+1)],v[(SIGNAL_WIDTH+1)],minv[(SIGNAL_WIDTH+1)];bool used[(SIGNAL_WIDTH+1)],supported[32];};
__device__ void work(Coop& s,int lane){
 if(s.command==1){
  bool supported=false;
#ifdef SPLUS_COMPACT_EVIDENCE
  const int columns=(SIGNAL_WIDTH+s.regions-1)/s.regions;
  for(int k=lane;k<SIGNAL_WIDTH*columns;k+=32){
   int i=k/columns,j=i%s.regions+(k%columns)*s.regions;
   if(j>=SIGNAL_WIDTH)continue;
#ifdef SPLUS_FREEZE_GOAL_COVER
   if(i>=12||j>=12)continue;
#endif
   const double value=s.support[i*2+((s.measured>>((SIGNAL_WIDTH-1)-j))&1)];
   s.e[k]=s.e[k]*s.factor+value;
   supported|=value>0.;
  }
#else
  for(int k=lane;k<(SIGNAL_WIDTH*SIGNAL_WIDTH);k+=32){
   s.e[k]*=s.factor;int i=k/SIGNAL_WIDTH,j=k%SIGNAL_WIDTH;
#ifdef SPLUS_FREEZE_GOAL_COVER
   if(i>=12||j>=12)continue;
#endif
   if(
#ifdef SPLUS_CROSS_REGION_COVER
    true
#else
    i%s.regions==j%s.regions
#endif
   ){
    double value=s.support[i*2+((s.measured>>((SIGNAL_WIDTH-1)-j))&1)];
    s.e[k]+=value;supported|=value>0.;
   }
  }
#endif
  s.supported[lane]=supported;
 }
 if(s.command==2){
  for(int k=lane;k<s.n*s.n;k+=32){
   int a=k/s.n,b=k%s.n;
#ifdef SPLUS_COMPACT_EVIDENCE
   const int columns=(SIGNAL_WIDTH+s.regions-1)/s.regions;
   const int entry=s.features[a]*columns+b;
#else
   const int entry=s.features[a]*SIGNAL_WIDTH+s.features[b];
#endif
   s.costs[k]=-s.e[entry]/double(s.count>1?s.count:1)+(s.perm[s.features[b]]==s.features[a]?0.:1e-12);
  }
 }
 if(s.command==3){for(int j=lane+1;j<=s.n;j+=32)if(!s.used[j]){double cur=s.costs[(s.i0-1)*s.n+j-1]-s.u[s.i0]-s.v[j];if(cur<s.minv[j]){s.minv[j]=cur;s.way[j]=s.j0;}}}
 if(s.command==4){for(int j=lane;j<=s.n;j+=32){if(s.used[j]){s.u[s.p[j]]+=s.delta;s.v[j]-=s.delta;}else s.minv[j]-=s.delta;}}
}
__device__ void dispatch(Coop& s,int command){if(threadIdx.x==0)s.command=command;__syncthreads();work(s,threadIdx.x);__syncthreads();}
__device__ bool cover_observe(Coop& s,double*ev,const double*support,Signal measured,int regions,double factor){if(threadIdx.x==0){s.e=ev;s.support=support;s.measured=measured;s.regions=regions;s.factor=factor;}dispatch(s,1);bool result=false;for(int j=0;j<32;++j)result|=s.supported[j];return result;}
__device__ void cover_solve(double*e,int*perm,int count,int regions,Coop& s){
 if(threadIdx.x==0){s.e=e;s.perm=perm;s.count=count;}
 for(int region=0;region<(
#ifdef SPLUS_CROSS_REGION_COVER
 1
#else
 regions
#endif
 );++region){if(threadIdx.x==0){s.n=0;
#ifdef SPLUS_FREEZE_GOAL_COVER
  for(int j=region;j<12;j+=(
#ifdef SPLUS_CROSS_REGION_COVER
 12
#else
 regions
#endif
 ))s.features[s.n++]=j;
#ifdef SPLUS_CROSS_REGION_COVER
  s.n=12;for(int j=0;j<12;++j)s.features[j]=j;
#endif
#else
  for(int j=region;j<SIGNAL_WIDTH;j+=regions)s.features[s.n++]=j;
#endif
 }dispatch(s,2);int n=s.n;
 if(threadIdx.x==0)for(int j=0;j<(SIGNAL_WIDTH+1);++j){s.u[j]=0;s.v[j]=0;s.p[j]=0;s.way[j]=0;}__syncthreads();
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
__device__ void learning_agent(int n,const int*tasks,int episodes,unsigned*states,const int*pairs,const int*regions,const int*budgets,const int*plans,const double*weights,const double*expectations,const double*gates,const double*motor,const int*moves,int terms_stride,int limit,int*stats,const double*logits,int*permutations,double*evidence,int*evidence_counts,int*cover_updates,double feedback_half_life,const double*support,Coop& sh){
 int job=blockIdx.x;if(job>=n)return;int mi=job,nr=regions[mi],slots=nr*CHAINS_PER_REGION,nq=pairs[mi],initial_budget=budgets[mi];const double*emb=weights+mi*QMAX*(SIGNAL_WIDTH+1);const double*out=expectations+mi*terms_stride*SIGNAL_WIDTH;const double*gate=gates+mi*terms_stride;const double*act=motor+mi*terms_stride*(
#if defined(SPLUS_LIGHT_GRID) && !defined(SPLUS_LIGHT_GRID_LEGACY9)
12
#else
9
#endif
);RNG rng(states,n,job);
 int*perm=permutations+job*SIGNAL_WIDTH;
#ifdef SPLUS_COMPACT_EVIDENCE
 double*ev=evidence+job*SPLUS_COMPACT_EVIDENCE;
#else
 double*ev=evidence+job*(SIGNAL_WIDTH*SIGNAL_WIDTH);
#endif
 int ec=evidence_counts[job],totalstats[13]={0},updates=0;const double decay_factor=exp2(-1./feedback_half_life);
 for(int episode=0;episode<episodes;++episode){
 int position=tasks[episode*2],goal=tasks[episode*2+1],remaining=MOVE_CAP,counts[13]={0},active[REGMAX],budget[REGMAX];double nll=0.;int records=0;
#ifdef SPLUS_VIEW_TRACE
 int stimulus=tasks[episodes*2+episode];
#else
 int stimulus=goal;
#endif
 Signal obs=observation(position,stimulus);
#ifdef SPLUS_EVOLVED_WIRING
 const int* wiring=moves+12+SIGNAL_WIDTH*mi;
 obs=wire_observation(obs,wiring);
#endif
 for(int slot=0;slot<slots;++slot)active[slot]=-1;
 for(int r=0;r<nr;++r){active[r]=activate(obs,r,nr,nq,emb,perm,rng);budget[r]=initial_budget;}
 for(int iteration=0;iteration<limit&&remaining&&!reached(position,goal);++iteration){
  int multiplicity[REGMAX],qold[REGMAX],result[REGMAX],next[REGMAX],status[REGMAX],cost[REGMAX],before[REGMAX],modes[REGMAX];Signal signals[REGMAX];bool present[REGMAX];for(int r=0;r<slots;++r){multiplicity[r]=1;present[r]=false;signals[r]=-1;modes[r]=-1;}
  for(int r=0;r<slots;++r)if(active[r]>=0)for(int previous=0;previous<r;++previous)if(active[previous]==active[r]){budget[previous]+=budget[r];budget[r]=0;active[r]=-1;++multiplicity[previous];++counts[11];break;}
  bool any=false;
  for(int r=0;r<slots;++r){int q=active[r];if(q<0)continue;any=true;present[r]=true;qold[r]=q;before[r]=budget[r];const int*t=plans+(mi*QMAX+q)*4;int c=t[0],target=t[1],s=t[2],used=t[3];if(s==1||before[r]<used){c=-1;target=-1;s=1;used=before[r];}result[r]=c;next[r]=target;status[r]=s;cost[r]=used;counts[10]+=used;active[r]=target;budget[r]=target>=0&&s==0?before[r]-used:0;
   if(s){counts[7]+=s==1;counts[8]+=s==2;counts[9]+=s==3;continue;}
   bool action=rng.uniform()<gate[c];modes[r]=action;Signal signal=0;if(action)signal=112+sample(act+c*(
#if defined(SPLUS_LIGHT_GRID) && !defined(SPLUS_LIGHT_GRID_LEGACY9)
12
#else
9
#endif
),
#ifdef SPLUS_HORIZONTAL_ONLY
4
#elif defined(SPLUS_LIGHT_GRID) && !defined(SPLUS_LIGHT_GRID_LEGACY9)
12
#else
9
#endif
,rng);else for(int j=0;j<SIGNAL_WIDTH;++j)signal=(signal<<1)|(rng.uniform()<out[c*SIGNAL_WIDTH+perm[j]]);signals[r]=signal;
  }
  if(!any)break;
  int action_counts[
#if defined(SPLUS_LIGHT_GRID) && !defined(SPLUS_LIGHT_GRID_LEGACY9)
12
#else
9
#endif
]={0};bool expects=false;
  for(int r=0;r<slots;++r)if(present[r]&&status[r]==0){if(modes[r])++action_counts[signals[r]-112];else expects=true;}
#if defined(SPLUS_GRID_2D) || defined(SPLUS_LIGHT_GRID)
  int offset=iteration%slots;
  for(int k=0;k<slots&&remaining&&!reached(position,goal);++k){
   int slot=(offset+k)%slots;
   if(!present[slot]||status[slot]!=0||modes[slot]!=1)continue;
   int code=moves[signals[slot]-112];
#ifdef SPLUS_LIGHT_ORIENTED
   constexpr int grid_size=9;
   int heading=position/81,cell=position%81,x=cell%9,y=cell/9;
   if(code<2)heading=(heading+(code==0?3:1))%4;
   else{
    int fx=(heading==1)-(heading==3),fy=(heading==2)-(heading==0);
    int rx=-fy,ry=fx,dx=0,dy=0,step=1;
    if(code<5){dx=fx;dy=fy;step=code==2?1:code==3?3:5;}
    else if(code<8){dx=-fx;dy=-fy;step=code==5?1:code==6?3:5;}
    else if(code<10){dx=-rx;dy=-ry;step=code==8?1:3;}
    else{dx=rx;dy=ry;step=code==10?1:3;}
    x+=dx*step;y+=dy*step;
   }
#elif defined(SPLUS_LIGHT_GRID)
   constexpr int grid_size=9;
   int x=position%grid_size+code/11-5,y=position/grid_size+code%11-5;
#else
   constexpr int grid_size=7;
   int x=position%grid_size+code/3-1,y=position/grid_size+code%3-1;
#endif
   x=x<0?0:x>=grid_size?grid_size-1:x;
   y=y<0?0:y>=grid_size?grid_size-1:y;
#ifdef SPLUS_LIGHT_ORIENTED
   position=heading*81+y*grid_size+x;
#else
   position=y*grid_size+x;
#endif
#ifdef SPLUS_VIEW_TRACE
   if(threadIdx.x==0)stats[n*13+(job*episodes+episode)*MOVE_CAP+MOVE_CAP-remaining]=code+100*iteration+10000*position;
#endif
   --remaining;
  }
#else
  for(int a=0;a<9;++a)for(int k=0;k<action_counts[a]&&remaining&&!reached(position,goal);++k){
#ifdef SPLUS_LIGHTS_OUT
   position^=moves[a];
#else
   position+=moves[a];position=position< -20?-20:position>20?20:position;
#endif
   --remaining;}
#endif
  Signal measured=expects?observation(position,stimulus):-1;
#ifdef SPLUS_EVOLVED_WIRING
  if(measured>=0)measured=wire_observation(measured,wiring);
#endif
  bool pending=false;
  for(int r=0;r<slots;++r)if(present[r]){
   if(status[r]==0&&modes[r]==0){++counts[4];counts[5]+=signals[r]==measured;
    #ifndef SPLUS_FROZEN
    bool supported=cover_observe(sh,ev,support+(mi*terms_stride+result[r])*(2*SIGNAL_WIDTH),measured,nr,decay_factor);ec=ec?max(1,int(round(ec*decay_factor))):0;
    if(supported){++ec;pending=true;}
#endif
   }
   ++counts[2];
  }
  if(measured>=0&&remaining&&!reached(position,goal)){
   for(int region=0;region<nr;++region){
    for(int slot=region;slot<slots;slot+=nr){
     if(active[slot]>=0)continue;
     active[slot]=activate(measured,region,nr,nq,emb,perm,rng);
     budget[slot]=initial_budget;
     break;
    }
   }
  }
#ifndef SPLUS_FROZEN
  if(pending){cover_solve(ev,perm,ec,nr,sh);++updates;}
#endif
  ++counts[1];
 }
 counts[0]=reached(position,goal);counts[3]=MOVE_CAP-remaining;counts[6]=counts[0]?counts[3]:0;for(int j=0;j<13;++j)totalstats[j]+=counts[j];
 }
 if(threadIdx.x==0){for(int j=0;j<13;++j)stats[job*13+j]=totalstats[j];evidence_counts[job]=ec;cover_updates[job]=updates;states[624*n+job]=rng.index;}
}

extern "C" __global__ void prepare_support(int n,const double* logits,double*support){int k=blockIdx.x*blockDim.x+threadIdx.x;if(k>=n)return;double z=logits[k];for(int y=0;y<2;++y){double loss=fmax(z,0.)-z*y+log1p(exp(-fabs(z)));support[k*2+y]=fmax(0.,log(2.)-loss);}}

extern "C" __global__ void learning_population(int n,const int*tasks,int episodes,unsigned*states,const int*pairs,const int*regions,const int*budgets,const int*plans,const double*weights,const double*expectations,const double*gates,const double*motor,const int*moves,int terms_stride,int limit,int*stats,const double*logits,int*permutations,double*evidence,int*evidence_counts,int*cover_updates,double feedback_half_life,const double*support){__shared__ Coop sh;learning_agent(n,tasks,episodes,states,pairs,regions,budgets,plans,weights,expectations,gates,motor,moves,terms_stride,limit,stats,logits,permutations,evidence,evidence_counts,cover_updates,feedback_half_life,support,sh);}

// Native CUDA S+ navigator on packed actual and desired RGB332 fields.
// Entire frozen S lifetime is resident on CUDA; CPU prepares exact reduction prefixes.
// Defines QMAX, REGMAX, TRACE at compilation. No policy/learning approximation.
#ifndef CHAINS_PER_REGION
#define CHAINS_PER_REGION 1
#endif
#ifdef SPLUS_EYES
#ifdef SPLUS_DISTANCE
#ifndef EYES_MOVE_LIMIT
#define EYES_MOVE_LIMIT 12
#endif
constexpr int MOTOR_COUNT=6, MOVE_LIMIT=EYES_MOVE_LIMIT;
#else
constexpr int MOTOR_COUNT=6, MOVE_LIMIT=30;
#endif
__device__ int eye_move(int pose,int action) {
 const int dx[]={0,1,1,1,0,-1,-1,-1};
 const int dy[]={-1,-1,0,1,1,1,0,-1};
 int heading=pose/81,cell=pose%81;
 if(action<2)return ((heading+(action==0?7:1))%8)*81+cell;
 int direction=(heading+(action==2?0:action==5?4:action==8?6:2))%8;
 int x=max(0,min(8,cell%9+dx[direction]));
 int y=max(0,min(8,cell/9+dy[direction]));
 return heading*81+y*9+x;
}
#else
constexpr int MOTOR_COUNT=9, MOVE_LIMIT=12;
#endif
struct RNG {
 unsigned* state;
 int index;
 __device__ RNG(unsigned* bank,int job):state(bank+625*job),index(state[624]){}
 template<int Begin,int End> __device__ void twist_segment(){
  constexpr int chunks=(End-Begin+31)/32;
  const int lane=threadIdx.x%32;
  unsigned next[chunks];
  #pragma unroll
  for(int chunk=0;chunk<chunks;++chunk){
   int i=Begin+32*chunk+lane;
   if(i<End){
    unsigned y=(state[i]&0x80000000u)|(state[(i+1)%624]&0x7fffffffu);
    next[chunk]=state[(i+397)%624]^(y>>1)^((y&1)?0x9908b0dfu:0u);
   }
  }
  __syncwarp();
  #pragma unroll
  for(int chunk=0;chunk<chunks;++chunk){
   int i=Begin+32*chunk+lane;
   if(i<End)state[i]=next[chunk];
  }
  __syncwarp();
 }
 __device__ void twist(){
  // Each segment reads source words written by earlier segments or still untouched.
  twist_segment<0,227>();
  twist_segment<227,454>();
  twist_segment<454,623>();
  twist_segment<623,624>();
  index=0;
 }
 __device__ unsigned word_at(int i) const {
  unsigned y=state[i];
  y^=y>>11;y^=(y<<7)&0x9d2c5680u;y^=(y<<15)&0xefc60000u;
  return y^(y>>18);
 }
 __device__ double at(int i) const {
  unsigned a=word_at(i)>>5,b=word_at(i+1)>>6;
  return (a*67108864.0+b)/9007199254740992.0;
 }
 __device__ double uniform(){
  if(index==624)twist();
  double value=threadIdx.x==0?at(index):0.;
  index+=2;
  return __shfl_sync(0xffffffffu,value,0);
 }
};
__device__ int sample(const double*p,int n,RNG&rng){double total=0.;for(int i=0;i<n;++i)total+=p[i];double u=rng.uniform()*total,s=0.;for(int i=0;i<n-1;++i){s+=p[i];if(u<s)return i;}return n-1;}
constexpr int WIDTH=SIGNAL_WIDTH, VIEW_BITS=VIEW_WIDTH, VIEW_WORDS=(VIEW_BITS+31)/32;
constexpr int GOAL_BITS=WIDTH-VIEW_BITS, GOAL_WORDS=(GOAL_BITS+31)/32;
#ifndef NREGIONS
#define NREGIONS 4
#endif
static_assert(NREGIONS >= 1 && NREGIONS <= ((WIDTH == 10368 || WIDTH == 6144 || WIDTH == 9600) ? 64 : WIDTH == 864 ? 10 : 8) && (WIDTH % NREGIONS == 0 || WIDTH == 864 || WIDTH == 10368 || WIDTH == 6144 || WIDTH == 9600),
              "The signal width must split evenly across the configured regions");
constexpr int WORDS=VIEW_WORDS+GOAL_WORDS, COLS=(WIDTH+NREGIONS-1)/NREGIONS;
constexpr int CENTRE_BIT=GOAL_BITS*(VIEW_BITS/GOAL_BITS/2);
constexpr unsigned GOAL_MASK=GOAL_BITS<=24?(1ull<<((GOAL_BITS<=24)?GOAL_BITS:0))-1:0;
struct Signal {
 unsigned word[WORDS];
 __device__ int bit(int j) const {
  int offset=j%VIEW_BITS;
  return (word[(j/VIEW_BITS)*VIEW_WORDS+offset/32]>>(offset%32))&1;
 }
 __device__ void append_bits(int j,int count,unsigned bits){
  while(count){
   int offset=j%VIEW_BITS;
   int take=min(count,min(32-offset%32,VIEW_BITS-offset));
   unsigned mask=take==32?~0u:((1u<<take)-1);
   word[(j/VIEW_BITS)*VIEW_WORDS+offset/32]|=(bits&mask)<<(offset%32);
   j+=take;count-=take;
   if(count)bits>>=take;
  }
 }
 __device__ bool operator==(const Signal& other)const{
  for(int i=0;i<WORDS;++i)if(word[i]!=other.word[i])return false;
  return true;
 }
};
__device__ unsigned colour_at(const unsigned* view,int bit){
 unsigned value=view[bit/32]>>(bit%32);
 if(bit%32+GOAL_BITS>32)value|=view[bit/32+1]<<(32-bit%32);
 return value&GOAL_MASK;
}
__device__ Signal sample_prediction(const double* probabilities,const int* perm,RNG& rng){
 Signal prediction{};
 const int lane=threadIdx.x%32;
 for(int offset=0;offset<WIDTH;){
  if(rng.index==624)rng.twist();
  int count=min(32,min(WIDTH-offset,(624-rng.index)/2));
  bool bit=lane<count&&rng.at(rng.index+2*lane)<probabilities[perm[offset+lane]];
  unsigned selected=__ballot_sync(0xffffffffu,bit);
  if(lane==0)prediction.append_bits(offset,count,selected);
  rng.index+=2*count;
  offset+=count;
 }
 return prediction;
}
__device__ Signal measurement(const unsigned* scene,int position,int start,int target){
 Signal signal{};
 for(int j=0;j<VIEW_WORDS;++j){
#ifdef SPLUS_EYES_WIRING
  signal.word[j]=scene[position*WORDS+j];
#else
  signal.word[j]=scene[position*VIEW_WORDS+j];
#endif

 }
 if constexpr(GOAL_BITS==12||GOAL_BITS==24){
  constexpr int FIELD=VIEW_BITS/GOAL_BITS==49?7:5,RADIUS=FIELD/2;
  int x=target%GRID_SIZE-start%GRID_SIZE+RADIUS;
  int y=target/GRID_SIZE-start/GRID_SIZE+RADIUS;
  signal.word[VIEW_WORDS]=colour_at(scene+start*VIEW_WORDS,(y*FIELD+x)*GOAL_BITS);
 }else if constexpr(GOAL_BITS==8){
  signal.word[VIEW_WORDS]=colour_at(scene+target*VIEW_WORDS,CENTRE_BIT);
 }else{
#ifdef SPLUS_EYES_WIRING
  for(int j=0;j<VIEW_WORDS;++j)signal.word[VIEW_WORDS+j]=scene[target*WORDS+VIEW_WORDS+j];
#else
  for(int j=0;j<VIEW_WORDS;++j)signal.word[VIEW_WORDS+j]=scene[target*VIEW_WORDS+j];
#endif
 }
 return signal;
}
#ifdef SPLUS_DISTANCE
__device__ int squared_distance(int position,int target) {
 int dx=position%9-target%9,dy=position%81/9-target%81/9;
 return dx*dx+dy*dy;
}
__device__ int proximity_points(int nearest) {
 return nearest<=1 ? 1000000 : int(1000000.0/sqrt(double(nearest))+.5);
}
#endif
__device__ bool at_target(const Signal& signal,int position,int target){
 if constexpr(GOAL_BITS==12||GOAL_BITS==24){
  return position==target;
 }else if constexpr(GOAL_BITS==8){
  return ((signal.word[CENTRE_BIT/32]>>(CENTRE_BIT%32))&GOAL_MASK)==signal.word[VIEW_WORDS];
 }
 for(int j=0;j<VIEW_WORDS;++j)if(signal.word[j]!=signal.word[VIEW_WORDS+j])return false;
 return true;
}
__device__ int activate_serial(Signal obs,int region,int regions,int pairs,const double*w,const int*perm,RNG&rng){double p[QMAX],peak=-1.7976931348623157e308;for(int q=0;q<pairs;++q){const double*row=w+q*(WIDTH+1);double v=0.;for(int j=region;j<WIDTH;j+=regions)if(obs.bit(j))v+=row[perm[j]+1];v+=row[0];p[q]=v;if(v>peak)peak=v;}double total=0.;for(int q=0;q<pairs;++q){p[q]=exp(p[q]-peak);total+=p[q];}for(int q=0;q<pairs;++q)p[q]/=total;return sample(p,pairs,rng);}
__device__ int activate(Signal obs,int region,int regions,int pairs,const double*w,
                        const int*perm,RNG&rng,double* scratch){
 if(pairs>COLS+1)return activate_serial(obs,region,regions,pairs,w,perm,rng);
 int lane=threadIdx.x%32;
 for(int q=lane;q<pairs;q+=32){
  const double*row=w+q*(WIDTH+1);
  double value=0.;
  for(int j=region;j<WIDTH;j+=regions)if(obs.bit(j))value+=row[perm[j]+1];
  scratch[q]=value+row[0];
 }
 __syncwarp();
 double total=0.;
 if(lane==0){
  double peak=-1.7976931348623157e308;
  for(int q=0;q<pairs;++q)if(scratch[q]>peak)peak=scratch[q];
  for(int q=0;q<pairs;++q){scratch[q]=exp(scratch[q]-peak);total+=scratch[q];}
  for(int q=0;q<pairs;++q)scratch[q]/=total;
  // Preserve the original sampler's second, ordered summation.
  total=0.;
  for(int q=0;q<pairs;++q)total+=scratch[q];
 }
 double uniform=rng.uniform();
 int chosen=pairs-1;
 if(lane==0){
  double stop=uniform*total,cumulative=0.;
  for(int q=0;q<pairs-1;++q){
   cumulative+=scratch[q];
   if(stop<cumulative){chosen=q;break;}
  }
 }
 return __shfl_sync(0xffffffffu,chosen,0);
}

__device__ double sigmoid_cover(double x){double z=exp(-fabs(x));return x>=0?1./(1.+z):z/(1.+z);}

struct Coop {
 double *costs;
 int p[COLS+1],way[COLS+1];
 // Warp zero also borrows this scratch for activation outside the solve.
 double u[COLS+1];
#if defined(BLOCK_COVER) || defined(MAXWELL_SPLIT_COVER)
 double minimum[8];
 int column[8];
#endif
};
__device__ bool cover_observe(double* ev,const double* support,Signal measured,int regions,double factor){
 bool supported=false;
 for(int k=threadIdx.x;k<WIDTH*COLS;k+=32){
  int i=k/COLS,j=i%regions+(k%COLS)*regions;
  if(j>=WIDTH)continue;
  double value=support[i*2+measured.bit(j)];
  ev[k]=ev[k]*factor+value;
  supported|=value>0.;
 }
 __syncwarp();
 return __any_sync(0xffffffffu,supported);
}
// Read one immutable cost row. For the cached path the next row can
// be fetched while the current dual update is still in flight.
#if defined(MAXWELL_SPLIT_COVER)
constexpr int SOLVER_THREADS=128;
__device__ int solver_lane(){return threadIdx.x;}
__device__ void solver_sync(){__syncthreads();}
#elif defined(BLOCK_COVER)
constexpr int SOLVER_THREADS=256;
__device__ int solver_lane(){return threadIdx.x;}
__device__ void solver_sync(){__syncthreads();}
#else
constexpr int SOLVER_THREADS=32;
__device__ int solver_lane(){return threadIdx.x%32;}
__device__ void solver_sync(){__syncwarp();}
#endif
template<bool cached> __device__ __forceinline__ void read_cost_row(
 double *loaded,const double *matrix,const double *e,const int *perm,
 int count,int region,int row){
 const int lane=solver_lane();
 const int feature=region+(row-1)*NREGIONS;
 #pragma unroll
 for(int k=0;k<(COLS+SOLVER_THREADS-1)/SOLVER_THREADS;++k){
  int col=lane+SOLVER_THREADS*k;
  if(col<COLS){
   loaded[k]=cached?matrix[(row-1)*COLS+col]:
       -e[feature*COLS+col]/double(count>1?count:1)+(perm[region+col*NREGIONS]==feature?0.:1e-12);
  }
 }
}
// Each lane owns columns lane + SOLVER_THREADS*k for the whole assignment. Keeping
// prices and slacks local avoids two shared-memory scans per tree step.
template<bool cached> __device__ __noinline__ void solve_region(double* e,int* perm,int count,int region,Coop& s){
 constexpr int chunks=(COLS+SOLVER_THREADS-1)/SOLVER_THREADS;
 constexpr double infinity=1.7976931348623157e308;
 const int lane=solver_lane();
 double *matrix=s.costs;
 if constexpr(cached){
  for(int k=lane;k<COLS*COLS;k+=SOLVER_THREADS){
   int a=region+(k/COLS)*NREGIONS;
   int b=region+(k%COLS)*NREGIONS;
   // A short region gets one isolated dummy row and column in the solver.
   if(a>=WIDTH || b>=WIDTH){matrix[k]=a==b ? 0. : 1e12;continue;}
   matrix[k]=-e[a*COLS+k%COLS]/double(count>1?count:1)+(perm[b]==a?0.:1e-12);
  }
 }
 double price[chunks],slack[chunks];
 int previous[chunks];
 bool used[chunks];
 #pragma unroll
 for(int k=0;k<chunks;++k){
  int col=lane+SOLVER_THREADS*k;
  price[k]=0.;
  if(col<COLS){s.p[col+1]=0;s.u[col+1]=0.;}
 }
 solver_sync();
 for(int i=1;i<=COLS;++i){
  if(lane==0)s.p[0]=i;
  #pragma unroll
  for(int k=0;k<chunks;++k){
   used[k]=false;
   slack[k]=infinity;
   previous[k]=0;
  }
  int parent=0,row=i;
  double loaded[chunks];
  read_cost_row<cached>(loaded,matrix,e,perm,count,region,row);
  do{
   double delta=infinity;
   int best=COLS+1;
   double dual=s.u[row];
   #pragma unroll
   for(int k=0;k<chunks;++k){
    int col=lane+SOLVER_THREADS*k;
    if(col<COLS){
     double candidate=loaded[k]-dual-price[k];
     bool improve=!used[k] && candidate<slack[k];
     previous[k]=improve?parent:previous[k];
     slack[k]=improve?candidate:slack[k];
     double x=used[k]?infinity:slack[k];
     best=x<delta?col+1:best;
     delta=x<delta?x:delta;
    }
   }
#if defined(BLOCK_COVER) || defined(MAXWELL_SPLIT_COVER)
   // Preserve the original (cost, column) order across the solver block.
   #pragma unroll
   for(int offset=16;offset;offset/=2){
    double other=__shfl_down_sync(0xffffffffu,delta,offset);
    int column=__shfl_down_sync(0xffffffffu,best,offset);
    if(other<delta||(other==delta&&column<best)){delta=other;best=column;}
   }
   if(lane%32==0){s.minimum[lane/32]=delta;s.column[lane/32]=best;}
   __syncthreads();
   if(lane==0){
    for(int k=1;k<SOLVER_THREADS/32;++k){
     double x=s.minimum[k];int c=s.column[k];
     if(x<delta||(x==delta&&c<best)){delta=x;best=c;}
    }
    s.minimum[0]=delta;s.column[0]=best;
   }
   __syncthreads();
   delta=s.minimum[0];best=s.column[0];
#else
#if __CUDA_ARCH__ >= 800
   // Order finite doubles by raw bits after folding signed zero and
   // reversing the negative range. Compare both halves before tie-breaking.
   auto bits=__double_as_longlong(delta==0.?0.:delta);
   unsigned hi=unsigned(bits>>32)^(bits<0?~0u:0x80000000u);
   unsigned lo=unsigned(bits)^(bits<0?~0u:0u);
   unsigned h=__reduce_min_sync(0xffffffffu,hi);
   unsigned l=__reduce_min_sync(0xffffffffu,hi==h?lo:~0u);
   best=__reduce_min_sync(0xffffffffu,hi==h&&lo==l?best:COLS+1);
   delta=__shfl_sync(0xffffffffu,delta,(best-1)%32);
#else
   #pragma unroll
   for(int offset=16;offset>0;offset/=2){
    double other=__shfl_down_sync(0xffffffffu,delta,offset);
    int column=__shfl_down_sync(0xffffffffu,best,offset);
    if(other<delta||(other==delta&&column<best)){delta=other;best=column;}
   }
   delta=__shfl_sync(0xffffffffu,delta,0);
   best=__shfl_sync(0xffffffffu,best,0);
#endif
#endif
   row=s.p[best];
   if(row)read_cost_row<cached>(loaded,matrix,e,perm,count,region,row);
   // Column zero is the unmatched row i. Each other matched row
   // has exactly one owner. Zero dual steps leave all values unchanged.
   if(delta!=0.){
    if(lane==0)s.u[i]+=delta;
    #pragma unroll
    for(int k=0;k<chunks;++k){
     if(used[k]){
      s.u[s.p[lane+SOLVER_THREADS*k+1]]+=delta;
      price[k]-=delta;
     }else slack[k]-=delta;
    }
   }
   #pragma unroll
   for(int k=0;k<chunks;++k){
    if(lane+SOLVER_THREADS*k+1==best){
     used[k]=true;
     s.way[best]=previous[k];
    }
   }
   parent=best;
   solver_sync();
  }while(row!=0);
  if(lane==0){
   while(parent){
    int prev=s.way[parent];
    s.p[parent]=s.p[prev];
    parent=prev;
   }
  }
  solver_sync();
 }
 for(int j=lane;j<COLS && region+j*NREGIONS<WIDTH;j+=SOLVER_THREADS)perm[region+j*NREGIONS]=region+(s.p[j+1]-1)*NREGIONS;
 solver_sync();
}
__device__ void cover_region(double* e,int* perm,int count,int region,Coop& s){
 if(s.costs)solve_region<true>(e,perm,count,region,s);
 else solve_region<false>(e,perm,count,region,s);
}
struct CoverWorkers {
 int command,count,feedback_count;
 int terms[REGMAX];
#if REGMAX > 64
 unsigned long long supported[16][4];
#else
 unsigned long long supported[NREGIONS];
#endif
 Signal measured;
#ifdef MAXWELL_SPLIT_COVER
 unsigned sequence, finished;
#endif
};
#ifdef MAXWELL_SPLIT_COVER
// All worker blocks are simultaneously resident via cooperative launch.
// Release/acquire makes a command and completion visible across blocks.
__device__ unsigned cover_acquire(const unsigned* address) {
 unsigned value;
 asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(value) : "l"(address) : "memory");
 return value;
}
__device__ void cover_release(unsigned* address,unsigned value) {
 asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(address),"r"(value) : "memory");
}
__device__ void cover_finished(unsigned* address) {
 unsigned previous;
 asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;" : "=r"(previous) : "l"(address) : "memory");
}
__device__ void dispatch_cover(CoverWorkers& w,int command) {
 if(threadIdx.x==0){
  w.finished=0;
  w.command=command;
  cover_release(&w.sequence,w.sequence+1);
  if(command)while(cover_acquire(&w.finished)<NREGIONS)__nanosleep(64);
 }
 __syncwarp();
}
#endif

__device__ void observe_region(double* evidence,const double* support,double decay,
                               int region,const CoverWorkers& workers,
#if REGMAX > 64
                               unsigned long long* observed
#else
                               unsigned long long* observed
#endif
                               ){
 const int lane=threadIdx.x%32;
#if REGMAX > 64
 unsigned long long masks[4]={};
#else
 unsigned long long supported=0;
#endif
 for(int k=lane;k<COLS*COLS;k+=32){
  int i=region+(k/COLS)*NREGIONS;
  int j=region+(k%COLS)*NREGIONS;
  if(i>=WIDTH || j>=WIDTH)continue;
  int bit=workers.measured.bit(j);
  double value=evidence[i*COLS+k%COLS];
  for(int f=0;f<workers.feedback_count;++f){
   double addition=support[(workers.terms[f]*WIDTH+i)*2+bit];
   value=value*decay+addition;
#if REGMAX > 64
   if(addition>0.)masks[f/64]|=1ull<<(f%64);
#else
   if(addition>0.)supported|=1ull<<f;
#endif
  }
  evidence[i*COLS+k%COLS]=value;
 }
#if REGMAX > 64
 for(int k=0;k<4;++k){
  for(int offset=16;offset>0;offset/=2)
   masks[k]|=__shfl_down_sync(0xffffffffu,masks[k],offset);
  if(lane==0)observed[k]|=masks[k];
 }
#else
 for(int offset=16;offset>0;offset/=2)
  supported|=__shfl_down_sync(0xffffffffu,supported,offset);
 if(lane==0)*observed=supported;
#endif
}
__device__ void learning_agent(int n,const int*tasks,const unsigned* scenes,int episodes,unsigned*states,const int*pairs,const int*regions,const int*budgets,const int*plans,const double*weights,const double*expectations,const double*gates,const double*motor,const int*moves,int terms_stride,int limit,int*stats,const double*logits,int*permutations,double*evidence,int*evidence_counts,int*cover_updates,double feedback_half_life,int learning,const double*support,double*costs,Coop* regions_shared,CoverWorkers& workers){
#ifdef MAXWELL_SPLIT_COVER
 int job=blockIdx.x/(NREGIONS+1);
#else
 int job=blockIdx.x;
#endif
 if(job>=n)return;
 int mi=job,nr=regions[mi],slots=nr*CHAINS_PER_REGION,nq=pairs[mi],initial_budget=budgets[mi];
 const double* emb=weights+mi*QMAX*(WIDTH+1);
 const double* out=expectations+mi*terms_stride*WIDTH;
 const double* gate=gates+mi*terms_stride;
 const double* act=motor+mi*terms_stride*MOTOR_COUNT;
 RNG rng(states,job);
 int* perm=permutations+job*WIDTH;
 double* ev=evidence+job*WIDTH*COLS;
 const int warp=threadIdx.x/32,lane=threadIdx.x%32;
#ifdef MAXWELL_SPLIT_COVER
 const bool parallel=true;
 Coop& sh=regions_shared[0];
#else
#ifdef BLOCK_COVER
 const bool parallel=false;
 Coop& sh=regions_shared[0];
 if(threadIdx.x==0)sh.costs=costs?costs+job*COLS*COLS:nullptr;
 __syncthreads();
#else
 const bool parallel=blockDim.x>32;
 Coop& sh=regions_shared[warp];
 if(lane==0)sh.costs=costs?costs+(job*(blockDim.x/32)+warp)*COLS*COLS:nullptr;
 __syncwarp();
#endif
 const double decay_factor=exp2(-1./feedback_half_life);
 if(warp!=0){
  // Warp zero owns execution. Other warps update disjoint covering regions.
  for(;;){
   __syncthreads();
   if(workers.command==0)return;
#ifdef BLOCK_COVER
   cover_region(ev,perm,workers.count,0,sh);
#else
#if REGMAX > 64
   for(int region=warp;region<nr;region+=blockDim.x/32){
    if(workers.command==1)cover_region(ev,perm,workers.count,region,sh);
    else observe_region(ev,support+(mi*terms_stride)*(2*WIDTH),decay_factor,
                       region,workers,workers.supported[warp]);
   }
#else
   if(workers.command==1)cover_region(ev,perm,workers.count,warp,sh);
   else observe_region(ev,support+(mi*terms_stride)*(2*WIDTH),decay_factor,
                       warp,workers,workers.supported+warp);
#endif
#endif
   __syncthreads();
  }
 }
#endif
#ifdef MAXWELL_SPLIT_COVER
 const double decay_factor=exp2(-1./feedback_half_life);
#endif
 int ec=evidence_counts[job],totalstats[13]={0},updates=0;
 for(int episode=0;episode<episodes;++episode){
 int position=tasks[episode*2],target=tasks[episode*2+1],remaining=MOVE_LIMIT;
#ifdef SPLUS_EYES
#ifdef SPLUS_EYES_WIRING
 const unsigned* scene=scenes+job*648*WORDS;
#else
 const unsigned* scene=scenes;
#endif
#else
 const unsigned* scene=scenes+episode*GRID_SIZE*GRID_SIZE*VIEW_WORDS;
#endif
 const int start=position;
 Signal observed=measurement(scene,position,start,target);
#ifdef SPLUS_DISTANCE
 int nearest=squared_distance(position,target);
 bool success=nearest<=1;
#else
 bool success=at_target(observed,position,target);
#endif
 int counts[13]={0},active[REGMAX],budget[REGMAX];
 for(int slot=0;slot<slots;++slot)active[slot]=-1;
 for(int r=0;r<nr;++r){active[r]=activate(observed,r,nr,nq,emb,perm,rng,sh.u);budget[r]=initial_budget;}

 for(int iteration=0;iteration<limit&&remaining&&!success;++iteration){
  int multiplicity[REGMAX],qold[REGMAX],result[REGMAX],next[REGMAX],status[REGMAX],cost[REGMAX],before[REGMAX],signals[REGMAX],modes[REGMAX];
#if SIGNAL_WIDTH == 10368 || SIGNAL_WIDTH == 6144 || SIGNAL_WIDTH == 9600
  // Only the execution warp samples intentions. Keep one prediction bank
  // per candidate, beyond the cost matrices and the region workspaces.
  Signal* predictions=reinterpret_cast<Signal*>(regions_shared+(n-job)*NREGIONS)+job*REGMAX;
#else
  Signal predictions[REGMAX]{};
#endif
  bool present[REGMAX];for(int r=0;r<slots;++r){multiplicity[r]=1;present[r]=false;signals[r]=-1;modes[r]=-1;}
  for(int r=0;r<slots;++r)if(active[r]>=0)for(int previous=0;previous<r;++previous)if(active[previous]==active[r]){budget[previous]+=budget[r];budget[r]=0;active[r]=-1;++multiplicity[previous];++counts[11];break;}
  bool any=false;
  for(int r=0;r<slots;++r){int q=active[r];if(q<0)continue;any=true;present[r]=true;qold[r]=q;before[r]=budget[r];const int*t=plans+(mi*QMAX+q)*4;int c=t[0],target=t[1],s=t[2],used=t[3];if(s==1||before[r]<used){c=-1;target=-1;s=1;used=before[r];}result[r]=c;next[r]=target;status[r]=s;cost[r]=used;counts[10]+=used;active[r]=target;budget[r]=target>=0&&s==0?before[r]-used:0;
   if(s){counts[7]+=s==1;counts[8]+=s==2;counts[9]+=s==3;continue;}
   bool action=rng.uniform()<gate[c];modes[r]=action;int signal=0;if(action)signal=112+sample(act+c*MOTOR_COUNT,MOTOR_COUNT,rng);else {
    Signal prediction=sample_prediction(out+c*WIDTH,perm,rng);
#if SIGNAL_WIDTH == 10368 || SIGNAL_WIDTH == 6144 || SIGNAL_WIDTH == 9600
    if(lane==0)predictions[r]=prediction;
    __syncwarp();
#else
    predictions[r]=prediction;
#endif
   }
   signals[r]=signal;
  }
  if(!any)break;
  int action_counts[MOTOR_COUNT]={0};bool expects=false;
  for(int r=0;r<slots;++r)if(present[r]&&status[r]==0){if(modes[r])++action_counts[signals[r]-112];else expects=true;}
  int offset=iteration%slots;
  for(int k=0;k<slots&&remaining&&!success;++k){
   int slot=(offset+k)%slots;
   if(!present[slot]||status[slot]!=0||modes[slot]!=1)continue;
#ifdef SPLUS_EYES
   position=eye_move(position,moves[signals[slot]-112]);
#else
   int code=moves[signals[slot]-112],x=position%GRID_SIZE+code/3-1,y=position/GRID_SIZE+code%3-1;
   x=x<0?0:x>=GRID_SIZE?GRID_SIZE-1:x;y=y<0?0:y>=GRID_SIZE?GRID_SIZE-1:y;position=y*GRID_SIZE+x;
#endif
   observed=measurement(scene,position,start,target);
#ifdef SPLUS_DISTANCE
   nearest=min(nearest,squared_distance(position,target));
   success=nearest<=1;
#else
   success=at_target(observed,position,target);
#endif
#if SIGNAL_WIDTH == 10368 || SIGNAL_WIDTH == 6144 || SIGNAL_WIDTH == 9600
   if(moves[signals[slot]-112]>=2){
    --remaining;
#ifdef MAXWELL_SINGLE_TRANSLATION
    break;
#endif
   }
#else
   --remaining;
#endif
  }
  Signal measured=observed;
  bool pending=false;int feedback=0;
  for(int r=0;r<slots;++r)if(present[r]){
   if(status[r]==0&&modes[r]==0){++counts[4];
#if SIGNAL_WIDTH == 10368 || SIGNAL_WIDTH == 6144 || SIGNAL_WIDTH == 9600
    int exact=lane==0 && predictions[r]==measured;
    counts[5]+=__shfl_sync(0xffffffffu,exact,0);
#else
    counts[5]+=predictions[r]==measured;
#endif
    if(learning&&parallel){if(lane==0)workers.terms[feedback]=result[r];++feedback;}
    else if(learning){
    bool supported=cover_observe(ev,support+(mi*terms_stride+result[r])*(2*WIDTH),measured,nr,decay_factor);ec=ec?max(1,int(round(ec*decay_factor))):0;
    if(supported){++ec;pending=true;}}
   }
   ++counts[2];
  }
  if(feedback){
#if REGMAX > 64
   for(int i=lane;i<64;i+=32)workers.supported[i/4][i%4]=0;
#endif
   if(lane==0){workers.command=2;workers.measured=measured;workers.feedback_count=feedback;}
#ifdef MAXWELL_SPLIT_COVER
   dispatch_cover(workers,2);
#else
   __syncthreads();
#if REGMAX > 64
   for(int region=0;region<nr;region+=blockDim.x/32)
    observe_region(ev,support+(mi*terms_stride)*(2*WIDTH),decay_factor,region,workers,workers.supported[warp]);
#else
   observe_region(ev,support+(mi*terms_stride)*(2*WIDTH),decay_factor,0,workers,workers.supported);
#endif
   __syncthreads();
#endif
#if REGMAX <= 64
   unsigned long long supported=0;
   for(int region=0;region<nr;++region)supported|=workers.supported[region];
#endif
   for(int f=0;f<feedback;++f){
    ec=ec?max(1,int(round(ec*decay_factor))):0;
#if REGMAX > 64
    unsigned long long bits=0;
    for(int w=0;w<blockDim.x/32;++w)bits|=workers.supported[w][f/64];
    if(bits&(1ull<<(f%64))){++ec;pending=true;}
#else
    if(supported&(1ull<<f)){++ec;pending=true;}
#endif
   }
  }
  if(expects&&remaining&&!success){
   for(int region=0;region<nr;++region){
    for(int slot=region;slot<slots;slot+=nr){
     if(active[slot]>=0)continue;
     active[slot]=activate(measured,region,nr,nq,emb,perm,rng,sh.u);
     budget[slot]=initial_budget;
     break;
    }
   }
  }
  if(pending){
#ifdef MAXWELL_SPLIT_COVER
   if(lane==0)workers.count=ec;
   dispatch_cover(workers,1);
#else
   if(parallel || blockDim.x>32){
    if(lane==0){workers.count=ec;workers.command=1;}
    __syncthreads();
    for(int region=0;region<nr;region+=blockDim.x/32)
     cover_region(ev,perm,ec,region,sh);
    __syncthreads();
   }else{
    for(int region=0;region<nr;++region)cover_region(ev,perm,ec,region,sh);
   }
#endif
   ++updates;
  }
  ++counts[1];
 }
#ifdef SPLUS_DISTANCE
 counts[0]=proximity_points(nearest);
 counts[12]=success;
#else
 counts[0]=success;
#endif
 counts[3]=MOVE_LIMIT-remaining;counts[6]=counts[0]?counts[3]:0;for(int j=0;j<13;++j)totalstats[j]+=counts[j];
 }
#ifdef MAXWELL_SPLIT_COVER
 dispatch_cover(workers,0);
#else
 if(blockDim.x>32){
  if(lane==0)workers.command=0;
  __syncthreads();
 }
#endif
 if(threadIdx.x==0){for(int j=0;j<13;++j)stats[job*13+j]+=totalstats[j];evidence_counts[job]=ec;cover_updates[job]+=updates;states[625*job+624]=rng.index;}
}

extern "C" __global__ void prepare_support(int n,const double* logits,double*support){int k=blockIdx.x*blockDim.x+threadIdx.x;if(k>=n)return;double z=logits[k];for(int y=0;y<2;++y){double loss=fmax(z,0.)-z*y+log1p(exp(-fabs(z)));support[k*2+y]=fmax(0.,log(2.)-loss);}}

#if defined(MAXWELL_SPLIT_COVER)
#define EYES_LAUNCH __launch_bounds__(128)
#elif NREGIONS > 8
#define EYES_LAUNCH __launch_bounds__((NREGIONS>16?16:NREGIONS)*32)
#else
#define EYES_LAUNCH
#endif
extern "C" __global__ EYES_LAUNCH void learning_population(int n,const int*tasks,const unsigned* scenes,int episodes,unsigned*states,const int*pairs,const int*regions,const int*budgets,const int*plans,const double*weights,const double*expectations,const double*gates,const double*motor,const int*moves,int terms_stride,int limit,int*stats,const double*logits,int*permutations,double*evidence,int*evidence_counts,int*cover_updates,double feedback_half_life,int learning,const double*support,double*costs
#ifdef MAXWELL_SPLIT_COVER
 ,CoverWorkers* shared_workers
#endif
 ){
#ifdef MAXWELL_SPLIT_COVER
 static_assert(NREGIONS==12 && WIDTH==9600,"Specialist split-cover kernel");
 static_assert(sizeof(CoverWorkers)<=2048,"Insufficient command storage");
 const int job=blockIdx.x/(NREGIONS+1);
 const int role=blockIdx.x%(NREGIONS+1);
 CoverWorkers& shared=*reinterpret_cast<CoverWorkers*>(reinterpret_cast<char*>(shared_workers)+job*2048);
 Coop* work=reinterpret_cast<Coop*>(costs+n*NREGIONS*COLS*COLS)+job*NREGIONS;
 if(role==0){
  if(threadIdx.x<32) learning_agent(n,tasks,scenes,episodes,states,pairs,regions,budgets,plans,weights,expectations,gates,motor,moves,terms_stride,limit,stats,logits,permutations,evidence,evidence_counts,cover_updates,feedback_half_life,learning,support,costs,work,shared);
  return;
 }
 const int region=role-1;
 Coop& coop=work[region];
 double* ev=evidence+job*WIDTH*COLS;
 int* perm=permutations+job*WIDTH;
 if(threadIdx.x==0)coop.costs=costs+(job*NREGIONS+region)*COLS*COLS;
 __shared__ int command;
 unsigned last=0;
 const double factor=exp2(-1./feedback_half_life);
 for(;;){
  if(threadIdx.x==0){
   unsigned next;
   do{next=cover_acquire(&shared.sequence);if(next==last)__nanosleep(64);}while(next==last);
   last=next;
   command=shared.command;
  }
  __syncthreads();
  if(!command)return;
  if(command==1)cover_region(ev,perm,shared.count,region,coop);
  else if(threadIdx.x<32)observe_region(ev,support+job*terms_stride*(2*WIDTH),factor,
                                      region,shared,shared.supported+region);
  __threadfence();
  __syncthreads();
  if(threadIdx.x==0)cover_finished(&shared.finished);
  __syncthreads();
 }
#else
#if SIGNAL_WIDTH == 10368 || SIGNAL_WIDTH == 6144 || SIGNAL_WIDTH == 9600
 Coop* sh=reinterpret_cast<Coop*>(costs+n*(blockDim.x/32)*COLS*COLS)+blockIdx.x*NREGIONS;
#elif defined(SPLUS_EYES)
 extern __shared__ Coop sh[];
#else
 __shared__ Coop sh[NREGIONS];
#endif
 __shared__ CoverWorkers workers;learning_agent(n,tasks,scenes,episodes,states,pairs,regions,budgets,plans,weights,expectations,gates,motor,moves,terms_stride,limit,stats,logits,permutations,evidence,evidence_counts,cover_updates,feedback_half_life,learning,support,costs,sh,workers);
#endif
}

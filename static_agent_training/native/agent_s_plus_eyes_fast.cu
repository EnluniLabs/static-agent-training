// MT19937 takes words i-624, i-623 and i-227. Up to 227 words
// can be advanced simultaneously. Ring reads 0..620 and writes 624..847
// of each 1024-word window do not overlap, even across ring wraparound.
// All candidates begin at the same Python seed. Their offsets subsequently
// diverge. Tempering is deferred until the corresponding uniform is used.
extern "C" __global__ void mt(const unsigned* seed,unsigned* bank,int size){
 __shared__ unsigned ring[1024];
 int lane=threadIdx.x;
 for(int j=lane;j<624;j+=224)ring[j]=seed[j];
 __syncthreads();
 for(int off=0;off<size;off+=224){
  int j=lane+off;
  unsigned y=(ring[j&1023]&0x80000000u)|(ring[(j+1)&1023]&0x7fffffffu);
  unsigned word=ring[(j+397)&1023]^(y>>1)^((y&1)?0x9908b0dfu:0u);
  ring[(j+624)&1023]=word;
  if(j<size)bank[j]=word;
  __syncthreads();
 }
}

// Exact 12-region frozen Maxwell path. No lifetime learning here.
extern "C" __global__ void fast_frozen(const int* tasks, int episodes, const unsigned* scenes,int scene_stride,
 const int* pairs,const int* budgets,const int4* plans,const double* weights,const double* outputs,
 const double* gates,const double* motor,int terms,int* stats,const unsigned* bank,int draw_cap,int cap){
 RNG stream(const_cast<unsigned*>(bank),0);
 int job=blockIdx.x, r=threadIdx.x/32, lane=threadIdx.x%32, nq=pairs[job];
 const unsigned* scene=scenes+job*scene_stride;
 const double* w=weights+job*9601*QQ;
 __shared__ int active[48],budget[48],signal[48],pred[48],seek[12],slot[12];
 __shared__ double scratch[12][QQ];
 __shared__ int pos,stop,idx,remaining,nearest;
 const int moves[]={0,1,2,5,8,10};
 int count[13]={};
 if(threadIdx.x==0)idx=0;
 for(int e=0;e<episodes;e++){
  const int goal=tasks[2*e+1];
  if(threadIdx.x<48)active[threadIdx.x]=-1;
  if(threadIdx.x==0){
   pos=tasks[2*e];remaining=cap;nearest=squared_distance(pos,goal);stop=0;
   for(int j=0;j<12;j++){slot[j]=j;seek[j]=idx++;}
  }
  __syncthreads();
  for(int it=0;it<=64;it++){
   if(slot[r]>=0 && idx<=draw_cap){
    const unsigned* obs=scene+pos*300;
    const unsigned* target=scene+goal*300;
    for(int q=lane;q<nq;q+=32){
     double x=0.;
     #pragma unroll 8
     for(int j=0;j<400;j++){
      int b=j*12+r;
      if((obs[b/32]>>(b%32))&1)x+=w[(b+1)*QQ+q];
     }
     #pragma unroll 8
     for(int j=400;j<800;j++){
      int b=j*12+r;
      if((target[b/32]>>(b%32))&1)x+=w[(b+1)*QQ+q];
     }
     scratch[r][q]=x+w[q];
    }
    __syncwarp();
    if(lane==0){
     double* p=scratch[r];
     double peak=-1.7976931348623157e308,total=0.;
     for(int q=0;q<nq;q++)peak=fmax(peak,p[q]);
     for(int q=0;q<nq;q++){p[q]=exp(p[q]-peak);total+=p[q];}
     for(int q=0;q<nq;q++)p[q]/=total;
     total=0.;
     for(int q=0;q<nq;q++)total+=p[q];
     double threshold=stream.at(2*seek[r])*total, sum=0.;
     int a=nq-1;
     for(int q=0;q<nq-1;q++){sum+=p[q];if(threshold<sum){a=q;break;}}
     active[slot[r]]=a;budget[slot[r]]=budgets[job];
    }
   }
   __syncthreads();
   if(threadIdx.x==0){
    bool any=false,expects=false;
    if(it<64 && nearest>1 && remaining && idx<=draw_cap){
     for(int j=0;j<48;j++)if(active[j]>=0){
      for(int k=0;k<j;k++)if(active[k]==active[j]){
       budget[k]+=budget[j];active[j]=-1;++count[11];break;
      }
     }
     for(int j=0;j<48;j++){
      signal[j]=-1;pred[j]=-1;
      int q=active[j];if(q<0)continue;
      any=true;count[2]++;
      int4 p=plans[job*QQ+q];
      if(p.z==1||budget[j]<p.w){count[10]+=budget[j];active[j]=-1;count[7]++;continue;}
      count[10]+=p.w; active[j]=p.y;budget[j]=(p.y>=0&&p.z==0)?budget[j]-p.w:0;
      if(p.z){count[8]+=p.z==2;count[9]+=p.z==3;continue;}
      if(idx+2>draw_cap){idx=draw_cap+1;break;}
      int c=job*terms+p.x;
      if(stream.at(2*(idx++))<gates[c]){
       double total=0.,cum=0.;
       for(int k=0;k<6;k++)total+=motor[c*6+k];
       double u=stream.at(2*(idx++))*total;
       int m=5;
       for(int k=0;k<5;k++){cum+=motor[c*6+k];if(u<cum){m=k;break;}}
       signal[j]=moves[m];
      }else{
       expects=true;count[4]++;pred[j]=idx;idx+=9600;signal[j]=-c-2;
       if(idx>draw_cap)break;
      }
     }
     if(any && idx<=draw_cap){
      count[1]++;
      for(int k=0;k<48&&nearest>1;k++){
       int a=signal[(it+k)%48];if(a<0)continue;
       pos=eye_move(pos,a);nearest=min(nearest,squared_distance(pos,goal));
       if(a>=2){remaining--;break;}
      }
      if(expects){
       for(int j=0;j<48;j++)if(pred[j]>=0){
        const double *p=outputs+(-signal[j]-2)*9600;
        bool match=true;
        for(int b=0;b<9600;b++){
         int actual=(scene[(b<4800?pos:goal)*300+b/32]>>(b%32))&1;
         if((stream.at(2*(pred[j]+b))<p[b])!=actual){match=false;break;}
        }
        count[5]+=match;
       }
      }
      for(int j=0;j<12;j++){
       slot[j]=-1;
       if(expects&&remaining&&nearest>1)for(int k=j;k<48;k+=12)if(active[k]<0){
        slot[j]=k;seek[j]=idx++;break;
       }
      }
     }
    }
    stop=!any||idx>draw_cap||!remaining||nearest<=1;
   }
   __syncthreads();
   if(stop)break;
  }
  if(idx>draw_cap){if(threadIdx.x==0)stats[job*13]=-1;return;}
  if(threadIdx.x==0){
   count[0]+=proximity_points(nearest);count[12]+=nearest<=1;
   count[3]+=cap-remaining;count[6]+=cap-remaining;
  }
  __syncthreads();
 }
 if(threadIdx.x==0)for(int j=0;j<13;j++)stats[job*13+j]=count[j];
}

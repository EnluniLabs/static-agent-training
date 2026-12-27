// Light-grid bridge: retained lambda routing with 24 live slots per six-region bank.
#ifndef BRIDGE_LIGHT_GRID
#define BRIDGE_LIGHT_GRID 0
#endif
#ifdef LIGHT_VALUES
__device__ __constant__ int bridge_light_signals[81]={LIGHT_VALUES};
#endif
#ifndef BRIDGE_GRID_2D
#define BRIDGE_GRID_2D 0
#endif
__device__ int bridge_observation(int position,int goal){
#if BRIDGE_LIGHT_GRID
 return (bridge_light_signals[position]<<12)|bridge_light_signals[goal];
#elif BRIDGE_GRID_2D
 int x=position%7-3,y=position/7-3,gx=goal%7-3,gy=goal/7-3,cells=0;const int dx[]={-1,1,0,0},dy[]={0,0,-1,1};
 for(int i=0;i<4;++i){int xx=x+dx[i],yy=y+dy[i];cells=(cells<<2)|((xx< -3||xx>3||yy< -3||yy>3)?2:int(xx==gx&&yy==gy));}
 return (balanced(gx-x)<<16)|(balanced(gy-y)<<8)|cells;
#else
 return observation(position,goal);
#endif
}
// Appended to resident S utility source. Frozen controller routes internally only.
__device__ void transition(const int*plan,int q,int available,int&c,int&next,int&status,int&cost){const int*t=plan+q*4;c=t[0];next=t[1];status=t[2];cost=t[3];if(status==1||available<cost){c=-1;next=-1;status=1;cost=available;}}
extern "C" __global__ void bridge_lifetime(int n,const int*model_index,const int*tasks,unsigned*states,int banks,const int*module_map,const int*pairs,const int*regions,const int*budgets,const int*plans,const double*weights,const double*expectations,const double*gates,const double*motor,const double*routing,const int*target_counts,int target_stride,const int*moves,int terms_stride,int limit,int*stats,int*traces,int*trace_count){
 int job=blockIdx.x*blockDim.x+threadIdx.x;if(job>=n)return;int mi=model_index[job],ctrl=module_map[mi*(banks+1)+banks],position=tasks[job*2],goal=tasks[job*2+1],remaining=12,records=0,counts[14]={0};RNG rng(states,n,job);int active[48],capacity[48],offset[4],module[4],slots=0;
 for(int p=0;p<banks;++p){module[p]=module_map[mi*(banks+1)+p];offset[p]=slots;for(int r=0;r<regions[module[p]]*4;++r){active[slots]=-1;capacity[slots]=0;++slots;}}
 int obs=bridge_observation(position,goal),current=-1,bridge_budget=budgets[ctrl],bridge_active[48],bridge_capacity[48];if(regions[ctrl]==1)current=activate(obs,0,regions[ctrl],pairs[ctrl],weights+ctrl*QMAX*25,rng);else for(int r=0;r<regions[ctrl];++r){bridge_active[r]=activate(obs,r,regions[ctrl],pairs[ctrl],weights+ctrl*QMAX*25,rng);bridge_capacity[r]=budgets[ctrl];}
 for(int iteration=0;iteration<limit&&remaining&&position!=goal;++iteration){int first_record=records,pending=-1;
  if(current>=0){int q=current,before=bridge_budget,c,next,status,cost;transition(plans+ctrl*QMAX*4,q,before,c,next,status,cost);counts[5]+=cost;bridge_budget=before-cost;current=next;int target=-1;
   if(status){counts[6]+=status==1;counts[7]+=status==2;counts[48]+=status==3;current=-1;bridge_budget=0;}
   else {target=sample(routing+(mi*terms_stride+c)*target_stride,target_counts[mi],rng);++counts[11];int begin=0;
    for(int p=0;p<banks;++p){int nq=pairs[module[p]];if(target>=begin&&target<begin+nq){int qnext=target-begin,s=-1,lo=offset[p],hi=lo+regions[module[p]]*4;for(int k=lo;k<hi;++k)if(active[k]==qnext){s=k;break;}if(s<0)for(int k=lo;k<hi;++k)if(active[k]<0){s=k;break;}if(s>=0){if(active[s]==qnext){capacity[s]+=budgets[module[p]];++counts[4];}else{active[s]=qnext;capacity[s]=budgets[module[p]];}}break;}begin+=nq;}
    if(target>=target_counts[mi]-pairs[ctrl])pending=target-(target_counts[mi]-pairs[ctrl]);
   }
#if TRACE
   int*v=traces+(job*limit*(48+REGMAX)+records)*19;int values[]={0,iteration,-1,0,q,c,next,status,-1,-1,target,cost,before,before-cost,1,0,0,-1,-1};for(int k=0;k<19;++k)v[k]=values[k];
#endif
   ++records;
  }
  if(regions[ctrl]>1){int multiplicity[48],arrivals[48],arrival_count=0;for(int r=0;r<regions[ctrl];++r)multiplicity[r]=1;
   for(int r=0;r<regions[ctrl];++r)if(bridge_active[r]>=0)for(int previous=0;previous<r;++previous)if(bridge_active[previous]==bridge_active[r]){bridge_capacity[previous]+=bridge_capacity[r];bridge_capacity[r]=0;bridge_active[r]=-1;++multiplicity[previous];++counts[4];break;}
   for(int r=0;r<regions[ctrl];++r){int q=bridge_active[r];if(q<0)continue;int before=bridge_capacity[r],c,next,status,cost;transition(plans+ctrl*QMAX*4,q,before,c,next,status,cost);counts[5]+=cost;bridge_active[r]=next;bridge_capacity[r]=next>=0&&status==0?before-cost:0;int target=-1;
    if(status){counts[6]+=status==1;counts[7]+=status==2;counts[48]+=status==3;}
    else{target=sample(routing+(mi*terms_stride+c)*target_stride,target_counts[mi],rng);++counts[11];int begin=0;for(int p=0;p<banks;++p){int nq=pairs[module[p]];if(target>=begin&&target<begin+nq){int qnext=target-begin,s=-1,lo=offset[p],hi=lo+regions[module[p]]*4;for(int k=lo;k<hi;++k)if(active[k]==qnext){s=k;break;}if(s<0)for(int k=lo;k<hi;++k)if(active[k]<0){s=k;break;}if(s>=0){if(active[s]==qnext){capacity[s]+=budgets[module[p]];++counts[4];}else{active[s]=qnext;capacity[s]=budgets[module[p]];}}break;}begin+=nq;}if(target>=target_counts[mi]-pairs[ctrl])arrivals[arrival_count++]=target-(target_counts[mi]-pairs[ctrl]);}
#if TRACE
    int*v=traces+(job*1*limit*(48+REGMAX)+records)*19;int values[]={0,iteration,-1,r,q,c,next,status,-1,-1,target,cost,before,before-cost,multiplicity[r],0,0,-1,-1};for(int k=0;k<19;++k)v[k]=values[k];
#endif
    ++records;
   }
   for(int k=0;k<arrival_count;++k){int slot=-1;for(int r=0;r<regions[ctrl];++r)if(bridge_active[r]==arrivals[k]){slot=r;break;}if(slot>=0){bridge_capacity[slot]+=budgets[ctrl];++counts[4];}else{for(int r=0;r<regions[ctrl];++r)if(bridge_active[r]<0){slot=r;break;}if(slot>=0){bridge_active[slot]=arrivals[k];bridge_capacity[slot]=budgets[ctrl];}}}
  }
  int signals[48],modes[48],emitted_record[48];bool present[48];for(int s=0;s<slots;++s){signals[s]=-1;modes[s]=-1;present[s]=false;emitted_record[s]=-1;}
  for(int p=0;p<banks;++p){int m=module[p],begin=offset[p],nr=regions[m]*4,multiplicity[48];for(int r=0;r<nr;++r)multiplicity[r]=1;
   for(int r=0;r<nr;++r)if(active[begin+r]>=0)for(int previous=0;previous<r;++previous)if(active[begin+previous]==active[begin+r]){capacity[begin+previous]+=capacity[begin+r];capacity[begin+r]=0;active[begin+r]=-1;++multiplicity[previous];++counts[4];break;}
   for(int r=0;r<nr;++r){int s=begin+r,q=active[s];if(q<0)continue;int before=capacity[s],c,next,status,cost;transition(plans+m*QMAX*4,q,before,c,next,status,cost);counts[5]+=cost;active[s]=next;capacity[s]=next>=0&&status==0?before-cost:0;int signal=-1,mode=-1;
    if(status){counts[6]+=status==1;counts[7]+=status==2;counts[48]+=status==3;}
    else {present[s]=true;mode=rng.uniform()<gates[m*terms_stride+c];signal=0;if(mode)signal=112+sample(motor+(m*terms_stride+c)*12,12,rng);else for(int j=0;j<24;++j)signal=(signal<<1)|(rng.uniform()<expectations[(m*terms_stride+c)*24+j]);signals[s]=signal;modes[s]=mode;emitted_record[s]=records;}
#if TRACE
    int*v=traces+(job*limit*(48+REGMAX)+records)*19;int values[]={0,iteration,p,r,q,c,next,status,signal,mode,-1,cost,before,before-cost,multiplicity[r],0,0,-1,-1};for(int k=0;k<19;++k)v[k]=values[k];
#endif
    ++records;
   }
  }
  bool expects=false;int actions[12]={0};for(int s=0;s<slots;++s)if(present[s]){if(modes[s])++actions[signals[s]-112];else expects=true;}
#if BRIDGE_GRID_2D || BRIDGE_LIGHT_GRID
  // Same rotating emitter-slot execution as the native SGrid2D adapter.
  int rotation=slots?iteration%slots:0;
  for(int k=0;k<slots&&remaining&&position!=goal;++k){int slot=(rotation+k)%slots;if(!present[slot]||modes[slot]!=1)continue;
   int code=moves[signals[slot]-112],x=position%9+code/11-5,y=position/9+code%11-5;x=x<0?0:x>8?8:x;y=y<0?0:y>8?8:y;position=y*9+x;--remaining;
  }
#else
  for(int a=0;a<9;++a)for(int k=0;k<actions[a]&&remaining&&position!=goal;++k){position+=moves[a];position=position< -20?-20:position>20?20:position;--remaining;}
#endif
  int measured=expects?bridge_observation(position,goal):-1;
  for(int s=0;s<slots;++s)if(present[s]&&modes[s]==0){int mismatch=__popc(unsigned(signals[s]^measured));++counts[9];counts[10]+=mismatch==0;counts[13]+=24-mismatch;
#if TRACE
   int*v=traces+(job*limit*(48+REGMAX)+emitted_record[s])*19;v[17]=measured;v[18]=mismatch;
#endif
  }
  if(measured>=0&&remaining&&position!=goal){obs=measured;
   for(int p=0;p<banks;++p){int m=module[p],nr=regions[m]*4,begin=offset[p];bool local=false;for(int r=0;r<nr;++r)local|=present[begin+r]&&modes[begin+r]==0;
    if(local)for(int r=0;r<nr;++r)if(active[begin+r]<0){active[begin+r]=activate(obs,r%regions[m],regions[m],pairs[m],weights+m*QMAX*25,rng);capacity[begin+r]=budgets[m];}
   }
   if(regions[ctrl]==1&&current<0&&pending<0){current=activate(obs,0,1,pairs[ctrl],weights+ctrl*QMAX*25,rng);bridge_budget=budgets[ctrl];}
   if(regions[ctrl]>1)for(int r=0;r<regions[ctrl];++r)if(bridge_active[r]<0){bridge_active[r]=activate(obs,r,regions[ctrl],pairs[ctrl],weights+ctrl*QMAX*25,rng);bridge_capacity[r]=budgets[ctrl];}
  }
  if(pending>=0)current=pending;bool any=false;for(int s=0;s<slots;++s)any|=active[s]>=0;
  if(regions[ctrl]==1&&current<0&&!any&&remaining&&position!=goal){obs=bridge_observation(position,goal);current=activate(obs,0,1,pairs[ctrl],weights+ctrl*QMAX*25,rng);bridge_budget=budgets[ctrl];}
  if(regions[ctrl]>1&&!any&&remaining&&position!=goal){bool bridge_any=false;for(int r=0;r<regions[ctrl];++r)bridge_any|=bridge_active[r]>=0;if(!bridge_any){obs=bridge_observation(position,goal);for(int r=0;r<regions[ctrl];++r){bridge_active[r]=activate(obs,r,regions[ctrl],pairs[ctrl],weights+ctrl*QMAX*25,rng);bridge_capacity[r]=budgets[ctrl];}}}
#if TRACE
  for(int k=first_record;k<records;++k){int*v=traces+(job*limit*(48+REGMAX)+k)*19;v[15]=position;v[16]=12-remaining;}
#endif
  ++counts[1];
 }
 counts[0]=position==goal;counts[2]=12-remaining;counts[3]=records;for(int k=0;k<14;++k)stats[job*14+k]=counts[k];trace_count[job]=records;states[624*n+job]=rng.index;
}

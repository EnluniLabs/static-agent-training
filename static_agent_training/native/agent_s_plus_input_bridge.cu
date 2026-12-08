// Input-only S+ bridge covering; all bank reads and internal heads are frozen.
__device__ void cover_solve(double*e,int*perm,int count,int regions){
 for(int region=0;region<regions;++region){int features[24],n=0;for(int j=region;j<24;j+=regions)features[n++]=j;
 double u[25]={0},v[25]={0};int p[25]={0},way[25]={0};
 for(int i=1;i<=n;++i){p[0]=i;int j0=0;double minv[25];bool used[25]={false};for(int j=0;j<=n;++j)minv[j]=1.7976931348623157e308;
 do{used[j0]=true;int i0=p[j0],j1=0;double delta=1.7976931348623157e308;
 for(int j=1;j<=n;++j)if(!used[j]){double cur=-e[features[i0-1]*24+features[j-1]]/double(count>1?count:1)+(perm[features[j-1]]==features[i0-1]?0.:1e-12)-u[i0]-v[j];if(cur<minv[j]){minv[j]=cur;way[j]=j0;}if(minv[j]<delta){delta=minv[j];j1=j;}}
 for(int j=0;j<=n;++j)if(used[j]){u[p[j]]+=delta;v[j]-=delta;}else minv[j]-=delta;j0=j1;
 }while(p[j0]!=0);
 do{int j1=way[j0];p[j0]=p[j1];j0=j1;}while(j0);
 }
 for(int j=1;j<=n;++j)perm[features[j-1]]=features[p[j]-1];
 }
}
__device__ int cover_activate(int obs,int pairs,const double*w,const int*perm,RNG&rng){double p[QMAX],peak=-1.7976931348623157e308;for(int q=0;q<pairs;++q){const double*row=w+q*25;double v=0.;for(int j=0;j<24;++j)if((obs>>(23-j))&1)v+=row[perm[j]+1];v+=row[0];p[q]=v;if(v>peak)peak=v;}double total=0.;for(int q=0;q<pairs;++q){p[q]=exp(p[q]-peak);total+=p[q];}for(int q=0;q<pairs;++q)p[q]/=total;return sample(p,pairs,rng);}
// Grid mode changes only environment physics/observations, not agent execution.
#ifndef BRIDGE_GRID_2D
#define BRIDGE_GRID_2D 0
#endif
__device__ int bridge_observation(int position,int goal){
#if BRIDGE_GRID_2D
 int x=position%7-3,y=position/7-3,gx=goal%7-3,gy=goal/7-3,cells=0;const int dx[]={-1,1,0,0},dy[]={0,0,-1,1};
 for(int i=0;i<4;++i){int xx=x+dx[i],yy=y+dy[i];cells=(cells<<2)|((xx< -3||xx>3||yy< -3||yy>3)?2:int(xx==gx&&yy==gy));}
 return (balanced(gx-x)<<16)|(balanced(gy-y)<<8)|cells;
#else
 return observation(position,goal);
#endif
}
// Appended to resident S utility source. Frozen controller routes internally only.
__device__ void transition(const int*plan,int q,int available,int&c,int&next,int&status,int&cost){const int*t=plan+q*4;c=t[0];next=t[1];status=t[2];cost=t[3];if(status==1||available<cost){c=-1;next=-1;status=1;cost=available;}}
extern "C" __global__ void bridge_input_lifetime(int n,int episodes,const int*model_index,const int*tasks,unsigned*states,int banks,const int*module_map,const int*pairs,const int*regions,const int*budgets,const int*plans,const double*weights,const double*expectations,const double*gates,const double*motor,const double*routing,const int*target_counts,int target_stride,const int*moves,int terms_stride,int limit,int*stats,int*traces,int*trace_count,const double*logits,int*permutations,double*evidence,int*evidence_counts,int*cover_updates,double half_life,int learn){
 int job=blockIdx.x*blockDim.x+threadIdx.x;if(job>=n)return;int mi=model_index[job],ctrl=module_map[mi*(banks+1)+banks],records=0,counts[14]={0};RNG rng(states,n,job);int* perm=permutations+job*24;double* ev=evidence+job*576;int ec=evidence_counts[job],updates=0;double decay=exp2(-1./half_life);for(int episode=0;episode<episodes;++episode){int position=tasks[(job*episodes+episode)*2],goal=tasks[(job*episodes+episode)*2+1],remaining=12;int active[8],capacity[8],offset[4],module[4],slots=0;
 for(int p=0;p<banks;++p){module[p]=module_map[mi*(banks+1)+p];offset[p]=slots;for(int r=0;r<regions[module[p]];++r){active[slots]=-1;capacity[slots]=0;++slots;}}
 int obs=bridge_observation(position,goal),current=cover_activate(obs,pairs[ctrl],weights+ctrl*QMAX*25,perm,rng),bridge_budget=budgets[ctrl];
 for(int iteration=0;iteration<limit&&remaining&&position!=goal;++iteration){int first_record=records,pending=-1;
  if(current>=0){int q=current,before=bridge_budget,c,next,status,cost;transition(plans+ctrl*QMAX*4,q,before,c,next,status,cost);counts[5]+=cost;bridge_budget=before-cost;current=next;int target=-1;
   if(status){counts[6]+=status==1;counts[7]+=status==2;counts[8]+=status==3;current=-1;bridge_budget=0;}
   else {target=sample(routing+(mi*terms_stride+c)*target_stride,target_counts[mi],rng);++counts[11];int begin=0;
    for(int p=0;p<banks;++p){int nq=pairs[module[p]];if(target>=begin&&target<begin+nq){int qnext=target-begin,s=offset[p];if(active[s]==qnext){capacity[s]+=budgets[module[p]];++counts[4];}else{active[s]=qnext;capacity[s]=budgets[module[p]];}break;}begin+=nq;}
    if(target>=target_counts[mi]-pairs[ctrl])pending=target-(target_counts[mi]-pairs[ctrl]);
   }
#if TRACE
   int*v=traces+(job*episodes*limit*9+records)*19;int values[]={episode,counts[1],-1,0,q,c,next,status,-1,-1,target,cost,before,before-cost,1,0,0,-1,-1};for(int k=0;k<19;++k)v[k]=values[k];
#endif
   ++records;
  }
  int signals[8],modes[8],emitted_record[8],emitted_module[8],emitted_term[8];bool pending_cover=false;bool present[8];for(int s=0;s<slots;++s){signals[s]=-1;modes[s]=-1;present[s]=false;emitted_record[s]=-1;}
  for(int p=0;p<banks;++p){int m=module[p],begin=offset[p],nr=regions[m],multiplicity[8];for(int r=0;r<nr;++r)multiplicity[r]=1;
   for(int r=0;r<nr;++r)if(active[begin+r]>=0)for(int previous=0;previous<r;++previous)if(active[begin+previous]==active[begin+r]){capacity[begin+previous]+=capacity[begin+r];capacity[begin+r]=0;active[begin+r]=-1;++multiplicity[previous];++counts[4];break;}
   for(int r=0;r<nr;++r){int s=begin+r,q=active[s];if(q<0)continue;int before=capacity[s],c,next,status,cost;transition(plans+m*QMAX*4,q,before,c,next,status,cost);counts[5]+=cost;active[s]=next;capacity[s]=next>=0&&status==0?before-cost:0;int signal=-1,mode=-1;
    if(status){counts[6]+=status==1;counts[7]+=status==2;counts[8]+=status==3;}
    else {present[s]=true;emitted_module[s]=m;emitted_term[s]=c;mode=rng.uniform()<gates[m*terms_stride+c];signal=0;if(mode)signal=112+sample(motor+(m*terms_stride+c)*9,9,rng);else for(int j=0;j<24;++j)signal=(signal<<1)|(rng.uniform()<expectations[(m*terms_stride+c)*24+j]);signals[s]=signal;modes[s]=mode;emitted_record[s]=records;}
#if TRACE
    int*v=traces+(job*episodes*limit*9+records)*19;int values[]={episode,counts[1],p,r,q,c,next,status,signal,mode,-1,cost,before,before-cost,multiplicity[r],0,0,-1,-1};for(int k=0;k<19;++k)v[k]=values[k];
#endif
    ++records;
   }
  }
  bool expects=false;int actions[9]={0};for(int s=0;s<slots;++s)if(present[s]){if(modes[s])++actions[signals[s]-112];else expects=true;}
#if BRIDGE_GRID_2D
  // Same rotating emitter-slot execution as the native SGrid2D adapter.
  int rotation=slots?iteration%slots:0;
  for(int k=0;k<slots&&remaining&&position!=goal;++k){int slot=(rotation+k)%slots;if(!present[slot]||modes[slot]!=1)continue;
   int code=moves[signals[slot]-112],x=position%7+code/3-1,y=position/7+code%3-1;x=x<0?0:x>6?6:x;y=y<0?0:y>6?6:y;position=y*7+x;--remaining;
  }
#else
  for(int a=0;a<9;++a)for(int k=0;k<actions[a]&&remaining&&position!=goal;++k){position+=moves[a];position=position< -20?-20:position>20?20:position;--remaining;}
#endif
  int measured=expects?bridge_observation(position,goal):-1;
  for(int s=0;s<slots;++s)if(present[s]&&modes[s]==0){int mismatch=__popc(unsigned(signals[s]^measured));++counts[9];counts[10]+=mismatch==0;counts[13]+=24-mismatch;
   if(learn){for(int k=0;k<576;++k)ev[k]*=decay;ec=ec?max(1,int(round(ec*decay))):0;bool supported=false;
    for(int i=0;i<24;++i){double z=logits[(emitted_module[s]*terms_stride+emitted_term[s])*24+i];for(int j=0;j<24;++j){int y=(measured>>(23-j))&1;double value=fmax(0.,log(2.)-(fmax(z,0.)-z*y+log1p(exp(-fabs(z)))));ev[i*24+j]+=value;supported|=value>0.;}}
    if(supported){++ec;pending_cover=true;}
   }

#if TRACE
   int*v=traces+(job*episodes*limit*9+emitted_record[s])*19;v[17]=measured;v[18]=mismatch;
#endif
  }
  if(measured>=0&&remaining&&position!=goal){obs=measured;
   for(int p=0;p<banks;++p){int m=module[p],nr=regions[m],begin=offset[p];bool local=false;for(int r=0;r<nr;++r)local|=present[begin+r]&&modes[begin+r]==0;
    if(local)for(int r=0;r<nr;++r)if(active[begin+r]<0){active[begin+r]=activate(obs,r,nr,pairs[m],weights+m*QMAX*25,rng);capacity[begin+r]=budgets[m];}
   }
   if(current<0&&pending<0){current=cover_activate(obs,pairs[ctrl],weights+ctrl*QMAX*25,perm,rng);bridge_budget=budgets[ctrl];}
  }
  if(pending>=0)current=pending;bool any=false;for(int s=0;s<slots;++s)any|=active[s]>=0;
  if(current<0&&!any&&remaining&&position!=goal){obs=bridge_observation(position,goal);current=cover_activate(obs,pairs[ctrl],weights+ctrl*QMAX*25,perm,rng);bridge_budget=budgets[ctrl];}
#if TRACE
  for(int k=first_record;k<records;++k){int*v=traces+(job*episodes*limit*9+k)*19;v[15]=position;v[16]=12-remaining;}
#endif
  if(pending_cover){cover_solve(ev,perm,ec,1);++updates;}
  ++counts[1];
 }
 counts[0]+=position==goal;counts[2]+=12-remaining;}evidence_counts[job]=ec;cover_updates[job]=updates;counts[3]=records;for(int k=0;k<14;++k)stats[job*14+k]=counts[k];trace_count[job]=records;states[624*n+job]=rng.index;
}

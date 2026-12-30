#include <cmath>
#include <algorithm>
#include <numeric>
#include <cstring>
#include <vector>
#include <cstdint>
using namespace std;
struct R {
    unsigned state[624]; int i;
    void twist() {
        for(int j=0;j<227;j++) {
            unsigned y=(state[j]&0x80000000u)|(state[j+1]&0x7fffffffu);
            state[j]=state[j+397]^(y>>1)^((y&1)?0x9908b0dfu:0u);
        }
        for(int j=227;j<623;j++){
            unsigned y=(state[j]&0x80000000u)|(state[j+1]&0x7fffffffu);
            state[j]=state[j-227]^(y>>1)^((y&1)?0x9908b0dfu:0u);
        }
        unsigned y=(state[623]&0x80000000u)|(state[0]&0x7fffffffu);
        state[623]=state[396]^(y>>1)^((y&1)?0x9908b0dfu:0u);
        i=0;
    }
    unsigned word() {
        if(i==624)twist();
        unsigned y=state[i++];
        y^=y>>11;y^=(y<<7)&0x9d2c5680u;y^=(y<<15)&0xefc60000u;
        return y^(y>>18);
    }
    uint64_t anchor=0,key=0;
    bool aligned=false;
    double uniform(){
        if(aligned){
            uint64_t v=anchor+(++key)*0x9e3779b97f4a7c15ull;
            v=(v^(v>>30))*0xbf58476d1ce4e5b9ull;
            v=(v^(v>>27))*0x94d049bb133111ebull;
            return ((v^(v>>31))>>11)/9007199254740992.;
        }

        unsigned a=word()>>5,b=word()>>6;
        return (a*67108864.0+b)/9007199254740992.;
    }
    void skip(int words){i+=words;while(i>624){int j=i-624;twist();i=j;}}
    int sample(const double* p,int n) {
        double total=0.;for(int j=0;j<n;j++)total+=p[j];
        double u=uniform()*total,s=0.;for(int j=0;j<n-1;j++){s+=p[j];if(u<s)return j;}return n-1;
    }
};
constexpr int dx[]={0,1,1,1,0,-1,-1,-1};
constexpr int dy[]={-1,-1,0,1,1,1,0,-1};
int move_pose(int pose,int a) {
    int h=pose/81,c=pose%81;
    if(a<2)return ((h+(a==0?7:1))%8)*81+c;
    const int off[]={0,0,0,4,6,2};
    int d=(h+off[a])%8;
    return h*81+9*clamp(c/9+dy[d],0,8)+clamp(c%9+dx[d],0,8);
}
int dist2(int p,int g) {
    int x=p%9-g%9,y=p%81/9-g%81/9;
    return x*x+y*y;
}
// Each precomputed dot product holds one view's additive logits for each region.
extern "C" void replay(int nq,int n,int budget0,const int* plan,const double* ac,const double* gates,
  const double* actual,const double* desired,const double* bias,const int* tasks,const unsigned* seed,int* stats,
  int ablate,int quick) {
    R rng;memcpy(rng.state,seed,624*4);rng.i=seed[624];
    rng.anchor=seed[1]+(uint64_t(seed[2])<<32);rng.aligned=quick>=2;
    vector<double> scratch(nq);
    for(int episode=0;episode<n;++episode){
      uint64_t ep=uint64_t(episode)<<20;rng.key=ep;uint64_t offset=0;
      int start=tasks[episode*3],target=tasks[episode*3+1],cue=tasks[episode*3+2],pos=start;
      int nearest=dist2(start,target),active[48],budget[48];fill(active,active+48,-1);
      int* s=stats+episode*28;
      auto activate=[&](int region) {
        const double* a=actual+((ablate&1?start:pos)*12+region)*nq;
        const double* b=desired+(cue*12+region)*nq;
        double peak=-1e300;
        for(int j=0;j<nq;j++){
          scratch[j]=a[j]+b[j]+bias[j];
          peak=max(peak,scratch[j]);
        }
        double total=0.;for(double& v:scratch){v=exp(v-peak);total+=v;}
        for(double& v:scratch)v/=total;
        if(quick>=3)rng.key=ep+offset+region;
        return rng.sample(scratch.data(),nq);
      };
      for(int r=0;r<12;r++){active[r]=activate(r);budget[r]=budget0;}
      for(int it=0;it<64&&s[3]<15&&nearest>1;it++){
        offset=uint64_t(it+1)<<10;
        int actions[48];fill(actions,actions+48,-1);
        bool any=false,expects=false;
        for(int r=0;r<48;r++)if(active[r]>=0)for(int k=0;k<r;k++)if(active[r]==active[k]){budget[k]+=budget[r];active[r]=-1;++s[11];break;}
        for(int r=0;r<48;r++)if(active[r]>=0) {
          any=true;
          const int* pl=plan+active[r]*4;
          ++s[2];
          int c=pl[0],st=pl[2],used=pl[3];
          if(st==1||budget[r]<used){st=1;used=budget[r];active[r]=-1;}
          else active[r]=pl[1];
          budget[r]-=used;s[10]+=used;
          if(st){++s[6+st];continue;}
          if(quick>=3)rng.key=ep+offset+64+2*r;
          if(rng.uniform()<gates[c]){
            actions[r]=rng.sample(ac+6*c,6);s[13]++;
          } else {
            expects=true;s[4]++;
            if(!quick)rng.skip(19200);
          }
        }
        if(!any)break;
        s[1]++;
        for(int k=0;k<48;k++){
            int r=(it+k)%48,a=actions[r];
            if(a<0)continue;
            s[14]++;s[15+a]++;
            int old=pos;pos=move_pose(pos,a);
            if(a>=2) {
                if(s[3]==0){s[21]=(pos%9-old%9)*(target%9>start%9?1:-1);s[22]=dist2(pos,target)<dist2(old,target);}
                s[3]++;nearest=min(nearest,dist2(pos,target));break;
            }
        }
        if(expects&&nearest>1&&s[3]<15) {
            s[23]++;
            for(int r=0;r<12;r++) for(int k=r;k<48;k+=12) if(active[k]<0) {
                active[k]=activate(r);budget[k]=budget0;s[24]++;break;
            }
        }
      }
      s[0]=nearest<=1?1000000:int(1000000./sqrt(double(nearest))+.5);
      s[12]=nearest<=1;s[25]=pos;s[26]=nearest;s[27]=target;
    }
}

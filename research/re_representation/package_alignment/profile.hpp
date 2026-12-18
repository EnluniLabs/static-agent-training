// Optional sensor-level instrument for S+ package experiments. Included only by
// the research build. No access to task state, fitness, world ID or sensor map.
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <random>
#include <vector>
#include <numeric>
#define SPLUS_RECORD_SENSOR 1

namespace empirical {
constexpr int D = 24, A = 9, pairs = D * D, size = 1 + pairs + A * D * 4;
using Profile = std::array<double, size>;
using Map = std::array<int, D>;

struct Recorder {
    Profile table{};
    // Additional calibration-only summaries conditioned on each active input bit.
    std::array<Profile,D> conditional{};
    bool calibrating=false;
    int first=0;
    void count(int cell){
        ++table[cell];
        if(calibrating) for(int k=0;k<D;++k)
            if(bit(first,k)) ++conditional[k][cell];
    }
    int previous = 0, actions = 0, wire = -1;

    static int bit(int x, int i) { return (x >> (D - 1 - i)) & 1; }
    void begin(int observation) {
        first = previous = observation;
        actions = 0;
        count(0);
        for (int i = 0; i < D; ++i)
            if (bit(previous, i))
                for (int j = 0; j < D; ++j)
                    if(bit(previous,j)) count(1 + i * D + j);
    }
    template<class Events>
    void feedback(const Events& events, int slots, int observed) {
        for (int i = 0; i < slots; ++i) {
            const auto& e = events[i];
            if (e.pair >= 0 && e.chosen_action) {
                ++actions;
                wire = e.signal - 0x70;
            }
        }
        if (observed < 0) return;
        // A sole proposal in the interval executed. Discard the entire interval
        // if a batch (including a possibly truncated batch) is ambiguous.
        if (actions == 1 && wire >= 0 && wire < A) {
            for (int j = 0; j < D; ++j)
                count(1 + pairs + (wire * D + j) * 4 +
                      2 * bit(previous, j) + bit(observed, j));
        }
        actions = 0;
        previous = observed;
    }
};
thread_local Recorder recorder;

// Two empirical signatures. The first compares pairwise coordinate occupancy
// at activation. The second compares changes after an individual motor signal.
struct ProfileView {
    double joint[D][D][4]{}, transition[A][D][4]{}, n[A]{};
    explicit ProfileView(const double* t) {
        for (int i = 0; i < D; ++i)
            for (int j = 0; j < D; ++j) {
                double a=t[1+i*D+i], b=t[1+j*D+j], c=t[1+i*D+j];
                double v[4]={t[0]-a-b+c,b-c,a-c,c};
                for (int k=0;k<4;++k)
                    joint[i][j][k] = std::sqrt(std::max(0.,v[k])/t[0]);
            }
        for (int a=0;a<A;++a) {
            auto row=t+1+pairs+4*a*D;
            for(int k=0;k<4;++k) n[a]+=row[k];
            if(n[a]>0)
                for(int i=0;i<D;++i)
                    for(int k=0;k<4;++k)
                        transition[a][i][k]=std::sqrt(row[4*i+k]/n[a]);
        }
    }
};

double sq(double x){return x*x;}
struct Objective {
    double unary[D][D]{};
    std::vector<double> edge;
    Objective(const ProfileView& src,const ProfileView& obs,bool motors):edge(pairs*pairs) {
        for (int i=0;i<D;++i) for(int u=i%2;u<D;u+=2) {
            if(motors) for(int a=0;a<A;++a) {
                double n=std::min(src.n[a],obs.n[a]);
                // Downweight sparsely observed motor channels. Compare directed
                // changes only. Stationary bit frequencies depend on the policy.
                for (int k : {1,2})
                    unary[i][u]+=n/(n+32.)/A*sq(src.transition[a][u][k]-obs.transition[a][i][k]);
            }
            for(int j=0;j<D;++j) for(int v=j%2;v<D;v+=2) {
                auto& c=edge[(i*D+j)*pairs+u*D+v];
                for(int k=0;k<4;++k)
                    c+=sq(src.joint[u][v][k]-obs.joint[i][j][k]);
            }
        }
    }
    double pair(int i,int j,int u,int v) const {
        return edge[(i*D+j)*pairs+u*D+v];
    }
    double score(const Map& p) const {
        double v=0;
        for(int i=0;i<D;++i){
            v+=unary[i][p[i]];
            for(int j=0;j<i;++j) v+=pair(i,j,p[i],p[j]);
        }
        return v;
    }
    double delta(const Map& p,int i,int j) const {
        int u=p[i],v=p[j];
        double d=unary[i][v]+unary[j][u]-unary[i][u]-unary[j][v]
                 +pair(i,j,v,u)-pair(i,j,u,v);
        for(int k=0;k<D;++k) if(k!=i && k!=j) {
            int w=p[k];
            d+=pair(i,k,v,w)+pair(j,k,u,w)-pair(i,k,u,w)-pair(j,k,v,w);
        }
        return d;
    }
    void improve(Map& p) const {
        while(true){
            double best=-1e-12;
            int a=-1,b=-1;
            for(int i=0;i<D;++i) for(int j=i+2;j<D;j+=2) {
                double d=delta(p,i,j);
                if(d<best){a=i;b=j;best=d;}
            }
            if(a<0)return;
            std::swap(p[a],p[b]);
        }
    }
};
}

extern "C" void profile_begin(){empirical::recorder=empirical::Recorder{};}
extern "C" void calibrate_begin(){empirical::recorder.calibrating=true;}
extern "C" void calibrate_end(double* dest){
    for(const auto& t:empirical::recorder.conditional)
        dest=std::copy(t.begin(),t.end(),dest);
    empirical::recorder.calibrating=false;
}
extern "C" void profile_end(double* dest){
    const auto& t=empirical::recorder.table;
    std::copy(t.begin(),t.end(),dest);
}
extern "C" double profile_fit(const double* ref,const double* recent,int* current,int motors) {
    using namespace empirical;
    Objective f{ProfileView(ref), ProfileView(recent), bool(motors)};
    Map best;
    std::copy_n(current,D,best.begin());
    double cost=f.score(best);
    std::mt19937 rng(1289);
    for(int r=0;r<12;++r) {
        Map p=best;
        if(r){
            std::iota(p.begin(),p.end(),0);
            if(r>1)for(int k=D-1;k>=2;--k)std::swap(p[k],p[2*(rng()%(k/2+1))+k%2]);
        }
        f.improve(p);
        double s=f.score(p);
        if(s<cost-1e-12){best=p;cost=s;}
    }
    std::copy(best.begin(),best.end(),current);
    return cost;
}

// Is there empirical support for treating this block as the reference law
// under the proposed relabeling? Test even the marginal (diagonal) entries.
// alpha is a per-fit tolerance, not a confidence statement after model selection.
extern "C" int profile_compatible(const double* src,const double* obs,const int* p) {
    using namespace empirical;
    constexpr double alpha=0.01;
    const double limit=std::sqrt(.5*(1/src[0]+1/obs[0])*std::log(D*(D+1)/alpha));
    for(int i=0;i<D;++i) for(int j=0;j<=i;++j)
        if(std::abs(src[1+p[i]*D+p[j]]/src[0]-obs[1+i*D+j]/obs[0])>limit)
            return 0;
    return 1;
}

// A matching of full pair profiles also matches regional one-bit marginals.
// Sorted marginal matching gives a necessary feasibility test before the
// more expensive search. Neither branch nor coordinate labels are prescribed.
extern "C" int profile_subset(const double* src,const double* ones,const double* obs,
                              int* current,int motors,double* cost) {
    using namespace empirical;
    Map chosen{};
    int winner=-1;
    double best=std::numeric_limits<double>::infinity();
    for(int k=0;k<2*D;++k){
        Profile s;
        for(int h=0;h<size;++h){
            double v=ones[(k/2)*size+h];
            s[h]=k%2 ? v : src[h]-v;
        }
        // Decline under-sampled contexts, whose test has little power.
        if(s[0]<obs[0]) continue;
        double limit=std::sqrt(.5*(1/s[0]+1/obs[0])*std::log(D*(D+1)/0.01));
        bool possible=true;
        for(int r=0;r<2;++r){
            std::array<double,D/2> a,b;
            for(int i=r;i<D;i+=2){
                a[i/2]=s[1+i*D+i]/s[0];
                b[i/2]=obs[1+i*D+i]/obs[0];
            }
            std::sort(a.begin(),a.end());std::sort(b.begin(),b.end());
            for(int i=0;i<D/2;++i) if(std::abs(a[i]-b[i])>limit)possible=false;
        }
        if(!possible)continue;
        Map p;
        std::copy_n(current,D,p.begin());
        double d=profile_fit(s.data(),obs,p.data(),motors);
        if(d<best && profile_compatible(s.data(),obs,p.data())){
            best=d;winner=k;
            chosen=p;
        }
    }
    if(winner>=0){
        std::copy(chosen.begin(),chosen.end(),current);
        *cost=best;
    }
    return winner;
}

// Compare two mappings on just the current block without fitting a third one.
extern "C" double profile_advantage(const double* ref,const double* block,
                                    const int* incumbent,const int* proposal,int motors) {
    using namespace empirical;
    Objective f{ProfileView(ref), ProfileView(block), bool(motors)};
    Map a,b;
    std::copy_n(incumbent,D,a.begin());
    std::copy_n(proposal,D,b.begin());
    return f.score(a)-f.score(b);
}

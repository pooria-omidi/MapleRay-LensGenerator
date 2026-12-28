// Host driver for the project's iris solver. The optical functions are the
// actual CUDA source compiled as ordinary C++, without a CUDA dependency.
#include <algorithm>
#include <cmath>
#include <limits>
#include <thread>
#include <vector>
using namespace std;
#define __device__
#include "iris.cu"
#undef __device__

namespace {
const double invalid = numeric_limits<double>::infinity();

struct Job {
    const double *base, *grid;
    int d;
    double fno, angle, stop, L;

    double evaluate(State &a) const {
        a.calls++;
        if (construct(a.opt,base,a.q,d,fno,angle,stop,L)) return invalid;
        for (int i=0; i<R; ++i) {
            const double *g = grid + 4*i;
            double x=g[0], y=g[1];
            if (!trace<false>(a.opt,d,stop,(i/12)%3,x,y,g[2],g[3])) return invalid;
            a.trial[2*i]=x;
            a.trial[2*i+1]=y;
        }
        for (int i=0; i<6; ++i) {
            double sum=0;
            double *p=a.trial + 72*(i/2) + i%2;
            for (int j=0; j<36; ++j) sum+=p[2*j];
            for (int j=0; j<36; ++j) p[2*j]-=sum/36;
        }
        return norm2(a.trial,a.trial);
    }

    // Same curvature constraints, damping schedule and focus shift as the GPU solver.
    void run(int steps, double *out, double *history) const {
        State a{};
        copy_n(base+4*d,d,a.x);
        copy_n(a.x,d,a.q);
        a.lambda=.001;
        a.loss=evaluate(a);
        out[0]=a.loss;
        if (!isfinite(a.loss) || steps==0) return;
        double *r=a.res[d];
        copy_n(a.trial,M,r);
        for (int iter=0; iter<=steps; ++iter) {
            // Same snapshot layout as cuda_search.cu.
            copy_n(a.x,d,history);
            history[d]=a.loss;
            history[d+1]=a.calls;
            history[d+2]=a.accepted;
            history[d+3]=a.lambda;
            if (iter==steps) break;
            history+=d+4;
            for (int k=0; k<d; ++k) {
                copy_n(a.x,d,a.q);
                double delta=1.e-5;
                a.q[k]+=delta;
                bool ok=isfinite(evaluate(a));
                if (!ok) {
                    delta=-delta;
                    a.q[k]=a.x[k]+delta;
                    ok=isfinite(evaluate(a));
                }
                for (int j=0; j<M; ++j) a.res[k][j]=ok?(a.trial[j]-r[j])/delta:0.;
            }
            for (int i=0; i<d; ++i) {
                for (int j=0; j<=i; ++j) a.H[i][j]=norm2(a.res[i],a.res[j]);
                a.rhs[i]=-norm2(a.res[i],r);
            }
            for (int retry=0; retry<4; ++retry) {
                solve(a,d);
                double value=evaluate(a);
                if (value<a.loss) {
                    a.loss=value;
                    copy_n(a.q,d,a.x);
                    copy_n(a.trial,M,r);
                    a.accepted++;
                    a.lambda=fmax(a.lambda/3,1.e-10);
                    break;
                }
                a.lambda=fmin(a.lambda*8,1.e12);
            }
        }
        out[0]=a.loss;
        if (construct(a.opt,base,a.x,d,fno,angle,stop,L)) { out[0]=invalid; return; }
        for (int i=0; i<d; ++i) {
            out[1+i]=a.opt.ss[i].c;
            out[1+d+i]=a.opt.ss[i].r;
        }
        out[1+2*d]=a.opt.image;
    }
};
}

#if defined(_WIN32)
#define LG_PUBLIC __declspec(dllexport)
#else
#define LG_PUBLIC __attribute__((visibility("default")))
#endif
extern "C" LG_PUBLIC int search_cpu_history(
    int n,int d,const double *rows,const double *grid,double *out,
    double fno,double angle,double stop,double L,int steps,int workers,double *history) {
    if (!history || d<3 || d>D || n<1 || workers<1 || steps<0 || steps>42 || !(fno>0 && L>0)) return 1;
    workers=min(n,min(workers,12));
    auto task=[=](int worker) {
        for (int i=worker; i<n; i+=workers) {
            Job job{rows+5*d*i,grid,d,fno,angle,stop,L};
            job.run(steps,out+(2*d+2)*i,history+(steps+1)*(d+4)*i);
        }
    };
    vector<thread> pool;
    try {
        for (int i=1; i<workers; ++i) pool.emplace_back(task,i);
        task(0);
    } catch (...) {
        for (auto &t:pool) if(t.joinable()) t.join();
        return 2;
    }
    for (auto &t:pool) t.join();
    return 0;
}

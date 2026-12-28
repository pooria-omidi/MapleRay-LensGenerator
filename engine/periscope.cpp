// SPDX-License-Identifier: MIT
// Sphere intersections and vector Snell derivatives in the axis following the fold.
// Return local endpoints and optional paths. The first two output coordinates support
// reverse accumulation of derivatives against curvature and physical vertex spacing.
#include <cmath>
#include <algorithm>
#ifdef _WIN32
#define PS_PUBLIC extern "C" __declspec(dllexport)
#else
#define PS_PUBLIC extern "C" __attribute__((visibility("default")))
#endif
namespace {
constexpr int Max=22;
struct Dual {
    double v,d[5];
    Dual(double x=0.) :v(x),d{} {}
    static Dual variable(double x,int j) {Dual h(x);h.d[j]=1.;return h;}
};
inline Dual operator+(const Dual&a,const Dual&b){
    Dual r(a.v+b.v);
    for(int j=0;j<5;++j) r.d[j]=a.d[j]+b.d[j];
    return r;
}
inline Dual operator-(const Dual&a,const Dual&b){
    Dual r(a.v-b.v);
    for(int j=0;j<5;++j) r.d[j]=a.d[j]-b.d[j];
    return r;
}
inline Dual operator*(const Dual&a,const Dual&b){
    Dual r(a.v*b.v);
    for(int j=0;j<5;++j) r.d[j]=a.d[j]*b.v+b.d[j]*a.v;
    return r;
}
inline Dual operator/(const Dual&a,const Dual&b){
    const double k=1./b.v;
    Dual r(a.v*k);
    for(int j=0;j<5;++j) r.d[j]=(a.d[j]-r.v*b.d[j])*k;
    return r;
}
inline Dual root(const Dual&a){
    Dual r(std::sqrt(a.v));
    const double scale=.5/r.v;
    for(int j=0;j<5;++j) r.d[j]=scale*a.d[j];
    return r;
}
inline double root(double a){return std::sqrt(a);}
inline double num(double x){return x;}
inline double num(const Dual&x){return x.v;}
template<class S> inline S val(double x,int j){return Dual::variable(x,j);}
template<> inline double val<double>(double x,int){return x;}

// inputs [p_u,p_v,slope_u,slope_v,colour]. The vertex spacings include both end spaces.
template<class S> int ray(int m,const double*c,const double*dz,const double*glass,
     const double*limit,const double*origin,double*target,double*jac,double*points){
    int wave=int(origin[4]);
    double a=origin[2],b=origin[3],x=origin[0]+a*dz[0],y=origin[1]+b*dz[0];
    double prior=1.,previous=0.,axis=0.,opl=0.,rim=1e8,steplen=1e8,maxsin=0.;
    int clip=-1;
    double deriv[Max][4][5],slope[Max][2];
    for(int i=0;i<m;++i){
        const double next=glass[3*i+wave],ratio=prior/next;
        axis+=dz[i];
        const S X=val<S>(x,0),Y=val<S>(y,1),A=val<S>(a,2),B=val<S>(b,3),C=val<S>(c[i],4);
        const S sq=1.+A*A+B*B,t=1.-C*(X*A+Y*B),r=C*(X*X+Y*Y);
        const S disc=t*t-C*r*sq;
        if(!(num(disc)>1.e-12 && num(t)>0.)) return 1;
        const S z=r/(t+root(disc));
        const S h=X+A*z,k=Y+B*z;
        const S nx=0.-C*h,ny=0.-C*k,nz=1.-C*z;
        const S dot=A*nx+B*ny+nz;
        if(!(num(nz)>0. && num(dot)>0.)) return 2;
        const S g=(1.-ratio*ratio)*sq+ratio*ratio*dot*dot;
        if(!(num(g)>1.e-12))return 3;
        const S ell=root(g)-ratio*dot,oz=ratio+ell*nz;
        if(!(num(oz)>1.e-6))return 4;
        const S p=(ratio*A+ell*nx)/oz,q=(ratio*B+ell*ny)/oz;
        const S du=h+(dz[i+1]-z)*p,dv=k+(dz[i+1]-z)*q;
        const double distance=dz[i]+num(z)-previous;
        steplen=std::min(steplen,distance);
        opl+=prior*distance*std::sqrt(num(sq));
        previous=num(z);
        maxsin=std::max(maxsin,1.-num(dot)*num(dot)/num(sq));
        const double margin=limit[i]-std::sqrt(num(h)*num(h)+num(k)*num(k));
        if(margin<0. && clip<0)clip=i;
        rim=std::min(rim,margin);
        if(points){points[3*i]=num(h);points[3*i+1]=num(k);points[3*i+2]=axis+num(z);}
        if constexpr (sizeof(S)>sizeof(double)){
            slope[i][0]=p.v;slope[i][1]=q.v;
            for(int j=0;j<5;++j){
                deriv[i][0][j]=du.d[j];deriv[i][1][j]=dv.d[j];
                deriv[i][2][j]=p.d[j];deriv[i][3][j]=q.d[j];
            }
        }
        x=num(du);y=num(dv);a=num(p);b=num(q);prior=next;
    }
    const double last=dz[m]-previous;
    steplen=std::min(steplen,last);
    opl+=last*prior*std::sqrt(1.+a*a+b*b);
    if(!(std::isfinite(opl) && std::isfinite(x) && std::isfinite(y)))return 5;
    target[0]=x;target[1]=y;target[2]=a;target[3]=b;
    target[4]=opl;target[5]=rim;target[6]=clip;target[7]=steplen;target[8]=maxsin;
    if constexpr (sizeof(S)>sizeof(double)){
        for(int w=0;w<2;++w){
            double *g=jac+w*(2*m+1),e[4]={double(w==0),double(w==1),0.,0.};
            for(int i=m-1;i>=0;--i){
                double step[5];
                for(int j=0;j<5;++j){
                    step[j]=e[0]*deriv[i][0][j]+e[1]*deriv[i][1][j]
                         +e[2]*deriv[i][2][j]+e[3]*deriv[i][3][j];
                }
                g[i]=step[4];
                g[m+1+i]=e[0]*slope[i][0]+e[1]*slope[i][1];
                for(int j=0;j<4;++j)e[j]=step[j];
            }
            g[m]=e[0]*origin[2]+e[1]*origin[3];
        }
    }
    return 0;
}
}
PS_PUBLIC int periscope_trace_image(int m,int n,const double*shape,const double*glass,const double*limit,
                       const double*start,double*end,double*derivatives,double*positions){
    if(!shape||!glass||!limit||!start||!end||m<2||m>Max||n<1||n>1000000)return -1;
    int fails=0;
    for(int i=0;i<n;++i){
        auto sample=start+5*i;auto target=end+10*i;
        if(!(sample[4]==0.||sample[4]==1.||sample[4]==2.))return -2;
        auto path=positions ? positions+3*m*i : nullptr;
        int status;
        if(derivatives)status=ray<Dual>(m,shape,shape+m,glass,limit,sample,target,
                                     derivatives+i*2*(2*m+1),path);
        else status=ray<double>(m,shape,shape+m,glass,limit,sample,target,nullptr,path);
        target[9]=status;
        fails+=status!=0;
    }
    return fails;
}

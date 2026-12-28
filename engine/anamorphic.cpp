// SPDX-License-Identifier: MIT
// Analytic ray and surface derivatives for finite, crossed-cylinder imaging.
// Coordinates at each vertex plane are (x,y,dx/dz,dy/dz). A true surface
// intersection is found, refracted then extrapolated to its vertex plane.
#include <cmath>
#include <algorithm>

#ifdef _WIN32
#define LIB extern "C" __declspec(dllexport)
#else
#define LIB extern "C"
#endif

namespace {
constexpr int MAXS = 30;
struct State { double x, y, u, v; };
struct Local {
    // Output (x,y,u,v) derivatives w.r.t. input (x,y,u,v), curvature, gap.
    double m[4][6];
};

static bool step(State &s, Local &k, double t, double c, double ax,
                 double ay, double n2, double &a, double &b, double &sag) {
    const double u=s.u, v=s.v, x=s.x+t*u, y=s.y+t*v;
    const double qa=1.+ax*u*u+ay*v*v, qb=1.-c*(ax*x*u+ay*y*v);
    const double qc=c*(ax*x*x+ay*y*y), discr=qb*qb-qa*c*qc;
    if (!(discr>1.e-10 && qb>0.)) return false;
    const double h=qc/(qb+std::sqrt(discr));
    const double X=x+h*u, Y=y+h*v;
    const double nx=-c*ax*X, ny=-c*ay*Y, nz=1.-c*h;
    const double dot=u*nx+v*ny+nz, scale=n2-1.;
    const double rad=dot*dot+scale*(1.+u*u+v*v);
    if (!(nz>0. && dot>1.e-6 && rad>1.e-10)) return false;
    const double root=std::sqrt(rad), sigma=root-dot;
    const double zz=1.+sigma*nz;
    if (!(zz>1.e-5)) return false;
    const double U=(u+sigma*nx)/zz,V=(v+sigma*ny)/zz;
    // Tangent differentiation of 2h=c*(h*h+ax*X*X+ay*Y*Y).
    const double hc=.5*(h*h+ax*X*X+ay*Y*Y);
    for(int j=0;j<5;++j) {
        const double du=(j==2),dv=(j==3),dc=(j==4);
        const double dx=(j==0)+(h+t)*du,dy=(j==1)+(h+t)*dv;
        const double dh=(-nx*dx-ny*dy+hc*dc)/dot;
        const double dX=dx+u*dh,dY=dy+v*dh;
        const double dnx=-ax*(c*dX+dc*X), dny=-ay*(c*dY+dc*Y), dnz=-dc*h-c*dh;
        const double ds=(dot/root-1.)*(du*nx+u*dnx+dv*ny+v*dny+dnz)+scale*(u*du+v*dv)/root;
        const double dz=ds*nz+sigma*dnz;
        const double dU=(du+ds*nx+sigma*dnx-U*dz)/zz;
        const double dV=(dv+ds*ny+sigma*dny-V*dz)/zz;
        k.m[0][j]=dX-dh*U-h*dU;
        k.m[1][j]=dY-dh*V-h*dV;
        k.m[2][j]=dU;
        k.m[3][j]=dV;
    }
    for(int i=0;i<4;++i) k.m[i][5]=u*k.m[i][0]+v*k.m[i][1];
    s={X-h*U,Y-h*V,U,V};
    a=X; b=Y; sag=h;
    return true;
}

static inline void back(const Local &k, double *w, double *q, int j, int n) {
    const auto p=k.m;
    double a=w[0],b=w[1],c=w[2],d=w[3];
    for(int i=0;i<4;++i) w[i]=a*p[0][i]+b*p[1][i]+c*p[2][i]+d*p[3][i];
    if(q) {
        q[j]=a*p[0][4]+b*p[1][4]+c*p[2][4]+d*p[3][4];
        q[n+j]=a*p[0][5]+b*p[1][5]+c*p[2][5]+d*p[3][5];
    }
}

} // namespace

// properties [n_surf,5] = mask X, mask Y, three consecutive (n_out/n_in)^2.
// params = n curvatures, n+1 distances, stop radius. One stop plane.
// setup [n_rays,7] = source xy, stop xy on unit disk, initial u/v, wavelength index.
// out = hit xy, incident uv, emergent uv, aim residual, iterations, min path dz.
LIB int anamorphic_rays(int n, int stop, int count, const double *properties,
        const double *params, const double *setup, double *out, double *gradient,
        double *intercepts) {
    if(n>MAXS || stop<=0 || stop>=n || count<1 || count>1000000 ||
       !properties || !params || !setup || !out) return -1;
    Local k[MAXS];
    const int np=2*n+2;
    const double end=params[2*n], R=params[np-1];
    double qx[2*MAXS+2]={},qy[2*MAXS+2]={};
    int fails=0;
    for(int l=0;l<count;++l) {
        auto in=setup+7*l;
        auto r=out+9*l;
        auto g=gradient?gradient+2*np*l:nullptr;
        auto hits=intercepts?intercepts+3*n*l:nullptr;
        double u=in[4],v=in[5];
        if (!(in[6]==0. || in[6]==1. || in[6]==2.)) return -1;
        int color=2+static_cast<int>(in[6]);
        double sx[4],sy[4],det=0.,err=0.;
        double min_dz=1.e12,prev=0.;
        State ray={};
        int code=0,stepno=0;
        for(;stepno<10;++stepno) {
            ray={in[0],in[1],u,v};
            min_dz=1.e12; prev=0.;
            for(int j=0;j<=stop;++j) {
                auto pp=properties+5*j;
                double a,b,h;
                if(!step(ray,k[j],params[n+j],params[j],pp[0],pp[1],pp[color],a,b,h)) {
                    code=1; break;
                }
                min_dz=std::min(min_dz,params[n+j]+h-prev);
                prev=h;
                if(hits) {hits[3*j]=a;hits[3*j+1]=b;hits[3*j+2]=h;}
            }
            if(code) break;
            const double rx=R*in[2]-ray.x,ry=R*in[3]-ray.y;
            err=std::sqrt(rx*rx+ry*ry);
            bool done=err<2.e-11;
            if(!done||g) {
                for(int j=0;j<4;++j) {sx[j]=(j==0); sy[j]=(j==1);}
                for(int j=stop;j>=0;--j) {
                    back(k[j],sx,done?qx:nullptr,j,n);
                    back(k[j],sy,done?qy:nullptr,j,n);
                }
                det=sx[2]*sy[3]-sx[3]*sy[2];
                if(!(std::abs(det)>1.e-8)) {code=2;break;}
            }
            if(done) break;
            u+=(sy[3]*rx-sx[3]*ry)/det;
            v+=(sx[2]*ry-sy[2]*rx)/det;
        }
        if(!code&&stepno>=10) code=3;
        if(!code) for(int j=stop+1;j<n;++j) {
            auto pp=properties+5*j;
            double a,b,h;
            if(!step(ray,k[j],params[n+j],params[j],pp[0],pp[1],pp[color],a,b,h)) {
                code=4;break;
            }
            min_dz=std::min(min_dz,params[n+j]+h-prev);
            prev=h;
            if(hits) {hits[3*j]=a;hits[3*j+1]=b;hits[3*j+2]=h;}
        }
        if(code) {
            ++fails;
            for(int j=0;j<9;++j) r[j]=0.;
            r[7]=-code;
            if(g) std::fill(g,g+2*np,0.);
            if(hits) std::fill(hits,hits+3*n,0.);
            continue;
        }
        r[0]=ray.x+end*ray.u; r[1]=ray.y+end*ray.v;
        r[2]=u; r[3]=v; r[4]=ray.u; r[5]=ray.v;
        r[6]=err; r[7]=stepno+1; r[8]=std::min(min_dz,end-prev);
        if(g) for(int axis=0;axis<2;++axis) {
            double *row=g+axis*np;
            double w[4]={1.-axis,(double)axis,(1.-axis)*end,axis*end};
            row[2*n]=(axis==0)?ray.u:ray.v;
            for(int j=n-1;j>=0;--j) back(k[j],w,row,j,n);
            // Implicit target derivative through the stop constraint.
            const double fx=(w[2]*sy[3]-w[3]*sy[2])/det;
            const double fy=(w[3]*sx[2]-w[2]*sx[3])/det;
            for(int j=0;j<=stop;++j) {
                row[j]-=fx*qx[j]+fy*qy[j];
                row[n+j]-=fx*qx[n+j]+fy*qy[n+j];
            }
            row[np-1]=fx*in[2]+fy*in[3];
        }
    }
    return fails;
}

// Sequential spherical seed search. Lengths use target EFL, curvature its inverse.
// CPU and CUDA share this geometry and damped least-squares step.
// Every construct() recomputes the stop and the lens apertures at the current variables.
constexpr int D=16, R=108, M=2*R;
struct Surface { double z,n[3],c,r; };
struct Optics {
    Surface ss[D];
    double image,stopZ,mag,astop[3],bstop[3];
    int reason,prefix;
};
struct State {
    Optics opt;
    double x[D],q[D],res[D+1][M+1],trial[M+1],H[D][D],rhs[D],mean[6];
    double loss,proposed,lambda;
    int calls,accepted;
};

__device__ double sag(double c,double r){
    return c*r*r/(1+sqrt(1-c*c*r*r));
}

__device__ int construct(Optics &a,const double *base,const double *q,int d,double fno,double angle,double request,double L){
    // Public descriptors (front distance or after_surface + fraction) are packed on the host.
    int after=request<0 ? int(-request) : -1;
    a.prefix=after+1;
    if(after>=d-1 || (after>=0 && (after<1 || base[4*after+2]!=1.)))return 4;
    if(after>=0){
        a.stopZ=base[4*after]+(-request-after)*(base[4*after+4]-base[4*after]);
    } else a.stopZ=-request;
    double y=1,p=0,n=1,z=0;
    for(int i=0;i<d;i++){
        Surface &s=a.ss[i];
        s.z=base[4*i];
        for(int k=0;k<3;k++)s.n[k]=base[4*i+k+1];
        y+=(s.z-z)*p/n;
        if(i==d-1 && fabs(y)<.01)return 1;
        double c=(i==d-1)?(1+p)/(y*(s.n[1]-n)):q[i];
        if(!(fabs(c)<12))return 1;
        s.c=c;
        p-=y*(s.n[1]-n)*c;
        n=s.n[1];z=s.z;
    }
    a.image=z+y+.06*q[d-1];
    if(!(y>0 && a.image>z && fabs(q[d-1])<3))return 2;
    for(int w=0;w<3;w++){
        double A=1,B=0,C=0,E=1,N=1,Z=0;
        for(int i=0;i<a.prefix;i++){
            const Surface &s=a.ss[i];
            double dz=(s.z-Z)/N;
            A+=dz*C;B+=dz*E;
            double phi=(s.n[w]-N)*s.c;
            C-=phi*A;E-=phi*B;
            Z=s.z;N=s.n[w];
        }
        double dt=(a.stopZ-Z)/N;
        a.astop[w]=A+dt*C;
        a.bstop[w]=B+dt*E;
        if(!(a.astop[w]>.15 && a.astop[w]<4))return 4;
    }
    a.mag=a.astop[1];
    double rstop=a.mag/(2*fno);
    // The chief ray crosses the real iris, its entrance-plane height can have either sign.
    double h[3],u[3],x[3],v[3],med[3];
    for(int w=0;w<3;w++){
        h[w]=-a.bstop[w]/a.astop[w]*tan(angle);
        u[w]=tan(angle);x[w]=rstop/a.astop[w];v[w]=0;med[w]=1;
    }
    int group=0;
    double rad=0;
    for(int i=0;i<d;i++){
        Surface &s=a.ss[i];
        double dist=i ? s.z-a.ss[i-1].z : 0.;
        for(int w=0;w<3;w++){
            double dt=dist/med[w],phi=(s.n[w]-med[w])*s.c;
            h[w]+=u[w]*dt;x[w]+=v[w]*dt;
            u[w]-=h[w]*phi;v[w]-=x[w]*phi;
            med[w]=s.n[w];
            rad=fmax(rad,1.13*(fabs(h[w])+fabs(x[w]))+.004);
        }
        if(s.n[1]==1){
            for(int j=group;j<=i;j++)a.ss[j].r=rad;
            group=i+1;rad=0;
        }
    }
    for(int i=0;i<d;i++){
        const Surface &s=a.ss[i];
        if(!(fabs(s.c)*s.r<.9999 && s.r>0))return 3;
        double r=fmin(s.r,rstop);
        double sign=i<a.prefix ? -1. : 1.;
        if((sign*(s.z-a.stopZ)+fmin(0.,sign*sag(s.c,r)))*L<.01)return 4;
        if(i){
            const Surface &b=a.ss[i-1];
            r=fmin(s.r,b.r);
            if((s.z-b.z+fmin(0.,sag(s.c,r)-sag(b.c,r)))*L<.08)return 5;
        }
    }
    Surface &end=a.ss[d-1];
    return (a.image-z-fmax(0.,sag(end.c,end.r)))*L>.1 ? 0:6;
}

// First-vertex-plane intercepts parameterize the incoming infinite-conjugate ray.
// The first surface itself may lie before that plane.
template<bool independent, bool checkRadius>
__device__ bool march(const Optics &a,int d,int w,double &x,double &y,double dy,double dz,double plane){
    double z=0,dx=0,n=1;
    for(int i=0;i<d;i++){
        const Surface &s=a.ss[i];
        double c=s.c,h=z-s.z;
        double nx,ny,nz;
        if(independent){
            double ax=dx/dz,ay=dy/dz;
            double X=x-ax*h,Y=y-ay*h,t=0;
            for(int j=0;j<12;j++){
                x=X+ax*t;y=Y+ay*t;
                double q=x*x+y*y;
                double root=sqrt(1-c*c*q);
                double e=(t-c*q/(1+root))/(1-c*(x*ax+y*ay)/root);
                t-=e;
                if(fabs(e)<1e-13)break;
            }
            if(i && !(t>h))return false;
            x=X+ax*t;y=Y+ay*t;z=s.z+t;
            nx=-c*x;ny=-c*y;nz=sqrt(1-nx*nx-ny*ny);
            if(!(fabs(t-c*(x*x+y*y)/(1+nz))<1e-10))return false;
        }else{
            double b=dz-c*(x*dx+y*dy+h*dz);
            double v=c*(x*x+y*y+h*h)-2*h;
            double t=v/(b+sqrt(b*b-c*v));
            if(i && !(t>0))return false;
            x+=t*dx;y+=t*dy;z+=t*dz;
            nx=-c*x;ny=-c*y;nz=1-c*(z-s.z);
        }
        if(!(nz>0) || (checkRadius && !(x*x+y*y<=s.r*s.r*(1+1e-10))))return false;
        double dot=nx*dx+ny*dy+nz*dz,eta=n/s.n[w];
        if(!(dot>0))return false;
        if(independent){
            double tx=eta*(dx-dot*nx),ty=eta*(dy-dot*ny),tz=eta*(dz-dot*nz);
            double k=sqrt(1-tx*tx-ty*ty-tz*tz);
            dx=tx+k*nx;dy=ty+k*ny;dz=tz+k*nz;
        }else{
            double k=sqrt(1-eta*eta*(1-dot*dot))-eta*dot;
            dx=eta*dx+k*nx;dy=eta*dy+k*ny;dz=eta*dz+k*nz;
        }
        if(!(dz>0))return false;
        n=s.n[w];
    }
    double t=(plane-z)/dz;
    x+=dx*t;y+=dy*t;
    return t>0 && isfinite(x+y);
}

template<bool independent>
__device__ bool trace(Optics &a,int d,double request,int w,double &x,double &y,double dy,double dz){
    // Grid coordinates are specified in the entrance pupil. The reference stop
    // radius is common to F/d/C even though their prefix matrices differ.
    double tx=x*a.mag,ty=y*a.mag;
    x=tx/a.astop[w]; y=(ty-a.bstop[w]*dy/dz)/a.astop[w];
    if(a.prefix){
        bool reached=false;
        for(int k=0;k<7;k++){
            double qx=x,qy=y;
            if(!march<false,false>(a,a.prefix,w,qx,qy,dy,dz,a.stopZ))return false;
            double ex=qx-tx,ey=qy-ty;
            if(ex*ex+ey*ey<1e-24){reached=true;break;}
            double eps=1.e-7;
            double xx=x+eps,xy=y,yx=x,yy=y+eps;
            if(!march<false,false>(a,a.prefix,w,xx,xy,dy,dz,a.stopZ)
               ||!march<false,false>(a,a.prefix,w,yx,yy,dy,dz,a.stopZ))return false;
            double A=(xx-qx)/eps,B=(yx-qx)/eps,C=(xy-qy)/eps,E=(yy-qy)/eps;
            double det=A*E-B*C;
            if(!(det>1e-6))return false;
            x-=(E*ex-B*ey)/det;
            y-=(A*ey-C*ex)/det;
        }
        if(!reached)return false;
    }
    return march<independent,true>(a,d,w,x,y,dy,dz,a.image);
}

__device__ double norm2(const double *x,const double *y){
    double total=0;
    for(int j=0;j<M;j++)total+=x[j]*y[j];
    return total;
}

__device__ void solve(State &a,int d){
    double B[D][D],v[D],scale=1;
    for(int i=0;i<d;i++){
        v[i]=a.rhs[i];
        for(int j=0;j<=i;j++){
            double t=a.H[i][j];
            if(i==j)t+=a.lambda*(t+1e-10);
            for(int k=0;k<j;k++)t-=B[i][k]*B[j][k];
            B[i][j]=i==j?sqrt(t):t/B[j][j];
        }
        for(int j=0;j<i;j++)v[i]-=B[i][j]*v[j];
        v[i]/=B[i][i];
    }
    for(int i=d-1;i>=0;i--){
        for(int j=i+1;j<d;j++)v[i]-=B[j][i]*v[j];
        v[i]/=B[i][i]; scale=fmax(scale,fabs(v[i])/.45);
    }
    for(int i=0;i<d;i++)a.q[i]=a.x[i]+v[i]/scale;
}

// CUDA-only population scoring, local optimization and audit. Built after iris.cu.
__device__ __noinline__ bool evaluate(State &a,const double *base,int d,double fno,double angle,double stop,double L,const double* grid){
    int i=threadIdx.x;
    __syncthreads();
    if(!i){
        a.opt.reason=construct(a.opt,base,a.q,d,fno,angle,stop,L);
        a.calls++;
    }
    __syncthreads();
    if(a.opt.reason)return false;
    const double *g=grid+4*i;
    double x=g[0],y=g[1];
    if(__syncthreads_or(!trace<false>(a.opt,d,stop,(i/12)%3,x,y,g[2],g[3]))){
        if(!i)a.opt.reason=7;
        return false;
    }
    a.trial[2*i]=x;a.trial[2*i+1]=y;
    __syncthreads();
    if(i<6){
        double total=0;
        for(int j=0;j<36;j++)total+=a.trial[72*(i/2)+2*j+i%2];
        a.mean[i]=total/36;
    }
    __syncthreads();
    a.trial[2*i]=x-a.mean[2*(i/36)];a.trial[2*i+1]=y-a.mean[2*(i/36)+1];
    __syncthreads();
    return true;
}
extern "C" __global__ void optimize(const double *data,const double *grid,double *out,int d,
            double fno,double angle,double stop,double L,int steps){
    __shared__ State a;
    int i=threadIdx.x;
    const double *base=data+blockIdx.x*5*d;
    const int width=d+4;
    double *result=out+blockIdx.x*(steps+1)*width;
    if(i<d)a.x[i]=a.q[i]=base[4*d+i];
    if(!i){a.calls=0;a.lambda=.001;a.accepted=0;}
    if(!evaluate(a,base,d,fno,angle,stop,L,grid)){
        if(!i)result[d]=-a.opt.reason;
        return;
    }
    double *r=a.res[d];
    r[2*i]=a.trial[2*i];r[2*i+1]=a.trial[2*i+1];
    if(!i)a.loss=norm2(a.trial,a.trial);
    __syncthreads();
    for(int iter=0;iter<=steps;iter++){
        if(i<d)result[i]=a.x[i];
        if(!i){
            result[d]=a.loss;result[d+1]=a.calls;result[d+2]=a.accepted;result[d+3]=a.lambda;
        }
        if(iter==steps)break;
        result+=width;
        for(int k=0;k<d;k++){
            if(i<d)a.q[i]=a.x[i]+(i==k?1e-5:0);
            double delta=1e-5;
            bool ok=evaluate(a,base,d,fno,angle,stop,L,grid);
            if(!ok){
                delta=-delta;
                if(i==k)a.q[k]=a.x[k]+delta;
                ok=evaluate(a,base,d,fno,angle,stop,L,grid);
            }
            for(int j=2*i;j<=2*i+1;j++)a.res[k][j]=ok?(a.trial[j]-r[j])/delta:0.;
            __syncthreads();
        }
        for(int k=i;k<d*(d+1);k+=R){
            int row=k/(d+1),col=k%(d+1);
            if(col<=row)a.H[row][col]=norm2(a.res[row],a.res[col]);
            else if(col==d)a.rhs[row]=-norm2(a.res[row],r);
        }
        __syncthreads();
        for(int retry=0;retry<4;retry++){
            if(!i)solve(a,d);
            bool ok=evaluate(a,base,d,fno,angle,stop,L,grid);
            if(!i)a.proposed=ok?norm2(a.trial,a.trial):a.loss;
            __syncthreads();
            bool accept=a.proposed<a.loss;
            __syncthreads();
            if(accept){
                if(i<d)a.x[i]=a.q[i];
                r[2*i]=a.trial[2*i];r[2*i+1]=a.trial[2*i+1];
                if(!i){a.loss=a.proposed;a.accepted++;a.lambda=fmax(a.lambda/3,1e-10);}
                __syncthreads();
                break;
            }
            if(!i)a.lambda=fmin(a.lambda*8,1e12);
            __syncthreads();
        }
    }
}

// Reconstruct from the saved variables. Newton intersections and tangential Snell
// on the 21-field grid, analytic vertex root on the five-field grid.
extern "C" __global__ void audit(const double *data,const double *vars,const double *grid,
    double *measure,double *shapes,int d,double fno,double angle,double stop,double L,int nf,int nr){
    __shared__ Optics opt;
    __shared__ double xy[384][2];
    __shared__ int valid[384];
    int item=blockIdx.x/nf,field=blockIdx.x%nf,i=threadIdx.x;
    if(!i)opt.reason=construct(opt,data+item*5*d,vars+item*d,d,fno,angle,stop,L);
    __syncthreads();
    if(opt.reason)return;
    if(!field){
        double *s=shapes+item*(2*d+1);
        if(i<d){s[i]=opt.ss[i].c;s[i+d]=opt.ss[i].r;}
        if(!i)s[2*d]=opt.image;
    }
    const double *g=grid+4*(field*nr*3+i);
    double x=g[0],y=g[1];
    valid[i]=nf==21 ? trace<true>(opt,d,stop,i/nr,x,y,g[2],g[3]) :
                        trace<false>(opt,d,stop,i/nr,x,y,g[2],g[3]);
    xy[i][0]=x;xy[i][1]=y;
    __syncthreads();
    if(i<3){
        int good=0;
        double cx=0,cy=0,v=0;
        for(int j=i*nr;j<(i+1)*nr;j++)if(valid[j]){
            ++good;
            double dx=xy[j][0]-cx,dy=xy[j][1]-cy;
            cx+=dx/good;cy+=dy/good;
            v+=dx*(xy[j][0]-cx)+dy*(xy[j][1]-cy);
        }
        double *out=measure+12*blockIdx.x+4*i;
        out[0]=good;out[1]=cx*L;out[2]=cy*L;out[3]=good?sqrt(v/good)*L*1000:-1;
    }
}

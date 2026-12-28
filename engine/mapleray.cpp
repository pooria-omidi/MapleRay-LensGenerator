// MapleRay, specialized for Lens Generator. See NOTICE.md for source provenance.
// Coaxial spherical/plane surfaces, infinity objects, centered circular apertures.
// Millimetres throughout. A row is [z, curvature, semi-diameter, A4=0, nF, nd, nC].
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

namespace {
using Vec = std::array<double, 3>;
using XY = std::array<double, 2>;
using Columns = std::array<Vec, 2>;
constexpr double rim_slack = 5e-9;
enum Status { valid, miss, clipped, tir, singular };
struct Ray { Vec p, d; };
struct Face { double z, curvature, aperture; Vec n; };
struct Transfer { double a=1., b=0.; };

Vec operator+(Vec a, Vec b) { return {a[0]+b[0],a[1]+b[1],a[2]+b[2]}; }
Vec operator-(Vec a, Vec b) { return {a[0]-b[0],a[1]-b[1],a[2]-b[2]}; }
Vec operator*(double s, Vec v) { return {s*v[0],s*v[1],s*v[2]}; }
double dot(Vec a, Vec b) { return a[0]*b[0]+a[1]*b[1]+a[2]*b[2]; }
Vec unit(Vec v) { return (1./std::sqrt(dot(v,v)))*v; }

// MapleRay local_intersect. Select the vertex hemisphere and the forward-facing
// normal. The conjugate root avoids cancellation for a nearly planar face.
bool intersect(const Face& s, const Ray& ray, double& t, Vec& normal) {
    const Vec p = ray.p - Vec{0.,0.,s.z};
    const Vec d = ray.d;
    if (!(d[2] > 0.)) return false;
    if (s.curvature == 0.) {
        t = -p[2]/d[2];
        normal = {0.,0.,1.};
    } else {
        // The sphere equation is multiplied by curvature before solving.
        const double k = s.curvature;
        const double b = d[2] - k*dot(p,d);
        const double c = k*dot(p,p) - 2.*p[2];
        const double disc = b*b-k*c;
        if (!(disc > 0.)) return false;
        const double root = std::sqrt(disc);
        t = b >= 0. ? c/(b+root) : (b-root)/k;
        const Vec hit = p+t*d;
        if (!(1.-k*hit[2] > 0.)) return false;
        normal = unit({-k*hit[0],-k*hit[1],1.-k*hit[2]});
    }
    return t >= -1.e-9 && std::isfinite(t) && dot(d,normal) > 1.e-12;
}

// During aiming, propagate the two launch-position derivatives as well as the
// ray. During the final trace, enforce every clear aperture and store each hit.
Status march(const Face* faces, int last, int stop, int band, Ray& ray,
             Columns* jacobian, double* path, int& row) {
    Columns dp{{{1.,0.,0.},{0.,1.,0.}}}, dd{};
    double n = 1.;
    for (row=0; row<=last; ++row) {
        const Face& s = faces[row];
        double t;
        Vec normal;
        if (!intersect(s,ray,t,normal)) return miss;
        ray.p = ray.p+std::max(0.,t)*ray.d;
        if (s.curvature==0.) ray.p[2] = s.z;
        if (path) {
            const double r = s.aperture*(1.+rim_slack);
            if (row<last && ray.p[0]*ray.p[0]+ray.p[1]*ray.p[1] > r*r) return clipped;
            std::copy_n(ray.p.data(),3,path+3*row);
        }

        const double ci = dot(ray.d,normal);
        if (jacobian) for (int j=0; j<2; ++j) {
            const Vec fixed = dp[j]+t*dd[j];
            dp[j] = fixed-(dot(normal,fixed)/ci)*ray.d;
        }
        if (row==last) {
            if (jacobian) *jacobian=dp;
            break;
        }
        if (row==stop) continue;

        // MapleRay bend_ray and the spherical_aim_tangent differential.
        const double ratio = n/s.n[band];
        const Vec tangent = ratio*(ray.d-ci*normal);
        const double radicand = 1.-dot(tangent,tangent);
        if (!(radicand>0.)) return tir;
        const double ct = std::sqrt(radicand);
        const Vec out = tangent+ct*normal;
        const Vec direction = unit(out);
        if (jacobian) for (int j=0; j<2; ++j) {
            const Vec dn = -s.curvature*dp[j];
            const double dc = dot(dd[j],normal)+dot(ray.d,dn);
            const Vec dt = ratio*(dd[j]-dc*normal-ci*dn);
            const Vec dw = dt-(dot(tangent,dt)/ct)*normal+ct*dn;
            dd[j] = (1./std::sqrt(dot(out,out)))*(dw-dot(direction,dw)*direction);
        }
        ray.d = direction;
        n = s.n[band];
    }
    return valid;
}

// First row of the reduced-angle paraxial matrix up to the physical stop.
Transfer transfer(const Face* faces, int stop, int band) {
    double a=1., b=0., c=0., d=1., n=1.;
    for (int row=0; row<stop; ++row) {
        const Face& s = faces[row];
        const double power = (s.n[band]-n)*s.curvature;
        n = s.n[band];
        const double gap = (faces[row+1].z-s.z)/n;
        c-=power*a; d-=power*b;
        a+=gap*c;   b+=gap*d;
    }
    return {a,b};
}

// Full STOP for an incident parallel bundle. Solve for its intercept at z=0.
// A front stop needs no iteration. An internal stop uses a 2x2 Newton step.
Status aim(const Face* faces, int stop, int band, Transfer m,
           double z, double slope, XY target, Ray& ray) {
    if (!(std::abs(m.a)>1.e-8)) return singular;
    const Vec d = unit({0.,slope,1.});
    XY q{target[0]/m.a,(target[1]-m.b*slope)/m.a};
    for (int iteration=0; iteration<12; ++iteration) {
        ray = {{q[0],q[1]+z*slope,z},d};
        if (!stop) return valid;
        Ray probe = ray;
        Columns jac;
        int row;
        const Status rc = march(faces,stop,stop,band,probe,&jac,nullptr,row);
        if (rc!=valid) return rc;
        const double x = target[0]-probe.p[0], y = target[1]-probe.p[1];
        if (std::max(std::abs(x),std::abs(y))<=5.e-13) return valid;
        const double a=jac[0][0], b=jac[1][0], c=jac[0][1], e=jac[1][1];
        const double det = a*e-b*c;
        if (!(std::abs(det)>std::max(1.e-14,1.e-7*(a*a+b*b+c*c+e*e)))) return singular;
        q[0]+=(e*x-b*y)/det;
        q[1]+=(a*y-c*x)/det;
    }
    return singular;
}
} // namespace

#if defined(_WIN32)
#define LG_PUBLIC __declspec(dllexport)
#else
#define LG_PUBLIC __attribute__((visibility("default")))
#endif

// Ray rows are [band, tan(field), pupil_x, pupil_y]. Output includes the
// incident point, the stop, all refracting faces and the passive image plane.
static int bundles(bool finite,
    int count, int stop, const double* table, double launch_z, int nrays,
    const double* rays, double* paths, std::int32_t* fault) noexcept {
    if (!table || !rays || !paths || !fault || count<5 || count>18 ||
        stop<0 || stop>=count-1 || nrays<1 || nrays>1000000 ||
        !std::isfinite(launch_z) || launch_z>=0.) return 1;
    Face faces[18];
    for (int i=0; i<count; ++i) {
        const double* t = table+7*i;
        for (int k=0; k<7; ++k) if (!std::isfinite(t[k])) return 1;
        if ((i ? t[0]<=faces[i-1].z : t[0]!=0.) || !(t[2]>0.) ||
            std::abs(t[1]*t[2])>=1. || t[3]!=0. ||
            ((i==stop || i==count-1) && t[1]!=0.)) return 1;
        for (int k=4; k<7; ++k)
            if (t[k]<1. || ((i==stop || i==count-1 || i+1==stop) && t[k]!=1.)) return 1;
        faces[i]={t[0],t[1],t[2],{t[4],t[5],t[6]}};
    }
    Transfer model[3];
    for (int k=0; k<3; ++k) model[k]=transfer(faces,stop,k);
    for (int i=0; i<nrays; ++i) {
        const double* u = rays+4*i;
        for (int k=0; k<4; ++k) if (!std::isfinite(u[k])) return 1;
        if (u[0]<0. || u[0]>2. || std::floor(u[0])!=u[0]) return 1;
        const int band = static_cast<int>(u[0]);
        const double r = faces[stop].aperture;
        Ray ray;
        if (finite) {
            // With the stop in front, the ray from the object point to a
            // physical pupil sample is determined without Newton iteration.
            if (stop != 0) return 1;
            ray = {{0.,u[1],launch_z},unit({r*u[2],r*u[3]-u[1],-launch_z})};
        } else {
            const Status issue = aim(faces,stop,band,model[band],launch_z,u[1],{r*u[2],r*u[3]},ray);
            if (issue!=valid) {
                fault[0]=i; fault[1]=issue; return 2;
            }
        }
        double* path = paths+3*i*(count+1);
        std::copy_n(ray.p.data(),3,path);
        int row;
        const Status rc = march(faces,count-1,stop,band,ray,nullptr,path+3,row);
        if (rc!=valid) {
            fault[0]=i; fault[1]=row; fault[2]=rc; return 3;
        }
    }
    return 0;
}

extern "C" LG_PUBLIC int trace_lens(
    int count, int stop, const double* table, double z, int n,
    const double* rays, double* paths, std::int32_t* fault) noexcept {
    return bundles(false,count,stop,table,z,n,rays,paths,fault);
}

// Same ABI, second column is signed object height in mm.
extern "C" LG_PUBLIC int trace_object(
    int count, int stop, const double* table, double z, int n,
    const double* rays, double* paths, std::int32_t* fault) noexcept {
    return bundles(true,count,stop,table,z,n,rays,paths,fault);
}

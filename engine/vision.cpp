// SPDX-License-Identifier: MIT
// Finite conjugates. Object and detector planes are in air. Distances in mm.
#include <cmath>
#include <cstddef>

#if defined(_WIN32)
#define VISION_API extern "C" __declspec(dllexport)
#else
#define VISION_API extern "C" __attribute__((visibility("default")))
#endif

namespace {
constexpr int max_surfaces = 24;

struct Ray {
    double x, y, z, dx, dy, dz;
};

struct Stack {
    const double *z, *k;
    double eta[max_surfaces];
};

struct Point {
    double x, y, z;
};

// Project onto each tangent plane and solve the near-cap quadratic.
// A negative *total* propagation is rejected in the final audit. During
// fitting a trial may cross an edge while mechanical residuals repair it.
template<bool audit>
int visit(const Stack& s, int begin, int end, Ray& p, Point* hits) {
    for (int i = begin; i < end; ++i) {
        const double c = s.k[i], back = (s.z[i] - p.z) / p.dz;
        const double u = p.x + back*p.dx, v = p.y + back*p.dy;
        const double r2 = u*u + v*v, b = p.dz - c*(u*p.dx + v*p.dy);
        const double disc = b*b - c*c*r2;
        if (!(b > 0 && disc > 0)) return 1;
        const double cosine = std::sqrt(disc);
        const double to_cap = c*r2/(b + cosine);
        const double dz = to_cap*p.dz, nz = 1 - c*dz;
        if (!(nz > 0)) return 1;
        if (audit && !(back + to_cap > 0)) return 2;
        p.x = u + to_cap*p.dx;
        p.y = v + to_cap*p.dy;
        p.z = s.z[i] + dz;
        hits[i] = Point{p.x, p.y, p.z};
        const double eta = s.eta[i], ct2 = 1 - eta*eta*(1 - disc);
        if (!(ct2 > 0)) return 3;
        const double change = std::sqrt(ct2) - eta*cosine;
        p.dx = eta*p.dx - change*c*p.x;
        p.dy = eta*p.dy - change*c*p.y;
        p.dz = eta*p.dz + change*nz;
        if (!(p.dz > 1.e-10)) return 4;
    }
    return 0;
}

template<bool audit>
int sample(const Stack& s, int ns, int split, int iters, const double* planes,
           double h, double px, double py, double A, double invB,
           double* out, double* limit, double* path) {
    const double obj = planes[0], iris = planes[1], image = planes[3];
    double sx = px*invB, sy = (py - A*h)*invB;
    Ray p{};
    Point hits[max_surfaces];
    for (int i = 0; i < iters; ++i) {
        const double az = 1 / std::sqrt(1 + sx*sx + sy*sy);
        p = Ray{0, h, obj, sx*az, sy*az, az};
        const int code = visit<audit>(s, 0, split, p, hits);
        if (code) return code;
        const double t = (iris - p.z)/p.dz;
        if (audit && !(t > 0)) return 2;
        p.x += t*p.dx;
        p.y += t*p.dy;
        p.z = iris;
        const double ex = px - p.x, ey = py - p.y;
        const double e2 = ex*ex + ey*ey;
        if (i + 1 == iters || e2 < 1.e-22) {
            out[6] = std::sqrt(e2);
            if (audit && !(out[6] <= 1.e-8)) return 5;
            break;
        }
        sx += ex*invB;
        sy += ey*invB;
    }
    const int code = visit<audit>(s, split, ns, p, hits);
    if (code) return code;
    if (audit && !(image > p.z)) return 2;
    out[2] = sx;
    out[3] = sy;
    out[4] = p.dx/p.dz;
    out[5] = p.dy/p.dz;
    out[0] = p.x + (image - p.z)*out[4];
    out[1] = p.y + (image - p.z)*out[5];
    if (!(std::isfinite(out[0]) && std::isfinite(out[1]))) return 6;
    for (int j = 0; j < ns; ++j) {
        const Point& q = hits[j];
        const double r2 = q.x*q.x + q.y*q.y;
        if (r2 > limit[j]) limit[j] = r2;
        if (audit) {
            path[j*3] = q.x;
            path[j*3+1] = q.y;
            path[j*3+2] = q.z;
        }
    }
    return 0;
}
}  // namespace

// All buffers are owned by Python. out is [trial, F/d/C, field, pupil, 8].
// An audit also records every final surface hit for verification and views.
VISION_API int vision_trace(int trials, int ns, int split, int nf, int np, int iters,
                            int audit, const double* z, const double* k,
                            const double* n, const double* planes, const double* heights,
                            const double* pupil, double* out, double* limits, double* paths) {
    if (ns < 2 || ns > max_surfaces || split < 1 || split >= ns || iters < 1 ||
        trials < 1 || nf < 1 || np < 1) return -1;
    for (int t = 0; t < trials; ++t) {
        Stack s{z + t*ns, k + t*ns, {}};
        const double* pl = planes + t*4;
        double* limit = limits + t*ns;
        for (int j = 0; j < ns; ++j) limit[j] = 0;
        for (int color = 0; color < 3; ++color) {
            double a = 1, b = 0, c = 0, d = 1, pos = pl[0], index = 1;
            for (int j = 0; j < ns; ++j) {
                const double next = n[j*3 + color];
                s.eta[j] = index/next;
                if (j < split) {
                    const double tau = (s.z[j] - pos)/index, power = (next - index)*s.k[j];
                    a += tau*c;
                    b += tau*d;
                    c -= power*a;
                    d -= power*b;
                    pos = s.z[j];
                }
                index = next;
            }
            const double A = a + (pl[1] - pos)*c, B = b + (pl[1] - pos)*d;
            const double invB = std::abs(B) > 1.e-10 ? 1/B : 0;
            for (int f = 0; f < nf; ++f) {
                for (int j = 0; j < np; ++j) {
                    const double px = pupil[j*2]*pl[2], py = pupil[j*2+1]*pl[2];
                    int code = 5;
                    if (invB != 0) {
                        if (audit)
                            code = sample<true>(s, ns, split, iters, pl, heights[f], px, py,
                                                A, invB, out, limit, paths);
                        else
                            code = sample<false>(s, ns, split, iters, pl, heights[f], px, py,
                                                 A, invB, out, limit, paths);
                    }
                    if (code) {
                        for (int i = 0; i < 7; ++i) out[i] = 0;
                    }
                    out[7] = code;
                    out += 8;
                    if (audit) paths += ns*3;
                }
            }
        }
        for (int j = 0; j < ns; ++j) limit[j] = std::sqrt(limit[j]);
    }
    return 0;
}

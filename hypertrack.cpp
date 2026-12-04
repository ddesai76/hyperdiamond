// hypertrack.cpp:  DETECT, FUSE AND TRACK TARGETS FROM 4-D RADAR ON THE D4 LATTICE
// AUTHOR:          DANIEL DESAI
// UPDATED:         2026-12-03
// VERSION:         0.1.0
//
// Each sensor's tessar (distance, azimuth, elevation, doppler) goes onto the D4 lattice,
// through CFAR on the 24-neighborhood and 24-connected labeling; each region becomes a
// measurement for an EKF that tracks targets in the vehicle frame and reports time to collision.
//
//   hypertrack --simulate [--frames 80] [--out scene]     synthetic scene, three radars
//   hypertrack --input DIR                                 DIR/scene.json and DIR/cubes/*.json
//   hypertrack --selftest
//
// signet: in tessar::float::front, in tessar::float::front_left, in tessar::float::front_right, in text::prior = '', in float::dt = 0.05, out text::state, out float::ttc, out tessar::float::tracked

#include "hyperdiamond.hpp"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <map>
#include <numbers>
#include <string>
#include <vector>

#if __has_include(<signet.hpp>)
#include <signet.hpp>
#define HYPERTRACK_SIGNET 1
#endif

namespace hd = hyperdiamond;
namespace fs = std::filesystem;
using vec3 = std::array<double, 3>;
using hd::index4;

constexpr double deg = std::numbers::pi / 180.0;

// ---------------------------------------------------------------- small matrices

template <int R, int C> struct mat {
    std::array<double, R * C> a{};
    double& operator()(int i, int j) { return a[i * C + j]; }
    double operator()(int i, int j) const { return a[i * C + j]; }
    static mat eye() {
        mat m;
        for (int i = 0; i < std::min(R, C); ++i) m(i, i) = 1;
        return m;
    }
    mat<C, R> t() const {
        mat<C, R> m;
        for (int i = 0; i < R; ++i)
            for (int j = 0; j < C; ++j) m(j, i) = (*this)(i, j);
        return m;
    }
};
template <int R, int K, int C> mat<R, C> operator*(const mat<R, K>& x, const mat<K, C>& y) {
    mat<R, C> m;
    for (int i = 0; i < R; ++i)
        for (int k = 0; k < K; ++k)
            for (int j = 0; j < C; ++j) m(i, j) += x(i, k) * y(k, j);
    return m;
}
template <int R, int C> mat<R, C> operator+(mat<R, C> x, const mat<R, C>& y) {
    for (int i = 0; i < R * C; ++i) x.a[i] += y.a[i];
    return x;
}
template <int R, int C> mat<R, C> operator-(mat<R, C> x, const mat<R, C>& y) {
    for (int i = 0; i < R * C; ++i) x.a[i] -= y.a[i];
    return x;
}
template <int N> mat<N, N> inverse(mat<N, N> m) {   // Gauss-Jordan, partial pivoting
    mat<N, N> r = mat<N, N>::eye();
    for (int c = 0; c < N; ++c) {
        int p = c;
        for (int i = c + 1; i < N; ++i)
            if (std::abs(m(i, c)) > std::abs(m(p, c))) p = i;
        for (int j = 0; j < N; ++j) std::swap(m(c, j), m(p, j)), std::swap(r(c, j), r(p, j));
        const double d = m(c, c);
        for (int j = 0; j < N; ++j) m(c, j) /= d, r(c, j) /= d;
        for (int i = 0; i < N; ++i)
            if (i != c) {
                const double f = m(i, c);
                for (int j = 0; j < N; ++j) m(i, j) -= f * m(c, j), r(i, j) -= f * r(c, j);
            }
    }
    return r;
}

// ---------------------------------------------------------------- geometry

vec3 operator+(vec3 a, const vec3& b) { return {a[0] + b[0], a[1] + b[1], a[2] + b[2]}; }
vec3 operator-(vec3 a, const vec3& b) { return {a[0] - b[0], a[1] - b[1], a[2] - b[2]}; }
vec3 operator*(double s, vec3 a) { return {s * a[0], s * a[1], s * a[2]}; }
double dot(const vec3& a, const vec3& b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
double norm(const vec3& a) { return std::sqrt(dot(a, a)); }

struct quat {
    double w = 1, x = 0, y = 0, z = 0;
    static quat from_ypr(double yaw, double pitch, double roll) {   // Z, then Y, then X; radians
        const double cy = std::cos(yaw / 2), sy = std::sin(yaw / 2), cp = std::cos(pitch / 2), sp = std::sin(pitch / 2);
        const double cr = std::cos(roll / 2), sr = std::sin(roll / 2);
        return {cr * cp * cy + sr * sp * sy, sr * cp * cy - cr * sp * sy, cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy};
    }
    vec3 rotate(const vec3& v) const {   // q v q*
        const vec3 u{x, y, z}, t = 2.0 * vec3{u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]};
        return v + w * t + vec3{u[1] * t[2] - u[2] * t[1], u[2] * t[0] - u[0] * t[2], u[0] * t[1] - u[1] * t[0]};
    }
    quat conj() const { return {w, -x, -y, -z}; }
};

// A radar on the vehicle: x forward, y left, z up, origin at the rear axle.
struct sensor {
    std::string name;
    vec3 pos;
    double yaw = 0, pitch = 0, roll = 0;   // degrees
    quat q() const { return quat::from_ypr(yaw * deg, pitch * deg, roll * deg); }
};

std::vector<sensor> default_rig() {
    return {{"front", {3.8, 0.0, 0.5}, 0, 0, 0}, {"front_left", {3.5, 0.85, 0.5}, 50, 0, 0}, {"front_right", {3.5, -0.85, 0.5}, -50, 0, 0}};
}

// The cube every simulated radar produces: 48 x 24 x 8 x 32 cells.
std::array<hd::axis, 4> default_axes() {
    return {hd::axis::uniform("distance", "m", 0.625, 1.25, 48), hd::axis::uniform("azimuth", "deg", -57.5, 5.0, 24),
            hd::axis::uniform("elevation", "deg", -8.75, 2.5, 8), hd::axis::uniform("doppler", "m/s", -16.0, 1.0, 32)};
}

// Range, azimuth, elevation (radians) and doppler of state x = (position, velocity) seen by s.
std::array<double, 4> observe(const std::array<double, 6>& x, const sensor& s) {
    const quat qi = s.q().conj();
    const vec3 p = qi.rotate(vec3{x[0], x[1], x[2]} - s.pos), v = qi.rotate(vec3{x[3], x[4], x[5]});
    const double r = std::max(norm(p), 1e-6);
    return {r, std::atan2(p[1], p[0]), std::asin(std::clamp(p[2] / r, -1.0, 1.0)), dot(v, p) / r};
}

// ---------------------------------------------------------------- detection

struct detection {
    int sensor;
    std::string region;
    std::array<double, 4> z;        // distance, azimuth (rad), elevation (rad), doppler
    std::array<double, 4> sigma;    // its standard deviations
    vec3 pos;                       // vehicle frame
    double snr_db;
};

struct sensor_frame {
    hd::diamond<float> d;           // the cube on the lattice, regions renamed to tracks later
    std::vector<detection> dets;
};

// CA-CFAR. tess2diamond's max policy spreads a target into the cells across each facet and each
// vertex, so those are the guard cells; the training cells are the 24 facets doubled (squared length 8).
constexpr auto training = [] {
    std::array<index4, 24> t{};
    for (int k = 0; k < 24; ++k)
        for (int a = 0; a < 4; ++a) t[k][a] = 2 * hd::facets[k][a];
    return t;
}();

sensor_frame detect(const hd::tessar<float>& cube, const sensor& s, int si, double alpha) {
    sensor_frame f{hd::tess2diamond(cube, hd::policy::max), {}};
    const auto& d = f.d;
    const auto tr = d.jumps(training);
    const float* v = d.data().data();
    std::vector<float> noise(d.size(), 0.0f);
    hd::diamond<float> hits(d.axes(), d.parity());
    for (std::size_t n = 0; n < d.size(); ++n) {
        const index4 site = d.site_of(n);
        if (!d.has_margin(site, 2) || hd::is_empty(v[n])) continue;
        const auto& t = tr[site[3] & 1];
        double m = 0;
        for (int k = 0; k < 24; ++k) m += v[static_cast<std::ptrdiff_t>(n) + t[k]];
        noise[n] = static_cast<float>(m / 24);
        if (v[n] > alpha * noise[n]) hits.data()[n] = v[n];
    }
    hits.find_regions([](float) { return true; }, "D");
    const auto& ax = d.axes();
    for (const auto& r : hits.regions()) {
        std::array<double, 4> c{};
        double w = 0, peak = 0, nz = 1;
        for (const auto& site : r.cells) {
            const double p = d.get(site);
            const auto x = d.position(site);
            for (int a = 0; a < 4; ++a) c[a] += p * x[a];
            w += p;
            if (p > peak) peak = p, nz = noise[d.offset(site)];
        }
        for (auto& x : c) x /= w;
        detection m{si, r.id, {c[0], c[1] * deg, c[2] * deg, c[3]},
                    {0.35 * ax[0].step(), 0.35 * ax[1].step() * deg, 0.5 * ax[2].step() * deg, 0.35 * ax[3].step()}, {}, 10 * std::log10(peak / nz)};
        const double ce = std::cos(m.z[2]);
        m.pos = s.pos + s.q().rotate(m.z[0] * vec3{ce * std::cos(m.z[1]), ce * std::sin(m.z[1]), std::sin(m.z[2])});
        f.dets.push_back(m);
    }
    for (const auto& r : hits.regions()) f.d.add_region(r);
    return f;
}

// ---------------------------------------------------------------- tracking

struct track {
    std::string id;
    mat<6, 1> x;
    mat<6, 6> P;
    int hits = 0, misses = 0, age = 0;
    bool confirmed = false, updated = false;
    std::optional<double> ttc;
};

// When the relative path first enters the vehicle's footprint, within 10 s.
std::optional<double> time_to_collision(const vec3& p, const vec3& v) {
    constexpr double lo[2] = {-1.0, -0.95}, hi[2] = {3.9, 0.95}, horizon = 10.0;
    double t0 = 0, t1 = horizon;
    for (int a = 0; a < 2; ++a) {
        if (std::abs(v[a]) < 1e-9) {
            if (p[a] < lo[a] || p[a] > hi[a]) return std::nullopt;
            continue;
        }
        double ta = (lo[a] - p[a]) / v[a], tb = (hi[a] - p[a]) / v[a];
        if (ta > tb) std::swap(ta, tb);
        t0 = std::max(t0, ta), t1 = std::min(t1, tb);
        if (t0 > t1) return std::nullopt;
    }
    return t0;
}

class tracker {
  public:
    std::vector<track> tracks;
    int next_id = 1;
    double accel = 4.0;     // process noise, (m/s^2)^2
    double gate = 16.0;     // chi-square, 4 degrees of freedom

    void predict(double dt) {
        mat<6, 6> F = mat<6, 6>::eye(), Q;
        for (int i = 0; i < 3; ++i) {
            F(i, i + 3) = dt;
            Q(i, i) = accel * dt * dt * dt / 3, Q(i, i + 3) = Q(i + 3, i) = accel * dt * dt / 2, Q(i + 3, i + 3) = accel * dt;
        }
        for (auto& t : tracks) t.x = F * t.x, t.P = F * t.P * F.t() + Q, t.updated = false, ++t.age;
    }

    // Updates with one sensor's detections; returns the track ID each detection went to ("" if dropped).
    std::vector<std::string> update(const std::vector<detection>& dets, const sensor& s) {
        struct pair_t {
            double d2;
            std::size_t t, m;
        };
        std::vector<pair_t> pairs;
        std::vector<std::vector<double>> d2(tracks.size(), std::vector<double>(dets.size(), 1e300));
        for (std::size_t t = 0; t < tracks.size(); ++t)
            for (std::size_t m = 0; m < dets.size(); ++m) {
                const auto [y, S, H] = innovation(tracks[t], dets[m], s);
                const double v = (y.t() * inverse(S) * y)(0, 0);
                d2[t][m] = v;
                if (v < gate) pairs.push_back({v, t, m});
            }
        std::sort(pairs.begin(), pairs.end(), [](const pair_t& a, const pair_t& b) { return a.d2 < b.d2; });
        std::vector<std::string> to(dets.size());
        std::vector<bool> t_used(tracks.size()), m_used(dets.size());
        for (const auto& p : pairs) {   // greedy global nearest neighbor
            if (t_used[p.t] || m_used[p.m]) continue;
            t_used[p.t] = m_used[p.m] = true;
            correct(tracks[p.t], dets[p.m], s);
            to[p.m] = tracks[p.t].id;
        }
        for (std::size_t m = 0; m < dets.size(); ++m) {
            if (m_used[m]) continue;
            bool near_one = false;   // a fragment of a target already updated: drop it
            for (std::size_t t = 0; t < t_used.size(); ++t) near_one |= t_used[t] && d2[t][m] < gate;
            if (!near_one) to[m] = spawn(dets[m], s);
        }
        return to;
    }

    void manage() {
        for (auto& t : tracks) {
            t.misses = t.updated ? 0 : t.misses + 1;
            if (!t.confirmed && t.hits >= 3) t.confirmed = true;
        }
        std::erase_if(tracks, [](const track& t) { return t.misses >= (t.confirmed ? 10 : 2); });
        for (std::size_t a = 0; a < tracks.size(); ++a)   // two tracks on one target: keep the older
            for (std::size_t b = a + 1; b < tracks.size(); ++b) {
                const vec3 dp{tracks[a].x(0, 0) - tracks[b].x(0, 0), tracks[a].x(1, 0) - tracks[b].x(1, 0), tracks[a].x(2, 0) - tracks[b].x(2, 0)};
                const vec3 dv{tracks[a].x(3, 0) - tracks[b].x(3, 0), tracks[a].x(4, 0) - tracks[b].x(4, 0), tracks[a].x(5, 0) - tracks[b].x(5, 0)};
                if (norm(dp) < 1.5 && norm(dv) < 2.0) {
                    tracks.erase(tracks.begin() + static_cast<std::ptrdiff_t>(tracks[a].age >= tracks[b].age ? b : a));
                    --b;
                }
            }
        for (auto& t : tracks)
            t.ttc = t.confirmed ? time_to_collision({t.x(0, 0), t.x(1, 0), t.x(2, 0)}, {t.x(3, 0), t.x(4, 0), t.x(5, 0)}) : std::nullopt;
    }

    std::optional<double> ttc() const {
        std::optional<double> m;
        for (const auto& t : tracks)
            if (t.ttc && (!m || *t.ttc < *m)) m = t.ttc;
        return m;
    }

  private:
    static std::array<double, 6> state(const track& t) { return {t.x(0, 0), t.x(1, 0), t.x(2, 0), t.x(3, 0), t.x(4, 0), t.x(5, 0)}; }

    static std::tuple<mat<4, 1>, mat<4, 4>, mat<4, 6>> innovation(const track& t, const detection& m, const sensor& s) {
        const auto x = state(t);
        const auto z0 = observe(x, s);
        mat<4, 6> H;
        for (int j = 0; j < 6; ++j) {   // central differences
            auto xp = x, xm = x;
            xp[j] += 1e-4, xm[j] -= 1e-4;
            const auto a = observe(xp, s), b = observe(xm, s);
            for (int i = 0; i < 4; ++i) H(i, j) = (a[i] - b[i]) / 2e-4;
        }
        mat<4, 1> y;
        for (int i = 0; i < 4; ++i) y(i, 0) = m.z[i] - z0[i];
        y(1, 0) = std::remainder(y(1, 0), 2 * std::numbers::pi);
        mat<4, 4> R;
        for (int i = 0; i < 4; ++i) R(i, i) = m.sigma[i] * m.sigma[i];
        return {y, H * t.P * H.t() + R, H};
    }

    static void correct(track& t, const detection& m, const sensor& s) {
        const auto [y, S, H] = innovation(t, m, s);
        const mat<6, 4> K = t.P * H.t() * inverse(S);
        const mat<6, 6> I_KH = mat<6, 6>::eye() - K * H;
        mat<4, 4> R;
        for (int i = 0; i < 4; ++i) R(i, i) = m.sigma[i] * m.sigma[i];
        t.x = t.x + K * y;
        t.P = I_KH * t.P * I_KH.t() + K * R * K.t();   // Joseph form
        if (!t.updated) ++t.hits;
        t.updated = true;
    }

    std::string spawn(const detection& m, const sensor& s) {
        track t;
        t.id = "T" + std::to_string(next_id++);
        const double ce = std::cos(m.z[2]);
        const vec3 los{ce * std::cos(m.z[1]), ce * std::sin(m.z[1]), std::sin(m.z[2])};
        const vec3 v = s.q().rotate(m.z[3] * los);   // only the radial part is seen
        for (int i = 0; i < 3; ++i) t.x(i, 0) = m.pos[i], t.x(i + 3, 0) = v[i];
        const double cross = m.z[0] * std::max(m.sigma[1], m.sigma[2]);
        for (int i = 0; i < 3; ++i) t.P(i, i) = m.sigma[0] * m.sigma[0] + cross * cross, t.P(i + 3, i + 3) = 25.0;
        t.hits = 1, t.updated = true;
        tracks.push_back(t);
        return t.id;
    }
};

// ---------------------------------------------------------------- simulation

struct target {
    std::string name;
    vec3 p, v;     // vehicle frame, relative to the moving vehicle
    double rcs;    // m^2
};

std::vector<target> default_scene() {
    return {{"lead car", {45.0, 0.0, 0.6}, {-6.0, 0.0, 0.0}, 10.0},
            {"crossing cyclist", {40.0, 12.0, 0.8}, {-9.0, -3.0, 0.0}, 2.0},
            {"car in the next lane", {20.0, -3.5, 0.6}, {1.5, 0.0, 0.0}, 10.0}};
}

struct rng {   // xoshiro256**
    std::uint64_t s[4];
    explicit rng(std::uint64_t seed) {
        for (auto& x : s) seed += 0x9E3779B97F4A7C15ull, x = (seed ^ (seed >> 30)) * 0xBF58476D1CE4E5B9ull, x ^= x >> 27;
    }
    std::uint64_t next() {
        auto rotl = [](std::uint64_t x, int k) { return (x << k) | (x >> (64 - k)); };
        const std::uint64_t r = rotl(s[1] * 5, 7) * 9, t = s[1] << 17;
        s[2] ^= s[0], s[3] ^= s[1], s[1] ^= s[2], s[0] ^= s[3], s[2] ^= t, s[3] = rotl(s[3], 45);
        return r;
    }
    double uniform() { return static_cast<double>(next() >> 11) * 0x1.0p-53; }
    double exponential() { return -std::log1p(-uniform()); }
};

// A sensor's cube: exponential noise of mean 1 plus each visible target, spread over ~1 cell.
hd::tessar<float> simulate_cube(const sensor& s, const std::vector<target>& scene, double t, rng& g) {
    hd::tessar<float> cube(default_axes());
    for (auto& v : cube.data()) v = static_cast<float>(g.exponential());
    const auto& ax = cube.axes();
    for (const auto& tg : scene) {
        const vec3 p = tg.p + t * tg.v;
        const auto z = observe({p[0], p[1], p[2], tg.v[0], tg.v[1], tg.v[2]}, s);
        const std::array<double, 4> x{z[0], z[1] / deg, z[2] / deg, z[3]};
        std::array<double, 4> u{};
        bool seen = true;
        for (int a = 0; a < 4; ++a) {
            u[a] = (x[a] - ax[a].origin()) / ax[a].step();
            seen &= u[a] >= 0 && u[a] <= static_cast<double>(ax[a].size() - 1);
        }
        if (!seen) continue;
        const double snr = 1e8 * tg.rcs / std::pow(std::max(z[0], 1.0), 4), sig = 0.7;
        index4 i;
        for (i[0] = static_cast<int>(u[0]) - 2; i[0] <= static_cast<int>(u[0]) + 3; ++i[0])
            for (i[1] = static_cast<int>(u[1]) - 2; i[1] <= static_cast<int>(u[1]) + 3; ++i[1])
                for (i[2] = static_cast<int>(u[2]) - 2; i[2] <= static_cast<int>(u[2]) + 3; ++i[2])
                    for (i[3] = static_cast<int>(u[3]) - 2; i[3] <= static_cast<int>(u[3]) + 3; ++i[3]) {
                        if (!cube.contains(i)) continue;
                        double e = 0;
                        for (int a = 0; a < 4; ++a) e += (i[a] - u[a]) * (i[a] - u[a]);
                        cube.get(i) += static_cast<float>(snr * std::exp(-0.5 * e / (sig * sig)));
                    }
    }
    return cube;
}

// ---------------------------------------------------------------- output

std::string num(double v) {
    if (!std::isfinite(v)) return "null";
    char b[32];
    std::snprintf(b, sizeof b, "%.6g", v);
    return b;
}
std::string vec(const vec3& v) { return "[" + num(v[0]) + "," + num(v[1]) + "," + num(v[2]) + "]"; }
std::string opt(const std::optional<double>& v) { return v ? num(*v) : "null"; }

std::string tracks_json(const tracker& tr) {
    std::string o = "[";
    for (const auto& t : tr.tracks) {
        if (o.size() > 1) o += ',';
        o += "{\"id\":\"" + t.id + "\",\"confirmed\":" + (t.confirmed ? "true" : "false") + ",\"position\":" +
             vec({t.x(0, 0), t.x(1, 0), t.x(2, 0)}) + ",\"velocity\":" + vec({t.x(3, 0), t.x(4, 0), t.x(5, 0)}) +
             ",\"sigma\":" + vec({std::sqrt(t.P(0, 0)), std::sqrt(t.P(1, 1)), std::sqrt(t.P(2, 2))}) + ",\"ttc\":" + opt(t.ttc) + "}";
    }
    return o + "]";
}

std::string sensors_json(const std::vector<sensor>& rig) {
    std::string o = "[";
    for (const auto& s : rig)
        o += (o.size() > 1 ? "," : "") + std::string("{\"name\":\"") + s.name + "\",\"position\":" + vec(s.pos) + ",\"yaw\":" + num(s.yaw) +
             ",\"pitch\":" + num(s.pitch) + ",\"roll\":" + num(s.roll) + "}";
    return o + "]";
}

// The state a Signet feedback pass carries from one run to the next.
std::string state_json(const tracker& tr, double time) {
    std::string o = "{\"time\":" + num(time) + ",\"next_id\":" + std::to_string(tr.next_id) + ",\"tracks\":[";
    for (std::size_t n = 0; n < tr.tracks.size(); ++n) {
        const auto& t = tr.tracks[n];
        char b[32];
        o += (n ? ",{" : "{") + std::string("\"id\":\"") + t.id + "\",\"hits\":" + std::to_string(t.hits) + ",\"misses\":" + std::to_string(t.misses) +
             ",\"age\":" + std::to_string(t.age) + ",\"confirmed\":" + (t.confirmed ? "true" : "false") + ",\"x\":[";
        for (int i = 0; i < 6; ++i) std::snprintf(b, sizeof b, "%s%.17g", i ? "," : "", t.x(i, 0)), o += b;
        o += "],\"P\":[";
        for (int i = 0; i < 36; ++i) std::snprintf(b, sizeof b, "%s%.17g", i ? "," : "", t.P.a[i]), o += b;
        o += "]}";
    }
    return o + "]}";
}

tracker tracker_from_state(std::string_view text, double& time) {
    tracker tr;
    if (text.empty()) return tr;
    const auto j = hd::detail::json_reader(text).document();
    if (const auto* v = j.find("time")) time = v->num;
    if (const auto* v = j.find("next_id")) tr.next_id = static_cast<int>(v->num);
    if (const auto* ts = j.find("tracks"))
        for (const auto& x : ts->items) {
            track t;
            t.id = x.find("id")->str;
            t.hits = static_cast<int>(x.find("hits")->num), t.misses = static_cast<int>(x.find("misses")->num);
            t.age = static_cast<int>(x.find("age")->num), t.confirmed = x.find("confirmed")->num != 0;
            for (int i = 0; i < 6; ++i) t.x(i, 0) = x.find("x")->items.at(i).num;
            for (int i = 0; i < 36; ++i) t.P.a[i] = x.find("P")->items.at(i).num;
            tr.tracks.push_back(t);
        }
    return tr;
}

// The lattice cube with each detection region named for the track it went to.
hd::diamond<float> tracked_diamond(const sensor_frame& f, const std::vector<std::string>& to) {
    hd::diamond<float> d = f.d;
    d.clear_regions();
    std::map<std::string, std::string> rename;
    for (std::size_t m = 0; m < f.dets.size(); ++m)
        if (!to[m].empty()) rename[f.dets[m].region] = to[m];
    for (auto r : f.d.regions()) {
        if (auto it = rename.find(r.id); it != rename.end()) r.id = it->second;
        d.add_region(std::move(r));
    }
    return d;
}

hd::diamond<float> rounded(hd::diamond<float> d) {   // two decimals keep the files small
    for (auto& v : d.data())
        if (!hd::is_empty(v)) v = std::round(v * 100.0f) / 100.0f;
    return d;
}

// ---------------------------------------------------------------- one frame

struct frame_result {
    std::vector<detection> dets;
    std::vector<hd::diamond<float>> diamonds;
};

frame_result step(tracker& tr, const std::vector<sensor>& rig, const std::vector<std::optional<hd::tessar<float>>>& cubes, double dt, double alpha) {
    frame_result out;
    tr.predict(dt);
    for (std::size_t s = 0; s < rig.size(); ++s) {
        if (!cubes[s]) continue;
        auto f = detect(*cubes[s], rig[s], static_cast<int>(s), alpha);
        const auto to = tr.update(f.dets, rig[s]);
        out.diamonds.push_back(tracked_diamond(f, to));
        for (std::size_t m = 0; m < f.dets.size(); ++m) {
            f.dets[m].region = to[m].empty() ? f.dets[m].region : to[m];
            out.dets.push_back(f.dets[m]);
        }
    }
    tr.manage();
    return out;
}

std::string detections_json(const std::vector<detection>& dets, const std::vector<sensor>& rig) {
    std::string o = "[";
    for (const auto& m : dets)
        o += (o.size() > 1 ? "," : "") + std::string("{\"sensor\":\"") + rig[m.sensor].name + "\",\"region\":\"" + m.region + "\",\"position\":" +
             vec(m.pos) + ",\"doppler\":" + num(m.z[3]) + ",\"snr_db\":" + num(m.snr_db) + "}";
    return o + "]";
}

// ---------------------------------------------------------------- modes

struct options {
    int frames = 80, cube_every = 20;
    double dt = 0.05, alpha = 8.0;
    std::uint64_t seed = 1;
    bool raw = false;
    std::string out = "scene", input;
};

int run(const options& o, bool simulate) {
    const auto rig = default_rig();
    const auto scene = default_scene();
    rng g(o.seed);
    const std::string dir = simulate || o.out != "scene" ? o.out : o.input;
    fs::create_directories(fs::path(dir) / "diamonds");
    if (o.raw && simulate) fs::create_directories(fs::path(dir) / "cubes");
    tracker tr;
    std::string frames = "[";
    int n = 0, detections = 0;
    for (int k = 0; simulate ? k < o.frames : true; ++k) {
        const double t = k * o.dt;
        std::vector<std::optional<hd::tessar<float>>> cubes(rig.size());
        bool any = false;
        for (std::size_t s = 0; s < rig.size(); ++s) {
            char name[64];
            std::snprintf(name, sizeof name, "%s_%04d.json", rig[s].name.c_str(), k);
            if (simulate) {
                cubes[s] = simulate_cube(rig[s], scene, t, g);
                if (o.raw && o.cube_every > 0 && k % o.cube_every == 0) hd::save((fs::path(dir) / "cubes" / name).string(), *cubes[s]);
            } else if (fs::exists(fs::path(o.input) / "cubes" / name)) {
                cubes[s] = hd::load_tessar<float>((fs::path(o.input) / "cubes" / name).string());
            }
            any |= cubes[s].has_value();
        }
        if (!any) break;
        const auto r = step(tr, rig, cubes, k ? o.dt : 0.0, o.alpha);
        detections += static_cast<int>(r.dets.size());
        if (o.cube_every > 0 && k % o.cube_every == 0)
            for (std::size_t s = 0, i = 0; s < rig.size(); ++s)
                if (cubes[s]) {
                    char name[64];
                    std::snprintf(name, sizeof name, "%s_%04d.json", rig[s].name.c_str(), k);
                    hd::save((fs::path(dir) / "diamonds" / name).string(), rounded(r.diamonds[i++]));
                }
        std::string truth = "[";
        if (simulate)
            for (const auto& tg : scene) {
                const vec3 p = tg.p + t * tg.v;
                truth += (truth.size() > 1 ? "," : "") + std::string("{\"name\":\"") + tg.name + "\",\"position\":" + vec(p) + ",\"velocity\":" + vec(tg.v) +
                         ",\"ttc\":" + opt(time_to_collision(p, tg.v)) + "}";
            }
        frames += (n++ ? "," : "") + std::string("{\"frame\":") + std::to_string(k) + ",\"time\":" + num(t) + ",\"ttc\":" + opt(tr.ttc()) +
                  ",\"tracks\":" + tracks_json(tr) + ",\"detections\":" + detections_json(r.dets, rig) + ",\"truth\":" + truth + "]}";
    }
    frames += "]";
    const std::string scene_json = "{\"dt\":" + num(o.dt) + ",\"frames\":" + std::to_string(n) + ",\"cube_every\":" + std::to_string(o.cube_every) +
                                   ",\"sensors\":" + sensors_json(rig) + "}";
    if (simulate) hd::write_file((fs::path(dir) / "scene.json").string(), scene_json);
    hd::write_file((fs::path(dir) / "tracks.json").string(), "{\"scene\":" + scene_json + ",\"frames\":" + frames + "}");

    // summary against the truth
    std::printf("hypertrack: %d frames, %d detections, %zu tracks (%zu confirmed) -> %s/\n", n, detections, tr.tracks.size(),
                static_cast<std::size_t>(std::count_if(tr.tracks.begin(), tr.tracks.end(), [](const track& t) { return t.confirmed; })), dir.c_str());
    if (simulate) {
        const double t = (n - 1) * o.dt;
        for (const auto& tg : scene) {
            const vec3 p = tg.p + t * tg.v;
            const track* best = nullptr;
            double e = 1e9;
            for (const auto& tk : tr.tracks)
                if (tk.confirmed && norm(vec3{tk.x(0, 0), tk.x(1, 0), tk.x(2, 0)} - p) < e) e = norm(vec3{tk.x(0, 0), tk.x(1, 0), tk.x(2, 0)} - p), best = &tk;
            if (!best) {
                std::printf("  %-22s no track\n", tg.name.c_str());
                continue;
            }
            const double ev = norm(vec3{best->x(3, 0), best->x(4, 0), best->x(5, 0)} - tg.v);
            const auto tt = time_to_collision(p, tg.v);
            std::printf("  %-22s %-4s position error %.2f m, velocity error %.2f m/s, ttc %s (truth %s)\n", tg.name.c_str(), best->id.c_str(), e, ev,
                        best->ttc ? (num(*best->ttc) + " s").c_str() : "none", tt ? (num(*tt) + " s").c_str() : "none");
        }
    }
    return 0;
}

#ifdef HYPERTRACK_SIGNET
// One frame per run. Track state goes out on 'state' and comes back on 'prior' in the next pass.
int run_signet() {
    const auto rig = default_rig();
    std::vector<std::optional<hd::tessar<float>>> cubes(rig.size());
    for (std::size_t s = 0; s < rig.size(); ++s)
        if (signet::detail::inputs().count(rig[s].name)) {
            const auto& r = signet::detail::get(rig[s].name);
            if (!r.tok.empty() && r.tok[0] != "nan") cubes[s] = hd::tessar_from_json<float>(signet::detail::unescape(r.tok[0]));
        }
    std::string prior = signet::detail::inputs().count("prior") ? signet::in<std::string>("prior") : std::string();
    if (prior == "''") prior.clear();   // Signet 26.b.0.1.9.5 passes a text default as its literal
    const double dt = signet::detail::inputs().count("dt") ? signet::in<double>("dt") : 0.05;
    double time = 0;
    tracker tr = tracker_from_state(prior, time);
    const auto r = step(tr, rig, cubes, prior.empty() ? 0.0 : dt, 8.0);
    if (!prior.empty()) time += dt;
    signet::out("state", state_json(tr, time), "text");
    const auto ttc = tr.ttc();
    signet::out("ttc", ttc ? *ttc : std::nan(""), "float");
    if (!r.diamonds.empty()) signet::detail::emit("tracked", hd::to_json(rounded(r.diamonds.front()), false), "tessar::float");   // no "lattice" until Signet takes it
    return 0;
}
#endif

// ---------------------------------------------------------------- self-test

int selftest() {
    int failed = 0;
    auto check = [&](const char* what, bool ok, const std::string& more = "") {
        std::printf("%s  %s%s%s\n", ok ? "PASS" : "FAIL", what, more.empty() ? "" : ": ", more.c_str());
        failed += !ok;
    };
    const std::string v = hd::verify();
    check("lattice, Hurwitz units, 1,152 symmetries, nearest sites", v.empty(), v);

    rng g(7);
    const auto rig = default_rig();
    const std::vector<target> one{{"car", {30.0, 2.0, 0.6}, {-5.0, 0.5, 0.0}, 10.0}};
    const auto cube = simulate_cube(rig[0], one, 0.0, g);
    const auto d = hd::tess2diamond(cube, hd::policy::max);
    check("diamond holds half the cells", d.size() * 2 == cube.size());
    const auto back = hd::diamond2tess(d);
    check("diamond -> tessar -> diamond is exact", hd::to_json(hd::tess2diamond(back)) == hd::to_json(back));
    check("JSON round trip", hd::to_json(hd::tessar_from_json<float>(hd::to_json(back))) == hd::to_json(back));

    std::vector<std::byte> buf(hd::frame_bytes(d));
    hd::write_frame(std::span<std::byte>(buf), d);
    const auto view = hd::wrap_frame<hd::diamond<float>>(std::span<std::byte>(buf));
    check("shared-memory frame wraps without copying", view.is_view() && view.peak() == d.peak());

    const auto f = detect(cube, rig[0], 0, 8.0);
    const auto truth = observe({30.0, 2.0, 0.6, -5.0, 0.5, 0.0}, rig[0]);
    bool found = false;
    for (const auto& m : f.dets) found |= std::abs(m.z[0] - truth[0]) < 1.0 && std::abs(m.z[3] - truth[3]) < 1.0;
    check("CFAR finds the target", found, std::to_string(f.dets.size()) + " detection(s)");
    check("CFAR false alarms", f.dets.size() <= 2, std::to_string(f.dets.size() - (found ? 1 : 0)));

    tracker tr;
    for (int k = 0; k < 40; ++k) {
        std::vector<std::optional<hd::tessar<float>>> cubes{simulate_cube(rig[0], one, k * 0.05, g), std::nullopt, std::nullopt};
        step(tr, rig, cubes, k ? 0.05 : 0.0, 8.0);
    }
    const vec3 p = one[0].p + 39 * 0.05 * one[0].v;
    double e = 1e9;
    for (const auto& t : tr.tracks)
        if (t.confirmed) e = std::min(e, norm(vec3{t.x(0, 0), t.x(1, 0), t.x(2, 0)} - p));
    check("EKF converges on a straight path", e < 0.75, num(e) + " m");

    double time = 0;
    const auto again = tracker_from_state(state_json(tr, 1.95), time);
    check("track state survives a pass", again.tracks.size() == tr.tracks.size() && state_json(again, time) == state_json(tr, 1.95));
    std::printf("%s\n", failed ? "selftest FAILED" : "selftest ok");
    return failed ? 1 : 0;
}

// ---------------------------------------------------------------- main

int main(int argc, char** argv) try {
#ifdef HYPERTRACK_SIGNET
    if (std::getenv("SIGNET_MODULE") || std::getenv("STARFIRE_MODULE")) return run_signet();
#endif
    options o;
    bool simulate = false;
    std::vector<std::string> a(argv + 1, argv + argc);
    auto value = [&](std::size_t& i) -> const std::string& {
        if (i + 1 >= a.size()) throw std::invalid_argument(a[i] + " needs a value");
        return a[++i];
    };
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (a[i] == "--simulate") simulate = true;
        else if (a[i] == "--input") o.input = value(i);
        else if (a[i] == "--out") o.out = value(i);
        else if (a[i] == "--frames") o.frames = std::stoi(value(i));
        else if (a[i] == "--dt") o.dt = std::stod(value(i));
        else if (a[i] == "--seed") o.seed = std::stoull(value(i));
        else if (a[i] == "--cube-every") o.cube_every = std::stoi(value(i));
        else if (a[i] == "--alpha") o.alpha = std::stod(value(i));
        else if (a[i] == "--raw") o.raw = true;
        else if (a[i] == "--selftest") return selftest();
        else if (a[i] == "--version") return std::printf("hypertrack 0.1.0 (hyperdiamond %s)\n", hd::version.data()), 0;
        else {
            std::printf("usage: hypertrack --simulate [--frames N] [--dt S] [--seed N] [--out DIR] [--cube-every K] [--raw] [--alpha A]\n"
                        "       hypertrack --input DIR [--out DIR] [--alpha A]\n"
                        "       hypertrack --selftest | --version\n");
            return a[i] == "--help" || a[i] == "-h" ? 0 : 2;
        }
    }
    if (!simulate && o.input.empty()) return std::printf("hypertrack: give --simulate or --input DIR (--help for more)\n"), 2;
    return run(o, simulate);
} catch (const std::exception& e) {
    std::fprintf(stderr, "hypertrack: %s\n", e.what());
    return 1;
}

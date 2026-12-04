// hyperdiamond.hpp:  4-D DATA ON THE D4 LATTICE (C++23, standard library only)
// AUTHOR:            DANIEL DESAI
// UPDATED:           2026-12-03
// VERSION:           0.1.0
//
// tessar<T>:  a dense 4-D tensor with named, coordinated axes.
// diamond<T>: data on the D4 lattice, whose cells are 24-cells (hyper-diamonds).
// Plus tess2diamond / diamond2tess, Hurwitz quaternions, the 1,152 symmetries
// of the lattice, JSON and shared-memory frames.

#pragma once
#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <complex>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <fstream>
#include <limits>
#include <optional>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>
#if __has_include(<mdspan>)
#include <mdspan>
#endif

namespace hyperdiamond {

inline constexpr std::string_view version = "0.1.0";

using index4 = std::array<int, 4>;

// ---------------------------------------------------------------- values

template <class T> struct is_complex : std::false_type {};
template <class F> struct is_complex<std::complex<F>> : std::bool_constant<std::floating_point<F>> {};

template <class T>
concept cell_value = std::floating_point<T> || is_complex<T>::value;

template <cell_value T> constexpr T empty_value() {
    if constexpr (std::floating_point<T>) return std::numeric_limits<T>::quiet_NaN();
    else {
        using F = typename T::value_type;
        return T(std::numeric_limits<F>::quiet_NaN(), std::numeric_limits<F>::quiet_NaN());
    }
}

template <cell_value T> constexpr bool is_empty(const T& v) {
    if constexpr (std::floating_point<T>) return v != v;
    else return v.real() != v.real();
}

template <cell_value T> double magnitude(const T& v) { return static_cast<double>(std::abs(v)); }

[[noreturn]] inline void fail(const std::string& what) { throw std::invalid_argument("hyperdiamond: " + what); }

// ---------------------------------------------------------------- axes and regions

struct axis {
    std::string name, units;
    std::vector<double> coords;

    static axis uniform(std::string name, std::string units, double origin, double step, std::size_t n) {
        axis a{std::move(name), std::move(units), {}};
        a.coords.resize(n);
        for (std::size_t i = 0; i < n; ++i) a.coords[i] = origin + step * static_cast<double>(i);
        return a;
    }
    std::size_t size() const { return coords.size(); }
    double origin() const { return coords.at(0); }
    double step() const { return coords.size() > 1 ? coords[1] - coords[0] : 1.0; }
    bool is_uniform() const {
        if (coords.size() < 2) return true;
        const double s = step(), tol = 1e-9 * std::max(1.0, std::abs(s) * static_cast<double>(coords.size()));
        if (s == 0) return false;
        for (std::size_t i = 1; i < coords.size(); ++i)
            if (std::abs(coords[i] - (coords[0] + s * static_cast<double>(i))) > tol) return false;
        return true;
    }
    std::size_t nearest(double x) const {           // index of the closest coordinate
        std::size_t best = 0;
        for (std::size_t i = 1; i < coords.size(); ++i)
            if (std::abs(coords[i] - x) < std::abs(coords[best] - x)) best = i;
        return best;
    }
};

struct region {
    std::string id;
    std::vector<index4> cells;
};

struct lattice_info {
    bool d4 = false;   // false: every cell (Z4); true: only cells whose index sum has this parity
    int parity = 0;
};

// ---------------------------------------------------------------- D4 lattice constants

namespace detail {

constexpr long long rint(double x) {             // round half away from zero
    long long t = static_cast<long long>(x);
    const double f = x - static_cast<double>(t);
    if (f >= 0.5) ++t;
    else if (f <= -0.5) --t;
    return t;
}
constexpr double dabs(double x) { return x < 0 ? -x : x; }
constexpr int sum(const index4& v) { return v[0] + v[1] + v[2] + v[3]; }
constexpr int norm2(const index4& v) { return v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3]; }
constexpr int parity_of(int s) { return s & 1; }   // also right for negative s (two's complement)

}  // namespace detail

// Conway & Sloane: the nearest point of D4 (parity 0) or D4 + e0 (parity 1), in index units.
constexpr index4 nearest_site(const std::array<double, 4>& x, int parity = 0) {
    const double shift = parity ? 1.0 : 0.0;
    std::array<double, 4> y{x[0] - shift, x[1], x[2], x[3]};
    index4 f{};
    for (int i = 0; i < 4; ++i) f[i] = static_cast<int>(detail::rint(y[i]));
    if (detail::parity_of(detail::sum(f))) {
        int k = 0;
        double worst = -1;
        for (int i = 0; i < 4; ++i) {
            const double e = detail::dabs(y[i] - f[i]);
            if (e > worst) worst = e, k = i;
        }
        f[k] += (y[k] >= f[k]) ? 1 : -1;
    }
    f[0] += parity;
    return f;
}

// ---------------------------------------------------------------- Hurwitz quaternions

// (w + xi + yj + zk) / 2, stored doubled so every Hurwitz quaternion is four integers
// of one parity: all even (Lipschitz) or all odd (half-integer).
struct hurwitz {
    int w = 0, x = 0, y = 0, z = 0;

    constexpr bool operator==(const hurwitz&) const = default;
    constexpr hurwitz operator-() const { return {-w, -x, -y, -z}; }
    constexpr hurwitz conj() const { return {w, -x, -y, -z}; }
    constexpr int norm() const { return (w * w + x * x + y * y + z * z) / 4; }
    friend constexpr hurwitz operator+(hurwitz a, hurwitz b) { return {a.w + b.w, a.x + b.x, a.y + b.y, a.z + b.z}; }
    friend constexpr hurwitz operator*(hurwitz a, hurwitz b) {   // Hamilton product of halves: (2p)(2q)/2 = 2pq
        return {(a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z) / 2, (a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y) / 2,
                (a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x) / 2, (a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w) / 2};
    }
    constexpr bool valid() const { return ((w ^ x) & 1) == 0 && ((w ^ y) & 1) == 0 && ((w ^ z) & 1) == 0; }
};

namespace detail {
constexpr std::array<hurwitz, 24> make_units() {
    std::array<hurwitz, 24> u{};
    int n = 0;
    u[n++] = {2, 0, 0, 0};
    u[n++] = {-2, 0, 0, 0};
    u[n++] = {0, 2, 0, 0};
    u[n++] = {0, -2, 0, 0};
    u[n++] = {0, 0, 2, 0};
    u[n++] = {0, 0, -2, 0};
    u[n++] = {0, 0, 0, 2};
    u[n++] = {0, 0, 0, -2};
    for (int s = 0; s < 16; ++s)
        u[n++] = {(s & 8) ? -1 : 1, (s & 4) ? -1 : 1, (s & 2) ? -1 : 1, (s & 1) ? -1 : 1};
    return u;
}
}  // namespace detail

// The 24 unit Hurwitz quaternions: the binary tetrahedral group 2T, the vertices of a 24-cell.
inline constexpr std::array<hurwitz, 24> hurwitz_units = detail::make_units();

constexpr int find_unit(const hurwitz& q) {
    for (int k = 0; k < 24; ++k)
        if (hurwitz_units[k] == q) return k;
    return -1;
}

// cayley[i][j] is the index of hurwitz_units[i] * hurwitz_units[j].
inline constexpr auto cayley = [] {
    std::array<std::array<std::uint8_t, 24>, 24> t{};
    for (int i = 0; i < 24; ++i)
        for (int j = 0; j < 24; ++j) t[i][j] = static_cast<std::uint8_t>(find_unit(hurwitz_units[i] * hurwitz_units[j]));
    return t;
}();

// D4 is (1 + i) times the Hurwitz order: lattice vectors <-> Hurwitz quaternions.
constexpr index4 to_offset(const hurwitz& h) {
    const hurwitz p = hurwitz{2, 2, 0, 0} * h;     // doubled (1 + i) h
    return {p.w / 2, p.x / 2, p.y / 2, p.z / 2};
}
constexpr hurwitz to_hurwitz(const index4& v) {  // (1 - i) v / 2, v of even index sum
    return hurwitz{1, -1, 0, 0} * hurwitz{2 * v[0], 2 * v[1], 2 * v[2], 2 * v[3]};
}

// A 24-cell meets each of its 24 nearest neighbors across one octahedral facet: the offset
// across each facet, ordered so facets[k] = to_offset(hurwitz_units[k]).
inline constexpr auto facets = [] {
    std::array<index4, 24> r{};
    for (int k = 0; k < 24; ++k) r[k] = to_offset(hurwitz_units[k]);
    return r;
}();

// The offset to each of the 24 cells that touch a site's cell only at a vertex: twice that
// vertex, squared length 4.
inline constexpr auto vertices = [] {
    std::array<index4, 24> r{};
    int n = 0;
    for (int a = 0; a < 4; ++a)
        for (int s : {2, -2}) {
            index4 v{};
            v[a] = s;
            r[n++] = v;
        }
    for (int s = 0; s < 16; ++s) r[n++] = {(s & 8) ? -1 : 1, (s & 4) ? -1 : 1, (s & 2) ? -1 : 1, (s & 1) ? -1 : 1};
    return r;
}();

// The 12 facets within one layer of the last axis, where the sites form a face-centered cubic
// lattice; they are the 12 faces of the layer's rhombic dodecahedra.
inline constexpr auto layer_facets = [] {
    std::array<index4, 12> r{};
    int n = 0;
    for (const auto& v : facets)
        if (v[3] == 0) r[n++] = v;
    return r;
}();

// ---------------------------------------------------------------- symmetries: the Weyl group W(F4)

// A symmetry of D4, as a 4x4 matrix stored doubled (entries are 0, +-1/2 or +-1).
struct symmetry {
    std::array<std::int8_t, 16> m2{};

    constexpr bool operator==(const symmetry&) const = default;
    constexpr bool operator<(const symmetry& o) const { return m2 < o.m2; }
    constexpr index4 operator()(const index4& v) const {   // v must have an even index sum
        index4 r{};
        for (int i = 0; i < 4; ++i) {
            int s = 0;
            for (int j = 0; j < 4; ++j) s += m2[i * 4 + j] * v[j];
            r[i] = s / 2;
        }
        return r;
    }
    friend constexpr symmetry operator*(const symmetry& a, const symmetry& b) {   // a after b
        symmetry c;
        for (int i = 0; i < 4; ++i)
            for (int j = 0; j < 4; ++j) {
                int s = 0;
                for (int k = 0; k < 4; ++k) s += a.m2[i * 4 + k] * b.m2[k * 4 + j];
                c.m2[i * 4 + j] = static_cast<std::int8_t>(s / 2);
            }
        return c;
    }
    constexpr symmetry inverse() const {              // orthogonal: the transpose
        symmetry t;
        for (int i = 0; i < 4; ++i)
            for (int j = 0; j < 4; ++j) t.m2[i * 4 + j] = m2[j * 4 + i];
        return t;
    }
    // perm[k] is the neighbor that neighbor k becomes.
    constexpr std::array<std::uint8_t, 24> permutation() const {
        std::array<std::uint8_t, 24> p{};
        for (int k = 0; k < 24; ++k) {
            const index4 v = (*this)(facets[k]);
            for (int j = 0; j < 24; ++j)
                if (facets[j] == v) p[k] = static_cast<std::uint8_t>(j);
        }
        return p;
    }
};

namespace detail {
constexpr std::array<symmetry, 1152> make_symmetries() {
    // W(B4) (signed permutations) times three coset representatives: I and two reflections
    // in short facets 1/2(1,1,1,1) and 1/2(1,1,1,-1), which carry the frame {+-e_i} to the
    // other two frames of short facets.
    std::array<symmetry, 3> c{};
    for (int i = 0; i < 4; ++i) {
        c[0].m2[i * 5] = 2;
        for (int j = 0; j < 4; ++j) {
            const int s = (i == 3 ? -1 : 1) * (j == 3 ? -1 : 1);
            c[1].m2[i * 4 + j] = static_cast<std::int8_t>(i == j ? 1 : -1);
            c[2].m2[i * 4 + j] = static_cast<std::int8_t>(i == j ? 1 : -s);
        }
    }
    std::array<symmetry, 1152> g{};
    std::array<int, 4> perm{0, 1, 2, 3};
    int n = 0;
    for (int ci = 0; ci < 3; ++ci) {
        perm = {0, 1, 2, 3};
        do {
            for (int s = 0; s < 16; ++s) {
                symmetry b;
                for (int r = 0; r < 4; ++r) b.m2[r * 4 + perm[r]] = static_cast<std::int8_t>((s >> r) & 1 ? -2 : 2);
                g[n++] = b * c[ci];
            }
        } while (std::next_permutation(perm.begin(), perm.end()));
    }
    return g;
}
}  // namespace detail

// All 1,152 symmetries of the D4 lattice that fix the origin; [0] is the identity.
inline const std::array<symmetry, 1152>& symmetries() {
    static constexpr auto g = detail::make_symmetries();
    return g;
}

// 24 per-facet values carried by a symmetry: out[perm[k]] = in[k].
template <class V> constexpr std::array<V, 24> transform(const std::array<V, 24>& in, const symmetry& s) {
    const auto p = s.permutation();
    std::array<V, 24> out{};
    for (int k = 0; k < 24; ++k) out[p[k]] = in[k];
    return out;
}

// ---------------------------------------------------------------- storage

namespace detail {

template <class T> class buffer {        // owns its cells, or views someone else's
    std::vector<T> own_;
    T* ptr_ = nullptr;
    std::size_t n_ = 0;
    bool view_ = false;

  public:
    buffer() = default;
    buffer(std::size_t n, const T& fill) : own_(n, fill), ptr_(own_.data()), n_(n) {}
    static buffer wrap(std::span<T> s) {
        buffer b;
        b.ptr_ = s.data(), b.n_ = s.size(), b.view_ = true;
        return b;
    }
    buffer(const buffer& o) : own_(o.own_), ptr_(o.view_ ? o.ptr_ : own_.data()), n_(o.n_), view_(o.view_) {}
    buffer(buffer&& o) noexcept : own_(std::move(o.own_)), ptr_(o.view_ ? o.ptr_ : own_.data()), n_(o.n_), view_(o.view_) {
        o.ptr_ = nullptr, o.n_ = 0;
    }
    buffer& operator=(buffer o) noexcept {
        own_ = std::move(o.own_), view_ = o.view_, n_ = o.n_;
        ptr_ = view_ ? o.ptr_ : own_.data();
        return *this;
    }
    T* data() { return ptr_; }
    const T* data() const { return ptr_; }
    std::size_t size() const { return n_; }
    bool is_view() const { return view_; }
};

inline void check_axes(const std::array<axis, 4>& ax) {
    for (int a = 0; a < 4; ++a) {
        if (ax[a].name.empty()) fail("axis " + std::to_string(a) + " has no name");
        if (ax[a].coords.empty()) fail("axis " + ax[a].name + " has no coordinates");
        for (int b = 0; b < a; ++b)
            if (ax[a].name == ax[b].name) fail("two axes are named " + ax[a].name);
    }
}

inline std::array<double, 2> box_edges(const axis& a, std::size_t i) {   // halfway to each neighbor
    const auto& c = a.coords;
    if (c.size() == 1) return {c[0], c[0]};
    const double lo = i > 0 ? (c[i] - c[i - 1]) / 2 : (c[1] - c[0]) / 2;
    const double hi = i + 1 < c.size() ? (c[i + 1] - c[i]) / 2 : (c[i] - c[i - 1]) / 2;
    return {std::min(c[i] - lo, c[i] + hi), std::max(c[i] - lo, c[i] + hi)};
}

// The classes' internals, for the queries they share.
struct access {
    template <class C> static std::array<double, 2> edges(const C& c, int a, std::size_t i) { return c.edges(a, i); }
    template <class C> static C blank(const C& c) { return c.blank(); }
    template <class C> static auto& regions(C& c) { return c.regions_ref(); }
};

// Queries shared by tessar and diamond. C provides axes(), for_each(f(index4, const T&)),
// contains(index4), get(index4), and through access: edges, blank, regions.
template <class C> int axis_of(const C& c, std::string_view name) {
    for (int a = 0; a < 4; ++a)
        if (c.axes()[a].name == name) return a;
    std::string have;
    for (const auto& x : c.axes()) have += (have.empty() ? "" : ", ") + x.name;
    fail("no axis " + std::string(name) + "; this one has " + have);
}
inline void check_axis_index(int a) {
    if (a < 0 || a > 3) fail("axis index " + std::to_string(a) + " is not 0 to 3");
}

template <class C> std::optional<index4> peak_cell(const C& c) {
    std::optional<index4> best;
    double m = -1;
    c.for_each([&](const index4& i, const auto& v) {
        if (!is_empty(v) && magnitude(v) > m) m = magnitude(v), best = i;
    });
    return best;
}

template <class C> std::optional<std::array<double, 2>> support(const C& c, int a) {
    check_axis_index(a);
    std::optional<std::array<double, 2>> s;
    c.for_each([&](const index4& i, const auto& v) {
        if (is_empty(v)) return;
        const auto e = access::edges(c, a, static_cast<std::size_t>(i[a]));
        if (!s) s = e;
        else (*s)[0] = std::min((*s)[0], e[0]), (*s)[1] = std::max((*s)[1], e[1]);
    });
    return s;
}

template <class C, class T> std::vector<T> project(const C& c, int a) {
    check_axis_index(a);
    std::vector<T> out(c.axes()[a].size(), empty_value<T>());
    c.for_each([&](const index4& i, const T& v) {
        auto& o = out[static_cast<std::size_t>(i[a])];
        if (!is_empty(v) && (is_empty(o) || magnitude(v) > magnitude(o))) o = v;
    });
    return out;
}

template <class C, class T> std::vector<T> line(const C& c, int a, const std::array<double, 3>& at) {
    check_axis_index(a);
    index4 i{};
    for (int b = 0, k = 0; b < 4; ++b)
        if (b != a) i[b] = static_cast<int>(c.axes()[b].nearest(at[k++]));
    std::vector<T> out(c.axes()[a].size(), empty_value<T>());
    for (std::size_t n = 0; n < out.size(); ++n) {
        i[a] = static_cast<int>(n);
        if (c.contains(i)) out[n] = c.get(i);
    }
    return out;
}

template <class C> void check_region(const C& c, const region& r, std::size_t skip) {
    if (r.id.empty()) fail("a region needs an ID");
    const auto& rs = access::regions(c);
    for (std::size_t k = 0; k < rs.size(); ++k)
        if (k != skip && rs[k].id == r.id) fail("two regions are named " + r.id);
    for (const auto& i : r.cells) {
        auto show = [&] { return "[" + std::to_string(i[0]) + ", " + std::to_string(i[1]) + ", " + std::to_string(i[2]) + ", " + std::to_string(i[3]) + "]"; };
        if (!c.contains(i)) fail("region " + r.id + ": cell " + show() + " is outside");
        if (is_empty(c.get(i))) fail("region " + r.id + ": cell " + show() + " is empty");
        for (std::size_t k = 0; k < rs.size(); ++k)
            if (k != skip && std::find(rs[k].cells.begin(), rs[k].cells.end(), i) != rs[k].cells.end())
                fail("cell " + show() + " is in regions " + rs[k].id + " and " + r.id);
    }
}

template <class C> C region_of(const C& c, std::string_view id) {
    for (const auto& r : access::regions(c))
        if (r.id == id) {
            C out = access::blank(c);
            for (const auto& i : r.cells) out.get(i) = c.get(i);
            access::regions(out).push_back(r);
            return out;
        }
    std::string have;
    for (const auto& r : access::regions(c)) have += (have.empty() ? "" : ", ") + r.id;
    fail("no region " + std::string(id) + "; this one has " + (have.empty() ? "none" : have));
}

}  // namespace detail

// ---------------------------------------------------------------- tessar

template <cell_value T> class tessar {
  public:
    using value_type = T;

    tessar() = default;
    explicit tessar(std::array<axis, 4> axes) : axes_(std::move(axes)) {
        detail::check_axes(axes_);
        cells_ = detail::buffer<T>(count(), empty_value<T>());
    }
    // A tessar over someone else's cells (axis 0 outermost); no copy.
    static tessar wrap(std::array<axis, 4> axes, std::span<T> cells) {
        tessar t;
        t.axes_ = std::move(axes);
        detail::check_axes(t.axes_);
        if (cells.size() != t.count()) fail("wrap: " + std::to_string(cells.size()) + " cells for " + std::to_string(t.count()));
        t.cells_ = detail::buffer<T>::wrap(cells);
        return t;
    }

    const std::array<axis, 4>& axes() const { return axes_; }
    int axis_index(std::string_view name) const { return detail::axis_of(*this, name); }
    std::array<std::size_t, 4> extents() const { return {axes_[0].size(), axes_[1].size(), axes_[2].size(), axes_[3].size()}; }
    std::size_t size() const { return cells_.size(); }
    std::span<T> data() { return {cells_.data(), cells_.size()}; }
    std::span<const T> data() const { return {cells_.data(), cells_.size()}; }
    bool is_view() const { return cells_.is_view(); }

    std::size_t offset(const index4& i) const {
        return ((static_cast<std::size_t>(i[0]) * axes_[1].size() + i[1]) * axes_[2].size() + i[2]) * axes_[3].size() + i[3];
    }
    index4 index_of(std::size_t off) const {
        index4 i{};
        for (int a = 3; a >= 0; --a) i[a] = static_cast<int>(off % axes_[a].size()), off /= axes_[a].size();
        return i;
    }
    bool contains(const index4& i) const {
        for (int a = 0; a < 4; ++a)
            if (i[a] < 0 || static_cast<std::size_t>(i[a]) >= axes_[a].size()) return false;
        if (lattice_.d4 && detail::parity_of(detail::sum(i)) != lattice_.parity) return false;
        return true;
    }
    T& get(const index4& i) { return cells_.data()[offset(i)]; }
    const T& get(const index4& i) const { return cells_.data()[offset(i)]; }
    T& operator[](int i, int j, int k, int l) { return get({i, j, k, l}); }
    const T& operator[](int i, int j, int k, int l) const { return get({i, j, k, l}); }
    T& operator[](const index4& i) { return get(i); }
    const T& operator[](const index4& i) const { return get(i); }
    T& at(const index4& i) {
        if (!contains(i)) fail("cell outside the tessar");
        return get(i);
    }
    bool occupied(const index4& i) const { return contains(i) && !is_empty(get(i)); }

    template <class F> void for_each(F&& f) {
        for (std::size_t n = 0; n < size(); ++n) f(index_of(n), cells_.data()[n]);
    }
    template <class F> void for_each(F&& f) const {
        for (std::size_t n = 0; n < size(); ++n) f(index_of(n), std::as_const(cells_.data()[n]));
    }

    // A D4 marker: only cells of one index-sum parity may be occupied (see diamond2tess).
    lattice_info lattice() const { return lattice_; }
    void set_lattice(lattice_info l) {
        if (l.d4)
            for (std::size_t n = 0; n < size(); ++n)
                if (!is_empty(cells_.data()[n]) && detail::parity_of(detail::sum(index_of(n))) != l.parity)
                    fail("set_lattice: an occupied cell has the wrong parity");
        lattice_ = l;
    }

    const std::vector<hyperdiamond::region>& regions() const { return regions_; }
    std::vector<std::string> region_ids() const {
        std::vector<std::string> ids;
        for (const auto& r : regions_) ids.push_back(r.id);
        return ids;
    }
    void add_region(hyperdiamond::region r) {
        detail::check_region(*this, r, regions_.size());
        regions_.push_back(std::move(r));
    }
    void clear_regions() { regions_.clear(); }
    tessar region(std::string_view id) const { return detail::region_of(*this, id); }

    std::optional<index4> peak() const { return detail::peak_cell(*this); }
    std::optional<double> peak(int a) const {
        detail::check_axis_index(a);
        auto p = peak();
        return p ? std::optional<double>(axes_[a].coords[(*p)[a]]) : std::nullopt;
    }
    std::optional<double> peak(std::string_view a) const { return peak(axis_index(a)); }
    std::optional<std::array<double, 2>> support(int a) const { return detail::support(*this, a); }
    std::optional<std::array<double, 2>> support(std::string_view a) const { return support(axis_index(a)); }
    std::optional<std::array<std::array<double, 2>, 4>> support() const {
        std::array<std::array<double, 2>, 4> s{};
        for (int a = 0; a < 4; ++a) {
            auto e = support(a);
            if (!e) return std::nullopt;
            s[a] = *e;
        }
        return s;
    }
    // The occupied cells cropped to their bounding hypercuboid, with their regions.
    std::optional<tessar> signature() const {
        index4 lo{std::numeric_limits<int>::max(), std::numeric_limits<int>::max(), std::numeric_limits<int>::max(), std::numeric_limits<int>::max()}, hi{-1, -1, -1, -1};
        for_each([&](const index4& i, const T& v) {
            if (is_empty(v)) return;
            for (int a = 0; a < 4; ++a) lo[a] = std::min(lo[a], i[a]), hi[a] = std::max(hi[a], i[a]);
        });
        if (hi[0] < 0) return std::nullopt;
        std::array<axis, 4> ax;
        for (int a = 0; a < 4; ++a)
            ax[a] = {axes_[a].name, axes_[a].units,
                     std::vector<double>(axes_[a].coords.begin() + lo[a], axes_[a].coords.begin() + hi[a] + 1)};
        tessar out(std::move(ax));
        out.for_each([&](const index4& i, T& v) { v = get({i[0] + lo[0], i[1] + lo[1], i[2] + lo[2], i[3] + lo[3]}); });
        if (lattice_.d4) out.lattice_ = {true, detail::parity_of(lattice_.parity + detail::sum(lo))};
        for (auto r : regions_) {
            for (auto& c : r.cells)
                for (int a = 0; a < 4; ++a) c[a] -= lo[a];
            out.regions_.push_back(std::move(r));
        }
        return out;
    }
    std::vector<T> project(int a) const { return detail::project<tessar, T>(*this, a); }
    std::vector<T> project(std::string_view a) const { return project(axis_index(a)); }
    std::vector<T> line(int a, const std::array<double, 3>& at) const { return detail::line<tessar, T>(*this, a, at); }
    std::vector<T> line(std::string_view a, const std::array<double, 3>& at) const { return line(axis_index(a), at); }

#if defined(__cpp_lib_mdspan)
    auto mdspan() { return std::mdspan<T, std::dextents<std::size_t, 4>>(cells_.data(), axes_[0].size(), axes_[1].size(), axes_[2].size(), axes_[3].size()); }
#endif

  private:
    friend struct detail::access;
    std::array<double, 2> edges(int a, std::size_t i) const { return detail::box_edges(axes_[a], i); }
    tessar blank() const {
        tessar t(axes_);
        t.lattice_ = lattice_;
        return t;
    }
    std::vector<hyperdiamond::region>& regions_ref() { return regions_; }
    const std::vector<hyperdiamond::region>& regions_ref() const { return regions_; }
    std::size_t count() const {
        std::size_t n = 1;
        for (const auto& a : axes_) n *= a.size();
        return n;
    }
    std::array<axis, 4> axes_;
    detail::buffer<T> cells_;
    lattice_info lattice_;
    std::vector<hyperdiamond::region> regions_;
};

// The outer product of four series: cell (i, j, k, l) is a[i] b[j] c[k] d[l].
template <cell_value T>
tessar<T> outer(std::array<axis, 4> axes, const std::vector<T>& a, const std::vector<T>& b, const std::vector<T>& c, const std::vector<T>& d) {
    const std::array<std::size_t, 4> n{a.size(), b.size(), c.size(), d.size()};
    for (int k = 0; k < 4; ++k)
        if (axes[k].size() != n[k]) fail("outer: axis " + axes[k].name + " has " + std::to_string(axes[k].size()) + " coordinates for " + std::to_string(n[k]) + " values");
    tessar<T> t(std::move(axes));
    t.for_each([&](const index4& i, T& v) { v = a[i[0]] * b[i[1]] * c[i[2]] * d[i[3]]; });
    return t;
}

// ---------------------------------------------------------------- diamond

// Sites (i, j, k, l) with (i + j + k + l) % 2 == parity. Stored densely as (i, j, k, l / 2):
// l is innermost and contiguous, and its low bit follows from the other three.
template <cell_value T> class diamond {
  public:
    using value_type = T;

    diamond() = default;
    diamond(std::array<axis, 4> axes, int parity = 0) : axes_(std::move(axes)), parity_(parity & 1) {
        check();
        cells_ = detail::buffer<T>(count(), empty_value<T>());
    }
    static diamond wrap(std::array<axis, 4> axes, int parity, std::span<T> cells) {
        diamond d;
        d.axes_ = std::move(axes), d.parity_ = parity & 1;
        d.check();
        if (cells.size() != d.count()) fail("wrap: " + std::to_string(cells.size()) + " sites for " + std::to_string(d.count()));
        d.cells_ = detail::buffer<T>::wrap(cells);
        return d;
    }

    const std::array<axis, 4>& axes() const { return axes_; }
    int axis_index(std::string_view name) const { return detail::axis_of(*this, name); }
    int parity() const { return parity_; }
    std::array<std::size_t, 4> extents() const { return {axes_[0].size(), axes_[1].size(), axes_[2].size(), axes_[3].size()}; }
    std::size_t size() const { return cells_.size(); }        // sites, half the extents' product
    std::span<T> data() { return {cells_.data(), cells_.size()}; }
    std::span<const T> data() const { return {cells_.data(), cells_.size()}; }
    bool is_view() const { return cells_.is_view(); }

    std::size_t offset(const index4& s) const {
        return ((static_cast<std::size_t>(s[0]) * axes_[1].size() + s[1]) * axes_[2].size() + s[2]) * half() + (s[3] >> 1);
    }
    index4 site_of(std::size_t off) const {
        const int h = static_cast<int>(off % half());
        off /= half();
        const int k = static_cast<int>(off % axes_[2].size());
        off /= axes_[2].size();
        const int j = static_cast<int>(off % axes_[1].size());
        const int i = static_cast<int>(off / axes_[1].size());
        return {i, j, k, 2 * h + ((i + j + k + parity_) & 1)};
    }
    bool in_range(const index4& s) const {
        for (int a = 0; a < 4; ++a)
            if (s[a] < 0 || static_cast<std::size_t>(s[a]) >= axes_[a].size()) return false;
        return true;
    }
    bool contains(const index4& s) const { return in_range(s) && detail::parity_of(detail::sum(s)) == parity_; }
    T& get(const index4& s) { return cells_.data()[offset(s)]; }
    const T& get(const index4& s) const { return cells_.data()[offset(s)]; }
    T& operator[](int i, int j, int k, int l) { return get({i, j, k, l}); }
    const T& operator[](int i, int j, int k, int l) const { return get({i, j, k, l}); }
    T& operator[](const index4& s) { return get(s); }
    const T& operator[](const index4& s) const { return get(s); }
    T& at(const index4& s) {
        if (!contains(s)) fail("site not on this diamond");
        return get(s);
    }
    bool occupied(const index4& s) const { return contains(s) && !is_empty(get(s)); }

    template <class F> void for_each(F&& f) {
        for (std::size_t n = 0; n < size(); ++n) f(site_of(n), cells_.data()[n]);
    }
    template <class F> void for_each(F&& f) const {
        for (std::size_t n = 0; n < size(); ++n) f(site_of(n), std::as_const(cells_.data()[n]));
    }

    // Physical coordinates of a site, and the nearest site to a point.
    std::array<double, 4> position(const index4& s) const {
        return {axes_[0].coords[s[0]], axes_[1].coords[s[1]], axes_[2].coords[s[2]], axes_[3].coords[s[3]]};
    }
    std::optional<index4> nearest(const std::array<double, 4>& x) const {
        std::array<double, 4> u{};
        for (int a = 0; a < 4; ++a) u[a] = (x[a] - axes_[a].origin()) / axes_[a].step();
        const index4 s = nearest_site(u, parity_);
        return in_range(s) ? std::optional<index4>(s) : std::nullopt;
    }

    // Neighbors within range, as f(k, site): k indexes facets (and units).
    template <class F> void for_each_facet(const index4& s, F&& f) const {
        for (int k = 0; k < 24; ++k) {
            const index4 n{s[0] + facets[k][0], s[1] + facets[k][1], s[2] + facets[k][2], s[3] + facets[k][3]};
            if (in_range(n)) f(k, n);
        }
    }
    // Jumps through storage for lattice offsets v, one table per low bit of l:
    // data()[offset(s) + t[l & 1][k]] is site s + v[k]. Within an inner loop over l at fixed i, j, k the table never changes.
    template <std::size_t N> std::array<std::array<std::ptrdiff_t, N>, 2> jumps(const std::array<index4, N>& v) const {
        std::array<std::array<std::ptrdiff_t, N>, 2> t{};
        const auto n1 = static_cast<std::ptrdiff_t>(axes_[1].size()), n2 = static_cast<std::ptrdiff_t>(axes_[2].size());
        const auto h = static_cast<std::ptrdiff_t>(half());
        for (int q = 0; q < 2; ++q)
            for (std::size_t k = 0; k < N; ++k) {
                const std::ptrdiff_t dh = (q + v[k][3]) >> 1;   // floor((q + dl) / 2)
                t[q][k] = ((v[k][0] * n1 + v[k][1]) * n2 + v[k][2]) * h + dh;
            }
        return t;
    }
    // True when every site within m index steps along every axis is in range.
    bool has_margin(const index4& s, int m) const {
        for (int a = 0; a < 4; ++a)
            if (s[a] < m || static_cast<std::size_t>(s[a] + m) >= axes_[a].size()) return false;
        return true;
    }
    // Sites with l fixed form a face-centered cubic lattice, shifted half a cell per step of l.
    template <class F> void for_each_in_layer(int l, F&& f) const {
        for (int i = 0; i < static_cast<int>(axes_[0].size()); ++i)
            for (int j = 0; j < static_cast<int>(axes_[1].size()); ++j)
                for (int k = 0; k < static_cast<int>(axes_[2].size()); ++k)
                    if (detail::parity_of(i + j + k + l) == parity_) f(index4{i, j, k, l}, get({i, j, k, l}));
    }

    // Groups occupied sites that pass keep(value) into 24-connected regions id0, id1, ...
    // (largest first), replacing any regions. Returns how many.
    template <class P> std::size_t find_regions(P&& keep, std::string_view prefix = "R") {
        std::vector<std::uint8_t> seen(size(), 0);
        std::vector<std::vector<index4>> groups;
        for (std::size_t n = 0; n < size(); ++n) {
            if (seen[n] || is_empty(cells_.data()[n]) || !keep(cells_.data()[n])) continue;
            std::vector<index4> g;
            std::deque<index4> q{site_of(n)};
            seen[n] = 1;
            while (!q.empty()) {
                const index4 s = q.front();
                q.pop_front();
                g.push_back(s);
                for_each_facet(s, [&](int, const index4& t) {
                    const std::size_t o = offset(t);
                    if (!seen[o] && !is_empty(cells_.data()[o]) && keep(cells_.data()[o])) seen[o] = 1, q.push_back(t);
                });
            }
            groups.push_back(std::move(g));
        }
        std::stable_sort(groups.begin(), groups.end(), [](const auto& a, const auto& b) { return a.size() > b.size(); });
        regions_.clear();
        for (std::size_t g = 0; g < groups.size(); ++g) regions_.push_back({std::string(prefix) + std::to_string(g), std::move(groups[g])});
        return regions_.size();
    }
    std::size_t find_regions(double threshold, std::string_view prefix = "R") {
        return find_regions([threshold](const T& v) { return magnitude(v) >= threshold; }, prefix);
    }

    const std::vector<hyperdiamond::region>& regions() const { return regions_; }
    std::vector<std::string> region_ids() const {
        std::vector<std::string> ids;
        for (const auto& r : regions_) ids.push_back(r.id);
        return ids;
    }
    void add_region(hyperdiamond::region r) {
        detail::check_region(*this, r, regions_.size());
        regions_.push_back(std::move(r));
    }
    void clear_regions() { regions_.clear(); }
    diamond region(std::string_view id) const { return detail::region_of(*this, id); }

    std::optional<index4> peak() const { return detail::peak_cell(*this); }
    std::optional<double> peak(int a) const {
        detail::check_axis_index(a);
        auto p = peak();
        return p ? std::optional<double>(axes_[a].coords[(*p)[a]]) : std::nullopt;
    }
    std::optional<double> peak(std::string_view a) const { return peak(axis_index(a)); }
    // A 24-cell reaches one full step along each axis, so a site's edges are +-step.
    std::optional<std::array<double, 2>> support(int a) const { return detail::support(*this, a); }
    std::optional<std::array<double, 2>> support(std::string_view a) const { return support(axis_index(a)); }
    std::optional<std::array<std::array<double, 2>, 4>> support() const {
        std::array<std::array<double, 2>, 4> s{};
        for (int a = 0; a < 4; ++a) {
            auto e = support(a);
            if (!e) return std::nullopt;
            s[a] = *e;
        }
        return s;
    }
    // Occupied sites cropped to their bounding hypercuboid (l kept to an even extent), with
    // their regions; the parity follows the crop.
    std::optional<diamond> signature() const {
        index4 lo{std::numeric_limits<int>::max(), std::numeric_limits<int>::max(), std::numeric_limits<int>::max(), std::numeric_limits<int>::max()}, hi{-1, -1, -1, -1};
        for_each([&](const index4& s, const T& v) {
            if (is_empty(v)) return;
            for (int a = 0; a < 4; ++a) lo[a] = std::min(lo[a], s[a]), hi[a] = std::max(hi[a], s[a]);
        });
        if (hi[0] < 0) return std::nullopt;
        if ((hi[3] - lo[3] + 1) % 2) {
            if (static_cast<std::size_t>(hi[3] + 1) < axes_[3].size()) ++hi[3];
            else --lo[3];
        }
        std::array<axis, 4> ax;
        for (int a = 0; a < 4; ++a)
            ax[a] = {axes_[a].name, axes_[a].units,
                     std::vector<double>(axes_[a].coords.begin() + lo[a], axes_[a].coords.begin() + hi[a] + 1)};
        diamond out(std::move(ax), detail::parity_of(parity_ + detail::sum(lo)));
        out.for_each([&](const index4& s, T& v) { v = get({s[0] + lo[0], s[1] + lo[1], s[2] + lo[2], s[3] + lo[3]}); });
        for (auto r : regions_) {
            for (auto& c : r.cells)
                for (int a = 0; a < 4; ++a) c[a] -= lo[a];
            out.regions_.push_back(std::move(r));
        }
        return out;
    }
    std::vector<T> project(int a) const { return detail::project<diamond, T>(*this, a); }
    std::vector<T> project(std::string_view a) const { return project(axis_index(a)); }
    std::vector<T> line(int a, const std::array<double, 3>& at) const { return detail::line<diamond, T>(*this, a, at); }
    std::vector<T> line(std::string_view a, const std::array<double, 3>& at) const { return line(axis_index(a), at); }

#if defined(__cpp_lib_mdspan)
    // The storage as (i, j, k, l / 2).
    auto mdspan() { return std::mdspan<T, std::dextents<std::size_t, 4>>(cells_.data(), axes_[0].size(), axes_[1].size(), axes_[2].size(), half()); }
#endif

  private:
    friend struct detail::access;
    std::array<double, 2> edges(int a, std::size_t i) const {
        const double c = axes_[a].coords[i], s = std::abs(axes_[a].step());
        return {c - s, c + s};
    }
    diamond blank() const { return diamond(axes_, parity_); }
    std::vector<hyperdiamond::region>& regions_ref() { return regions_; }
    const std::vector<hyperdiamond::region>& regions_ref() const { return regions_; }

    std::size_t half() const { return axes_[3].size() / 2; }
    std::size_t count() const { return axes_[0].size() * axes_[1].size() * axes_[2].size() * half(); }
    void check() const {
        detail::check_axes(axes_);
        for (const auto& a : axes_)
            if (!a.is_uniform()) fail("axis " + a.name + " is not evenly spaced; a diamond needs a uniform grid");
        if (axes_[3].size() % 2) fail("axis " + axes_[3].name + " needs an even number of coordinates");
    }
    std::array<axis, 4> axes_;
    int parity_ = 0;
    detail::buffer<T> cells_;
    std::vector<hyperdiamond::region> regions_;
};

// ---------------------------------------------------------------- conversions

enum class policy {
    exact,      // copy lattice cells; refuse if an off-lattice cell is occupied
    decimate,   // keep lattice cells, drop the rest
    split,      // add each off-lattice cell to its 8 lattice neighbors, an eighth each (for power)
    max         // each site takes the strongest of itself and its 8 off-lattice neighbors
};

// A diamond as a tessar: lattice cells copied, the rest empty, marked D4. Lossless.
template <cell_value T> tessar<T> diamond2tess(const diamond<T>& d) {
    tessar<T> t(d.axes());
    d.for_each([&](const index4& s, const T& v) { t.get(s) = v; });
    t.set_lattice({true, d.parity()});
    for (const auto& r : d.regions()) t.add_region(r);
    return t;
}

// A tessar on the D4 lattice. Axes must be evenly spaced; an odd last axis gains one empty
// coordinate. A tessar marked D4 keeps its own parity.
template <cell_value T> diamond<T> tess2diamond(const tessar<T>& t, policy how = policy::exact, int parity = 0) {
    if (t.lattice().d4) parity = t.lattice().parity;
    parity &= 1;
    auto ax = t.axes();
    for (const auto& a : ax)
        if (!a.is_uniform()) fail("tess2diamond: axis " + a.name + " is not evenly spaced");
    if (ax[3].size() % 2) ax[3].coords.push_back(ax[3].coords.back() + ax[3].step());
    diamond<T> d(std::move(ax), parity);
    const auto ext = t.extents();
    auto in = [&](const index4& i) {
        for (int a = 0; a < 4; ++a)
            if (i[a] < 0 || static_cast<std::size_t>(i[a]) >= ext[a]) return false;
        return true;
    };
    auto value = [&](const index4& i) { return in(i) ? t.get(i) : empty_value<T>(); };
    if (how == policy::exact)
        t.for_each([&](const index4& i, const T& v) {
            if (!is_empty(v) && detail::parity_of(detail::sum(i)) != parity)
                fail("tess2diamond: cell [" + std::to_string(i[0]) + ", " + std::to_string(i[1]) + ", " + std::to_string(i[2]) + ", " +
                     std::to_string(i[3]) + "] is off the lattice (use policy::decimate, split or max)");
        });
    d.for_each([&](const index4& s, T& v) {
        v = value(s);
        if (how == policy::exact || how == policy::decimate) return;
        for (int a = 0; a < 4; ++a)
            for (int dl : {-1, 1}) {
                index4 n = s;
                n[a] += dl;
                const T w = value(n);
                if (is_empty(w)) continue;
                if (how == policy::split) v = is_empty(v) ? w / T(8) : v + w / T(8);
                else if (is_empty(v) || magnitude(w) > magnitude(v)) v = w;
            }
    });
    // regions: lattice cells stay; an off-lattice cell joins its l - 1 or l + 1 site
    std::vector<std::uint8_t> taken(d.size(), 0);
    for (const auto& r : t.regions()) {
        region out{r.id, {}};
        for (const auto& c : r.cells) {
            std::optional<index4> s;
            if (d.contains(c)) s = c;
            else if (how != policy::exact && how != policy::decimate)
                for (int dl : {-1, 1}) {
                    const index4 n{c[0], c[1], c[2], c[3] + dl};
                    if (d.contains(n) && !taken[d.offset(n)] && !is_empty(d.get(n))) {
                        s = n;
                        break;
                    }
                }
            if (s && !taken[d.offset(*s)] && !is_empty(d.get(*s))) taken[d.offset(*s)] = 1, out.cells.push_back(*s);
        }
        if (!out.cells.empty()) d.add_region(std::move(out));
    }
    return d;
}

// ---------------------------------------------------------------- JSON

namespace detail {

struct json {
    enum kind_t { null, boolean, number, string, array, object } kind = null;
    double num = 0;
    std::string str;
    std::vector<json> items;          // array items, or object values
    std::vector<std::string> keys;    // object keys
    const json* find(std::string_view k) const {
        for (std::size_t i = 0; i < keys.size(); ++i)
            if (keys[i] == k) return &items[i];
        return nullptr;
    }
};

class json_reader {
    std::string_view s_;
    std::size_t p_ = 0;
    [[noreturn]] void bad(const char* what) const { fail(std::string("JSON: ") + what + " at byte " + std::to_string(p_)); }
    void ws() {
        while (p_ < s_.size() && (s_[p_] == ' ' || s_[p_] == '\n' || s_[p_] == '\r' || s_[p_] == '\t')) ++p_;
    }
    bool eat(char c) {
        ws();
        if (p_ < s_.size() && s_[p_] == c) return ++p_, true;
        return false;
    }
    void expect(char c) {
        if (!eat(c)) bad((std::string("expected '") + c + "'").c_str());
    }
    std::string text() {
        expect('"');
        std::string out;
        while (p_ < s_.size() && s_[p_] != '"') {
            char c = s_[p_++];
            if (c != '\\') {
                out += c;
                continue;
            }
            if (p_ >= s_.size()) bad("bad escape");
            c = s_[p_++];
            switch (c) {
                case 'n': out += '\n'; break;
                case 't': out += '\t'; break;
                case 'r': out += '\r'; break;
                case 'b': out += '\b'; break;
                case 'f': out += '\f'; break;
                case 'u': {
                    if (p_ + 4 > s_.size()) bad("bad \\u escape");
                    unsigned cp = 0;
                    std::from_chars(s_.data() + p_, s_.data() + p_ + 4, cp, 16);
                    p_ += 4;
                    if (cp < 0x80) out += static_cast<char>(cp);
                    else if (cp < 0x800) out += static_cast<char>(0xC0 | (cp >> 6)), out += static_cast<char>(0x80 | (cp & 0x3F));
                    else out += static_cast<char>(0xE0 | (cp >> 12)), out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F)), out += static_cast<char>(0x80 | (cp & 0x3F));
                    break;
                }
                default: out += c;
            }
        }
        expect('"');
        return out;
    }

  public:
    explicit json_reader(std::string_view s) : s_(s) {}
    json value() {
        ws();
        if (p_ >= s_.size()) bad("unexpected end");
        json j;
        const char c = s_[p_];
        if (c == '{') {
            ++p_;
            j.kind = json::object;
            if (eat('}')) return j;
            do {
                j.keys.push_back(text());
                expect(':');
                j.items.push_back(value());
            } while (eat(','));
            expect('}');
        } else if (c == '[') {
            ++p_;
            j.kind = json::array;
            if (eat(']')) return j;
            do j.items.push_back(value());
            while (eat(','));
            expect(']');
        } else if (c == '"') {
            j.kind = json::string, j.str = text();
        } else if (s_.substr(p_, 4) == "null") {
            p_ += 4;
        } else if (s_.substr(p_, 4) == "true") {
            j.kind = json::boolean, j.num = 1, p_ += 4;
        } else if (s_.substr(p_, 5) == "false") {
            j.kind = json::boolean, p_ += 5;
        } else {
            j.kind = json::number;
            auto [end, ec] = std::from_chars(s_.data() + p_, s_.data() + s_.size(), j.num);
            if (ec != std::errc()) bad("bad number");
            p_ = static_cast<std::size_t>(end - s_.data());
        }
        return j;
    }
    json document() {
        json j = value();
        ws();
        if (p_ != s_.size()) bad("trailing text");
        return j;
    }
};

inline void put_number(std::string& out, double v) {
    char b[32];
    auto [e, ec] = std::to_chars(b, b + sizeof b, v);
    out.append(b, e);
}
inline void put_number(std::string& out, float v) {
    char b[32];
    auto [e, ec] = std::to_chars(b, b + sizeof b, v);
    out.append(b, e);
}
inline void put_number(std::string& out, long double v) { put_number(out, static_cast<double>(v)); }

inline void put_text(std::string& out, std::string_view s) {
    out += '"';
    for (char c : s) {
        if (c == '"' || c == '\\') out += '\\', out += c;
        else if (c == '\n') out += "\\n";
        else if (c == '\t') out += "\\t";
        else if (static_cast<unsigned char>(c) < 0x20) {
            char b[8];
            std::snprintf(b, sizeof b, "\\u%04x", c);
            out += b;
        } else out += c;
    }
    out += '"';
}

// One component of every cell, nested axis 0 outermost; part(v) gives the number.
template <cell_value T, class F> void put_nested(std::string& o, const tessar<T>& t, F part) {
    const auto n = t.extents();
    const T* p = t.data().data();
    o += '[';
    for (std::size_t i = 0; i < n[0]; ++i) {
        o += i ? ",[" : "[";
        for (std::size_t j = 0; j < n[1]; ++j) {
            o += j ? ",[" : "[";
            for (std::size_t k = 0; k < n[2]; ++k) {
                o += k ? ",[" : "[";
                for (std::size_t l = 0; l < n[3]; ++l, ++p) {
                    if (l) o += ',';
                    if (is_empty(*p)) o += "null";
                    else put_number(o, part(*p));
                }
                o += ']';
            }
            o += ']';
        }
        o += ']';
    }
    o += ']';
}

template <cell_value T> T get_value(const json& j) {
    if (j.kind == json::null) return empty_value<T>();
    if (j.kind == json::number) {
        if constexpr (std::floating_point<T>) return static_cast<T>(j.num);
        else return T(static_cast<typename T::value_type>(j.num), 0);
    }
    if (j.kind == json::object) {
        const json *re = j.find("re"), *im = j.find("im");
        if (re && im) {
            if constexpr (std::floating_point<T>) fail("a complex value in a real tessar (read it as tessar<std::complex<...>>)");
            else return T(static_cast<typename T::value_type>(re->num), static_cast<typename T::value_type>(im->num));
        }
    }
    fail("a tessar cell is not a number, a complex number or null");
}

}  // namespace detail

// A tessar as JSON: {"axes", "values" (nested, axis 0 outermost; null when empty; complex as
// {"re": [...], "im": [...]}), "regions", "lattice"}. This is the tessar of the Signet language,
// so either side reads the other's files. marker = false leaves out "lattice", for readers that
// don't know it.
template <cell_value T> std::string to_json(const tessar<T>& t, bool marker = true) {
    std::string o = "{\"axes\":[";
    for (int a = 0; a < 4; ++a) {
        const auto& ax = t.axes()[a];
        o += a ? ",{\"name\":" : "{\"name\":";
        detail::put_text(o, ax.name);
        if (!ax.units.empty()) o += ",\"units\":", detail::put_text(o, ax.units);
        o += ",\"coords\":[";
        for (std::size_t i = 0; i < ax.size(); ++i) {
            if (i) o += ',';
            detail::put_number(o, ax.coords[i]);
        }
        o += "]}";
    }
    o += "],\"values\":";
    if constexpr (std::floating_point<T>) detail::put_nested(o, t, [](const T& v) { return v; });
    else {
        o += "{\"re\":";
        detail::put_nested(o, t, [](const T& v) { return v.real(); });
        o += ",\"im\":";
        detail::put_nested(o, t, [](const T& v) { return v.imag(); });
        o += '}';
    }
    if (!t.regions().empty()) {
        o += ",\"regions\":[";
        for (std::size_t r = 0; r < t.regions().size(); ++r) {
            o += r ? ",{\"id\":" : "{\"id\":";
            detail::put_text(o, t.regions()[r].id);
            o += ",\"cells\":[";
            for (std::size_t c = 0; c < t.regions()[r].cells.size(); ++c) {
                const auto& i = t.regions()[r].cells[c];
                o += (c ? ",[" : "[") + std::to_string(i[0]) + ',' + std::to_string(i[1]) + ',' + std::to_string(i[2]) + ',' + std::to_string(i[3]) + ']';
            }
            o += "]}";
        }
        o += ']';
    }
    if (marker && t.lattice().d4) o += ",\"lattice\":{\"type\":\"D4\",\"parity\":" + std::to_string(t.lattice().parity) + "}";
    o += '}';
    return o;
}
template <cell_value T> std::string to_json(const diamond<T>& d, bool marker = true) { return to_json(diamond2tess(d), marker); }

// A tessar from JSON; also takes a Signet Signal ({"value": tessar, ...}).
template <cell_value T> tessar<T> tessar_from_json(std::string_view text) {
    const detail::json doc = detail::json_reader(text).document();
    const detail::json* root = &doc;
    if (const auto* v = doc.find("value"); v && v->kind == detail::json::object) root = v;
    const detail::json* ja = root->find("axes");
    const detail::json* jv = root->find("values");
    if (!ja || !jv || ja->items.size() != 4) fail("JSON: a tessar needs four \"axes\" and \"values\"");
    std::array<axis, 4> ax;
    for (int a = 0; a < 4; ++a) {
        const auto& x = ja->items[a];
        const auto *name = x.find("name"), *unit = x.find("units"), *coords = x.find("coords");
        if (!name || !coords) fail("JSON: an axis needs \"name\" and \"coords\"");
        ax[a].name = name->str;
        if (unit) ax[a].units = unit->str;
        for (const auto& c : coords->items) ax[a].coords.push_back(c.num);
    }
    tessar<T> t(std::move(ax));
    const auto n = t.extents();
    T* p = t.data().data();
    auto shape = [&](const detail::json& j, std::size_t want) {
        if (j.kind != detail::json::array || j.items.size() != want) fail("JSON: \"values\" is not shaped like the axes");
    };
    auto walk = [&](const detail::json& top, auto cell) {
        shape(top, n[0]);
        T* q = p;
        for (const auto& a : top.items) {
            shape(a, n[1]);
            for (const auto& b : a.items) {
                shape(b, n[2]);
                for (const auto& c : b.items) {
                    shape(c, n[3]);
                    for (const auto& d : c.items) cell(*q++, d);
                }
            }
        }
    };
    const auto *re = jv->find("re"), *im = jv->find("im");
    if (jv->kind == detail::json::object && re && im) {     // split complex form
        if constexpr (std::floating_point<T>) fail("a complex tessar read as real (use tessar<std::complex<...>>)");
        else {
            using F = typename T::value_type;
            walk(*re, [](T& v, const detail::json& x) { v = x.kind == detail::json::null ? empty_value<T>() : T(static_cast<F>(x.num), 0); });
            walk(*im, [](T& v, const detail::json& x) {
                if (x.kind == detail::json::null) v = empty_value<T>();
                else if (!is_empty(v)) v.imag(static_cast<F>(x.num));
            });
        }
    } else {
        walk(*jv, [](T& v, const detail::json& x) { v = detail::get_value<T>(x); });
    }
    if (const auto* l = root->find("lattice"); l && l->kind == detail::json::object) {
        const auto *type = l->find("type"), *par = l->find("parity");
        if (type && type->str == "D4") t.set_lattice({true, par ? static_cast<int>(par->num) & 1 : 0});
    }
    if (const auto* rs = root->find("regions"))
        for (const auto& r : rs->items) {
            region g;
            if (const auto* id = r.find("id")) g.id = id->str;
            if (const auto* cs = r.find("cells"))
                for (const auto& c : cs->items) {
                    if (c.items.size() != 4) fail("JSON: a region cell needs four indices");
                    g.cells.push_back({static_cast<int>(c.items[0].num), static_cast<int>(c.items[1].num), static_cast<int>(c.items[2].num), static_cast<int>(c.items[3].num)});
                }
            t.add_region(std::move(g));
        }
    return t;
}
template <cell_value T> diamond<T> diamond_from_json(std::string_view text, policy how = policy::exact, int parity = 0) {
    return tess2diamond(tessar_from_json<T>(text), how, parity);
}

inline std::string read_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) fail("can't read " + path);
    std::ostringstream s;
    s << f.rdbuf();
    return s.str();
}
inline void write_file(const std::string& path, const std::string& text) {
    std::ofstream f(path, std::ios::binary);
    f << text;
    if (!f) fail("can't write " + path);
}
template <cell_value T> void save(const std::string& path, const tessar<T>& t, bool marker = true) { write_file(path, to_json(t, marker)); }
template <cell_value T> void save(const std::string& path, const diamond<T>& d, bool marker = true) { write_file(path, to_json(d, marker)); }
template <cell_value T> tessar<T> load_tessar(const std::string& path) { return tessar_from_json<T>(read_file(path)); }
template <cell_value T> diamond<T> load_diamond(const std::string& path, policy how = policy::exact, int parity = 0) {
    return diamond_from_json<T>(read_file(path), how, parity);
}

// ---------------------------------------------------------------- shared-memory frames

// A fixed header, then the cells, so a producer can write a frame into shared memory and a
// consumer can wrap it without copying. Axes must be evenly spaced. Regions are not carried.
struct alignas(64) frame_header {
    char magic[8] = {'H', 'Y', 'P', 'D', 'I', 'A', 'M', '1'};
    std::uint32_t kind = 0;      // 0 tessar, 1 diamond
    std::uint32_t parity = 0;
    std::uint32_t dtype = 0;     // 0 float, 1 double, 2 complex<float>, 3 complex<double>
    std::uint32_t reserved = 0;
    std::uint64_t extents[4] = {};
    double origin[4] = {}, step[4] = {};
    char names[4][24] = {}, units[4][8] = {};
    std::uint64_t cells = 0;
};
static_assert(sizeof(frame_header) % 64 == 0);

namespace detail {
template <class T> constexpr std::uint32_t dtype_of() {
    if constexpr (std::is_same_v<T, float>) return 0;
    else if constexpr (std::is_same_v<T, double>) return 1;
    else if constexpr (std::is_same_v<T, std::complex<float>>) return 2;
    else if constexpr (std::is_same_v<T, std::complex<double>>) return 3;
    else return 99;
}
inline std::size_t bounded_len(const char* s, std::size_t n) {
    std::size_t k = 0;
    while (k < n && s[k]) ++k;
    return k;
}
}  // namespace detail

template <class C> std::size_t frame_bytes(const C& c) { return sizeof(frame_header) + c.size() * sizeof(typename C::value_type); }

template <class C> void write_frame(std::span<std::byte> buf, const C& c) {
    using T = typename C::value_type;
    static_assert(detail::dtype_of<T>() != 99, "frames hold float, double or their complex forms");
    if (buf.size() < frame_bytes(c)) fail("write_frame: buffer too small");
    frame_header h;
    h.kind = std::is_same_v<C, diamond<T>> ? 1 : 0;
    if constexpr (std::is_same_v<C, diamond<T>>) h.parity = static_cast<std::uint32_t>(c.parity());
    h.dtype = detail::dtype_of<T>();
    for (int a = 0; a < 4; ++a) {
        const auto& x = c.axes()[a];
        if (!x.is_uniform()) fail("write_frame: axis " + x.name + " is not evenly spaced");
        h.extents[a] = x.size(), h.origin[a] = x.origin(), h.step[a] = x.step();
        std::strncpy(h.names[a], x.name.c_str(), sizeof h.names[a] - 1);
        std::strncpy(h.units[a], x.units.c_str(), sizeof h.units[a] - 1);
    }
    h.cells = c.size();
    std::memcpy(buf.data(), &h, sizeof h);
    std::memcpy(buf.data() + sizeof h, c.data().data(), c.size() * sizeof(T));
}

// Wraps a frame in place. C is tessar<T> or diamond<T>; the frame must match.
template <class C> C wrap_frame(std::span<std::byte> buf) {
    using T = typename C::value_type;
    if (buf.size() < sizeof(frame_header)) fail("wrap_frame: too small for a header");
    frame_header h;
    std::memcpy(&h, buf.data(), sizeof h);
    if (std::memcmp(h.magic, "HYPDIAM1", 8) != 0) fail("wrap_frame: not a hyperdiamond frame");
    if (h.dtype != detail::dtype_of<T>()) fail("wrap_frame: the frame holds another value type");
    constexpr bool is_d = std::is_same_v<C, diamond<T>>;
    if (h.kind != (is_d ? 1u : 0u)) fail(is_d ? "wrap_frame: the frame is a tessar" : "wrap_frame: the frame is a diamond");
    if (reinterpret_cast<std::uintptr_t>(buf.data() + sizeof h) % alignof(T)) fail("wrap_frame: cells are misaligned");
    if (buf.size() < sizeof h + h.cells * sizeof(T)) fail("wrap_frame: truncated");
    std::array<axis, 4> ax;
    for (int a = 0; a < 4; ++a)
        ax[a] = axis::uniform(std::string(h.names[a], detail::bounded_len(h.names[a], sizeof h.names[a])),
                              std::string(h.units[a], detail::bounded_len(h.units[a], sizeof h.units[a])), h.origin[a], h.step[a], h.extents[a]);
    std::span<T> cells(reinterpret_cast<T*>(buf.data() + sizeof h), h.cells);
    if constexpr (is_d) return diamond<T>::wrap(std::move(ax), static_cast<int>(h.parity), cells);
    else return tessar<T>::wrap(std::move(ax), cells);
}

// ---------------------------------------------------------------- self-checks

static_assert(hurwitz_units[0] == hurwitz{2, 0, 0, 0});
static_assert([] {
    for (const auto& u : hurwitz_units)
        if (!u.valid() || u.norm() != 1) return false;
    for (const auto& row : cayley) {          // a group: every row a permutation
        std::array<bool, 24> hit{};
        for (auto c : row) {
            if (c >= 24 || hit[c]) return false;
            hit[c] = true;
        }
    }
    for (int k = 0; k < 24; ++k)
        if (cayley[0][k] != k || cayley[k][0] != k) return false;
    return true;
}(), "the 24 units form the binary tetrahedral group");
static_assert([] {
    for (int a = 0; a < 24; ++a) {
        if (detail::norm2(facets[a]) != 2 || detail::parity_of(detail::sum(facets[a]))) return false;
        if (detail::norm2(vertices[a]) != 4) return false;
        if (to_hurwitz(facets[a]) != hurwitz_units[a]) return false;
        for (int b = 0; b < a; ++b)
            if (facets[a] == facets[b] || vertices[a] == vertices[b]) return false;
    }
    for (const auto& v : layer_facets)
        if (v[3] != 0 || detail::norm2(v) != 2) return false;
    return true;
}(), "facets are the 24 shortest D4 vectors, one per unit");
static_assert(nearest_site({0.4, 0.4, 0.1, 0.0}) == index4{0, 0, 0, 0});
static_assert(nearest_site({0.6, 0.1, 0.0, 0.0}) == index4{0, 0, 0, 0});
static_assert(nearest_site({0.9, 0.6, 0.0, 0.0}) == index4{1, 1, 0, 0});
static_assert(nearest_site({0.9, 0.0, 0.0, 0.0}, 1) == index4{1, 0, 0, 0});
static_assert(nearest_site({-0.6, -0.1, 0.0, 0.0}) == index4{0, 0, 0, 0});

// Full checks, too slow for compile time: the 1,152 symmetries are distinct, preserve the
// facets, and close under composition; nearest_site finds the nearest site. Empty on success.
inline std::string verify() {
    const auto& g = symmetries();
    if (!(g[0] == symmetry{{2, 0, 0, 0, 0, 2, 0, 0, 0, 0, 2, 0, 0, 0, 0, 2}})) return "symmetries[0] is not the identity";
    std::vector<symmetry> sorted(g.begin(), g.end());
    std::sort(sorted.begin(), sorted.end());
    if (std::adjacent_find(sorted.begin(), sorted.end()) != sorted.end()) return "two symmetries are equal";
    for (const auto& s : g) {
        const auto p = s.permutation();
        std::array<bool, 24> hit{};
        for (int k = 0; k < 24; ++k) {
            if (!(s(facets[k]) == facets[p[k]]) || hit[p[k]]) return "a symmetry does not permute the facets";
            hit[p[k]] = true;
        }
        if (!std::binary_search(sorted.begin(), sorted.end(), s.inverse())) return "a symmetry's inverse is missing";
    }
    for (std::size_t a = 0; a < g.size(); a += 37)
        for (std::size_t b = 0; b < g.size(); b += 41)
            if (!std::binary_search(sorted.begin(), sorted.end(), g[a] * g[b])) return "symmetries are not closed";
    std::uint64_t x = 0x9E3779B97F4A7C15ull;
    for (int n = 0; n < 20000; ++n) {
        std::array<double, 4> p{};
        for (auto& c : p) x ^= x << 13, x ^= x >> 7, x ^= x << 17, c = static_cast<double>(x % 2000001) / 1e5 - 10.0;
        for (int par = 0; par < 2; ++par) {
            const index4 q = nearest_site(p, par);
            if (detail::parity_of(detail::sum(q)) != par) return "nearest_site gave the wrong parity";
            auto d2 = [&](const index4& s) {
                double r = 0;
                for (int a = 0; a < 4; ++a) r += (p[a] - s[a]) * (p[a] - s[a]);
                return r;
            };
            for (const auto& v : facets)
                if (d2({q[0] + v[0], q[1] + v[1], q[2] + v[2], q[3] + v[3]}) < d2(q) - 1e-12) return "nearest_site missed a nearer site";
        }
    }
    return {};
}

}  // namespace hyperdiamond

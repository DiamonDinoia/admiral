#pragma once

// Pass schedule for the DIF chain: picks the radix of each pass over dif_passes.hpp.

#include <complex>
#include <cstddef>
#include <cstdint>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include <poet/poet.hpp>

#include "codelet.hpp"
#include "dif_passes.hpp"
#include "math.hpp"
#include "scratch.hpp"
#include "simd_swizzle.hpp"
#include "twiddles.hpp"

#include "macros.hpp"

namespace admiral {
namespace detail {

template<typename T>
struct dif_rt {
    const std::complex<T>* in;
    std::complex<T>* out;
    T scale;
    const dif_twiddle_set<T>* dtw;
};

constexpr std::size_t es_stride(unsigned es, int bit) { return ((es >> bit) & 1u) + 1u; }

template<typename T, bool Forward, std::size_t IP>
void dif_tape_step_first(const T*, const T*, T* dr, T* di,
                         const dif_step<T>& s, const dif_rt<T>& rt) {
    const auto& tw = rt.dtw->passes[s.p];
    // The literal 1 below is the only l1 this pass ever sees, so it is also a template
    // argument, folding the per-row offsets into a table built once per pass.
    dif_pass_first<T, Forward, IP, 1u>(rt.in, dr, di, 1, s.ido, tw.first.data(), tw.second.data(),
                                       es_stride(s.es, 1),
                                       rt.dtw->p0_block);
}

template<typename T, std::size_t P, bool Chiplet>
void dif_tape_step_body(const T* sr, const T* si, T* dr, T* di,
                        const dif_step<T>& s, const dif_rt<T>& rt) {
    const auto& tw = rt.dtw->passes[s.p];
    if constexpr (Chiplet)
        dif_pass_prime_chip<T, P>(sr, si, dr, di, s.l1, s.ido, tw.first.data(),
                                  tw.second.data(), es_stride(s.es, 0), es_stride(s.es, 1));
    else
        dif_pass<T, P>(sr, si, dr, di, s.l1, s.ido, tw.first.data(), tw.second.data(),
                       es_stride(s.es, 0), es_stride(s.es, 1));
}

template<typename T, std::size_t IP>
void dif_tape_step_ip(const T*, const T*, T* dr, T* di,
                      const dif_step<T>& s, const dif_rt<T>& rt) {
    const auto& tw = rt.dtw->passes[s.p];
    const std::size_t es = es_stride(s.es, 1);
    dif_pass_ip_flat<T, IP>(dr, di, dr, di, s.l1, s.ido, tw.first.data(), tw.second.data(),
                            es, es);
}

template<typename T, std::size_t P1, std::size_t P2, std::size_t Tile>
void dif_tape_step_f2(const T* sr, const T* si, T* dr, T* di,
                      const dif_step<T>& s, const dif_rt<T>& rt) {
    dif_pass_fused2<T, P1, P2, Tile>(sr, si, dr, di, s.l1, s.ido,
                                     rt.dtw->packed_pair[s.p].data());
}

template<typename T, std::size_t Tile>
void dif_tape_step_f3(const T* sr, const T* si, T* dr, T* di,
                      const dif_step<T>& s, const dif_rt<T>& rt) {
    const auto& t0 = rt.dtw->passes[s.p];
    const auto& t1 = rt.dtw->passes[s.p + 1];
    const auto& t2 = rt.dtw->passes[s.p + 2];
    dif_pass_fused3<T, 4, 4, 4, Tile>(sr, si, dr, di, s.l1, s.ido,
                                      t0.first.data(), t0.second.data(), t1.first.data(),
                                      t1.second.data(), t2.first.data(), t2.second.data());
}

template<typename T, bool Forward, std::size_t IP, bool Chiplet = false>
void dif_tape_step_last(const T* sr, const T* si, T*, T*,
                        const dif_step<T>& s, const dif_rt<T>& rt) {
    const auto& tw = rt.dtw->passes[s.p];
    dif_pass_last<T, Forward, IP, Chiplet>(sr, si, rt.out, s.l1, 1, tw.first.data(),
                                           tw.second.data(), rt.scale,
                                           (s.es & 4u) ? rt.dtw->rowperm.data() : nullptr);
}

template<typename T, bool Forward>
void dif_tape_step_single(const T* sr, const T* si, T*, T*,
                          const dif_step<T>& s, const dif_rt<T>& rt) {
    for (std::size_t k = 0; k < s.n; ++k) {
        const auto [xr, xi] = plane_vals<Forward>(sr[k] * rt.scale, si[k] * rt.scale);
        rt.out[k] = std::complex<T>(xr, xi);
    }
}

template<typename T, bool Chiplet>
struct dif_thunk_body_maker {
    using fn_t = typename dif_step<T>::fn_t;
    template<std::size_t P>
    fn_t operator()() const noexcept { return &dif_tape_step_body<T, P, Chiplet>; }
};

template<typename T>
struct dif_thunk_ip_maker {
    using fn_t = typename dif_step<T>::fn_t;
    template<std::size_t IP>
    fn_t operator()() const noexcept { return &dif_tape_step_ip<T, IP>; }
};

template<typename T>
struct dif_thunk_f2_maker {
    using fn_t = typename dif_step<T>::fn_t;
    template<std::size_t P1, std::size_t P2, std::size_t Tile>
    fn_t operator()() const noexcept { return &dif_tape_step_f2<T, P1, P2, Tile>; }
};

template<typename T>
struct dif_thunk_f3_maker {
    using fn_t = typename dif_step<T>::fn_t;
    template<std::size_t Tile>
    fn_t operator()() const noexcept { return &dif_tape_step_f3<T, Tile>; }
};

template<typename T, bool Forward, std::size_t P>
void dif_tape_step_first_chip(const T*, const T*, T* dr, T* di,
                              const dif_step<T>& s, const dif_rt<T>& rt) {
    const auto& tw = rt.dtw->passes[s.p];
    dif_pass_first_prime<T, Forward, P>(reinterpret_cast<const T*>(rt.in), dr, di, s.ido,
                                        tw.first.data(), tw.second.data(),
                                        es_stride(s.es, 1));
}

// The first and last pass kernels split into groups. Each (T, Forward, group) compiles in its own
// TU (src/inst_dif_group.cpp.in), because one TU with all of them does not fit in the memory
// of a 4 GiB build machine. A chiplet group keeps the primes that share a Rader butterfly clone,
// as src/inst_dif_thunks_ip.cpp.in does.
template<bool Chip, std::size_t... Rs>
struct dif_group {};

// A plain group: the radices Rs exist on every target, the radices Ws only on 32-register
// targets (dif_radix_set).
template<std::size_t... Ws>
struct dif_wide {
    template<std::size_t... Rs>
    using group = std::conditional_t<dif_wide_radices, dif_group<false, Rs..., Ws...>,
                                     dif_group<false, Rs...>>;
};

using dif_tape_groups =
    std::tuple<dif_wide<9, 10, 15>::group<8, 11>, dif_wide<16, 32>::group<2, 3>,
               dif_wide<25>::group<4, 5, 7>, dif_group<true, 29, 43, 59, 71>,
               dif_group<true, 23, 47, 67, 89>, dif_group<true, 53, 79, 13, 17, 19>,
               dif_group<true, 31, 37, 41, 83>, dif_group<true, 61, 73, 97>>;

template<bool Chip, std::size_t... Rs>
constexpr std::size_t dif_group_hits(std::size_t r, bool chip, dif_group<Chip, Rs...>) {
    return Chip == chip ? (std::size_t{Rs == r} + ... + 0) : 0;
}

template<bool Chip, std::size_t... Rs>
constexpr std::size_t dif_group_size(dif_group<Chip, Rs...>) {
    return sizeof...(Rs);
}

// Each radix of dif_radix_set is in one plain group, each generic prime in one chiplet group,
// and no group holds a radix outside those sets. No group is empty: an empty group compiles to
// the same object in each tier, and two empty groups are one type with two explicit
// instantiations.
template<typename... Gs>
constexpr bool dif_groups_partition(std::tuple<Gs...>*) {
    if (((dif_group_size(Gs{}) == 0) || ...)) return false;
    for (const std::size_t r : dif_candidate_radices)
        if ((dif_group_hits(r, false, Gs{}) + ...) != 1) return false;
    for (const std::size_t r : dif_generic_radices)
        if ((dif_group_hits(r, true, Gs{}) + ...) != 1) return false;
    return (dif_group_size(Gs{}) + ...) == dif_candidate_radices.size() + dif_generic_radices.size();
}
static_assert(dif_groups_partition(static_cast<dif_tape_groups*>(nullptr)));

// src/dif_tape_group.hpp defines the two functions. Each returns nullptr when ip is not a
// radix of Group.
template<typename T, bool Forward, typename Group>
struct dif_tape_group {
    using fn_t = typename dif_step<T>::fn_t;
    static auto first(std::size_t ip) -> fn_t;
    static auto last(std::size_t ip) -> fn_t;
};

// The first (Last false) or last pass kernel of radix ip, from the first group that has it.
template<typename T, bool Forward, bool Last, typename... Gs>
[[nodiscard]] typename dif_step<T>::fn_t dif_tape_end(std::size_t ip, std::tuple<Gs...>*) {
    typename dif_step<T>::fn_t f = nullptr;
    (void)(((f = Last ? dif_tape_group<T, Forward, Gs>::last(ip)
                      : dif_tape_group<T, Forward, Gs>::first(ip)) != nullptr) ||
           ...);
    if (f == nullptr) throw poet::no_match_error("dif_tape_end: no group has the radix");
    return f;
}

template<typename T, bool Forward, bool Last>
[[nodiscard]] typename dif_step<T>::fn_t dif_tape_end(std::size_t ip) {
    return dif_tape_end<T, Forward, Last>(ip, static_cast<dif_tape_groups*>(nullptr));
}

template<typename T>
struct dif_thunk {
    using fn_t = typename dif_step<T>::fn_t;
    static auto body(std::size_t ip) -> fn_t;
    static auto chiplet(std::size_t ip) -> fn_t;
    static auto in_place(std::size_t ip) -> fn_t;
    static auto fused2(std::size_t p1, std::size_t p2, std::size_t tile) -> fn_t;
    static auto fused3(std::size_t tile) -> fn_t;
};

template<typename T>
auto dif_thunk<T>::body(std::size_t ip) -> fn_t {
    return dispatch_dif_radix(ip, dif_thunk_body_maker<T, false>{});
}

template<typename T>
auto dif_thunk<T>::chiplet(std::size_t ip) -> fn_t {
    return poet::dispatch(poet::throw_on_no_match, dif_thunk_body_maker<T, true>{},
                          poet::dispatch_param<dif_generic_radix_seq>{ip});
}

template<typename T>
auto dif_thunk<T>::in_place(std::size_t ip) -> fn_t {
    return poet::dispatch(poet::throw_on_no_match, dif_thunk_ip_maker<T>{},
                          poet::dispatch_param<dif_ip_radix_set>{ip});
}

template<typename T>
auto dif_thunk<T>::fused2(std::size_t p1, std::size_t p2, std::size_t tile) -> fn_t {
    return poet::dispatch(poet::throw_on_no_match, dif_thunk_f2_maker<T>{},
                          poet::dispatch_param<dif_fused_pair_set>{p1},
                          poet::dispatch_param<dif_fused_pair_set>{p2},
                          poet::dispatch_param<fused_tile_set>{tile});
}

template<typename T>
auto dif_thunk<T>::fused3(std::size_t tile) -> fn_t {
    return poet::dispatch(poet::throw_on_no_match, dif_thunk_f3_maker<T>{},
                          poet::dispatch_param<fused_tile_set>{tile});
}

extern template struct dif_thunk<float>;
extern template struct dif_thunk<double>;

// es == 2 plane bits for the blocked variant: a pass may run es2 only when its ido stays
// a multiple of W; the last pass never qualifies (ido == 1). The fixpoint clears es2 on
// every in-place pass boundary, since an in-place pass rewrites its own plane layout.
template<typename T>
[[nodiscard]] ADM_ALWAYS_INLINE std::uint64_t compute_dif_es2(const dif_twiddle_set<T>& dtw, std::size_t N,
                                            std::size_t n_passes) {
    constexpr std::size_t W = xsimd::batch<T>::size;
    std::uint64_t es2 = 0;
    std::uint64_t blk = 0;
    std::size_t lb = 1;
    for (std::size_t p = 0; p < n_passes; ++p) {
        const std::size_t ip = dtw.radices[p], idop = N / (lb * ip);
        lb *= ip;
        if (dtw.sched[p] != dif_fuse::plain) continue;
        // A non-last pass walks the column axis in W-wide chunks, so its ido must be a
        // multiple of W. The last pass has ido == 1 and instead reads IP contiguous
        // elements per row, so W has to divide IP there.
        const bool ok = p + 1 < n_passes && idop % W == 0;
        if (ok) blk |= std::uint64_t{1} << p;
    }
    for (std::size_t p = 0; p + 1 < n_passes; ++p)
        if ((blk >> p & 1u) && (blk >> (p + 1) & 1u)) es2 |= std::uint64_t{1} << p;
    for (bool changed = true; changed;) {
        changed = false;
        for (std::size_t p = 1; p < n_passes; ++p)
            if ((dtw.ip_mask >> p & 1u) && ((es2 >> p ^ es2 >> (p - 1)) & 1u)) {
                es2 &= ~((std::uint64_t{1} << p) | (std::uint64_t{1} << (p - 1)));
                changed = true;
            }
    }
    return es2;
}

// The last pass of a tape variant: reads the live plane, writes the transform's output.
// Variant-independent (no es2 marks), so one value ends both variants.
template<typename T, bool Forward>
[[nodiscard]] ADM_ALWAYS_INLINE dif_step<T>
dif_tape_last_step(const dif_twiddle_set<T>& dtw, std::size_t l1, bool ping) {
    const std::size_t p = dtw.radices.size() - 1;
    dif_step<T> st{};
    st.p = p;
    st.l1 = l1;
    st.src = static_cast<std::uint8_t>(ping);
    st.es = dtw.rowperm.empty() ? std::uint8_t{0} : std::uint8_t{4};
    st.sim = static_cast<std::uint8_t>(ping);
    st.fn = dif_tape_end<T, Forward, true>(dtw.radices[p]);
    return st;
}

// Whether the call can alias the output as the cc1 pair, so the scratch holds only cc0.
// It depends on the tape shape and N only, so it is one value per tape. Correct at all N.
template<typename T>
[[nodiscard]] bool dif_out_aliasable_plan(bool forward, std::size_t N,
                                         const dif_twiddle_set<T>& tw) {
    const auto& tv = tw.tape[forward ? 0 : 1].blk;
    if (tv.size() < 2 || tv.front().dst != 0 || tv.back().src != 0) return false;
    return N * sizeof(T) % span_align<T> == 0;
}

template<typename T, bool Forward>
void dif_build_tape(dif_twiddle_set<T>& dtw, std::size_t N) {
    const std::size_t n_passes = dtw.radices.size();
    if (n_passes == 0) return;
    auto& tp = dtw.tape[Forward ? 0 : 1];

    // One pass fills both variants: the fn choice and the step frame are
    // variant-independent (marks only), and the flat variant is the blk one with a zero
    // es2 bitset. The dispatch runs once per step instead of once per variant.
    const std::uint64_t es2 = compute_dif_es2(dtw, N, n_passes);
    const auto es_bit = [&](std::size_t p) { return static_cast<unsigned>(es2 >> p & 1u); };
    const auto b8 = [](bool b) { return static_cast<std::uint8_t>(b); };
    std::size_t k = 0;

    {
        dif_step<T> st{};
        st.dst = 0;
        st.dim = static_cast<std::uint8_t>(es_bit(0) ? 2 : 0);
        st.es = static_cast<std::uint8_t>(es_bit(0) << 1);
        st.ido = N / dtw.radices[0];
        st.fn = dif_tape_end<T, Forward, false>(dtw.radices[0]);
        tp.blk[k] = st;
        st.dim = 0;
        st.es = 0;
        tp.flat[k] = st;
        ++k;
    }

    if (n_passes == 1) {
        dif_step<T> st{};
        st.fn = &dif_tape_step_single<T, Forward>;
        st.n = N;
        tp.blk[k] = st;
        tp.flat[k] = st;
        return;
    }

    const std::size_t tile = fused_tile_bytes(cpu_cache().l1d);
    std::size_t l1 = dtw.radices[0];
    bool ping = false;
    for (std::size_t p = 1; p + 1 < n_passes; ++p) {
        const std::size_t ip = dtw.radices[p];
        const std::size_t ido = N / (l1 * ip);
        dif_step<T> st{};
        st.p = p;
        st.l1 = l1;
        st.ido = ido;
        st.src = b8(ping);
        st.dst = b8(!ping);
        std::uint8_t sim_flat = b8(ping);
        st.sim = es_bit(p - 1) ? static_cast<std::uint8_t>(2) : b8(ping);
        st.dim = es_bit(p) ? static_cast<std::uint8_t>(2) : b8(!ping);
        st.es = static_cast<std::uint8_t>(es_bit(p - 1) | es_bit(p) << 1);

        if (dif_is_generic_radix(ip)) {
            st.fn = dif_thunk<T>::chiplet(ip);
            st.n = ip;
            tp.blk[k] = st;
            st.sim = sim_flat;
            st.dim = b8(!ping);
            st.es = 0;
            tp.flat[k] = st;
            ++k;
            l1 *= ip;
            ping = !ping;
            continue;
        }
        if (dtw.ip_mask >> p & 1u) {
            st.dst = st.src;
            st.dim = st.sim;
            st.es = static_cast<std::uint8_t>(es_bit(p) << 1);
            st.fn = dif_thunk<T>::in_place(ip);
            tp.blk[k] = st;
            st.sim = sim_flat;
            st.dim = sim_flat;
            st.es = 0;
            tp.flat[k] = st;
            ++k;
            l1 *= ip;
            continue;
        }
        if (dtw.sched[p] == dif_fuse::f3head) {
            st.fn = dif_thunk<T>::fused3(tile);
            tp.blk[k] = st;
            st.sim = sim_flat;
            st.dim = b8(!ping);
            st.es = 0;
            tp.flat[k] = st;
            ++k;
            l1 *= 64u;
            ping = !ping;
            p += 2;
            continue;
        }
        if (dtw.sched[p] == dif_fuse::f2head) {
            st.fn = dif_thunk<T>::fused2(ip, dtw.radices[p + 1], tile);
            tp.blk[k] = st;
            st.sim = sim_flat;
            st.dim = b8(!ping);
            st.es = 0;
            tp.flat[k] = st;
            ++k;
            l1 *= ip * dtw.radices[p + 1];
            ping = !ping;
            ++p;
            continue;
        }
        st.fn = dif_thunk<T>::body(ip);
        tp.blk[k] = st;
        st.sim = sim_flat;
        st.dim = b8(!ping);
        st.es = 0;
        tp.flat[k] = st;
        ++k;
        l1 *= ip;
        ping = !ping;
    }

    const dif_step<T> last = dif_tape_last_step<T, Forward>(dtw, l1, ping);
    tp.blk[k] = last;
    tp.flat[k] = last;
    tp.out_aliasable = dif_out_aliasable_plan<T>(Forward, N, dtw);
}

template<typename T, bool Forward>
void iterative_dif_execute_ws(const std::complex<T>* in, std::complex<T>* out,
                               std::size_t N,
                               T* cc0re, T* cc0im, T* cc1re, T* cc1im,
                               const dif_twiddle_set<T>& dtw,
                               T scale_val = T(1),
                               std::size_t soa_stride = 0) {
    if (N <= 1) return;
    constexpr std::size_t W = xsimd::batch<T>::size;
    const auto& tp = dtw.tape[Forward ? 0 : 1];
    const dif_buf<dif_step<T>>& tv = soa_stride >= N ? tp.blk : tp.flat;
    const dif_rt<T> rt{in, out, scale_val, &dtw};
    for (const dif_step<T>& st : tv) {
        T* const dr = st.dst ? cc1re : cc0re;
        const T* const sr = st.src ? cc1re : cc0re;
        T* const di = st.dim == 2 ? dr + W : (st.dim ? cc1im : cc0im);
        const T* const si = st.sim == 2 ? sr + W : (st.sim ? cc1im : cc0im);
        st.fn(sr, si, dr, di, st, rt);
    }
}

extern template void iterative_dif_execute_ws<float, true>(
    const std::complex<float>*, std::complex<float>*, std::size_t, float*, float*, float*, float*,
    const dif_twiddle_set<float>&, float, std::size_t);
extern template void iterative_dif_execute_ws<float, false>(
    const std::complex<float>*, std::complex<float>*, std::size_t, float*, float*, float*, float*,
    const dif_twiddle_set<float>&, float, std::size_t);
extern template void iterative_dif_execute_ws<double, true>(
    const std::complex<double>*, std::complex<double>*, std::size_t, double*, double*, double*,
    double*, const dif_twiddle_set<double>&, double, std::size_t);
extern template void iterative_dif_execute_ws<double, false>(
    const std::complex<double>*, std::complex<double>*, std::size_t, double*, double*, double*,
    double*, const dif_twiddle_set<double>&, double, std::size_t);
extern template void dif_build_tape<float, true>(dif_twiddle_set<float>&, std::size_t);
extern template void dif_build_tape<float, false>(dif_twiddle_set<float>&, std::size_t);
extern template void dif_build_tape<double, true>(dif_twiddle_set<double>&, std::size_t);
extern template void dif_build_tape<double, false>(dif_twiddle_set<double>&, std::size_t);

template<typename T>
void dif_dispatch(bool forward, const std::complex<T>* in, std::complex<T>* out, std::size_t N,
                  T* cc0re, T* cc0im, T* cc1re, T* cc1im, const dif_twiddle_set<T>& dtw,
                  T scale_val = T(1), std::size_t soa_stride = 0) {
    if (forward)
        iterative_dif_execute_ws<T, true>(in, out, N, cc0re, cc0im, cc1re, cc1im, dtw, scale_val,
                                          soa_stride);
    else
        iterative_dif_execute_ws<T, false>(in, out, N, cc0re, cc0im, cc1re, cc1im, dtw, scale_val,
                                           soa_stride);
}

// The direction is fixed for a plan's life (Forward is a template argument at the plan's
// call site), and the aliasable answer's plan-invariant half is computed at tape build.
// The per-call test reads one flag plus the caller's output alignment.
template<typename T, bool Forward>
void dif_execute_in_place(const std::complex<T>* in, std::complex<T>* out,
                          std::size_t N, const dif_twiddle_set<T>& tw, T scale = T(1)) {
    const dif_tape_pair<T>& tp = tw.tape[Forward ? 0 : 1];
    if (tp.out_aliasable && reinterpret_cast<std::uintptr_t>(out) % span_align<T> == 0) {
        soa_scratch<T, 2> sc(N);
        T* const o = reinterpret_cast<T*>(out);
        iterative_dif_execute_ws<T, Forward>(in, out, N, sc.buf(0), sc.buf(1), o, o + N, tw,
                                             scale, sc.stride());
        return;
    }
    soa_scratch<T, 4> sc(N);
    iterative_dif_execute_ws<T, Forward>(in, out, N, sc.buf(0), sc.buf(1), sc.buf(2),
                                         sc.buf(3), tw, scale, sc.stride());
}

template<typename T>
void dif_execute_in_place(bool forward, const std::complex<T>* in, std::complex<T>* out,
                          std::size_t N, const dif_twiddle_set<T>& tw, T scale = T(1)) {
    if (forward)
        dif_execute_in_place<T, true>(in, out, N, tw, scale);
    else
        dif_execute_in_place<T, false>(in, out, N, tw, scale);
}

}
}

#include "undef_macros.hpp"

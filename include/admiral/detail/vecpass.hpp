#pragma once

#include <admiral/detail/butterfly.hpp>
#include <admiral/detail/twiddles.hpp>
#include <admiral/detail/portable_trig.hpp>
#include <vector>

#include "macros.hpp"

namespace admiral {
namespace detail {
// One forward DFT of N per lane on split planes, out of place (src/codelet_dispatch.cpp.in).
// N must be a catalog size of at most kFourStepLeafMax; any other N transforms nothing.
template<typename T>
void tile_codelet_dispatch(const xsimd::batch<T>* xre, const xsimd::batch<T>* xim,
                           xsimd::batch<T>* yre, xsimd::batch<T>* yim, std::size_t N);
}
}

namespace vp {

struct pass_info {
    std::size_t ip;
    std::size_t l1;
    std::size_t ido;
    std::size_t tw_offset;
};

template<typename T>
struct multipass_tables {
    admiral::detail::dif_factor_plan fp;
    std::vector<pass_info>       passes;
    std::vector<T>               tw_re, tw_im;
    std::size_t                  M = 0;

    // plan: build_dif_factor_plan<T>(M_), elected once by the caller. The twiddles come from a
    // two-level circle of den M_ (turns_memo), the plan-table class of portable_trig; a
    // power-of-two den reads the precomputed circle first. The memo is local, so the values
    // depend only on M_.
    void build(std::size_t M_, const admiral::detail::dif_factor_plan& plan) {
        M = M_;
        fp = plan;
        admiral::detail::portable_trig::turns_memo memo;
        passes.clear();
        tw_re.clear();
        tw_im.clear();

        std::size_t l1 = 1;
        for (std::size_t p = 0; p < fp.count; ++p) {
            const std::size_t ip  = fp.radices[p];
            const std::size_t ido = M / (l1 * ip);
            const std::size_t tw_sz = (ip - 1) * ido;

            pass_info pi{};
            pi.ip = ip;
            pi.l1 = l1;
            pi.ido = ido;
            pi.tw_offset = tw_re.size();
            tw_re.resize(tw_re.size() + tw_sz);
            tw_im.resize(tw_im.size() + tw_sz);
            for (std::size_t j = 1; j < ip; ++j) {
                for (std::size_t a = 0; a < ido; ++a) {
                    const auto [sn, cs] =
                        admiral::detail::portable_trig::sincos_turns<true>(j * l1 * a, M, &memo);
                    tw_re[pi.tw_offset + (j - 1) * ido + a] = static_cast<T>(cs);
                    tw_im[pi.tw_offset + (j - 1) * ido + a] = static_cast<T>(sn);
                }
            }

            passes.push_back(pi);
            l1 *= ip;
        }
    }
};

namespace detail {

template<std::size_t IP, typename T, bool Forward, typename V>
ADM_ALWAYS_INLINE void vpass_one(const V* src_re, const V* src_im,
                                 V* dst_re, V* dst_im,
                                 std::size_t l1, std::size_t ido,
                                 const T* tw_re, const T* tw_im) {
    for (std::size_t b = 0; b < l1; ++b) {
        for (std::size_t a = 0; a < ido; ++a) {
            V tr[IP], ti[IP];
            for (std::size_t j = 0; j < IP; ++j) {
                tr[j] = src_re[a + ido * (j + IP * b)];
                ti[j] = src_im[a + ido * (j + IP * b)];
            }
            // One butterfly, one sink: the inverse feeds the same code the swapped planes
            // (br/bi) and swaps the two store expressions (the fma/fnma role swap); every
            // discarded arm vanishes at instantiation, so one direction's kept text matches
            // the historical twin it replaces exactly.
            const auto [br, bi] = admiral::detail::plane_refs<Forward>(tr, ti);
            admiral::detail::dif_butterfly<T, IP, V>(br, bi,
                [&](const auto k, V sr, V si) {
                    if constexpr (k > 0u) {
                        const V owr(tw_re[(k - 1u) * ido + a]);
                        const V owi(tw_im[(k - 1u) * ido + a]);
                        if constexpr (Forward) {
                            dst_re[a + ido * (b + l1 * k)] =
                                admiral::detail::piece_fnma(owi, si, owr * sr);
                            dst_im[a + ido * (b + l1 * k)] =
                                admiral::detail::piece_fma(owr, si, owi * sr);
                        } else {
                            dst_re[a + ido * (b + l1 * k)] =
                                admiral::detail::piece_fma(owr, si, owi * sr);
                            dst_im[a + ido * (b + l1 * k)] =
                                admiral::detail::piece_fnma(owi, si, owr * sr);
                        }
                    } else {
                        if constexpr (Forward) {
                            dst_re[a + ido * (b + l1 * k)] = sr;
                            dst_im[a + ido * (b + l1 * k)] = si;
                        } else {
                            dst_re[a + ido * (b + l1 * k)] = si;
                            dst_im[a + ido * (b + l1 * k)] = sr;
                        }
                    }
                });
        }
    }
}

template<typename T, bool Forward, typename V>
struct vpass_invoke_t {
    template<std::size_t IP>
    void operator()(const V* src_re, const V* src_im, V* dst_re, V* dst_im,
                    std::size_t l1, std::size_t ido, const T* tw_re, const T* tw_im) const {
        vpass_one<IP, T, Forward, V>(src_re, src_im, dst_re, dst_im, l1, ido, tw_re, tw_im);
    }
};
template<typename T, bool Forward, typename V>
inline constexpr vpass_invoke_t<T, Forward, V> vpass_invoke{};

template<typename T, bool Forward, typename V>
ADM_ALWAYS_INLINE void vpass_dispatch(std::size_t ip,
                                      const V* src_re, const V* src_im,
                                      V* dst_re, V* dst_im,
                                      std::size_t l1, std::size_t ido,
                                      const T* tw_re, const T* tw_im) {
    poet::dispatch(vpass_invoke<T, Forward, V>,
                   poet::dispatch_param<admiral::detail::dif_radix_set>{ip},
                   src_re, src_im, dst_re, dst_im, l1, ido, tw_re, tw_im);
}

}

template<typename T, bool Forward, typename V>
inline std::pair<const V*, const V*>
multipass_run(const multipass_tables<T>& tab,
              V* cur_re, V* cur_im, V* nxt_re, V* nxt_im) {
    const T* all_tw_re = tab.tw_re.data();
    const T* all_tw_im = tab.tw_im.data();
    bool use_nxt = false;
    for (const pass_info& pi : tab.passes) {
        const V* src_re = use_nxt ? nxt_re : cur_re;
        const V* src_im = use_nxt ? nxt_im : cur_im;
        V* dst_re       = use_nxt ? cur_re : nxt_re;
        V* dst_im       = use_nxt ? cur_im : nxt_im;
        detail::vpass_dispatch<T, Forward, V>(pi.ip, src_re, src_im, dst_re, dst_im,
                                              pi.l1, pi.ido,
                                              all_tw_re + pi.tw_offset, all_tw_im + pi.tw_offset);
        use_nxt = !use_nxt;
    }
    return { use_nxt ? nxt_re : cur_re, use_nxt ? nxt_im : cur_im };
}

}

#include "undef_macros.hpp"

#pragma once

// Vectorized Cooley-Tukey DIF passes over the butterflies of butterfly.hpp.

#include <algorithm>
#include <cassert>
#include <complex>
#include <cstddef>
#include <type_traits>
#include <utility>

#include <poet/poet.hpp>
#include "cxx_compat.hpp"
#include "simd.hpp"

#include "butterfly.hpp"
#include "cache.hpp"
#include "codelet.hpp"
#include "granule_codelet.hpp"
#include "simd_swizzle.hpp"
#include "macros.hpp"

namespace admiral {
namespace detail {

// Twiddle-store pair for one butterfly output: re = fnma(owi, si, owr * sr), im = fma(owr,
// si, owi * sr). One always-inline wrapper per store flavor; each carries exactly the pair
// of statements its site needs, argument order kept from the macro spelling.
template<typename T, typename V>
ADM_ALWAYS_INLINE void tw_store_unaligned(T* dre, T* dim, V owr, V owi, V sr, V si) {
    piece_fnma(owi, si, (owr) * (sr)).store_unaligned(dre);
    piece_fma(owr, si, (owi) * (sr)).store_unaligned(dim);
}
template<typename T, typename V>
ADM_ALWAYS_INLINE void tw_store_aligned(T* dre, T* dim, V owr, V owi, V sr, V si) {
    piece_fnma(owi, si, (owr) * (sr)).store_aligned(dre);
    piece_fma(owr, si, (owi) * (sr)).store_aligned(dim);
}
template<typename T, typename V, typename M, typename U>
ADM_ALWAYS_INLINE void tw_store_masked(T* dre, T* dim, M m, U um, V owr, V owi, V sr,
                                       V si) {
    piece_fnma(owi, si, (owr) * (sr)).store(dre, m, um);
    piece_fma(owr, si, (owi) * (sr)).store(dim, m, um);
}
template<typename T>
ADM_ALWAYS_INLINE void tw_store_scalar(T& dre, T& dim, T owr, T owi, T sr, T si) {
    dre = piece_fnma(owi, si, (owr) * (sr));
    dim = piece_fma(owr, si, (owi) * (sr));
}
template<typename T, std::size_t PW, typename V>
ADM_ALWAYS_INLINE void tw_store_piece(T* dre, T* dim, V owr, V owi, V sr, V si) {
    store_piece<T, PW>(dre, piece_fnma(owi, si, (owr) * (sr)));
    store_piece<T, PW>(dim, piece_fma(owr, si, (owi) * (sr)));
}

// Shared body of small_ido_piece and small_ido_piece_tw below: the twins differ only in
// where the k>0 twiddles come from -- the hoist lambda loads them per k from twre/twim, or
// the caller already hoisted them and its lambda just forwards the array elements. The
// lambda is handed the k index and the store continuation. ld/st stay `static constexpr`
// (MSVC C3861: MSVC does not find a block-scope `constexpr auto` holding a function
// pointer from inside a lambda body).
template<typename T, std::size_t IP, std::size_t PW, typename CC, typename CH,
         typename Hoist>
ADM_ALWAYS_INLINE void small_ido_body(CC ccre, CC ccim, CH chre, CH chim,
                                      std::size_t ido, std::size_t b, std::size_t a,
                                      std::size_t obase, std::size_t kstride,
                                      Hoist&& hoist) {
    using V = sized_piece_t<T, PW>;
    static constexpr auto ld = load_piece<T, PW>;
    static constexpr auto st = store_piece<T, PW>;
    V tr[IP], ti_arr[IP];
    poet::static_for<IP>([&](auto J) {
        const std::size_t off = a + ido * (J + IP * b);
        tr[J] = ld(ccre + off);
        ti_arr[J] = ld(ccim + off);
    });
    dif_butterfly<T, IP, V>(tr, ti_arr, [&](const auto k, V sr, V si) {
        const std::size_t off = obase + a + kstride * k;
        if constexpr (k > 0u) {
            hoist(k, [&](const V& owr, const V& owi) {
                tw_store_piece<T, PW>(chre + off, chim + off, owr, owi, sr, si);
            });
        } else {
            st(chre + off, sr);
            st(chim + off, si);
        }
    });
}

template<typename T, std::size_t IP, std::size_t PW, typename CC, typename CH>
ADM_ALWAYS_INLINE void small_ido_piece(CC ccre, CC ccim, CH chre, CH chim,
                                       std::size_t ido, std::size_t b, std::size_t a,
                                       std::size_t obase, std::size_t kstride,
                                       const T* twre, const T* twim) {
    using V = sized_piece_t<T, PW>;
    // Some (IP, PW, InPlace) instantiation contexts fold the hoist path away without ever
    // reading ld; the attribute keeps -Werror=unused-but-set-variable quiet there.
    [[maybe_unused]] static constexpr auto ld = load_piece<T, PW>;
    small_ido_body<T, IP, PW>(ccre, ccim, chre, chim, ido, b, a, obase, kstride,
                              [&](const auto k, auto&& use) {
                                  const V owr = ld(twre + (k - 1u) * ido + a);
                                  const V owi = ld(twim + (k - 1u) * ido + a);
                                  use(owr, owi);
                              });
}

template<typename T, std::size_t IP, std::size_t PW, typename CC, typename CH>
ADM_ALWAYS_INLINE void small_ido_piece_tw(CC ccre, CC ccim, CH chre, CH chim,
                                          std::size_t ido, std::size_t b, std::size_t a,
                                          std::size_t obase, std::size_t kstride,
                                          const sized_piece_t<T, PW>* owr,
                                          const sized_piece_t<T, PW>* owi) {
    small_ido_body<T, IP, PW>(ccre, ccim, chre, chim, ido, b, a, obase, kstride,
                              [&](const auto k, auto&& use) { use(owr[k], owi[k]); });
}

template<typename T, std::size_t IP>
void dif_pass_small_ido(const T* ccre, const T* ccim,
                        T* chre, T* chim,
                        std::size_t l1, std::size_t ido,
                        const T* twre, const T* twim) {
    constexpr std::size_t W0 = sized_piece_width<T, xsimd::batch<T>::size / 2>();
    if constexpr (IP <= 3 && 2 * (IP - 1u) + 2 * IP + 4u <= poet::vector_register_count()) {
        constexpr std::size_t kL1 = 48u * 1024u;
        std::size_t bt = (kL1 / 2u) / (4u * IP * ido * sizeof(T));
        if (bt == 0) bt = 1;
        bt = std::min(bt, l1);
        for (std::size_t b0 = 0; b0 < l1; b0 += bt) {
            const std::size_t bend = b0 + bt < l1 ? b0 + bt : l1;
            sized_cover<T, W0, true>(0, ido, [&](auto PWc, std::size_t a) {
                constexpr std::size_t PW = PWc.value;
                using V = sized_piece_t<T, PW>;
                V owr[IP], owi[IP];
                poet::static_for<1, IP>([&](const auto k) {
                    owr[k] = load_piece<T, PW>(twre + (k - 1u) * ido + a);
                    owi[k] = load_piece<T, PW>(twim + (k - 1u) * ido + a);
                });
                for (std::size_t b = b0; b < bend; ++b)
                    small_ido_piece_tw<T, IP, PW>(ccre, ccim, chre, chim, ido, b, a,
                                                  ido * b, ido * l1, owr, owi);
            });
        }
    } else {
        poet::dynamic_for<1, 1>(std::size_t{0}, l1, [&](std::size_t b) ADM_LAMBDA_ALWAYS_INLINE {
            sized_cover<T, W0, true>(0, ido, [&](auto PWc, std::size_t a) {
                small_ido_piece<T, IP, PWc.value>(ccre, ccim, chre, chim, ido, b, a,
                                                  ido * b, ido * l1, twre, twim);
            });
        });
    }
}

template<typename T, std::size_t IP, bool InPlace, typename CC, typename CH>
void dif_pass_body(CC ccre, CC ccim, CH chre, CH chim,
              std::size_t l1, std::size_t ido,
              const T* twre, const T* twim,
                   std::size_t esi, std::size_t eso) {
    using batch = xsimd::batch<T>;
    constexpr std::size_t W = batch::size;
    const std::size_t idi = ido * esi, idz = ido * eso;

    if constexpr (!InPlace && W > 4) {
        if (ido >= 4 && ido < W) {
            dif_pass_small_ido<T, IP>(ccre, ccim, chre, chim, l1, ido, twre, twim);
            return;
        }
    }

    if constexpr (!InPlace && IP >= 2 && IP <= 5 && poet::vector_register_count() <= 16
                  && (IP == 4 || W >= 4)) {
        if (ido >= W && ido % W == 0
            && l1 * IP * ido * (4u * sizeof(T)) <= kIpTileBytes) {
            for (std::size_t aa = 0; aa < ido; aa += W) {
                batch owr[IP - 1], owi[IP - 1];
                poet::static_for<0, IP - 1>([&](const auto k) {
                    owr[k] = batch::load_unaligned(twre + (k * ido + aa));
                    owi[k] = batch::load_unaligned(twim + (k * ido + aa));
                });
                for (std::size_t b = 0; b < l1; ++b) {
                    batch tr[IP], ti_arr[IP];
                    poet::static_for<0, IP>([&](const auto j) {
                        tr[j] = batch::load_unaligned(ccre + (aa * esi + idi * (j + IP * b)));
                        ti_arr[j] = batch::load_unaligned(ccim + (aa * esi + idi * (j + IP * b)));
                    });
                    dif_butterfly<T, IP>(tr, ti_arr, [&](const auto k, batch sr, batch si) {
                        if constexpr (k > 0u) {
                            tw_store_unaligned(chre + (aa * eso + idz * (b + l1 * k)),
                                                          chim + (aa * eso + idz * (b + l1 * k)),
                                                          owr[k - 1], owi[k - 1], sr, si);
                        } else {
                            sr.store_unaligned(chre + (aa * eso + idz * (b + l1 * k)));
                            si.store_unaligned(chim + (aa * eso + idz * (b + l1 * k)));
                        }
                    });
                }
            }
            return;
        }
    }

    // An in-place pass rewrites the same IP vector slots it reads, so the column index can carry
    // the outer loop. The twiddles then leave the butterfly and one base pointer pair plus IP row
    // offsets stay live, in place of the ~30 strided streams the frame had to hold and reload.
    // With AVX or AVX-512 the remainder column takes the same loop order under a lane mask: the
    // b-outer tail below spills one address stream per row. SSE and NEON keep that tail, because
    // xsimd runs their runtime-mask loads and stores one lane at a time.
    std::size_t amain = 0;
    if constexpr (InPlace && !dif_butterfly_wants_reload<IP>) {
        if (ido >= W && ccre == chre && ccim == chim && esi == eso) {
            amain = ido - ido % W;
            T* const re = chre;
            T* const im = chim;
            // m is the lane mask of the remainder column, std::false_type for a full column.
            const auto ip_col = [&](std::size_t aa, auto m) ADM_LAMBDA_ALWAYS_INLINE {
                [[maybe_unused]] constexpr bool masked =  // cl C4189s where the read folds away
                    !std::is_same_v<decltype(m), std::false_type>;
                constexpr auto um = xsimd::unaligned_mode{};
                const auto ld = [&](const T* p) ADM_LAMBDA_ALWAYS_INLINE {
                    if constexpr (masked)
                        return batch::load(p, m, um);
                    else
                        return batch::load_unaligned(p);
                };
                batch owr[IP - 1], owi[IP - 1];
                poet::static_for<0, IP - 1>([&](const auto k) ADM_LAMBDA_ALWAYS_INLINE {
                    owr[k] = ld(twre + (k * ido + aa));
                    owi[k] = ld(twim + (k * ido + aa));
                });
                for (std::size_t b = 0; b < l1; ++b) {
                    const std::size_t o0 = aa * esi + idi * IP * b;
                    batch tr[IP], ti_arr[IP];
                    poet::static_for<0, IP>([&](const auto j) ADM_LAMBDA_ALWAYS_INLINE {
                        tr[j] = ld(re + (o0 + idi * j));
                        ti_arr[j] = ld(im + (o0 + idi * j));
                    });
                    dif_butterfly<T, IP>(tr, ti_arr,
                                         [&](const auto k, batch sr, batch si)
                                             ADM_LAMBDA_ALWAYS_INLINE {
                        const std::size_t off = o0 + idi * k;
                        if constexpr (k > 0u && masked) {
                            tw_store_masked(re + off, im + off, m, um, owr[k - 1u], owi[k - 1u], sr,
                                            si);
                        } else if constexpr (k > 0u) {
                            tw_store_unaligned(re + off, im + off, owr[k - 1u],
                                                          owi[k - 1u], sr, si);
                        } else if constexpr (masked) {
                            sr.store(re + off, m, um);
                            si.store(im + off, m, um);
                        } else {
                            sr.store_unaligned(re + off);
                            si.store_unaligned(im + off);
                        }
                    });
                }
            };
            for (std::size_t aa = 0; aa < amain; aa += W)
                ip_col(aa, std::false_type{});
            if constexpr (XSIMD_WITH_AVX) {
                if (amain < ido)
                    ip_col(amain, lane_prefix_mask<T>(ido - amain));
                return;
            } else if (amain == ido) {
                return;
            }
        }
    }

    for (std::size_t b = 0; b < l1; ++b) {
        const std::size_t obase   = InPlace ? idz * IP * b : idz * b;
        const std::size_t kstride = InPlace ? idz : idz * l1;
        constexpr bool kSplitCols = InPlace && dif_butterfly_wants_reload<IP>;
        // The half sweep below runs the whole vector range for this case, so the monolithic
        // do_batch leaf is never called: keep it out of the instantiation and the leaf state
        // of the sweeps has no sibling body to share the register file with.
        constexpr bool kHalfSweep = dif_butterfly_wants_reload<IP> && !InPlace;
        const auto ocol = [](std::size_t k) {
            if constexpr (kSplitCols) return (k & 1u) * (IP / 2u) + k / 2u;
            else                      return k;
        };
        {
            constexpr std::size_t U = dif_pass_unroll<IP>();
            auto do_batch = [&](std::size_t aa) ADM_LAMBDA_ALWAYS_INLINE {
                auto emit_tw = [&](const auto k, batch sr, batch si) {
                    const std::size_t off = obase + aa * eso + kstride * ocol(k);
                    if constexpr (k > 0u) {
                        const batch owr = batch::load_unaligned(twre + ((k - 1u) * ido + aa));
                        const batch owi = batch::load_unaligned(twim + ((k - 1u) * ido + aa));
                        tw_store_unaligned(chre + off, chim + off, owr, owi, sr, si);
                    } else {
                        sr.store_unaligned(chre + off);
                        si.store_unaligned(chim + off);
                    }
                };
                // The leaf loads its columns by poet schedule, so the fill keeps static
                // slots and the butterfly state stays in registers through the leaf.
                batch tr[IP], ti_arr[IP];
                poet::static_for<0, IP>([&](const auto j) ADM_LAMBDA_ALWAYS_INLINE {
                    tr[j] = batch::load_unaligned(ccre + (aa * esi + idi * (j + IP * b)));
                    ti_arr[j] = batch::load_unaligned(ccim + (aa * esi + idi * (j + IP * b)));
                });
                dif_butterfly<T, IP>(tr, ti_arr, emit_tw);
            };
            auto do_half = [&](std::size_t aa, auto ODD) ADM_LAMBDA_ALWAYS_INLINE {
                constexpr std::size_t H = IP / 2;
                const std::size_t obs = obase + aa * eso;
                const std::size_t ib = aa * esi + idi * (IP * b);
                auto emit_h = [&](const auto k, batch sr, batch si) ADM_LAMBDA_ALWAYS_INLINE {
                    const std::size_t off = obs + kstride * k;
                    if constexpr (k > 0u) {
                        const batch owr = batch::load_unaligned(twre + ((k - 1u) * ido + aa));
                        const batch owi = batch::load_unaligned(twim + ((k - 1u) * ido + aa));
                        tw_store_unaligned(chre + off, chim + off, owr, owi, sr, si);
                    } else {
                        sr.store_unaligned(chre + off);
                        si.store_unaligned(chim + off);
                    }
                };
                batch hr[H], hi[H];
                poet::static_for<0, H>([&](const auto n) ADM_LAMBDA_ALWAYS_INLINE {
                    const batch ar = batch::load_unaligned(ccre + (ib + idi * n));
                    const batch ai = batch::load_unaligned(ccim + (ib + idi * n));
                    const batch br = batch::load_unaligned(ccre + (ib + idi * (n + H)));
                    const batch bi = batch::load_unaligned(ccim + (ib + idi * (n + H)));
                    if constexpr (ODD) {
                        auto [fr2, fi2] = apply_stage_twiddle<T, IP, n, batch>(
                            ar - br, ai - bi);
                        hr[n] = fr2;
                        hi[n] = fi2;
                    } else {
                        hr[n] = ar + br;
                        hi[n] = ai + bi;
                    }
                });
                pow2_dif_butterfly<T, H, batch>(
                    hr, hi, [&](auto Kc, batch yr, batch yi) ADM_LAMBDA_ALWAYS_INLINE {
                        emit_h(IC<2 * Kc + ODD>{}, yr, yi);
                    });
            };
            std::size_t a = amain;
            if constexpr (kHalfSweep) {
                auto sweep = [&](auto ODD) {
                    std::size_t ah = 0;
                    for (; ah + 2 * W <= ido; ah += 2 * W) {
                        do_half(ah, ODD);
                        do_half(ah + W, ODD);
                    }
                    for (; ah + W <= ido; ah += W) do_half(ah, ODD);
                    if (ido >= W && (ido - ah) * 2 >= W) { do_half(ido - W, ODD); ah = ido; }
                    return ah;
                };
                sweep(std::bool_constant<false>{});
                a = sweep(std::bool_constant<true>{});
            } else if constexpr (kSplitCols && !dif_butterfly_wants_reload<IP / 2>) {
                // The sums stay in registers for the even half. The stage-twiddled differences go
                // to rows n + H and reload for the odd half: 3H loads and 3H stores per column.
                constexpr std::size_t H = IP / 2;
                auto ip_col = [chre, chim, obase, twre, twim, idz, ido,
                               eso](std::size_t aa) ADM_LAMBDA_ALWAYS_INLINE {
                    T* const re = chre + (obase + aa * eso);
                    T* const im = chim + (obase + aa * eso);
                    batch hr[H], hi[H];
                    poet::static_for<0, H>([&](const auto n) ADM_LAMBDA_ALWAYS_INLINE {
                        const batch ar = batch::load_unaligned(re + idz * n);
                        const batch ai = batch::load_unaligned(im + idz * n);
                        const batch br = batch::load_unaligned(re + idz * (n + H));
                        const batch bi = batch::load_unaligned(im + idz * (n + H));
                        hr[n] = ar + br;
                        hi[n] = ai + bi;
                        const auto [fr, fi] =
                            apply_stage_twiddle<T, IP, n, batch>(ar - br, ai - bi);
                        fr.store_unaligned(re + idz * (n + H));
                        fi.store_unaligned(im + idz * (n + H));
                    });
                    const T* const wre = twre + aa;
                    const T* const wim = twim + aa;
                    // MSVC 19.44 cannot fold the reference-captured ODD (P2280): it reads odd.
                    auto half = [&](auto ODD) ADM_LAMBDA_ALWAYS_INLINE {
                        constexpr std::size_t odd = ODD;
                        pow2_dif_butterfly<T, H, batch>(
                            hr, hi, [&](auto Kc, batch yr, batch yi) ADM_LAMBDA_ALWAYS_INLINE {
                                constexpr std::size_t k = 2u * Kc + odd, slot = odd * H + Kc;
                                if constexpr (k > 0u) {
                                    const batch owr = batch::load_unaligned(wre + (k - 1u) * ido);
                                    const batch owi = batch::load_unaligned(wim + (k - 1u) * ido);
                                    tw_store_unaligned(re + idz * slot, im + idz * slot, owr, owi,
                                                       yr, yi);
                                } else {
                                    yr.store_unaligned(re);
                                    yi.store_unaligned(im);
                                }
                            });
                    };
                    half(std::bool_constant<false>{});
                    poet::static_for<0, H>([&](const auto n) ADM_LAMBDA_ALWAYS_INLINE {
                        hr[n] = batch::load_unaligned(re + idz * (n + H));
                        hi[n] = batch::load_unaligned(im + idz * (n + H));
                    });
                    half(std::bool_constant<true>{});
                };
                // The amain precondition: one buffer and one stride. Otherwise do_batch runs.
                if (ccre == chre && ccim == chim && esi == eso) {
                    a = ido - ido % W;
                    for (std::size_t ah = 0; ah < a; ah += W)
                        ip_col(ah);
                }
            } else if constexpr (kSplitCols) {
                constexpr std::size_t H = IP / 2;
                auto ip_combine = [&](std::size_t aa) ADM_LAMBDA_ALWAYS_INLINE {
                    poet::static_for<0, H>([&](const auto n) {
                        const std::size_t o0 = aa * esi + idi * (n + IP * b);
                        const std::size_t o1 = aa * esi + idi * (n + H + IP * b);
                        const batch ar = batch::load_unaligned(ccre + o0);
                        const batch ai = batch::load_unaligned(ccim + o0);
                        const batch br = batch::load_unaligned(ccre + o1);
                        const batch bi = batch::load_unaligned(ccim + o1);
                        (ar + br).store_unaligned(chre + o0);
                        (ai + bi).store_unaligned(chim + o0);
                        const auto [fr, fi] =
                            apply_stage_twiddle<T, IP, n, batch>(ar - br, ai - bi);
                        fr.store_unaligned(chre + o1);
                        fi.store_unaligned(chim + o1);
                    });
                };
                auto ip_half = [&](std::size_t aa, auto ODD) ADM_LAMBDA_ALWAYS_INLINE {
                    // The store lambda sees ODD only through its reference capture, and MSVC 19.44
                    // cannot fold a reference in a constant expression (P2280): it reads odd.
                    constexpr std::size_t odd = ODD, src = odd * H;
                    batch hr[H], hi[H];
                    poet::static_for<0, H>([&](const auto n) {
                        hr[n] = batch::load_unaligned(ccre + (aa * esi + idi * (n + src + IP * b)));
                        hi[n] = batch::load_unaligned(ccim + (aa * esi + idi * (n + src + IP * b)));
                    });
                    pow2_dif_butterfly<T, H, batch>(hr, hi, [&](auto Kc, batch yr, batch yi) {
                        constexpr std::size_t k = 2u * Kc + odd;
                        const std::size_t off = obase + aa * eso + kstride * (src + Kc);
                        if constexpr (k > 0u) {
                            const batch owr = batch::load_unaligned(twre + ((k - 1u) * ido + aa));
                            const batch owi = batch::load_unaligned(twim + ((k - 1u) * ido + aa));
                            tw_store_unaligned(chre + off, chim + off,
                                                          owr, owi, yr, yi);
                        } else {
                            yr.store_unaligned(chre + off);
                            yi.store_unaligned(chim + off);
                        }
                    });
                };
                constexpr std::size_t kTileCols =
                    std::max(W, (kIpTileBytes / (IP * 2u * sizeof(T))) / W * W);
                const std::size_t afull = ido - ido % W;
                for (std::size_t t = 0; t < afull; t += kTileCols) {
                    const std::size_t hi = std::min(t + kTileCols, afull);
                    for (std::size_t ah = t; ah < hi; ah += W) ip_combine(ah);
                    for (std::size_t ah = t; ah < hi; ah += W)
                        ip_half(ah, std::bool_constant<false>{});
                    for (std::size_t ah = t; ah < hi; ah += W)
                        ip_half(ah, std::bool_constant<true>{});
                }
                a = afull;
            } else if constexpr (U > 1) {
                for (; a + U * W <= ido; a += U * W) {
                    poet::static_for<0, U>([&](auto UU) {
                        do_batch(a + UU * W);
                    });
                }
            }
            if constexpr (!kHalfSweep) {
                for (; a + W <= ido; a += W) do_batch(a);
            }
            // The masked batch arm for the tail: one helper for the two `route` paths. It
            // uses `lane_prefix_mask` with `tw_store_masked` on the tier batch. The remainder
            // is one masked vector, so no scalar tail stays and each lane keeps the scalar
            // butterfly sequence.
            auto tail_masked = [&](std::size_t aa) ADM_LAMBDA_ALWAYS_INLINE {
                constexpr auto um = xsimd::unaligned_mode{};
                const std::size_t rem = ido - aa;
                const xsimd::batch_bool<T> m = lane_prefix_mask<T>(rem);
                batch tr[IP], ti_arr[IP];
                for (std::size_t j = 0; j < IP; ++j) {
                    tr[j] = batch::load(ccre + (aa * esi + idi * (j + IP * b)), m, um);
                    ti_arr[j] = batch::load(ccim + (aa * esi + idi * (j + IP * b)), m, um);
                }
                dif_butterfly<T, IP>(
                    tr, ti_arr, [&](const auto k, batch sr, batch si) {
                        const std::size_t off = obase + aa * eso + kstride * ocol(k);
                        if constexpr (k > 0u) {
                            const batch owr =
                                batch::load(twre + ((k - 1u) * ido + aa), m, um);
                            const batch owi =
                                batch::load(twim + ((k - 1u) * ido + aa), m, um);
                            tw_store_masked(chre + off, chim + off,
                                                       m, um, owr, owi, sr, si);
                        } else {
                            sr.store(chre + off, m, um);
                            si.store(chim + off, m, um);
                        }
                    });
            };
            if constexpr (InPlace) {
                if (a < ido) {
                    const std::size_t rem = ido - a;
                    if (kSplitCols || (2 * rem >= W && !((kPieceWidths<T> >> rem) & 1u))) {
                        tail_masked(a);
                    } else {
                        constexpr std::size_t W0 = sized_piece_width<T, W / 2>();
                        sized_cover<T, W0, false>(a, ido, [&](auto PWc, std::size_t aa) {
                            small_ido_piece<T, IP, PWc.value>(
                                ccre, ccim, chre, chim, ido, b, aa, obase, kstride, twre, twim);
                        });
                    }
                }
            } else {
                if constexpr (!kHalfSweep) {
                    if (ido >= W && (ido - a) * 2 >= W) { do_batch(ido - W); a = ido; }
                }
                if (a < ido) tail_masked(a);
            }
        }
    }
}

template<typename T, std::size_t IP>
ADM_ALWAYS_INLINE void dif_pass_impl(const T* ccre, const T* ccim,
                                     T* chre, T* chim,
                                     std::size_t l1, std::size_t ido,
                                     const T* twre, const T* twim,
                                     std::size_t esi, std::size_t eso) {
    dif_pass_body<T, IP, false, decltype(ccre), decltype(chre)>(
        ccre, ccim, chre, chim, l1, ido, twre, twim, esi, eso);
}

template<typename T, std::size_t IP, typename... A>
ADM_FLATTEN void dif_pass_ip_flat(A... a) { dif_pass_body<T, IP, true>(a...); }

template<typename T, std::size_t IP, typename... A>
ADM_FLATTEN void dif_pass_flat(A... a) { dif_pass_impl<T, IP>(a...); }

template<typename T, std::size_t IP>
void dif_pass(const T* ccre, const T* ccim,
              T* chre, T* chim,
              std::size_t l1, std::size_t ido,
              const T* twre, const T* twim, std::size_t esi, std::size_t eso) {
    if constexpr (dif_butterfly_wants_reload<IP>)
        dif_pass_impl<T, IP>(ccre, ccim, chre, chim, l1, ido, twre, twim, esi, eso);
    else
        dif_pass_flat<T, IP>(ccre, ccim, chre, chim, l1, ido, twre, twim, esi, eso);
}

template<typename T, std::size_t P>
ADM_NOINLINE void dif_pass_prime_chip(const T* ccre, const T* ccim,
                                      T* chre, T* chim,
                                      std::size_t l1, std::size_t ido,
                                      const T* twre, const T* twim,
                                      std::size_t esi, std::size_t eso) {
    using batch = xsimd::batch<T>;
    constexpr std::size_t W = batch::size;
    const std::size_t idi = ido * esi, idz = ido * eso;
    for (std::size_t b = 0; b < l1; ++b) {
        for (std::size_t aa = 0; aa < ido; aa += W) {
            const std::size_t rem = ido - aa;
            auto tile = [&](xsimd::batch_bool<T> m, auto full) ADM_LAMBDA_ALWAYS_INLINE {
                const auto um = xsimd::unaligned_mode{};
                batch xre[P], xim[P];
                for (unsigned j = 0; j < P; ++j) {
                    const T* xjr = ccre + (aa * esi + idi * (j + P * b));
                    const T* xji = ccim + (aa * esi + idi * (j + P * b));
                    if constexpr (full) {
                        xre[j] = batch::load_unaligned(xjr);
                        xim[j] = batch::load_unaligned(xji);
                    } else {
                        xre[j] = batch::load(xjr, m, um);
                        xim[j] = batch::load(xji, m, um);
                    }
                }
                batch yre[P], yim[P];
                rader_apply<P, T, batch>(xre, xim, 1, yre, yim);
                for (unsigned k = 0; k < P; ++k) {
                    const std::size_t off = aa * eso + idz * (b + l1 * k);
                    batch sr = yre[k], si = yim[k];
                    if (k > 0) {
                        const T* twr = twre + (std::size_t(k - 1u) * ido + aa);
                        const T* twi = twim + (std::size_t(k - 1u) * ido + aa);
                        if constexpr (full) {
                            const batch owr = batch::load_unaligned(twr);
                            const batch owi = batch::load_unaligned(twi);
                            tw_store_unaligned(chre + off, chim + off,
                                                          owr, owi, sr, si);
                        } else {
                            const batch owr = batch::load(twr, m, um);
                            const batch owi = batch::load(twi, m, um);
                            tw_store_masked(chre + off, chim + off, m, um,
                                                       owr, owi, sr, si);
                        }
                    } else {
                        if constexpr (full) {
                            sr.store_unaligned(chre + off);
                            si.store_unaligned(chim + off);
                        } else {
                            sr.store(chre + off, m, um);
                            si.store(chim + off, m, um);
                        }
                    }
                }
            };
            if (rem >= W) tile(xsimd::batch_bool<T>(true), std::bool_constant<true>{});
            else          tile(lane_prefix_mask<T>(rem), std::bool_constant<false>{});
        }
    }
}

// First pass over AOS-interleaved input, prime radix: dif_pass_prime_chip's Rader pipeline
// with deinterleaving loads and l1 == 1. Inverse swaps re/im on load (plane_refs<Forward>).
template<typename T, bool Forward, std::size_t P>
ADM_NOINLINE void dif_pass_first_prime(const T* ADM_RESTRICT src,
                                       T* chre, T* chim,
                                       std::size_t ido,
                                       const T* twre, const T* twim,
                                       std::size_t eso) {
    using batch = xsimd::batch<T>;
    constexpr std::size_t W = batch::size;
    const std::size_t idz = ido * eso;
    std::size_t a = 0;
    for (; a + W <= ido; a += W) {
        batch xre[P], xim[P];
        for (std::size_t j = 0; j < P; ++j) {
            batch xr, xi;
            auto [dr, di] = plane_refs<Forward>(xr, xi);
            aos_deinterleave<T>(src + 2u * (a + ido * j), dr, di);
            xre[j] = xr;
            xim[j] = xi;
        }
        batch yre[P], yim[P];
        rader_apply<P, T, batch>(xre, xim, 1, yre, yim);
        for (std::size_t k = 0; k < P; ++k) {
            const std::size_t off = a * eso + idz * k;
            if (k > 0) {
                const batch owr = batch::load_unaligned(twre + ((k - 1u) * ido + a));
                const batch owi = batch::load_unaligned(twim + ((k - 1u) * ido + a));
                tw_store_unaligned(chre + off, chim + off, owr, owi, yre[k], yim[k]);
            } else {
                yre[k].store_unaligned(chre + off);
                yim[k].store_unaligned(chim + off);
            }
        }
    }
    for (; a < ido; ++a) {
        T xr[P], xi[P];
        for (std::size_t j = 0; j < P; ++j) {
            auto [dr, di] = plane_refs<Forward>(xr[j], xi[j]);
            dr = src[2u * (a + ido * j)];
            di = src[2u * (a + ido * j) + 1u];
        }
        T yr[P], yi[P];
        rader_apply<P, T, T>(xr, xi, 1, yr, yi);
        for (std::size_t k = 0; k < P; ++k) {
            const std::size_t off = a * eso + idz * k;
            if (k > 0) {
                tw_store_scalar(chre[off], chim[off], twre[(k - 1u) * ido + a],
                                twim[(k - 1u) * ido + a], yr[k], yi[k]);
            } else {
                chre[off] = yr[k];
                chim[off] = yi[k];
            }
        }
    }
}

// TileBytes: one L1 tile, both planes. dif_build_tape picks it with fused_tile_bytes.
template<typename T, std::size_t P1, std::size_t P2, std::size_t TileBytes>
void dif_pass_fused2(const T* ccre, const T* ccim,
                     T* chre, T* chim,
                     std::size_t l1, std::size_t ido,
                     const T* ptw) {
    using batch = xsimd::batch<T>;
    constexpr std::size_t W  = batch::size;
    constexpr std::size_t WaMax = (TileBytes / (2 * P1 * P2 * sizeof(T)) / W) * W;
    static_assert(WaMax >= W, "fused2: L1 tile too small for this SIMD width");
    const std::size_t ido2 = ido / P2;
    const std::size_t l12  = l1 * P1;
    constexpr std::size_t stride1 = 2u * (P1 - 1u);
    const std::size_t tw2_off = ido * stride1;
    constexpr std::size_t stride2 = 2u * (P2 - 1u);

    alignas(xsimd::batch<T>::arch_type::alignment()) T lbre[P1 * P2 * WaMax];
    alignas(xsimd::batch<T>::arch_type::alignment()) T lbim[P1 * P2 * WaMax];

    for (std::size_t b = 0; b < l1; ++b) {
        for (std::size_t a0 = 0; a0 < ido2; a0 += WaMax) {
            const std::size_t Wa = ido2 - a0 < WaMax ? ido2 - a0 : WaMax;

            for (std::size_t j2 = 0; j2 < P2; ++j2) {
                const T* ptw1_cur = ptw + (a0 + j2 * ido2) * stride1;
                for (std::size_t t = 0; t < Wa; t += W) {
                    const std::size_t a = a0 + ido2 * j2 + t;
                    batch tr[P1], ti_arr[P1];
                    for (std::size_t j = 0; j < P1; ++j) {
                        tr[j]     = batch::load_unaligned(ccre + (a + ido * (j + P1 * b)));
                        ti_arr[j] = batch::load_unaligned(ccim + (a + ido * (j + P1 * b)));
                    }
                    dif_butterfly<T, P1>(tr, ti_arr, [&](const auto k, batch sr, batch si) {
                        T* lr = lbre + ((k * P2 + j2) * WaMax + t);
                        T* li = lbim + ((k * P2 + j2) * WaMax + t);
                        if constexpr (k > 0u) {
                            const batch owr = batch::load_unaligned(ptw1_cur + (k - 1u) * 2u * W);
                            const batch owi = batch::load_unaligned(ptw1_cur + (k - 1u) * 2u * W + W);
                            tw_store_aligned(lr, li, owr, owi, sr, si);
                        } else {
                            sr.store_aligned(lr);
                            si.store_aligned(li);
                        }
                    });
                    ptw1_cur += stride1 * W;
                }
            }

            const T* ptw2_start = ptw + tw2_off + a0 * stride2;
            for (std::size_t k = 0; k < P1; ++k) {
                const std::size_t bp = b + l1 * k;
                const T* ptw2_cur = ptw2_start;
                for (std::size_t t = 0; t < Wa; t += W) {
                    const std::size_t a2 = a0 + t;
                    batch tr[P2], ti_arr[P2];
                    for (std::size_t j2 = 0; j2 < P2; ++j2) {
                        tr[j2]     = batch::load_aligned(lbre + ((k * P2 + j2) * WaMax + t));
                        ti_arr[j2] = batch::load_aligned(lbim + ((k * P2 + j2) * WaMax + t));
                    }
                    dif_butterfly<T, P2>(tr, ti_arr, [&](const auto k2, batch sr, batch si) {
                        if constexpr (k2 > 0u) {
                            const batch owr = batch::load_unaligned(ptw2_cur + (k2 - 1u) * 2u * W);
                            const batch owi = batch::load_unaligned(ptw2_cur + (k2 - 1u) * 2u * W + W);
                            tw_store_unaligned(chre + (a2 + ido2 * (bp + l12 * k2)),
                                                          chim + (a2 + ido2 * (bp + l12 * k2)),
                                                          owr, owi, sr, si);
                        } else {
                            sr.store_unaligned(chre + (a2 + ido2 * (bp + l12 * k2)));
                            si.store_unaligned(chim + (a2 + ido2 * (bp + l12 * k2)));
                        }
                    });
                    ptw2_cur += stride2 * W;
                }
            }
        }
    }
}

// TileBytes: one L1 tile per stage, both planes; tile1 and tile2 each hold TileBytes.
template<typename T, std::size_t P1, std::size_t P2, std::size_t P3, std::size_t TileBytes>
void dif_pass_fused3(const T* ccre, const T* ccim,
                     T* chre, T* chim,
                     std::size_t l1, std::size_t ido,
                     const T* tw1re, const T* tw1im,
                     const T* tw2re, const T* tw2im,
                     const T* tw3re, const T* tw3im) {
    using batch = xsimd::batch<T>;
    constexpr std::size_t W  = batch::size;
    constexpr std::size_t WaMax = (TileBytes / (2 * P1 * P2 * P3 * sizeof(T)) / W) * W;
    static_assert(WaMax >= W,
                  "fused3: WaMax must be >= W (tile too small for target)");

    const std::size_t ido2 = ido / P2;
    const std::size_t ido3 = ido / (P2 * P3);
    const std::size_t l12  = l1 * P1;
    const std::size_t l123 = l1 * P1 * P2;

    alignas(xsimd::batch<T>::arch_type::alignment()) T tile1re[P1 * P2 * P3 * WaMax];
    alignas(xsimd::batch<T>::arch_type::alignment()) T tile1im[P1 * P2 * P3 * WaMax];
    alignas(xsimd::batch<T>::arch_type::alignment()) T tile2re[P1 * P2 * P3 * WaMax];
    alignas(xsimd::batch<T>::arch_type::alignment()) T tile2im[P1 * P2 * P3 * WaMax];

    for (std::size_t b = 0; b < l1; ++b) {
        for (std::size_t a0 = 0; a0 < ido3; a0 += WaMax) {
            const std::size_t Wa = ido3 - a0 < WaMax ? ido3 - a0 : WaMax;

            for (std::size_t j2 = 0; j2 < P2; ++j2) {
                for (std::size_t j3 = 0; j3 < P3; ++j3) {
                    for (std::size_t t = 0; t < Wa; t += W) {
                        const std::size_t a = a0 + ido3 * (j3 + P3 * j2) + t;
                        batch tr[P1], ti_arr[P1];
                        for (std::size_t j = 0; j < P1; ++j) {
                            tr[j]     = batch::load_unaligned(ccre + (a + ido * (j + P1 * b)));
                            ti_arr[j] = batch::load_unaligned(ccim + (a + ido * (j + P1 * b)));
                        }
                        dif_butterfly<T, P1>(tr, ti_arr, [&](auto Kc, batch sr, batch si) {
                            T* lr = tile1re + ((Kc * P2 * P3 + j2 * P3 + j3) * WaMax + t);
                            T* li = tile1im + ((Kc * P2 * P3 + j2 * P3 + j3) * WaMax + t);
                            if constexpr (Kc > 0u) {
                                const batch owr = batch::load_unaligned(tw1re + ((Kc - 1u) * ido + a));
                                const batch owi = batch::load_unaligned(tw1im + ((Kc - 1u) * ido + a));
                                tw_store_aligned(lr, li, owr, owi, sr, si);
                            } else {
                                sr.store_aligned(lr);
                                si.store_aligned(li);
                            }
                        });
                    }
                }
            }

            for (std::size_t k1 = 0; k1 < P1; ++k1) {
                for (std::size_t j3 = 0; j3 < P3; ++j3) {
                    for (std::size_t t = 0; t < Wa; t += W) {
                        const std::size_t a1 = a0 + ido3 * j3 + t;
                        batch tr[P2], ti_arr[P2];
                        for (std::size_t j2 = 0; j2 < P2; ++j2) {
                            tr[j2]     = batch::load_aligned(tile1re + ((k1 * P2 * P3 + j2 * P3 + j3) * WaMax + t));
                            ti_arr[j2] = batch::load_aligned(tile1im + ((k1 * P2 * P3 + j2 * P3 + j3) * WaMax + t));
                        }
                        dif_butterfly<T, P2>(tr, ti_arr, [&](auto Kc, batch sr, batch si) {
                            T* lr = tile2re + ((k1 * P2 * P3 + Kc * P3 + j3) * WaMax + t);
                            T* li = tile2im + ((k1 * P2 * P3 + Kc * P3 + j3) * WaMax + t);
                            if constexpr (Kc > 0u) {
                                const batch owr = batch::load_unaligned(tw2re + ((Kc - 1u) * ido2 + a1));
                                const batch owi = batch::load_unaligned(tw2im + ((Kc - 1u) * ido2 + a1));
                                tw_store_aligned(lr, li, owr, owi, sr, si);
                            } else {
                                sr.store_aligned(lr);
                                si.store_aligned(li);
                            }
                        });
                    }
                }
            }

            for (std::size_t k1 = 0; k1 < P1; ++k1) {
                for (std::size_t k2 = 0; k2 < P2; ++k2) {
                    const std::size_t bp2 = b + l1 * k1 + l12 * k2;
                    for (std::size_t t = 0; t < Wa; t += W) {
                        const std::size_t a3 = a0 + t;
                        batch tr[P3], ti_arr[P3];
                        for (std::size_t j3 = 0; j3 < P3; ++j3) {
                            tr[j3]     = batch::load_aligned(tile2re + ((k1 * P2 * P3 + k2 * P3 + j3) * WaMax + t));
                            ti_arr[j3] = batch::load_aligned(tile2im + ((k1 * P2 * P3 + k2 * P3 + j3) * WaMax + t));
                        }
                        dif_butterfly<T, P3>(tr, ti_arr, [&](auto Kc, batch sr, batch si) {
                            if constexpr (Kc > 0u) {
                                const batch owr = batch::load_unaligned(tw3re + ((Kc - 1u) * ido3 + a3));
                                const batch owi = batch::load_unaligned(tw3im + ((Kc - 1u) * ido3 + a3));
                                tw_store_unaligned(
                                    chre + (a3 + ido3 * (bp2 + l123 * Kc)),
                                    chim + (a3 + ido3 * (bp2 + l123 * Kc)),
                                    owr, owi, sr, si);
                            } else {
                                sr.store_unaligned(chre + (a3 + ido3 * (bp2 + l123 * Kc)));
                                si.store_unaligned(chim + (a3 + ido3 * (bp2 + l123 * Kc)));
                            }
                        });
                    }
                }
            }
        }
    }
}

// `pow2_dif_butterfly` (butterfly.hpp:249) keeps the inputs live through the two half groups.
// The live set is 4 x IP plus the twiddle pair and the emit pair.
// The Gentleman-Sande recursion `dif_last_sub_dft` keeps 2 x IP plus one pair.
// `dif_pass_first_gs` uses the recursion when the radix IP is a power of two.
// The count 4 x IP + 4 is more than `poet::vector_register_count()`, the tier count.
template<std::size_t IP>
[[nodiscard]] ADM_CONSTEVAL bool dif_pass_first_gs() {
    return detail::has_single_bit(IP) && 4u * IP + 4u > poet::vector_register_count();
}

template<typename T, std::size_t N, typename V, typename Emit>
ADM_ALWAYS_INLINE void dif_last_sub_dft(V (&xr)[N], V (&xi)[N], Emit&& emit);

template<typename T, bool Forward, std::size_t IP, bool Split = false, std::size_t L1 = 0>
void dif_pass_first_impl(const std::complex<T>* data,
                    T* chre, T* chim,
                    std::size_t l1, std::size_t ido,
                    const T* twre, const T* twim,
                    std::size_t eso, std::size_t blk = 0) {
    using batch_t = xsimd::batch<T>;
    constexpr std::size_t W = batch_t::size;
    // L1 == 1 is the only value the engine passes. Then b == 0, the input row j sits at ido*j,
    // the twiddle row k at ido*(k-1) and the output row k at eso*ido*k, so ONE array of IP
    // hoisted ido multiples addresses all three families off three base pointers.
    if constexpr (L1 == 1u && !Split) {
        const T* const src = reinterpret_cast<const T*>(data);
        std::size_t roff[IP];
        poet::static_for<0, IP>([&](const auto j) ADM_LAMBDA_ALWAYS_INLINE { roff[j] = j * ido; });
        auto one = [&](std::size_t aa) ADM_LAMBDA_ALWAYS_INLINE {
            auto emit_tw = [&](const auto k, batch_t sr, batch_t si) ADM_LAMBDA_ALWAYS_INLINE {
                const std::size_t o = (aa + roff[k]) * eso;
                if constexpr (k > 0u) {
                    const std::size_t t = roff[k - 1u] + aa;
                    const batch_t owr = batch_t::load_unaligned(twre + t);
                    const batch_t owi = batch_t::load_unaligned(twim + t);
                    (owr * sr - owi * si).store_unaligned(chre + o);
                    (owr * si + owi * sr).store_unaligned(chim + o);
                } else {
                    sr.store_unaligned(chre + o);
                    si.store_unaligned(chim + o);
                }
            };
            if constexpr (dif_staged_radix<IP>) {
                auto load_in = [&](const auto j, batch_t& lr, batch_t& li)
                                   ADM_LAMBDA_ALWAYS_INLINE {
                    auto [dr, di] = plane_refs<Forward>(lr, li);
                    aos_deinterleave<T>(src + 2u * (aa + roff[j]), dr, di);
                };
                staged_dif_butterfly<T, IP, batch_t>(load_in, emit_tw);
            } else {
                batch_t btr[IP], bti[IP];
                poet::static_for<0, IP>([&](const auto j) ADM_LAMBDA_ALWAYS_INLINE {
                    auto [dr, di] = plane_refs<Forward>(btr[j], bti[j]);
                    aos_deinterleave<T>(src + 2u * (aa + roff[j]), dr, di);
                });
                if constexpr (dif_pass_first_gs<IP>())
                    dif_last_sub_dft<T, IP>(btr, bti, emit_tw);
                else
                    dif_butterfly<T, IP>(btr, bti, emit_tw);
            }
        };
        std::size_t a = 0;
        for (; a + W <= ido; a += W) one(a);
        if (ido >= W && (ido - a) * 2 >= W) { one(ido - W); a = ido; }
        for (; a < ido; ++a) {
            T tr[IP], ti[IP];
            poet::static_for<0, IP>([&](const auto j) ADM_LAMBDA_ALWAYS_INLINE {
                const auto& c = data[a + roff[j]];
                auto [dr, di] = plane_refs<Forward>(tr[j], ti[j]);
                dr = c.real();
                di = c.imag();
            });
            dif_butterfly<T, IP>(tr, ti, [&](const auto k, T sr, T si) {
                const std::size_t o = (a + roff[k]) * eso;
                if constexpr (k > 0u) {
                    T owr = T(1), owi = T(0);
                    if (ido > 1) {
                        owr = twre[roff[k - 1u] + a];
                        owi = twim[roff[k - 1u] + a];
                    }
                    chre[o] = owr * sr - owi * si;
                    chim[o] = owr * si + owi * sr;
                } else {
                    chre[o] = sr;
                    chim[o] = si;
                }
            });
        }
        return;
    }
    const std::size_t idz = ido * eso;
    std::size_t bsh = 0, nb = 0;
    const T* are = nullptr;
    const T* aim = nullptr;
    if constexpr (Split) {
        bsh = static_cast<std::size_t>(detail::countr_zero(blk));
        nb = (ido + blk - 1) >> bsh;
        are = twre + (IP - 1) * blk;
        aim = twim + (IP - 1) * blk;
    }

    // Two columns per iteration share one set of output stream pointers, and the outputs
    // cannot alias the input or the twiddle table, so the twiddle loads may cross the stores.
    T* const ore = chre;
    T* const oim = chim;
    for (std::size_t b = 0; b < l1; ++b) {
        constexpr std::size_t U = dif_pass_unroll<IP>();
        auto do_batch = [&](std::size_t aa) ADM_LAMBDA_ALWAYS_INLINE {
            const std::size_t a0 = Split ? (aa & (blk - 1u)) : aa;
            const std::size_t a1 = Split ? (aa >> bsh) : 0u;
            auto emit_tw = [&](const auto k, batch_t sr, batch_t si) {
                if constexpr (k > 0u) {
                    batch_t owr, owi;
                    if constexpr (Split) {
                        const batch_t cr = batch_t::load_unaligned(twre + ((k - 1u) * blk + a0));
                        const batch_t ci = batch_t::load_unaligned(twim + ((k - 1u) * blk + a0));
                        const T ar = are[(k - 1u) * nb + a1], ai = aim[(k - 1u) * nb + a1];
                        owr = ar * cr - ai * ci;
                        owi = ar * ci + ai * cr;
                    } else {
                        owr = batch_t::load_unaligned(twre + ((k - 1u) * ido + aa));
                        owi = batch_t::load_unaligned(twim + ((k - 1u) * ido + aa));
                    }
                    (owr * sr - owi * si)
                        .store_unaligned(ore + (aa * eso + idz * (b + l1 * k)));
                    (owr * si + owi * sr)
                        .store_unaligned(oim + (aa * eso + idz * (b + l1 * k)));
                } else {
                    sr.store_unaligned(ore + (aa * eso + idz * (b + l1 * k)));
                    si.store_unaligned(oim + (aa * eso + idz * (b + l1 * k)));
                }
            };
            if constexpr (dif_staged_radix<IP>) {
                auto load_in = [&](const auto j, batch_t& lr, batch_t& li)
                                   ADM_LAMBDA_ALWAYS_INLINE {
                    const T* src = reinterpret_cast<const T*>(data + aa + ido * (j + IP * b));
                    auto [dr, di] = plane_refs<Forward>(lr, li);
                    aos_deinterleave<T>(src, dr, di);
                };
                staged_dif_butterfly<T, IP, batch_t>(load_in, emit_tw);
            } else {
                batch_t btr[IP], bti[IP];
                for (std::size_t j = 0; j < IP; ++j) {
                    const T* src = reinterpret_cast<const T*>(data + aa + ido * (j + IP * b));
                    auto [dr, di] = plane_refs<Forward>(btr[j], bti[j]);
                    aos_deinterleave<T>(src, dr, di);
                }
                if constexpr (dif_pass_first_gs<IP>())
                    dif_last_sub_dft<T, IP>(btr, bti, emit_tw);
                else
                    dif_butterfly<T, IP>(btr, bti, emit_tw);
            }
        };
        std::size_t a = 0;
        if constexpr (U > 1) {
            for (; a + U * W <= ido; a += U * W) {
                poet::static_for<0, U>([&](auto UU) {
                    do_batch(a + UU * W);
                });
            }
        }
        for (; a + W <= ido; a += W) do_batch(a);
        if (!Split && ido >= W && (ido - a) * 2 >= W) { do_batch(ido - W); a = ido; }
        for (; a < ido; ++a) {
            T tr[IP], ti[IP];
            for (std::size_t j = 0; j < IP; ++j) {
                const auto& c = data[a + ido * (j + IP * b)];
                auto [dr, di] = plane_refs<Forward>(tr[j], ti[j]);
                dr = c.real();
                di = c.imag();
            }
            dif_butterfly<T, IP>(tr, ti, [&](const auto k, T sr, T si) {
                if constexpr (k > 0u) {
                    T owr = T(1), owi = T(0);
                    if constexpr (Split) {
                        const T cr = twre[(k - 1u) * blk + (a & (blk - 1u))];
                        const T ci = twim[(k - 1u) * blk + (a & (blk - 1u))];
                        const T ar = are[(k - 1u) * nb + (a >> bsh)];
                        const T ai = aim[(k - 1u) * nb + (a >> bsh)];
                        owr = ar * cr - ai * ci;
                        owi = ar * ci + ai * cr;
                    } else if (ido > 1) {
                        owr = twre[(k - 1u) * ido + a];
                        owi = twim[(k - 1u) * ido + a];
                    }
                    chre[a * eso + idz * (b + l1 * k)] = owr * sr - owi * si;
                    chim[a * eso + idz * (b + l1 * k)] = owr * si + owi * sr;
                } else {
                    chre[a * eso + idz * (b + l1 * k)] = sr;
                    chim[a * eso + idz * (b + l1 * k)] = si;
                }
            });
        }
    }
}

template<typename T, bool Forward, std::size_t IP, bool Split, std::size_t L1, typename... A>
ADM_FLATTEN void dif_pass_first_flat(A... a) {
    dif_pass_first_impl<T, Forward, IP, Split, L1>(a...);
}

template<typename T, bool Forward, std::size_t IP, std::size_t L1 = 0>
void dif_pass_first(const std::complex<T>* data,
                    T* chre, T* chim,
                    std::size_t l1, std::size_t ido,
                    const T* twre, const T* twim,
                    std::size_t eso, std::size_t blk) {
    const auto run = [&](auto split) {
        if constexpr (dif_butterfly_wants_reload<IP>)
            dif_pass_first_impl<T, Forward, IP, split, L1>(data, chre, chim, l1, ido, twre,
                                                           twim, eso, blk);
        else
            dif_pass_first_flat<T, Forward, IP, split, L1>(data, chre, chim, l1, ido, twre,
                                                           twim, eso, blk);
    };
    if (blk != 0) run(std::bool_constant<true>{});
    else run(std::bool_constant<false>{});
}

template<std::size_t... Is>
constexpr auto dif_tail_seq_shift(std::index_sequence<Is...>) -> std::index_sequence<(Is + 1)...>;
template<std::size_t W>
using dif_last_tail_seq = decltype(dif_tail_seq_shift(std::make_index_sequence<W - 1>{}));

template<typename T, std::size_t IP>
struct dif_last_batch {
    static constexpr std::size_t Wn = xsimd::batch<T>::size;
    static constexpr std::size_t Wfit = detail::bit_ceil(IP);
    using sized_t = xsimd::make_sized_batch_t<T, std::min(Wfit, Wn)>;
    using type = std::conditional_t<std::is_void_v<sized_t>, xsimd::batch<T>, sized_t>;
};

// Lane-axis stage twiddle w_IP^(R*lane) for the W4 row_split form.
// stage twiddle varies per lane. apply_stage_twiddle cannot serve that.
template<typename T, std::size_t IP, std::size_t R, std::size_t W, bool Imag>
[[nodiscard]] ADM_CONSTEVAL std::array<T, W> lane_stage_twiddle() {
    std::array<T, W> a{};
    for (std::size_t lane = 0; lane < W; ++lane) {
        const auto sc = ct_sincos_turns<ct_real_t<T>>(true, R * lane, IP);
        a[lane] = static_cast<T>(Imag ? sc.s : sc.c);
    }
    return a;
}

// Whole row is the identity root in the shared stage-twiddle dialect: R*lane ≡ 0 for every
// lane, which over the emitted range R < IP is exactly R == 0.
template<std::size_t IP, std::size_t R, std::size_t W>
[[nodiscard]] constexpr bool lane_row_is_one() {
    for (std::size_t lane = 0; lane < W; ++lane)
        if (ct_root_form(R * lane, IP, true) != root_form::one) return false;
    return true;
}

// The last pass multiplies by its scale only in the Scaled instance: dif_pass_last runs the
// other instance when the caller's scale is exactly 1, where v * 1 == v keeps the same bits.
template <bool Scaled, typename V>
[[nodiscard]] ADM_ALWAYS_INLINE V last_scaled(V v, V sv) {
    if constexpr (Scaled)
        return v * sv;
    else
        return v;
}

// One stage-A output row of the last pass: R == 0 carries no twiddle, so its scale multiply
// applies directly; every other row takes the scale prescaled into its twiddle pair, which
// removes one multiply per output point of the pass.
template <typename T, bool Scaled, std::size_t IP, std::size_t R, typename V>
[[nodiscard]] ADM_ALWAYS_INLINE std::pair<V, V> lane_stage_apply(V yr, V yi, V sv) {
    if constexpr (lane_row_is_one<IP, R, V::size>()) {
        return {last_scaled<Scaled>(yr, sv), last_scaled<Scaled>(yi, sv)};
    } else {
        alignas(V::arch_type::alignment()) static constexpr auto twr =
            lane_stage_twiddle<T, IP, R, V::size, false>();
        alignas(V::arch_type::alignment()) static constexpr auto twi =
            lane_stage_twiddle<T, IP, R, V::size, true>();
        const V wr = last_scaled<Scaled>(V::load_aligned(twr.data()), sv);
        const V wi = last_scaled<Scaled>(V::load_aligned(twi.data()), sv);
        return {piece_fnma(wi, yi, wr * yr), piece_fma(wr, yi, wi * yr)};
    }
}

// In-place Gentleman-Sande recursion: each butterfly writes its output pair into the input
// slots it frees and the halves recurse through pointers, so the live set is the 2 x N run
// plus one working pair. pow2_dif_butterfly instead holds its inputs through both half
// groups (about 4 x N live), which spills at N >= 8.
template<typename T, std::size_t N, typename V, typename Emit>
ADM_ALWAYS_INLINE void dif_last_sub_dft_run(V* xr, V* xi, Emit&& emit) {
    if constexpr (N == 2) {
        const V ur = xr[0] + xr[1];
        const V ui = xi[0] + xi[1];
        const V vr = xr[0] - xr[1];
        const V vi = xi[0] - xi[1];
        emit(IC<0>{}, ur, ui);
        emit(IC<1>{}, vr, vi);
    } else {
        static_assert(detail::has_single_bit(N), "dif_last_sub_dft_run: N must be a power of two");
        constexpr std::size_t H = N / 2;
        poet::static_for<0, H>([&](const auto n) {
            const V ur = xr[n] + xr[n + H];
            const V ui = xi[n] + xi[n + H];
            const auto [vr, vi] =
                apply_stage_twiddle<T, N, std::size_t(n)>(xr[n] - xr[n + H], xi[n] - xi[n + H]);
            xr[n] = ur;
            xi[n] = ui;
            xr[n + H] = vr;
            xi[n + H] = vi;
        });
        dif_last_sub_dft_run<T, H>(xr, xi, [&](const auto k, V yr, V yi) {
            emit(IC<2 * k>{}, yr, yi);
        });
        dif_last_sub_dft_run<T, H>(xr + H, xi + H, [&](const auto k, V yr, V yi) {
            emit(IC<2 * k + 1>{}, yr, yi);
        });
    }
}

template<typename T, std::size_t N, typename V, typename Emit>
ADM_ALWAYS_INLINE void dif_last_sub_dft(V (&xr)[N], V (&xi)[N], Emit&& emit) {
    if constexpr (detail::has_single_bit(N)) {
        dif_last_sub_dft_run<T, N>(xr, xi, std::forward<Emit>(emit));
    } else {
        radix_sym_dft<T, N>(xr, xi, std::forward<Emit>(emit));
    }
}

// Factor pick for the staged terminal radix: balanced N1 x N2 with N2 the smaller factor,
// chosen so each stage's live set (about 3 x N plus the emit pair) fits the register file.
template<std::size_t IP>
[[nodiscard]] ADM_CONSTEVAL std::pair<std::size_t, std::size_t> dif_last_split() {
    constexpr std::size_t vrc = poet::vector_register_count();
    std::size_t n1b = 0;
    std::size_t n2b = 0;
    for (std::size_t n2 = 2; n2 * n2 <= IP; ++n2) {
        if (IP % n2 != 0) continue;
        const std::size_t n1 = IP / n2;
        if (3u * n1 + 6u > vrc) continue;
        if (n1b == 0 || n1 < n1b) {
            n1b = n1;
            n2b = n2;
        }
    }
    return {n1b, n2b};
}

// Packed-complex Rows-aware tail leaf: one register per tile column carries the Rows live
// rows as AoS re/im pairs (2 * Rows lanes), so the fill shuffles no zero row, the staged
// grid stays in registers, and the packed lanes are exactly the Rows complex values the
// emit stores at data + b + l1 * k. Rows is a plan fact (it is l1). The leaf takes the
// square terminal splits. At an odd split the symmetric DFT keeps the radix_sym_dft value
// form at 2 fma per (m, k) pair (the SoA plane form pays 4). At a power-of-two split the
// planar tile would transpose and transform W - Rows zero rows.
template <typename T, std::size_t IP, std::size_t Rows, bool Chiplet>
inline constexpr bool dif_last_packed = [] {
    constexpr auto s = dif_last_split<IP>();
    return !std::is_void_v<xsimd::make_sized_batch_t<T, 2 * Rows>> &&
           Rows < dif_last_batch<T, IP>::type::size && !Chiplet && s.first != 0 &&
           s.first == s.second;
}();

template <typename T, bool Forward, std::size_t IP, std::size_t Rows, bool Chiplet = false,
          bool Scaled = true>
ADM_ALWAYS_INLINE ADM_FLATTEN void
dif_pass_last_block(const T* ccre, const T* ccim, std::complex<T>* data, std::size_t l1,
                    std::size_t b, [[maybe_unused]] T scale_val, const std::uint32_t* rowperm) {
    using batch_t = typename dif_last_batch<T, IP>::type;
    constexpr std::size_t W = batch_t::size;
    const auto row = [&](std::size_t i) ADM_LAMBDA_ALWAYS_INLINE -> std::size_t {
        return rowperm ? std::size_t(rowperm[i]) : i;
    };
    {
        // W4 `row_split`: kept verbatim wherever the W4 `route` took it. The `staged`
        // split below does not replace it. There it measures parity or worse. `Stage B`
        // runs the in-place Gentleman-Sande `dif_last_sub_dft`. So its live set is 2 x W
        // plus one working pair. The `butterfly` that keeps its inputs through the two
        // half groups holds about 4 x W and spills at W >= 8. The counts come from the
        // radix and the tier (`poet::vector_register_count()`).
        constexpr bool row_split_path =
            dif_row_split_bytes(IP, W, sizeof(T), poet::vector_register_count()) != 0 && Rows == W;
        if constexpr (row_split_path) {
            constexpr std::size_t G = IP / W;
            alignas(batch_t::arch_type::alignment()) T stg_re[G * W * W];
            alignas(batch_t::arch_type::alignment()) T stg_im[G * W * W];
            static_assert(sizeof(stg_re) + sizeof(stg_im) ==
                          dif_row_split_bytes(IP, W, sizeof(T), poet::vector_register_count()));
            static_assert(W == xsimd::batch<T>::size); // the lane count dif_first_blocked counts
            const batch_t sv(scale_val);
            const auto stage = [&](std::size_t bb, std::size_t r) ADM_LAMBDA_ALWAYS_INLINE {
                batch_t rr[G], ri[G];
                poet::static_for<0, G>([&](const auto t) {
                    rr[t] = batch_t::load_unaligned(ccre + (IP * r + t * W));
                    ri[t] = batch_t::load_unaligned(ccim + (IP * r + t * W));
                });
                // Stage A: one radix-G over the vector index, then the lane twiddle with the
                // pass scale folded in.
                sub_dft<T, G, batch_t>(
                    rr, ri, [&](const auto p, batch_t yr, batch_t yi) ADM_LAMBDA_ALWAYS_INLINE {
                        const auto [fr, fi] =
                            lane_stage_apply<T, Scaled, IP, p, batch_t>(yr, yi, sv);
                        fr.store_aligned(stg_re + (p * W + bb) * W);
                        fi.store_aligned(stg_im + (p * W + bb) * W);
                    });
            };
            if (rowperm)
                for (std::size_t bb = 0; bb < W; ++bb) stage(bb, std::size_t(rowperm[b + bb]));
            else
                for (std::size_t bb = 0; bb < W; ++bb) stage(bb, b + bb);
            poet::static_for<0, G>([&](const auto p) {
                // Stage A emits r in natural order, so stage B needs no bit-reversal offset.
                constexpr std::size_t K0 = std::size_t(p);
                batch_t tr2[W], ti2[W];
                for (std::size_t s = 0; s < W; ++s) {
                    tr2[s] = batch_t::load_aligned(stg_re + (p * W + s) * W);
                    ti2[s] = batch_t::load_aligned(stg_im + (p * W + s) * W);
                }
                xsimd::transpose(tr2, tr2 + W);
                xsimd::transpose(ti2, ti2 + W);
                dif_last_sub_dft<T, W, batch_t>(
                    tr2, ti2, [&](const auto k, batch_t yr, batch_t yi) {
                        T* dst = reinterpret_cast<T*>(data + b + l1 * (k * G + K0));
                        const auto [xr, xi] = plane_vals<Forward>(yr, yi);
                        aos_interleave<T>(dst, xr, xi);
                    });
            });
            return;
        }
        // Packed-complex leaf for the live rows: Rows < W carries at most one W-row tile
        // with Rows live lanes, so the planar form shuffles W - Rows zero rows and holds
        // 2 x IP vectors against the register file. The pair form holds one register per
        // column and the grid round trip fits registers. Rows is a plan fact (it is l1).
        {
            constexpr auto psplit = dif_last_split<IP>();
            using pk_t = xsimd::make_sized_batch_t<T, 2 * Rows>;
            if constexpr (dif_last_packed<T, IP, Rows, Chiplet>) {
                constexpr std::size_t N = psplit.first;
                constexpr std::size_t P = pk_t::size;
                pk_t bt[IP];
                poet::static_for<0, (IP + P - 1) / P>([&](const auto ch) {
                    constexpr std::size_t c0 = std::size_t(ch) * P;
                    constexpr std::size_t rem = IP - c0;
                    pk_t src[2 * Rows];
                    poet::static_for<0, Rows>([&](const auto rr) {
                        const std::size_t ro = IP * row(b + std::size_t(rr));
                        if constexpr (c0 + P <= IP) {
                            src[2 * std::size_t(rr)] = pk_t::load_unaligned(ccre + ro + c0);
                            src[2 * std::size_t(rr) + 1] = pk_t::load_unaligned(ccim + ro + c0);
                        } else {
                            using arch = typename pk_t::arch_type;
                            const auto m = xsimd::make_batch_bool_constant<T, lane_lt<rem>, arch>();
                            src[2 * std::size_t(rr)] =
                                pk_t::load(ccre + ro + c0, m, xsimd::unaligned_mode{});
                            src[2 * std::size_t(rr) + 1] =
                                pk_t::load(ccim + ro + c0, m, xsimd::unaligned_mode{});
                        }
                    });
                    xsimd::transpose(src, src + P);
                    poet::static_for<0, P>([&](const auto jj) {
                        if constexpr (c0 + std::size_t(jj) < IP) bt[c0 + std::size_t(jj)] = src[jj];
                    });
                });
                alignas(pk_t::arch_type::alignment()) T grid[IP * P];
                const pk_t sv(scale_val);
                // Stage A: one sub-DFT per strided column group, then the stage
                // twiddle into the grid; stage B runs the transposed groups and emits each
                // output the moment it is final. Same indices as the planar staged form.
                poet::static_for<0, N>([&](const auto n) {
                    // MSVC 19.44 cannot fold the captured n in the inner lambda (P2280, C2131).
                    [[maybe_unused]] constexpr std::size_t n0 = n;
                    pk_t x[N];
                    poet::static_for<0, N>([&](const auto m) {
                        x[std::size_t(m)] = bt[std::size_t(n) + N * std::size_t(m)];
                    });
                    granule_sub_dft<T, N, pk_t, true>(x, x);
                    poet::static_for<0, N>([&](const auto k) {
                        constexpr std::size_t e = (std::size_t(k) * n0) % IP;
                        granule_stage_twiddle<T, IP, e, pk_t, true>(x[std::size_t(k)])
                            .store_aligned(grid + (std::size_t(k) * N + std::size_t(n)) * P);
                    });
                });
                poet::static_for<0, N>([&](const auto r) {
                    pk_t x[N];
                    poet::static_for<0, N>([&](const auto n) {
                        x[std::size_t(n)] =
                            pk_t::load_aligned(grid + (std::size_t(r) * N + std::size_t(n)) * P);
                    });
                    granule_sub_dft<T, N, pk_t, true>(x, x);
                    poet::static_for<0, N>([&](const auto k2) {
                        pk_t o = last_scaled<Scaled>(x[std::size_t(k2)], sv);
                        if constexpr (!Forward)
                            o = granule_swp(o);
                        o.store_unaligned(reinterpret_cast<T*>(
                            data + b + l1 * (std::size_t(r) + N * std::size_t(k2))));
                    });
                });
                return;
            }
        }
        // Staged Gentleman-Sande split of the terminal radix: stage A runs
        // dif_last_sub_dft<N1> per strided column group and writes the twiddle grid,
        // stage B runs dif_last_sub_dft<N2> per grid row and emits each output pair the
        // moment it is final, so no out_re/out_im arrays are live. The fill is the shared
        // load_tile below (contiguous loads plus transpose): a gather fill halves the
        // stack ops but the vgather cost is higher than the stack ops it removes. Only a
        // square split (N1 == N2) takes this path; every other pair keeps the W4 form.
        constexpr auto split = dif_last_split<IP>();
        batch_t btr[IP], bti[IP];
        if constexpr (IP >= W) {
            auto load_tile = [&](const auto off) ADM_LAMBDA_ALWAYS_INLINE {
                batch_t rr[W], ri[W];
                poet::static_for<0, W>([&](const auto bb) {
                    if constexpr (detail::cmp_less(bb.value, Rows)) {
                        rr[bb] = batch_t::load_unaligned(ccre + (IP * row(b + bb) + off));
                        ri[bb] =
                            batch_t::load_unaligned(ccim + (IP * row(b + bb) + off));
                    } else {
                        rr[bb] = batch_t(T(0));
                        ri[bb] = batch_t(T(0));
                    }
                });
                xsimd::transpose(rr, rr + W);
                xsimd::transpose(ri, ri + W);
                poet::static_for<0, W>([&](const auto a) {
                    if constexpr (IC<off>{} + a < IP) {
                        btr[IC<off>{} + a] = rr[a];
                        bti[IC<off>{} + a] = ri[a];
                    }
                });
            };
            poet::static_for<0, IP / W>([&](auto Tc) {
                load_tile(IC<Tc * W>{});
            });
            if constexpr (IP % W != 0)
                load_tile(IC<IP - W>{});
        } else {
            using arch = typename batch_t::arch_type;
            constexpr auto mask = xsimd::make_batch_bool_constant<T, lane_lt<IP>, arch>();
            batch_t rr[W], ri[W];
            poet::static_for<0, W>([&](const auto bb) {
                if constexpr (detail::cmp_less(bb.value, Rows)) {
                    rr[bb] = batch_t::load(ccre + IP * row(b + bb), mask,
                                           xsimd::unaligned_mode{});
                    ri[bb] = batch_t::load(ccim + IP * row(b + bb), mask,
                                           xsimd::unaligned_mode{});
                } else {
                    rr[bb] = batch_t(T(0));
                    ri[bb] = batch_t(T(0));
                }
            });
            xsimd::transpose(rr, rr + W);
            xsimd::transpose(ri, ri + W);
            for (std::size_t j = 0; j < IP; ++j) { btr[j] = rr[j]; bti[j] = ri[j]; }
        }
        if constexpr (!Chiplet && split.first != 0 && split.first == split.second) {
            constexpr std::size_t N1 = split.first;
            constexpr std::size_t N2 = split.second;
            alignas(batch_t::arch_type::alignment()) T ar[IP * W];
            alignas(batch_t::arch_type::alignment()) T ai[IP * W];
            const batch_t sv(scale_val);
            const auto emit = [&](const auto k, batch_t sr, batch_t si) ADM_LAMBDA_ALWAYS_INLINE {
                const auto [xr, xi] =
                    plane_vals<Forward>(last_scaled<Scaled>(sr, sv), last_scaled<Scaled>(si, sv));
                T* dst = reinterpret_cast<T*>(data + b + l1 * std::size_t(k));
                if constexpr (Rows == W) {
                    aos_interleave<T>(dst, xr, xi);
                } else {
                    aos_interleave_prefix<Rows>(dst, xr, xi);
                }
            };
            poet::static_for<0, N2>([&](const auto n) {
                batch_t br[N1], bi[N1];
                poet::static_for<0, N1>([&](const auto m) {
                    constexpr std::size_t j = IC<n + N2 * m>{};
                    br[m] = btr[j];
                    bi[m] = bti[j];
                });
                dif_last_sub_dft<T, N1, batch_t>(br, bi, [&](const auto r, batch_t yr, batch_t yi) {
                    constexpr std::size_t e = IC<(r * n) % IP>{};
                    const auto [fr, fi] = apply_stage_twiddle<T, IP, e, batch_t>(yr, yi);
                    fr.store_aligned(ar + (r * N2 + n) * W);
                    fi.store_aligned(ai + (r * N2 + n) * W);
                });
            });
            poet::static_for<0, N1>([&](const auto r) {
                constexpr std::size_t off = std::size_t(r) * N2 * W;
                batch_t cr[N2], ci[N2];
                poet::static_for<0, N2>([&](const auto n) {
                    cr[n] = batch_t::load_aligned(ar + off + n * W);
                    ci[n] = batch_t::load_aligned(ai + off + n * W);
                });
                dif_last_sub_dft<T, N2, batch_t>(cr, ci, [&](const auto k2, batch_t yr, batch_t yi) {
                    emit(IC<r + N1 * k2>{}, yr, yi);
                });
            });
            return;
        }
        const batch_t sv(scale_val);
        // `emit_direct` stores each output pair when the `butterfly` makes it. So no
        // output array is live in the two branches below.
        const auto emit_direct = [&](const auto k, batch_t yr, batch_t yi) {
            const auto [xr, xi] =
                plane_vals<Forward>(last_scaled<Scaled>(yr, sv), last_scaled<Scaled>(yi, sv));
            T* dst = reinterpret_cast<T*>(data + b + l1 * std::size_t(k));
            if constexpr (Rows == W) {
                aos_interleave<T>(dst, xr, xi);
            } else {
                aos_interleave_prefix<Rows>(dst, xr, xi);
            }
        };
        if constexpr (Chiplet) {
            batch_t out_re[IP], out_im[IP];
            rader_apply<IP, T, batch_t>(btr, bti, 1, out_re, out_im);
            for (std::size_t k = 0; k < IP; ++k) {
                emit_direct(k, out_re[k], out_im[k]);
            }
        } else if constexpr (detail::has_single_bit(IP)) {
            // The `dif_butterfly_terminal` kept its inputs through the two half groups
            // and wrote its outputs to IP pairs of arrays. So the hot loop held about
            // 4 x IP vectors and spilled at IP >= 8. The in-place Gentleman-Sande
            // `dif_last_sub_dft` frees each slot as it works (2 x IP plus one working
            // pair). The `emit_direct` stores each output when the `sub_dft` calculates
            // it. This shape covers the power-of-two radices (the `run`). The live
            // counts come from the radix and the tier (`poet::vector_register_count()`).
            dif_last_sub_dft<T, IP, batch_t>(btr, bti, emit_direct);
        } else {
            // A radix that is not a power of two keeps `dif_butterfly_terminal` with
            // the same `emit_direct`. The non-power-of-two path of `dif_last_sub_dft`
            // runs `radix_sym_dft`. It holds 4 x ((IP - 1) / 2) working vectors and
            // the inputs at the same time. So it spills and reloads the pairs and
            // adds instructions and loads at the odd radices. The pick `butterfly`
            // is better there. This branch removes only the output arrays.
            dif_butterfly_terminal<T, IP>(btr, bti, emit_direct);
        }
    }
}

template <typename T, std::size_t IP, bool Chiplet, std::size_t... Rows>
constexpr std::uint64_t dif_last_packed_rows(std::index_sequence<Rows...>) {
    static_assert(((Rows < 64) && ...), "one uint64 bit per tail row");
    return ((std::uint64_t(dif_last_packed<T, IP, Rows, Chiplet>) << Rows) | ... | 0u);
}

// Both dif_pass_last instances share this tail table, and only a packed row adds the unscaled
// copy. A table per Scaled value doubled the compile time of the dif TUs.
template<typename T, bool Forward, std::size_t IP, bool Chiplet = false>
struct dif_last_tail_invoke_t {
    template<std::size_t Rows>
    void operator()(const T* ccre, const T* ccim,
                    std::complex<T>* data, std::size_t l1, std::size_t b, T scale_val,
                    const std::uint32_t* rowperm) const {
        if constexpr (dif_last_packed<T, IP, Rows, Chiplet>)
            if (scale_val == T(1))
                return dif_pass_last_block<T, Forward, IP, Rows, Chiplet, false>(
                    ccre, ccim, data, l1, b, scale_val, rowperm);
        dif_pass_last_block<T, Forward, IP, Rows, Chiplet>(ccre, ccim, data, l1, b, scale_val,
                                                  rowperm);
    }
};
template<typename T, bool Forward, std::size_t IP, bool Chiplet = false>
inline constexpr dif_last_tail_invoke_t<T, Forward, IP, Chiplet> dif_last_tail_invoke{};

template <typename T, bool Forward, std::size_t IP, bool Chiplet = false, bool Scaled = true>
void dif_pass_last(const T* ccre, const T* ccim, std::complex<T>* data, std::size_t l1,
                   [[maybe_unused]] std::size_t ido, [[maybe_unused]] const T* twre,
                   [[maybe_unused]] const T* twim, [[maybe_unused]] T scale_val = T(1),
                   const std::uint32_t* rowperm = nullptr) {
    if constexpr (Scaled)
        if (scale_val == T(1))
            return dif_pass_last<T, Forward, IP, Chiplet, false>(ccre, ccim, data, l1, ido, twre,
                                                                 twim, scale_val, rowperm);
    using batch_t = typename dif_last_batch<T, IP>::type;
    constexpr std::size_t W = batch_t::size;
    assert(ido == 1);
    if (l1 < W) {
        poet::dispatch(dif_last_tail_invoke<T, Forward, IP, Chiplet>,
                       poet::dispatch_param<dif_last_tail_seq<W>>{l1},
                       ccre, ccim, data, l1, std::size_t{0}, scale_val, rowperm);
        return;
    }
    // The output address may pick the store strategy and the block boundaries, never the
    // compute code. The peel shifts the boundaries so full blocks store cache-line-aligned
    // segments (its measured win, ~16% at 8 blocks on a misaligned output). Every block is
    // the same full-tile body at the one call below, so no address-derived value can change
    // the code that computes a row: the later stores overwrite the earlier ones in a fixed
    // order and the last writer of each column is the same computation in every cell. The
    // old peel called the kernel at two sites: MSVC 19.51 rounds the clones apart under
    // /fp:fast (1-2 ulp in the stage-twiddle multiplies) and the output bits then move with
    // the caller's allocator.
    const std::size_t peel = l1 > 4u * W ? aos_store_align_peel<T, W>(data, l1, l1) : 0;
    // A remainder that the packed leaf takes runs as one Rows tail in place of a full block that
    // recomputes W - rem rows. The tail is address-free at any l1. The l1 <= 4W bound is a cost
    // choice, not a bit condition: above 4W the recomputed rows are under 1/4 of the pass, and
    // the tail is not measured there.
    static_assert(W <= 64, "packed holds one uint64 bit per tail row");
    constexpr std::uint64_t packed = dif_last_packed_rows<T, IP, Chiplet>(dif_last_tail_seq<W>{});
    const std::size_t rem = l1 <= 4u * W && ((packed >> (l1 % W)) & 1u) ? l1 % W : 0;
    if (rem != 0)
        poet::dispatch(dif_last_tail_invoke<T, Forward, IP, Chiplet>,
                       poet::dispatch_param<dif_last_tail_seq<W>>{rem}, ccre, ccim, data, l1,
                       l1 - rem, scale_val, rowperm);
    const std::size_t tail0 = l1 - rem - W;
    std::size_t b = 0;
    for (;;) {
        dif_pass_last_block<T, Forward, IP, W, Chiplet, Scaled>(ccre, ccim, data, l1, b, scale_val,
                                                                rowperm);
        if (b >= tail0) break;
        b = (b == 0 && peel != 0 && peel <= tail0) ? peel
          : (b + W <= tail0 ? b + W : tail0);
    }
}
}
}

#include "undef_macros.hpp"

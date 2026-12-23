// The power-of-two circle, built by constant evaluation. The loop is the run-time fold's own
// sincos_small_eval<long double> plus sincos_octant_mix, cast to double once, on the full unit
// circle of den 65536. Power-of-two scaling is exact, so a den d reads the same bits the fold
// computes for d. The entries are in level order: entry 0 holds 0 turns, and entries
// [2^(l-1), 2^l) hold the odd numerators j of den 2^l in increasing order. A den d thus reads
// only the first d entries.
#include <admiral/detail/portable_trig.hpp>

#include <array>
#include <cstddef>

#ifdef ADM_POW2_CIRCLE

namespace admiral {
namespace detail {
namespace portable_trig {

// The bits are the 64-bit-mantissa long double fold rounded once to double. portable_trig.hpp
// defines ADM_POW2_CIRCLE only for that format, so this table exists only for that format.
constexpr std::array<ct_sincos_v<double>, kPow2CircleDen> pow2_circle = [] {
    std::array<ct_sincos_v<double>, kPow2CircleDen> t{};
    for (std::size_t p = 0; p < 65536; ++p) {
        // Level l is the bit width of p. Entry p holds the odd numerator j over 2^l, that is
        // i = j 2^(16-l) over 65536.
        std::size_t l = 0;
        while ((std::size_t{1} << l) <= p)
            ++l;
        const std::size_t j = p == 0 ? 0 : 2 * (p - (std::size_t{1} << (l - 1))) + 1;
        const std::size_t i = p == 0 ? 0 : j << (16 - l);
        const std::size_t oct = (8 * i) / 65536;
        const std::size_t rem = 8 * i - oct * 65536;
        const long double res =
            static_cast<long double>(rem) *
            (ct_pi<long double> / (static_cast<long double>(4) * static_cast<long double>(65536)));
        const ct_sincos_v<long double> w =
            sincos_octant_mix<long double>(oct, sincos_small_eval<long double>(res));
        t[p] = {static_cast<double>(w.s), static_cast<double>(w.c)};
    }
    return t;
}();

// Entry 4 holds sqrt(2) / 2 on both axes. This check proves that the table is a constant
// expression with those bits.
static_assert(pow2_circle[4].s == 0x1.6a09e667f3bcdp-1 && pow2_circle[4].c == 0x1.6a09e667f3bcdp-1);

} // namespace portable_trig
} // namespace detail
} // namespace admiral

#endif

// Prints one dif_elected_table specialization of include/admiral/detail/elected_chains.inc:
// the live DIF chain election (dif_elected_chain<T, false>) for every 2^a 3^b 5^c size in
// [2, 4096], at the cost-model key of this build (sizeof(T), xsimd::batch<T>::size,
// poet::vector_register_count()). Build it once per tier key with the library math flags
// (-ffast-math -fno-math-errno -ffinite-math-only -ffp-contract=on -fno-associative-math)
// and -march=x86-64, x86-64-v3 or x86-64-v4. The file is the header comment, then the blocks.
#include <admiral/detail/twiddles.hpp>

#include <cstdio>

template<typename T>
static void emit() {
    using namespace admiral::detail;
    std::printf("template<> struct dif_elected_table<%zu, %zu, %zu> {\n"
                "    static constexpr dif_elected_row rows[] = {\n",
                sizeof(T), std::size_t{xsimd::batch<T>::size},
                std::size_t{poet::vector_register_count()});
    for (std::size_t n = 2; n <= kDifElectedMaxN; ++n) {
        if (!dif_elected_size(n)) continue;
        const dif_factor_plan p = dif_elected_chain<T, false>(n);
        std::printf("        {%zu, %zu, {", n, p.count);
        for (std::size_t k = 0; k < sizeof(dif_elected_row::radix); ++k)
            std::printf("%s%zu", k ? ", " : "", k < p.count ? p[k] : std::size_t{0});
        std::printf("}},\n");
    }
    std::printf("    };\n};\n");
}

int main() {
    emit<double>();
    emit<float>();
}

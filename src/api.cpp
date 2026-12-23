// The public API, built once at the floor ISA. Each call reaches the engine tier that
// xsimd::dispatch picked on the first call for its precision; a plan keeps that tier's state.
// The per-arch tier map is src/tiers/<arch>.hpp (tier_archs for this file, ADM_TIER_TABLE
// for the test files); the flags of each tier are in cmake/tiers/<arch>.cmake.

#include "api_tier.hpp"

#include "tiers/tier_map.hpp"

#include <xsimd/xsimd.hpp>

namespace admiral {

namespace {

#if defined(ADM_DISPATCH) && defined(ADM_TIER_MAP)
using detail::tier_archs;
#else
using tier_archs = xsimd::arch_list<xsimd::default_arch>;
#endif

template<typename T>
const detail::tier_ops<T>& ops() {
    return *detail::tier_slot<T>();
}

}

namespace detail {

template<typename T>
const tier_ops<T>*& tier_slot() {
    static const tier_ops<T>* p =
        xsimd::dispatch<tier_archs>(tier_entry{})(static_cast<T*>(nullptr));
    return p;
}

template const tier_ops<float>*& tier_slot<float>();
template const tier_ops<double>*& tier_slot<double>();
template const tier_ops<long double>*& tier_slot<long double>();

}

#include "api_members.hpp"

template class ADM_API_INST plan<float>;
template class ADM_API_INST axis_plan<float>;
template class ADM_API_INST strides_plan<float>;
template class ADM_API_INST plan_r2c<float>;
template class ADM_API_INST plan_r2r<float>;
template ADM_API_INST void forward<float>(span<const std::complex<float>>,
                                          span<std::complex<float>>, const options&, float);
template ADM_API_INST void inverse<float>(span<const std::complex<float>>,
                                          span<std::complex<float>>, const options&, float);
template ADM_API_INST void forward<float>(std::complex<float>*, span<const std::size_t>,
                                          const options&, float);
template ADM_API_INST void inverse<float>(std::complex<float>*, span<const std::size_t>,
                                          const options&, float);
template ADM_API_INST void forward<float>(const float*, std::complex<float>*,
                                          span<const std::size_t>, const options&, float);
template ADM_API_INST void inverse<float>(std::complex<float>*, float*, span<const std::size_t>,
                                          const options&, float);

template class ADM_API_INST plan<double>;
template class ADM_API_INST axis_plan<double>;
template class ADM_API_INST strides_plan<double>;
template class ADM_API_INST plan_r2c<double>;
template class ADM_API_INST plan_r2r<double>;
template ADM_API_INST void forward<double>(span<const std::complex<double>>,
                                           span<std::complex<double>>, const options&, double);
template ADM_API_INST void inverse<double>(span<const std::complex<double>>,
                                           span<std::complex<double>>, const options&, double);
template ADM_API_INST void forward<double>(std::complex<double>*, span<const std::size_t>,
                                           const options&, double);
template ADM_API_INST void inverse<double>(std::complex<double>*, span<const std::size_t>,
                                           const options&, double);
template ADM_API_INST void forward<double>(const double*, std::complex<double>*,
                                           span<const std::size_t>, const options&, double);
template ADM_API_INST void inverse<double>(std::complex<double>*, double*, span<const std::size_t>,
                                           const options&, double);

template class ADM_API_INST plan<long double>;
template class ADM_API_INST plan_r2c<long double>;
template ADM_API_INST void forward<long double>(span<const std::complex<long double>>,
                                                span<std::complex<long double>>, const options&,
                                                long double);
template ADM_API_INST void inverse<long double>(span<const std::complex<long double>>,
                                                span<std::complex<long double>>, const options&,
                                                long double);
template ADM_API_INST void forward<long double>(std::complex<long double>*, span<const std::size_t>,
                                                const options&, long double);
template ADM_API_INST void inverse<long double>(std::complex<long double>*, span<const std::size_t>,
                                                const options&, long double);
template ADM_API_INST void forward<long double>(const long double*, std::complex<long double>*,
                                                span<const std::size_t>, const options&,
                                                long double);
template ADM_API_INST void inverse<long double>(std::complex<long double>*, long double*,
                                                span<const std::size_t>, const options&,
                                                long double);
}

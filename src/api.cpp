// The tier slot of the public API, built once at the floor ISA. The public members are in
// inst_api.cpp.in. Each call reaches the engine tier that xsimd::dispatch picked on the first
// call for its precision; a plan keeps that tier's state.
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

} // namespace detail
}

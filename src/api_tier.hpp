#pragma once

// The seam between the public API (api_members.hpp) and the engine (cpp_api.hpp). The public
// classes hold these bases and the engine derives its states from them. Under ADM_DISPATCH the
// API builds once at the floor ISA and the engine once per ISA tier, so a plan runs the tier
// that built it.

#include "admiral/admiral.hpp"

#include <memory>

namespace admiral::detail {

template<typename T>
struct plan_state {
    virtual ~plan_state() = default;
    [[nodiscard]] virtual std::size_t size() const noexcept = 0;
    virtual void run(bool is_forward, std::complex<T>* data, T fct) const = 0;
    virtual void run(bool is_forward, const std::complex<T>* src, std::complex<T>* dst,
                     T fct) const = 0;
};

template<typename T>
struct axis_state {
    virtual ~axis_state() = default;
    virtual void execute(std::complex<T>* data, span<const std::size_t> lo,
                         span<const std::size_t> hi, T fct) const = 0;
};

template<typename T>
struct strides_state {
    virtual ~strides_state() = default;
    [[nodiscard]] virtual std::size_t size() const noexcept = 0;
    virtual void run(bool is_forward, const std::complex<T>* src, std::complex<T>* dst,
                     T fct) const = 0;
};

template<typename T>
struct real_state {
    virtual ~real_state() = default;
    [[nodiscard]] virtual std::size_t real_size() const noexcept = 0;
    [[nodiscard]] virtual std::size_t cplx_size() const noexcept = 0;
    virtual void forward(const T* in, std::complex<T>* out, T fct) const = 0;
    virtual void inverse(std::complex<T>* spec, T* out, T fct) const = 0;
    // One transform at a time. float and double override with the tile route of nd_real_plan.
    virtual void forward_many(const T* in, std::size_t idist, std::complex<T>* out,
                              std::size_t odist, std::size_t howmany, T fct) const {
        for (std::size_t t = 0; t < howmany; ++t) forward(in + t * idist, out + t * odist, fct);
    }
    virtual void inverse_many(std::complex<T>* spec, std::size_t idist, T* out, std::size_t odist,
                              std::size_t howmany, T fct) const {
        for (std::size_t t = 0; t < howmany; ++t)
            inverse(spec + t * idist, out + t * odist, fct);
    }
};

template<typename T>
struct r2r_state {
    virtual ~r2r_state() = default;
    [[nodiscard]] virtual std::size_t size() const noexcept = 0;
    virtual void forward(const T* in, T* out, T fct) const = 0;
    virtual void inverse(const T* in, T* out, T fct) const = 0;
};

// The entry points of one engine build. axis, strides and r2r stay null for long double.
template<typename T>
struct tier_ops {
    std::unique_ptr<plan_state<T>> (*plan)(span<const std::size_t>, const options&);
    std::unique_ptr<real_state<T>> (*real)(span<const std::size_t>, const options&);
    std::unique_ptr<axis_state<T>> (*axis)(span<const std::size_t>, std::size_t, bool,
                                           const options&);
    std::unique_ptr<strides_state<T>> (*strides)(std::size_t, std::size_t, std::size_t,
                                                 std::size_t, std::size_t, std::size_t,
                                                 const options&);
    std::unique_ptr<r2r_state<T>> (*r2r)(std::size_t, r2r_kind, std::size_t, const options&,
                                         std::size_t);
    void (*one_1d)(const std::complex<T>*, std::complex<T>*, std::size_t, bool, const options&, T);
    void (*one_nd)(std::complex<T>*, span<const std::size_t>, bool, const options&, T);
    void (*one_r2c)(const T*, std::complex<T>*, span<const std::size_t>, const options&, T);
    void (*one_c2r)(std::complex<T>*, T*, span<const std::size_t>, const options&, T);
};

// The rest is for ADM_DISPATCH. xsimd's run-time dispatch calls this once per precision with the
// best available Arch. Each tier TU defines it for its own xsimd::default_arch only, so the Arch
// in the mangled name keeps the tiers apart.
struct tier_entry {
    template<class Arch, typename T>
    const tier_ops<T>* operator()(Arch, T*) const noexcept;
};

// The slot that api.cpp fills on the first call and every public entry reads. The tests
// overwrite it to pin a tier.
template<typename T>
const tier_ops<T>*& tier_slot();

}

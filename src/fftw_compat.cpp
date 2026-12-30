
#include "admiral/fftw3.h"
#include "admiral/admiral.hpp"
#include "admiral/detail/scratch.hpp"

#include <algorithm>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#if !defined(_WIN32)
#include <dlfcn.h>
#endif
#if defined(__linux__)
#include <link.h>
#include <string>
#endif
#if defined(_MSC_VER)
#include <malloc.h>
#endif
#include <memory>
#include <utility>
#include <vector>
#include "admiral/detail/cxx_compat.hpp"

// What a plan does with a pair of arrays.
struct fftw_job {
    virtual ~fftw_job() = default;
    virtual void run(void* in, void* out) const = 0;
};

template<typename T>
struct fftw_handle {
    using value_type = T;

    // A plan from another FFTW starts with a pointer, never this value. One value for each
    // precision, so a float plan given to a double call is foreign too.
    static constexpr std::uint64_t kTag =
        sizeof(T) == sizeof(double) ? 0x41444d4646545744ull : 0x41444d4646545746ull;  // ADMFFTWD/F

    fftw_handle(std::unique_ptr<fftw_job> j, void* i, void* o)
        : work(std::move(j)), in(i), out(o) {}

    std::uint64_t tag = kTag;
    std::unique_ptr<fftw_job> work;
    void* in;
    void* out;
};

struct fftw_plan_s  : fftw_handle<double> { using fftw_handle<double>::fftw_handle; };
struct fftwf_plan_s : fftw_handle<float>  { using fftw_handle<float>::fftw_handle; };

namespace {

constexpr size_t kAlign = admiral::detail::span_align<double>;
static_assert(kAlign == admiral::detail::span_align<float>);

void* aligned_malloc(size_t n) {
    if (n == 0) n = 1;
#if defined(_MSC_VER)
    return _aligned_malloc(n, kAlign);
#else
    void* p = nullptr;
    if (posix_memalign(&p, kAlign, n) != 0) return nullptr;
    return p;
#endif
}

// MSVC pairs `_aligned_malloc` with `_aligned_free`; handing that block to `free` is undefined.
void aligned_free(void* p) noexcept {
#if defined(_MSC_VER)
    _aligned_free(p);
#else
    free(p);
#endif
}

#if defined(__linux__)
struct later_objects {
    bool after_shim = false;
    std::vector<std::string> names;
};

// dl_iterate_phdr callback: the names of the objects loaded after the one that holds this code.
// It must not call dlopen, because dlopen takes the two loader locks in the other order.
int add_later_object(dl_phdr_info* info, size_t, void* arg) {
    auto& w = *static_cast<later_objects*>(arg);
    if (w.after_shim) {
        w.names.emplace_back(info->dlpi_name);
        return 0;
    }
    const auto self = reinterpret_cast<ElfW(Addr)>(&add_later_object);
    for (ElfW(Half) i = 0; i < info->dlpi_phnum; ++i) {
        const ElfW(Phdr)& ph = info->dlpi_phdr[i];
        if (ph.p_type == PT_LOAD && self - (info->dlpi_addr + ph.p_vaddr) < ph.p_memsz)
            w.after_shim = true;
    }
    return 0;
}

// The first object loaded after this one that defines `name` itself, whatever its soname and
// scope: RTLD_NEXT cannot see an FFTW that a plugin opened with dlopen(RTLD_LOCAL).
// The walk skips the objects loaded before, so a second copy of the shim cannot find the first.
// The handle of the hit stays open and keeps the pointer valid. noexcept: a failed allocation
// terminates here and does not go through the C ABI of fftw_destroy_plan.
void* later_definition(const char* name) noexcept {
    later_objects w;
    dl_iterate_phdr(add_later_object, &w);
    for (const std::string& lib : w.names) {
        void* h = dlopen(lib.c_str(), RTLD_LAZY | RTLD_NOLOAD);
        if (h == nullptr) continue;
        void* f = dlsym(h, name);
        Dl_info d;
        // dlsym also searches the dependencies of `lib`. Each of them comes up in the walk.
        if (f != nullptr && dladdr(f, &d) != 0 && lib == d.dli_fname) return f;
        dlclose(h);
    }
    return nullptr;
}
#endif

// The next FFTW's `name`: dlsym(RTLD_NEXT), then on Linux later_definition.
// With none found: null, or a message and abort when `required`.
template<typename F>
F* next_fftw(const char* name, bool required = true) {
#if !defined(_WIN32)
    void* f = dlsym(RTLD_NEXT, name);
#if defined(__linux__)
    if (f == nullptr) f = later_definition(name);
#endif
    if (f != nullptr) return reinterpret_cast<F*>(f);
#endif
    // Windows has no RTLD_NEXT. A program can import planners from libfftw3-3.dll and execute
    // from admiral_fftw.dll, so a foreign plan can arrive there too and it aborts.
    if (!required) return nullptr;
    std::fprintf(stderr, "admiral_fftw: %s got a plan this library did not create\n", name);
    std::abort();
}

thread_local bool forwarding = false;

// Calls the next FFTW. That FFTW can call this library again: a second copy of the shim does
// when its own search finds this copy. The second visit on one thread aborts instead of looping.
template<typename F, typename... A>
void forward(F* next, const char* name, A... args) {
    if (forwarding) {
        std::fprintf(stderr, "admiral_fftw: %s came back to this library from the next FFTW\n",
                     name);
        std::abort();
    }
    forwarding = true;
    next(args...);
    forwarding = false;
}

template<typename H>
void run(H* p, void* in, void* out) {
    if (in == nullptr || out == nullptr) return;
    p->work->run(in, out);
}

template<typename T>
struct c2c_job final : fftw_job {
    c2c_job(admiral::span<const size_t> shape, int s, const admiral::options& o)
        : plan(shape, o), sign(s) {}

    void run(void* in, void* out) const override {
        auto* ci = static_cast<const std::complex<T>*>(in);
        auto* co = static_cast<std::complex<T>*>(out);
        const bool inplace = (in == out);
        if (sign == FFTW_FORWARD) {
            if (inplace)
                plan.forward(co);
            else
                plan.forward(ci, co);
        } else {
            if (inplace)
                plan.inverse(co);
            else
                plan.inverse(ci, co);
        }
    }

    admiral::plan<T> plan;
    int sign;
};

// FFTW's advanced layout: element (i0, .., id) of transform t is at
// t * dist + stride * ((i0 * embed[1] + i1) * embed[2] + .. + id).
struct layout {
    std::vector<size_t> n, embed;
    std::ptrdiff_t stride, dist;
    size_t howmany;

    [[nodiscard]] size_t size() const {
        size_t s = 1;
        for (const size_t e : n)
            s *= e;
        return s;
    }

    // Contiguous transforms with no padding inside one: a plan reads the array as it is.
    [[nodiscard]] bool packed() const {
        return stride == 1 && std::equal(n.begin() + 1, n.end(), embed.begin() + 1) &&
               (howmany <= 1 || dist >= static_cast<std::ptrdiff_t>(size()));
    }

    // f(packed index, strided offset) for each element.
    template<typename F>
    void for_each(F f) const {
        const size_t len = n.back(), lines = size() / len;
        size_t k = 0;
        for (size_t t = 0; t < howmany; ++t)
            for (size_t line = 0; line < lines; ++line) {
                size_t rem = line, off = 0, mult = embed.back();
                for (size_t a = n.size() - 1; a-- > 0;) {
                    off += (rem % n[a]) * mult;
                    rem /= n[a];
                    mult *= embed[a];
                }
                const std::ptrdiff_t base = static_cast<std::ptrdiff_t>(t) * dist +
                                            static_cast<std::ptrdiff_t>(off) * stride;
                for (size_t j = 0; j < len; ++j)
                    f(k++, base + static_cast<std::ptrdiff_t>(j) * stride);
            }
    }

    template<typename E>
    auto gather(const void* src) const {
        auto buf = admiral::detail::make_aligned_buffer<E>(howmany * size());
        for_each([&, p = static_cast<const E*>(src), b = buf.get()](size_t k, std::ptrdiff_t at) {
            b[k] = p[at];
        });
        return buf;
    }

    template<typename E>
    void scatter(const E* src, void* dst) const {
        for_each([src, p = static_cast<E*>(dst)](size_t k, std::ptrdiff_t at) { p[at] = src[k]; });
    }
};

// r2c (Forward) and c2r. A packed out-of-place pair goes straight to the batch plan. Every other
// layout, in place included, goes through packed copies of the whole batch.
template<typename T, bool Forward>
struct real_job final : fftw_job {
    using C = std::complex<T>;

    real_job(layout r, layout c, bool inplace, const admiral::options& o)
        : real(std::move(r)), cplx(std::move(c)),
          direct(!inplace && real.packed() && cplx.packed()),
          plan(admiral::span<const size_t>(real.n), std::max<size_t>(real.howmany, 1),
               direct ? static_cast<size_t>(real.dist) : real.size(),
               direct ? static_cast<size_t>(cplx.dist) : cplx.size(), o) {}

    void run(void* in, void* out) const override {
        if (real.howmany == 0)
            return;
        if constexpr (Forward) {
            if (direct)
                return plan.forward(static_cast<const T*>(in), static_cast<C*>(out));
            const auto x = real.template gather<T>(in);
            const auto y = admiral::detail::make_aligned_buffer<C>(cplx.howmany * cplx.size());
            plan.forward(x.get(), y.get());
            cplx.scatter(y.get(), out);
        } else {
            // FFTW lets a c2r destroy its input, except under FFTW_PRESERVE_INPUT. The planner
            // refuses that flag above rank 1, and the rank-1 inverse keeps the input.
            if (direct)
                return plan.inverse(static_cast<C*>(in), static_cast<T*>(out));
            const auto x = cplx.template gather<C>(in);
            const auto y = admiral::detail::make_aligned_buffer<T>(real.howmany * real.size());
            plan.inverse(x.get(), y.get());
            real.scatter(y.get(), out);
        }
    }

    layout real, cplx;
    bool direct;
    admiral::plan_r2c<T> plan;
};

// Rank-1 DCT and DST. The plan runs in place, so only the layout decides about the copies.
template<typename T>
struct r2r_job final : fftw_job {
    r2r_job(layout i, layout o, admiral::r2r_kind kind, const admiral::options& opts)
        : il(std::move(i)), ol(std::move(o)), direct(dense(il) && dense(ol)),
          plan(il.n[0], kind, std::max<size_t>(il.howmany, 1), opts) {}

    static bool dense(const layout& l) {
        return l.stride == 1 && (l.howmany <= 1 || l.dist == static_cast<std::ptrdiff_t>(l.n[0]));
    }

    void run(void* in, void* out) const override {
        if (il.howmany == 0)
            return;
        if (direct)
            return plan.forward(static_cast<const T*>(in), static_cast<T*>(out));
        const auto x = il.template gather<T>(in);
        plan.forward(x.get(), x.get());
        ol.scatter(x.get(), out);
    }

    layout il, ol;
    bool direct;
    admiral::plan_r2r<T> plan;
};

admiral::options plan_options(unsigned flags) {
    return {1, (flags & FFTW_ESTIMATE) ? admiral::effort::estimate : admiral::effort::measure};
}

// Empty for a bad rank or extent.
std::vector<size_t> extents(int rank, const int* n) {
    if (rank < 1 || n == nullptr)
        return {};
    std::vector<size_t> shape(static_cast<size_t>(rank));
    for (size_t i = 0; i < shape.size(); ++i) {
        if (n[i] < 1)
            return {};
        shape[i] = static_cast<size_t>(n[i]);
    }
    return shape;
}

// The planner's failure channel is a NULL plan, so each planner body, the shape vector's
// allocation included, runs inside a try: nothing crosses the extern "C" boundary.
template<typename H>
H* make_plan(int rank, const int* n, void* in, void* out, int sign, unsigned flags) {
    using T = typename H::value_type;
    try {
        const std::vector<size_t> shape = extents(rank, n);
        if (shape.empty())
            return nullptr;
        auto job = std::make_unique<c2c_job<T>>(admiral::span<const size_t>(shape), sign,
                                                plan_options(flags));
        return std::make_unique<H>(std::move(job), in, out).release();
    } catch (...) {
        return nullptr;
    }
}

// A NULL embed is the FFTW default: the logical extents, with the last one `last`.
std::vector<size_t> embedding(const std::vector<size_t>& shape, const int* embed, size_t last) {
    std::vector<size_t> e = shape;
    e.back() = last;
    if (embed != nullptr)
        for (size_t i = 0; i < e.size(); ++i)
            e[i] = static_cast<size_t>(embed[i]);
    return e;
}

template<typename H, bool Forward>
H* make_real(int rank, const int* n, int howmany, void* in, const int* inembed, int istride,
             int idist, void* out, const int* onembed, int ostride, int odist, unsigned flags) {
    using T = typename H::value_type;
    try {
        const std::vector<size_t> shape = extents(rank, n);
        if (shape.empty() || howmany < 0)
            return nullptr;
        const bool inplace = (in == out);
        // FFTW has no input-preserving c2r above rank 1.
        if (!Forward && rank > 1 && !inplace && (flags & FFTW_PRESERVE_INPUT))
            return nullptr;
        std::vector<size_t> half = shape;
        half.back() = shape.back() / 2 + 1;
        const size_t batch = static_cast<size_t>(howmany);
        // In place, the real array is padded to the bytes of the complex one.
        const size_t real_last = inplace ? 2 * half.back() : shape.back();
        layout real{shape, embedding(shape, Forward ? inembed : onembed, real_last),
                    Forward ? istride : ostride, Forward ? idist : odist, batch};
        layout cplx{half, embedding(half, Forward ? onembed : inembed, half.back()),
                    Forward ? ostride : istride, Forward ? odist : idist, batch};
        auto job = std::make_unique<real_job<T, Forward>>(std::move(real), std::move(cplx), inplace,
                                                          plan_options(flags));
        return std::make_unique<H>(std::move(job), in, out).release();
    } catch (...) {
        return nullptr;
    }
}

// Halfcomplex and DHT kinds have no transform here.
bool r2r_kind_of(fftw_r2r_kind k, admiral::r2r_kind& out) {
    using K = admiral::r2r_kind;
    switch (k) {
        case FFTW_REDFT00:
            out = K::dct1;
            return true;
        case FFTW_REDFT10:
            out = K::dct2;
            return true;
        case FFTW_REDFT01:
            out = K::dct3;
            return true;
        case FFTW_REDFT11:
            out = K::dct4;
            return true;
        case FFTW_RODFT00:
            out = K::dst1;
            return true;
        case FFTW_RODFT10:
            out = K::dst2;
            return true;
        case FFTW_RODFT01:
            out = K::dst3;
            return true;
        case FFTW_RODFT11:
            out = K::dst4;
            return true;
        case FFTW_R2HC:
        case FFTW_HC2R:
        case FFTW_DHT:
            break;
    }
    return false;
}

template<typename H>
H* make_r2r(int rank, const int* n, int howmany, void* in, const int* inembed, int istride,
            int idist, void* out, const int* onembed, int ostride, int odist,
            const fftw_r2r_kind* kind, unsigned flags) {
    using T = typename H::value_type;
    try {
        const std::vector<size_t> shape = extents(rank, n);
        admiral::r2r_kind k{};
        if (shape.size() != 1 || howmany < 0 || kind == nullptr || !r2r_kind_of(*kind, k))
            return nullptr;
        const size_t batch = static_cast<size_t>(howmany);
        layout il{shape, embedding(shape, inembed, shape[0]), istride, idist, batch};
        layout ol{shape, embedding(shape, onembed, shape[0]), ostride, odist, batch};
        auto job =
            std::make_unique<r2r_job<T>>(std::move(il), std::move(ol), k, plan_options(flags));
        return std::make_unique<H>(std::move(job), in, out).release();
    } catch (...) {
        return nullptr;
    }
}

// The next FFTW's planner, for a request that this library refuses: null when no FFTW is loaded.
// `busy` belongs to one planner on one thread: a second visit is a loop and also gives null.
template<typename F, typename... A>
auto chain_planner(const char* name, bool& busy, A... args) {
    F* next = busy ? nullptr : next_fftw<F>(name, false);
    decltype(next(args...)) p = nullptr;
    if (next != nullptr) {
        busy = true;
        p = next(args...);
        busy = false;
    }
    return p;
}
}

extern "C" {

#define ADM_FFTW_SHIM(PREFIX, T, COMPLEX_T) \
    PREFIX##_plan PREFIX##_plan_dft(int rank, const int* n, COMPLEX_T* in, COMPLEX_T* out, \
                                    int sign, unsigned flags) { \
        return make_plan<PREFIX##_plan_s>(rank, n, in, out, sign, flags); \
    } \
    PREFIX##_plan PREFIX##_plan_dft_1d(int n0, COMPLEX_T* in, COMPLEX_T* out, int sign, \
                                       unsigned flags) { \
        const int n[1] = {n0}; \
        return PREFIX##_plan_dft(1, n, in, out, sign, flags); \
    } \
    PREFIX##_plan PREFIX##_plan_dft_2d(int n0, int n1, COMPLEX_T* in, COMPLEX_T* out, \
                                       int sign, unsigned flags) { \
        const int n[2] = {n0, n1}; \
        return PREFIX##_plan_dft(2, n, in, out, sign, flags); \
    } \
    PREFIX##_plan PREFIX##_plan_dft_3d(int n0, int n1, int n2, COMPLEX_T* in, COMPLEX_T* out, \
                                       int sign, unsigned flags) { \
        const int n[3] = {n0, n1, n2}; \
        return PREFIX##_plan_dft(3, n, in, out, sign, flags); \
    } \
    PREFIX##_plan PREFIX##_plan_many_dft_r2c( \
        int rank, const int* n, int howmany, T* in, const int* inembed, int istride, int idist, \
        COMPLEX_T* out, const int* onembed, int ostride, int odist, unsigned flags) { \
        if (auto* p = make_real<PREFIX##_plan_s, true>(rank, n, howmany, in, inembed, istride, \
                                                       idist, out, onembed, ostride, odist, \
                                                       flags)) \
            return p; \
        static thread_local bool busy = false; \
        return chain_planner<decltype(PREFIX##_plan_many_dft_r2c)>( \
            #PREFIX "_plan_many_dft_r2c", busy, rank, n, howmany, in, inembed, istride, idist, \
            out, onembed, ostride, odist, flags); \
    } \
    PREFIX##_plan PREFIX##_plan_dft_r2c(int rank, const int* n, T* in, COMPLEX_T* out, \
                                        unsigned flags) { \
        return PREFIX##_plan_many_dft_r2c(rank, n, 1, in, nullptr, 1, 0, out, nullptr, 1, 0, \
                                          flags); \
    } \
    PREFIX##_plan PREFIX##_plan_dft_r2c_1d(int n0, T* in, COMPLEX_T* out, unsigned flags) { \
        const int n[1] = {n0}; \
        return PREFIX##_plan_dft_r2c(1, n, in, out, flags); \
    } \
    PREFIX##_plan PREFIX##_plan_dft_r2c_2d(int n0, int n1, T* in, COMPLEX_T* out, \
                                           unsigned flags) { \
        const int n[2] = {n0, n1}; \
        return PREFIX##_plan_dft_r2c(2, n, in, out, flags); \
    } \
    PREFIX##_plan PREFIX##_plan_dft_r2c_3d(int n0, int n1, int n2, T* in, COMPLEX_T* out, \
                                           unsigned flags) { \
        const int n[3] = {n0, n1, n2}; \
        return PREFIX##_plan_dft_r2c(3, n, in, out, flags); \
    } \
    PREFIX##_plan PREFIX##_plan_many_dft_c2r( \
        int rank, const int* n, int howmany, COMPLEX_T* in, const int* inembed, int istride, \
        int idist, T* out, const int* onembed, int ostride, int odist, unsigned flags) { \
        if (auto* p = make_real<PREFIX##_plan_s, false>(rank, n, howmany, in, inembed, istride, \
                                                        idist, out, onembed, ostride, odist, \
                                                        flags)) \
            return p; \
        static thread_local bool busy = false; \
        return chain_planner<decltype(PREFIX##_plan_many_dft_c2r)>( \
            #PREFIX "_plan_many_dft_c2r", busy, rank, n, howmany, in, inembed, istride, idist, \
            out, onembed, ostride, odist, flags); \
    } \
    PREFIX##_plan PREFIX##_plan_dft_c2r(int rank, const int* n, COMPLEX_T* in, T* out, \
                                        unsigned flags) { \
        return PREFIX##_plan_many_dft_c2r(rank, n, 1, in, nullptr, 1, 0, out, nullptr, 1, 0, \
                                          flags); \
    } \
    PREFIX##_plan PREFIX##_plan_dft_c2r_1d(int n0, COMPLEX_T* in, T* out, unsigned flags) { \
        const int n[1] = {n0}; \
        return PREFIX##_plan_dft_c2r(1, n, in, out, flags); \
    } \
    PREFIX##_plan PREFIX##_plan_dft_c2r_2d(int n0, int n1, COMPLEX_T* in, T* out, \
                                           unsigned flags) { \
        const int n[2] = {n0, n1}; \
        return PREFIX##_plan_dft_c2r(2, n, in, out, flags); \
    } \
    PREFIX##_plan PREFIX##_plan_dft_c2r_3d(int n0, int n1, int n2, COMPLEX_T* in, T* out, \
                                           unsigned flags) { \
        const int n[3] = {n0, n1, n2}; \
        return PREFIX##_plan_dft_c2r(3, n, in, out, flags); \
    } \
    PREFIX##_plan PREFIX##_plan_many_r2r( \
        int rank, const int* n, int howmany, T* in, const int* inembed, int istride, int idist, \
        T* out, const int* onembed, int ostride, int odist, const PREFIX##_r2r_kind* kind, \
        unsigned flags) { \
        if (auto* p = make_r2r<PREFIX##_plan_s>(rank, n, howmany, in, inembed, istride, idist, \
                                                out, onembed, ostride, odist, kind, flags)) \
            return p; \
        static thread_local bool busy = false; \
        return chain_planner<decltype(PREFIX##_plan_many_r2r)>( \
            #PREFIX "_plan_many_r2r", busy, rank, n, howmany, in, inembed, istride, idist, out, \
            onembed, ostride, odist, kind, flags); \
    } \
    PREFIX##_plan PREFIX##_plan_r2r_1d(int n0, T* in, T* out, PREFIX##_r2r_kind kind, \
                                       unsigned flags) { \
        if (auto* p = make_r2r<PREFIX##_plan_s>(1, &n0, 1, in, nullptr, 1, 0, out, nullptr, 1, 0, \
                                                &kind, flags)) \
            return p; \
        static thread_local bool busy = false; \
        return chain_planner<decltype(PREFIX##_plan_r2r_1d)>(#PREFIX "_plan_r2r_1d", busy, n0, \
                                                             in, out, kind, flags); \
    } \
    void PREFIX##_execute_dft_r2c(const PREFIX##_plan p, T* in, COMPLEX_T* out) noexcept { \
        if (p == nullptr) return; \
        if (p->tag == PREFIX##_plan_s::kTag) return run(p, in, out); \
        static const auto next = next_fftw<void(PREFIX##_plan, T*, COMPLEX_T*)>( \
            #PREFIX "_execute_dft_r2c"); \
        forward(next, #PREFIX "_execute_dft_r2c", p, in, out); \
    } \
    void PREFIX##_execute_dft_c2r(const PREFIX##_plan p, COMPLEX_T* in, T* out) noexcept { \
        if (p == nullptr) return; \
        if (p->tag == PREFIX##_plan_s::kTag) return run(p, in, out); \
        static const auto next = next_fftw<void(PREFIX##_plan, COMPLEX_T*, T*)>( \
            #PREFIX "_execute_dft_c2r"); \
        forward(next, #PREFIX "_execute_dft_c2r", p, in, out); \
    } \
    void PREFIX##_execute_r2r(const PREFIX##_plan p, T* in, T* out) noexcept { \
        if (p == nullptr) return; \
        if (p->tag == PREFIX##_plan_s::kTag) return run(p, in, out); \
        static const auto next = \
            next_fftw<void(PREFIX##_plan, T*, T*)>(#PREFIX "_execute_r2r"); \
        forward(next, #PREFIX "_execute_r2r", p, in, out); \
    } \
    void PREFIX##_execute(const PREFIX##_plan p) noexcept { \
        if (p == nullptr) return; \
        if (p->tag == PREFIX##_plan_s::kTag) return run(p, p->in, p->out); \
        static const auto next = next_fftw<void(PREFIX##_plan)>(#PREFIX "_execute"); \
        forward(next, #PREFIX "_execute", p); \
    } \
    void PREFIX##_execute_dft(const PREFIX##_plan p, COMPLEX_T* in, \
                              COMPLEX_T* out) noexcept { \
        if (p == nullptr) return; \
        if (p->tag == PREFIX##_plan_s::kTag) return run(p, in, out); \
        static const auto next = \
            next_fftw<void(PREFIX##_plan, COMPLEX_T*, COMPLEX_T*)>(#PREFIX "_execute_dft"); \
        forward(next, #PREFIX "_execute_dft", p, in, out); \
    } \
    void PREFIX##_destroy_plan(PREFIX##_plan p) { \
        if (p == nullptr) return; \
        if (p->tag == PREFIX##_plan_s::kTag) return delete p; \
        static const auto next = next_fftw<void(PREFIX##_plan)>(#PREFIX "_destroy_plan"); \
        forward(next, #PREFIX "_destroy_plan", p); \
    } \
    void*    PREFIX##_malloc(size_t n)                 { return aligned_malloc(n); } \
    void     PREFIX##_free(void* p)                    { aligned_free(p); } \
    T*       PREFIX##_alloc_real(size_t n)             { return static_cast<T*>(aligned_malloc(n * sizeof(T))); } \
    COMPLEX_T* PREFIX##_alloc_complex(size_t n)        { return static_cast<COMPLEX_T*>(aligned_malloc(n * sizeof(COMPLEX_T))); } \
    void PREFIX##_cleanup(void) { \
        /* Not cached: an FFTW that loads later must be found. Each hit keeps one dlopen reference. */ \
        const auto next = next_fftw<void()>(#PREFIX "_cleanup", false); \
        if (next != nullptr) forward(next, #PREFIX "_cleanup"); \
    }

ADM_FFTW_SHIM(fftw,  double, fftw_complex)
ADM_FFTW_SHIM(fftwf, float,  fftwf_complex)

}

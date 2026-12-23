#pragma once

#include <stdexcept>

#include <admiral/detail/api.h>

#ifndef ADM_API
#  define ADM_API ADM_VISIBILITY
#endif

namespace admiral {

class ADM_API error : public std::runtime_error {
public:
    explicit error(const char* what) : std::runtime_error(what) {}
#ifdef ADM_DISPATCH
    // The destructor is the key function: a dispatch build emits the typeinfo and the vtable
    // only in src/errors.cpp, built once at the floor, so no engine tier carries a copy
    // (renamed tier copies would defeat catch by type). Defined only when the library itself
    // is built with ADM_DISPATCH; consumers and ADM_DISPATCH=OFF builds keep the implicit one.
    ~error() override;
#endif
};

class ADM_API size_error : public error {
public:
    explicit size_error(const char* what) : error(what) {}
#ifdef ADM_DISPATCH
    ~size_error() override;
#endif
};

class ADM_API unsupported_error : public error {
public:
    explicit unsupported_error(const char* what) : error(what) {}
#ifdef ADM_DISPATCH
    ~unsupported_error() override;
#endif
};

class ADM_API internal_error : public error {
public:
    explicit internal_error(const char* what) : error(what) {}
#ifdef ADM_DISPATCH
    ~internal_error() override;
#endif
};

}

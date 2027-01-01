# x86-64 tiers: floor x86-64 (sse2), tiers v3 (fma3<avx2>) and v4 (avx512bw). ADM_DISPATCH reads these.
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$")
    set(ADM_TIER_FLOOR x86-64)
    set(ADM_TIER_TAGS v3 v4)
    if(CMAKE_CXX_COMPILER_ID STREQUAL "MSVC")
        # cl only: clang-cl drops /arch under the floor's -march.
        set(_adm_tier_flag_v3 /arch:AVX2)
        set(_adm_tier_flag_v4 /arch:AVX512)
    else()
        set(_adm_tier_flag_v3 -march=x86-64-v3)
        set(_adm_tier_flag_v4 -march=x86-64-v4)
    endif()
    # Shorter live ranges make the AVX2 kernels 2 % faster. Unswitched loops add code and no speed.
    if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU" AND CMAKE_BUILD_TYPE STREQUAL "Release")
        target_compile_options(admiral_optimization_flags INTERFACE
            -flive-range-shrinkage -fno-unswitch-loops)
    endif()
endif()

include(${CMAKE_CURRENT_SOURCE_DIR}/CodeletCatalog.cmake)

# The radices of dif_radix_set, each with a column pass, and the radices of the Rader passes
# that inst_dif_thunks_ip and inst_dif_thunks_chip split. Radix 2 stays in the col_dif_execute_ws
# TU: clang inlines its passes into the dispatch thunk. A target with 32 or more vector registers
# (the condition below, which radix_set.hpp tests through poet) adds ADM_RADICES_WIDE. Keep the
# condition equal to that register count.
set(ADM_RADICES_NARROW 3 4 5 7 8 11)
set(ADM_RADICES_WIDE 16 32 9 15 25 10)
set(ADM_WIDE_TARGET_COND "defined(__AVX512F__) || defined(_M_ARM64) || defined(__ARM_NEON) || defined(__ARM_NEON__) || defined(__ALTIVEC__) || defined(__mips_msa)")
# A radix stages when its 2R live registers do not fit (dif_staged_radix, butterfly.hpp). poet
# counts 64 vector registers on VSX, so 2*16 fits and only radix 32 stages. Every other
# 32-register target stages 16 and 32.
set(ADM_RADICES_STAGED 16 32)
set(ADM_RADICES_STAGED_VSX 32)
set(ADM_RADER_RADICES 29 43 59 71 73 83 97)
string(REPLACE ";" ", " ADM_RADICES_NARROW_CSV "${ADM_RADICES_NARROW}")
string(REPLACE ";" ", " ADM_RADICES_WIDE_CSV "${ADM_RADICES_NARROW};${ADM_RADICES_WIDE}")
configure_file(radix_set.hpp.in ${ADM_GENERATED_INCLUDE_DIR}/admiral/detail/radix_set.hpp @ONLY)

# One line for each radix R of LIST: PATTERN with @R@ replaced.
function(adm_radix_lines out pattern)
    set(text "")
    foreach(R IN LISTS ARGN)
        string(REPLACE "@R@" ${R} line "${pattern}")
        string(APPEND text "${line}\n")
    endforeach()
    set(${out} "${text}" PARENT_SCOPE)
endfunction()

# PATTERN is the line of each radix and STAGED_PATTERN the line of each staged radix.
function(adm_radix_block out pattern staged_pattern)
    adm_radix_lines(narrow "${pattern}" ${ADM_RADICES_NARROW})
    adm_radix_lines(wide "${pattern}" ${ADM_RADICES_NARROW} ${ADM_RADICES_WIDE})
    adm_radix_lines(staged "${staged_pattern}" ${ADM_RADICES_STAGED})
    adm_radix_lines(staged_vsx "${staged_pattern}" ${ADM_RADICES_STAGED_VSX})
    set(${out} "#if ${ADM_WIDE_TARGET_COND}\n${wide}#if defined(__VSX__)\n${staged_vsx}#else\n${staged}#endif\n#else\n${narrow}#endif\n"
        PARENT_SCOPE)
endfunction()

set(_adm_pass "void dif_col_pass<@T@, @R@>(const @T@*, const @T@*, @T@*, @T@*, std::size_t, std::size_t, std::size_t, const @T@*, const @T@*)")
foreach(_adm_variant first first_staged)
    set(_adm_${_adm_variant} "void dif_col_pass_${_adm_variant}<@T@, @FWD@, @R@>(const std::complex<@T@>*, std::size_t, @T@*, @T@*, std::size_t, std::size_t, std::size_t, const @T@*, const @T@*)")
endforeach()
adm_radix_block(ADM_BLOCK_col "extern template ${_adm_pass};\nextern template ${_adm_first};"
                "extern template ${_adm_first_staged};")
adm_radix_block(ADM_BLOCK_col_first "template ${_adm_first};" "template ${_adm_first_staged};")
adm_radix_block(ADM_BLOCK_col_mid "template ${_adm_pass};" "")

# The static_asserts of inst_col_mid: in each arm of the target test, dif_radix_set is 2 and the
# radices of the arm, and exactly the staged radices of the arm have dif_staged_radix.
function(adm_radix_check_arm out radices staged)
    string(REPLACE ";" ", " csv "${radices}")
    list(LENGTH staged n_staged)
    adm_radix_lines(staged_lines "static_assert(dif_staged_radix<@R@>);" ${staged})
    set(${out}
        "static_assert(std::is_same_v<dif_radix_set, std::integer_sequence<std::size_t, 2, ${csv}>>);\nstatic_assert(col_staged_count(dif_radix_set{}) == ${n_staged});\n${staged_lines}"
        PARENT_SCOPE)
endfunction()
set(_adm_wide ${ADM_RADICES_NARROW} ${ADM_RADICES_WIDE})
adm_radix_check_arm(_adm_check_wide "${_adm_wide}" "${ADM_RADICES_STAGED}")
adm_radix_check_arm(_adm_check_vsx "${_adm_wide}" "${ADM_RADICES_STAGED_VSX}")
adm_radix_check_arm(_adm_check_narrow "${ADM_RADICES_NARROW}" "")
set(ADM_RADIX_CHECK "#if ${ADM_WIDE_TARGET_COND}\n#if defined(__VSX__)\n${_adm_check_vsx}#else\n${_adm_check_wide}#endif\n#else\n${_adm_check_narrow}#endif\n")
set(_adm_rader "void dif_tape_step_body<@T@, @R@, true>(const @T@*, const @T@*, @T@*, @T@*, const dif_step<@T@>&, const dif_rt<@T@>&)")
adm_radix_lines(ADM_BLOCK_dif_thunks_ip "template ${_adm_rader};" ${ADM_RADER_RADICES})
adm_radix_lines(ADM_BLOCK_dif_thunks_chip "extern template ${_adm_rader};" ${ADM_RADER_RADICES})


# The ISA-dependent engine. ADM_DISPATCH builds it once at the floor and once more per upper
# tier. The shared TUs (one snmalloc state, one probe cache, one set of error key functions and
# the dispatch seam) build only at the floor.
#
# The explicit instantiation TUs: inst_<family>.cpp.in becomes inst_<family>_<f|d>.cpp, with @T@
# float or double. A family of _adm_by_dir splits by direction, into
# inst_<family>_<f|d>_<fwd|inv>.cpp with @FWD@ true or false. The dif_group family splits once
# more, into one TU for each group @IDX@ of dif_tape_groups (dif_driver.hpp): a group count below
# the tuple size fails the link, a count above it fails the compile.
option(ADM_DISPATCH "Add run-time engine tiers above the floor (tier map: cmake/tiers/)" OFF)
set(_adm_types float double)
set(_adm_fwds true false)
set(_adm_dirs fwd inv)
set(_adm_by_dir col col_first dif)
set(ADM_DIF_GROUPS 8)
math(EXPR _adm_dif_last_group "${ADM_DIF_GROUPS} - 1")
set(ADM_TIER_SOURCES "")
function(adm_inst family name)
    if(DEFINED ADM_BLOCK_${family})
        string(CONFIGURE "${ADM_BLOCK_${family}}" ADM_RADIX_BLOCK @ONLY)
    endif()
    configure_file(inst_${family}.cpp.in ${name}.cpp @ONLY)
    set(ADM_TIER_SOURCES ${ADM_TIER_SOURCES} ${CMAKE_CURRENT_BINARY_DIR}/${name}.cpp PARENT_SCOPE)
endfunction()
foreach(family col col_first col_mid dif dif_thunks dif_thunks_ip dif_thunks_chip plan gt nd real)
    foreach(T IN LISTS _adm_types)
        string(SUBSTRING ${T} 0 1 t)
        if(family IN_LIST _adm_by_dir)
            foreach(FWD dir IN ZIP_LISTS _adm_fwds _adm_dirs)
                adm_inst(${family} inst_${family}_${t}_${dir})
            endforeach()
        else()
            adm_inst(${family} inst_${family}_${t})
        endif()
    endforeach()
endforeach()
# The API TUs. @ADM_T_SIMD@ is 0 for long double, which has no axis, strides or r2r plans. Without
# ADM_DISPATCH one TU holds the engine and the public API. With it, the engine TU builds in every
# tier and the public API TU (inst_api_pub_<t>.cpp) builds once, at the floor.
set(ADM_API_SOURCES "")
foreach(T IN ITEMS float double "long double")
    if(T STREQUAL "long double")
        set(t ld)
        set(ADM_T_SIMD 0)
    else()
        string(SUBSTRING ${T} 0 1 t)
        set(ADM_T_SIMD 1)
    endif()
    set(ADM_API_ENGINE 1)
    if(ADM_DISPATCH)
        set(ADM_API_PUBLIC 0)
    else()
        set(ADM_API_PUBLIC 1)
    endif()
    adm_inst(api inst_api_${t})
    if(ADM_DISPATCH)
        set(ADM_API_ENGINE 0)
        set(ADM_API_PUBLIC 1)
        configure_file(inst_api.cpp.in inst_api_pub_${t}.cpp @ONLY)
        list(APPEND ADM_API_SOURCES ${CMAKE_CURRENT_BINARY_DIR}/inst_api_pub_${t}.cpp)
    endif()
endforeach()
set(_adm_api_ld ${CMAKE_CURRENT_BINARY_DIR}/inst_api_ld.cpp)
foreach(T IN LISTS _adm_types)
    string(SUBSTRING ${T} 0 1 t)
    foreach(FWD dir IN ZIP_LISTS _adm_fwds _adm_dirs)
        foreach(IDX RANGE ${_adm_dif_last_group})
            adm_inst(dif_group inst_dif_group_${t}_${dir}_${IDX})
        endforeach()
    endforeach()
endforeach()
if(ADM_DISPATCH)
    if(NOT ADM_TIER_TAGS)
        message(FATAL_ERROR "ADM_DISPATCH has no tiers for ${CMAKE_SYSTEM_PROCESSOR} (cmake/tiers)")
    endif()
    if(NOT ADM_TARGET_ARCH STREQUAL ADM_TIER_FLOOR)
        message(FATAL_ERROR "ADM_DISPATCH needs ADM_TARGET_ARCH=${ADM_TIER_FLOOR} (the floor), not ${ADM_TARGET_ARCH}")
    endif()
    if(CMAKE_INTERPROCEDURAL_OPTIMIZATION)
        message(FATAL_ERROR "ADM_DISPATCH conflicts with CMAKE_INTERPROCEDURAL_OPTIMIZATION: LTO objects hold IR, not machine code, and the tier rename needs machine code")
    endif()
    # llvm-nm/llvm-objcopy preferred; GNU binutils nm/objcopy do the same rename job
    # (cmake/rename_tier.cmake); a tool that cannot do it fails loud there.
    find_program(ADM_TIER_NM NAMES llvm-nm nm)
    find_program(ADM_TIER_OBJCOPY NAMES llvm-objcopy objcopy)
    if(NOT ADM_TIER_NM OR NOT ADM_TIER_OBJCOPY)
        message(FATAL_ERROR "ADM_DISPATCH needs nm and objcopy, llvm or GNU binutils (nm=${ADM_TIER_NM}, objcopy=${ADM_TIER_OBJCOPY})")
    endif()
endif()

# One copy of the engine: the floor target admiral_engine, or one ADM_DISPATCH tier.
function(adm_add_engine name)
    add_library(${name} OBJECT ${ARGN})
    target_compile_features(${name} PRIVATE cxx_std_${ADM_CXX_STANDARD})
    target_include_directories(${name} PRIVATE
        ${PROJECT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${ADM_GENERATED_INCLUDE_DIR})
    target_link_libraries(${name} PRIVATE xsimd poet::poet snmalloc ${ADM_THREADS_LIB})
    target_compile_definitions(${name} PRIVATE ADM_BUILDING)
    # scratch_alloc.cpp reads LD_PRELOAD via std::getenv; Windows CRT deprecates it under every
    # driver.
    if(WIN32)
        target_compile_definitions(${name} PRIVATE _CRT_SECURE_NO_WARNINGS)
    endif()
    adm_apply_build_profile(${name})
endfunction()
if(ADM_DISPATCH)
    adm_add_engine(admiral_engine
        ${ADM_TIER_SOURCES} ${ADM_API_SOURCES} api.cpp errors.cpp scratch_alloc.cpp
        large_route_probe.cpp pool_state.cpp host.cpp twiddle_circle.cpp)
    target_compile_definitions(admiral_engine PRIVATE ADM_DISPATCH)
else()
    adm_add_engine(admiral_engine ${ADM_TIER_SOURCES} scratch_alloc.cpp large_route_probe.cpp
                   pool_state.cpp host.cpp twiddle_circle.cpp)
endif()

include(CheckCXXCompilerFlag)

if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    set(_adm_col_numerics ${ADM_CLANG_OPT}-ffp-contract=on)
    # Overriding -ffast-math here is the whole point of the pin, and newer clangs report it
    # (AppleClang included: its ID is "AppleClang", not "Clang"). Probe for the suppression
    # rather than version-gating so older compilers that do not know it do not choke on it.
    check_cxx_compiler_flag("-Wno-overriding-option" ADM_HAVE_WNO_OVERRIDING_OPTION)
    if(ADM_HAVE_WNO_OVERRIDING_OPTION)
        list(APPEND _adm_col_numerics -Wno-overriding-option)
    endif()
elseif(CMAKE_CXX_COMPILER_ID MATCHES "MSVC")
    # cl takes no pin: a second /fp option is warning D9025, and the bit tests across alignment
    # classes pass under /fp:fast.
elseif(ADM_USE_FAST_MATH)
    message(WARNING "admiral: no fast-math numerics pin for ${CMAKE_CXX_COMPILER_ID}; "
                    "the column engine may not be bit-stable across data alignments")
endif()
set(_adm_col_sources ${ADM_TIER_SOURCES})
list(FILTER _adm_col_sources INCLUDE REGEX "/inst_col_")
set_source_files_properties(${_adm_col_sources} PROPERTIES COMPILE_OPTIONS "${_adm_col_numerics}")

# The power-of-two circle is one constant expression of 65536 entries. The clang family stops its
# constant evaluator at the default step limit; gcc gets its limit below. cl and clang-cl get no
# flag: their TU is empty, because long double has 53 bits there (ADM_POW2_CIRCLE needs 64).
if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|IntelLLVM" AND NOT CMAKE_CXX_COMPILER_FRONTEND_VARIANT STREQUAL "MSVC")
    set_source_files_properties(twiddle_circle.cpp PROPERTIES COMPILE_OPTIONS -fconstexpr-steps=16777216)
endif()

# gcc stops its constant evaluator at 2^25 operations. The circle takes 2^24 to 2^25, and UBSan
# instrumentation takes it past 2^25 (gcc 14.2.0), so gcc gets 2^27.
if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
    set_source_files_properties(twiddle_circle.cpp PROPERTIES COMPILE_OPTIONS -fconstexpr-ops-limit=134217728)
endif()

# The long double engine (dd_fft.hpp) splits values exactly; fast math folds the splits to zero.
# Contraction keeps the 0.5 ulp bound but moves low-order output bits, and the compilers default
# to different modes. Off costs at most 0.5% of the engine's instructions. icpx reassociates by
# default but defines no __FAST_MATH__, so only this flag, not kDdStrictFp, catches it.
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang|IntelLLVM")
    set_property(SOURCE ${_adm_api_ld} APPEND PROPERTY COMPILE_OPTIONS
        ${ADM_CLANG_OPT}-fno-fast-math ${ADM_CLANG_OPT}-ffp-contract=off)
    # Fast math also kept the x87 engine's complex products inline; without it each one calls
    # __mulxc3, and the x87 lines run at half speed.
    check_cxx_compiler_flag("-fcx-limited-range" ADM_HAVE_CX_LIMITED_RANGE)
    if(ADM_USE_FAST_MATH AND ADM_HAVE_CX_LIMITED_RANGE)
        set_property(SOURCE ${_adm_api_ld} APPEND PROPERTY COMPILE_OPTIONS
            ${ADM_CLANG_OPT}-fcx-limited-range)
    endif()
    if(ADM_HAVE_WNO_OVERRIDING_OPTION)
        set_property(SOURCE ${_adm_api_ld} APPEND PROPERTY COMPILE_OPTIONS -Wno-overriding-option)
    endif()
endif()
add_library(admiral_codelets STATIC
    ${ADM_CODELET_GENERATED}
    ${CMAKE_CURRENT_BINARY_DIR}/codelet_dispatch.cpp)

target_compile_features(admiral_codelets PUBLIC cxx_std_${ADM_CXX_STANDARD})
target_include_directories(admiral_codelets PRIVATE
    ${PROJECT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${ADM_GENERATED_INCLUDE_DIR})
target_link_libraries(admiral_codelets PUBLIC xsimd poet::poet)
target_compile_definitions(admiral_codelets PRIVATE ADM_BUILDING)
adm_apply_build_profile(admiral_codelets PUBLIC)

# The engine and the codelets are the only objects a test reaches through, and a test reaches
# admiral::detail. They therefore compile with default visibility, which makes src/*.map the
# only thing that decides the shipped ABI; admiral.map names the public entities for exactly
# that reason. ELF only: a PE has no visibility attribute and admiral_internal is not a DLL.
if(NOT WIN32)
    foreach(target admiral_engine admiral_codelets)
        set_target_properties(${target} PROPERTIES CXX_VISIBILITY_PRESET default)
    endforeach()
endif()

# ADM_DISPATCH: the floor is ADM_TARGET_ARCH=${ADM_TIER_FLOOR}. The engine and the codelets build
# once at the floor and once more per tier. cmake/rename_tier.cmake then gives every symbol that a
# tier defines, except the tier entry and @feat.00, the prefix admiral_<tag>_, so no symbol of one
# tier can bind to another. The rename covers local symbols too: a local COMDAT group signature
# binds a tier's groups to the floor's by name at link time (check_dispatch.sh (a) pins the prefixed
# state). The per-source COMPILE_OPTIONS of this file (the col pin and the inst_api_ld strict-FP
# set) ride the tier copies through CMake's directory-scoped source properties; check (g) asserts
# this per tier from compile_commands.json. The plan.hpp probe keeps its header static: one tier runs
# per process, and the probe result is ISA-specific, so each tier holds its own copy. The state that
# pools of the tier and of the floor share is in pool_state.cpp, and the host facts are in host.cpp.
set(ADM_TIER_OBJECTS "")
if(ADM_DISPATCH)
    if(MSVC)
        set(_adm_obj_ext .obj)
    else()
        set(_adm_obj_ext .o)
    endif()
    file(GENERATE OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/floor.list
         CONTENT "$<JOIN:$<TARGET_OBJECTS:admiral_engine>,\n>\n$<JOIN:$<TARGET_OBJECTS:admiral_codelets>,\n>\n"
         NEWLINE_STYLE LF)
    foreach(tag ${ADM_TIER_TAGS})
        set(eng admiral_engine_${tag})
        adm_add_engine(${eng} ${ADM_TIER_SOURCES} ${ADM_CODELET_GENERATED}
                       ${CMAKE_CURRENT_BINARY_DIR}/codelet_dispatch.cpp)
        target_compile_definitions(${eng} PRIVATE ADM_DISPATCH ADM_STATIC_DEFINE)
        # The tier flag library comes after the profile, so its -march wins over the floor's.
        add_library(admiral_tier_${tag}_flags INTERFACE)
        target_compile_options(admiral_tier_${tag}_flags INTERFACE ${_adm_tier_flag_${tag}})
        target_link_libraries(${eng} PRIVATE admiral_tier_${tag}_flags)
        if(NOT WIN32)
            set_target_properties(${eng} PROPERTIES CXX_VISIBILITY_PRESET default)
        endif()

        file(GENERATE OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/tier_${tag}.list
             CONTENT "$<JOIN:$<TARGET_OBJECTS:${eng}>,\n>\n"
             NEWLINE_STYLE LF)
        set(renamed "")
        foreach(src ${ADM_TIER_SOURCES} ${ADM_CODELET_GENERATED}
                    ${CMAKE_CURRENT_BINARY_DIR}/codelet_dispatch.cpp)
            get_filename_component(base ${src} NAME)
            list(APPEND renamed ${CMAKE_CURRENT_BINARY_DIR}/tier_${tag}/${base}${_adm_obj_ext})
        endforeach()
        add_custom_command(OUTPUT ${renamed}
            COMMAND ${CMAKE_COMMAND}
                    -DNM=${ADM_TIER_NM} -DOBJCOPY=${ADM_TIER_OBJCOPY}
                    -DTAG=${tag} -DLIST=${CMAKE_CURRENT_BINARY_DIR}/tier_${tag}.list
                    -DOUT=${CMAKE_CURRENT_BINARY_DIR}/tier_${tag}
                    -P ${CMAKE_CURRENT_SOURCE_DIR}/../cmake/rename_tier.cmake
            DEPENDS ${eng} $<TARGET_OBJECTS:${eng}> ${CMAKE_CURRENT_BINARY_DIR}/tier_${tag}.list
                    ${CMAKE_CURRENT_SOURCE_DIR}/../cmake/rename_tier.cmake
            VERBATIM)
        list(APPEND ADM_TIER_OBJECTS ${renamed})
    endforeach()
endif()

adm_add_surface(admiral
    VERSION_SCRIPT admiral.map
    EXPORT_NAME admiral)

adm_add_surface(admiral_c
    SOURCE c_api.cpp
    VERSION_SCRIPT admiral_c.map
    EXPORT_NAME admiral_c)

adm_add_surface(admiral_fftw
    SOURCE fftw_compat.cpp
    VERSION_SCRIPT admiral_fftw.map
    EXPORT_NAME fftw)
# fftw_compat.cpp calls dlsym on POSIX. CMAKE_DL_LIBS is empty on Windows.
target_link_libraries(admiral_fftw PRIVATE ${CMAKE_DL_LIBS})
target_link_libraries(admiral_fftw_static PUBLIC ${CMAKE_DL_LIBS})
target_link_libraries(admiral_fftw_objects INTERFACE ${CMAKE_DL_LIBS})

# One shared library, built once from the engine objects, linked by every consumer in this
# tree. As an archive it pasted the whole engine into each consumer instead.
#
# ELF ONLY, for two independent reasons. A PE export table holds at most 65535 entries and the
# engine carries far more template instantiations than that, so WINDOWS_EXPORT_ALL_SYMBOLS
# fails the link outright with LNK1189. And a DLL gives the engine its own CRT heap, which is
# the quantity "soa_scratch: small-n execute uses zero heap allocations" counts from the test
# executable. Windows keeps the INTERFACE target, which is what it built before.
if(WIN32)
    add_library(admiral_internal INTERFACE)
    set(adm_internal_scope INTERFACE)
    target_sources(admiral_internal INTERFACE
        $<TARGET_OBJECTS:admiral_engine>
        ${ADM_TIER_OBJECTS})
    target_link_libraries(admiral_internal INTERFACE admiral_codelets)
else()
    add_library(admiral_internal SHARED
        $<TARGET_OBJECTS:admiral_engine>
        $<TARGET_OBJECTS:admiral_codelets>
        ${ADM_TIER_OBJECTS})
    set(adm_internal_scope PUBLIC)
    # -Bsymbolic-functions binds the library's own cross-TU calls directly, the way the version
    # script already does inside the shipped surfaces, so only a consumer's entry call takes a
    # PLT hop. It leaves data symbols global, so a function-local static keeps one instance per
    # process.
    check_linker_flag(CXX "LINKER:-Bsymbolic-functions" ADM_HAVE_BSYMBOLIC_FUNCTIONS)
    if(ADM_HAVE_BSYMBOLIC_FUNCTIONS)
        target_link_options(admiral_internal PRIVATE "LINKER:-Bsymbolic-functions")
    endif()
endif()
target_include_directories(admiral_internal ${adm_internal_scope}
    ${PROJECT_SOURCE_DIR}/include
    ${ADM_GENERATED_INCLUDE_DIR})
target_compile_features(admiral_internal ${adm_internal_scope} cxx_std_${ADM_CXX_STANDARD})
# Consumers link the engine itself, not the shipped surface, so their headers must not say
# dllimport.
target_compile_definitions(admiral_internal ${adm_internal_scope} ADM_STATIC_DEFINE)
target_link_libraries(admiral_internal ${adm_internal_scope}
    xsimd poet::poet ${ADM_THREADS_LIB})
if(TARGET admiral_optimization_flags)
    target_link_libraries(admiral_internal ${adm_internal_scope} admiral_optimization_flags)
endif()

if(PROJECT_IS_TOP_LEVEL)
    include(${CMAKE_CURRENT_SOURCE_DIR}/Install.cmake)
endif()

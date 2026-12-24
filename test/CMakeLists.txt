
set(ADM_TEST_SOURCES
    kernels/test_granule.cpp
    kernels/test_ct_root.cpp
    kernels/test_dag_census.cpp
    transforms/test_threads.cpp
    transforms/test_real_lazy.cpp
    transforms/test_alloc.cpp
    transforms/test_stack.cpp
    kernels/test_iterative.cpp
    transforms/test_nd.cpp
    transforms/test_fct.cpp
    accuracy/test_sweeps.cpp
    transforms/test_bluestein_band.cpp
    transforms/test_thread_request.cpp
    transforms/test_route_forced.cpp
    kernels/test_codelet.cpp
    api/test_api_cxx.cpp
    api/test_api_c.cpp
    api/test_api_c_errors.cpp
    api/test_api_fftw.cpp
    kernels/test_ct_math.cpp
    kernels/test_twiddle_circle.cpp
    kernels/test_sized_walk.cpp
    kernels/test_factor_plan.cpp
    kernels/test_cxx_compat.cpp
    kernels/test_simd_swizzle.cpp
    transforms/test_plan.cpp
    transforms/test_axis.cpp
    transforms/test_cpu_cache.cpp
    transforms/test_strides.cpp
    transforms/test_large_align.cpp
    transforms/test_align_det.cpp
    transforms/test_generic_pass.cpp
    transforms/test_r2r.cpp
    accuracy/test_ulp.cpp
    accuracy/test_norm_gate.cpp
    accuracy/test_analytical.cpp
    accuracy/test_long_double.cpp
    accuracy/test_dd_ct_catalog.cpp
    accuracy/test_dd_rader.cpp
)

if(NOT ADM_ENABLE_THREADS)
    list(REMOVE_ITEM ADM_TEST_SOURCES transforms/test_threads.cpp)
endif()

list(APPEND CMAKE_MODULE_PATH ${Catch2_SOURCE_DIR}/extras)
include(Catch)

get_target_property(CATCH2_INCLUDE_DIRS Catch2::Catch2WithMain INTERFACE_INCLUDE_DIRECTORIES)

set(ADM_TEST_EXTRA_LIBS_test_api_c          admiral_c_objects)
set(ADM_TEST_EXTRA_LIBS_test_api_c_errors   admiral_c_objects)
set(ADM_TEST_EXTRA_LIBS_test_api_fftw       admiral_fftw_objects)

# The granule dialect's drivers are src-private; the test reaches them by the same path
# the engine does. The poison twin compiles the same source with one deliberately
# lane-flipped radix-3 pool entry and must fail its direct-DFT gates: it is the suite's
# committed positive control on the dialect's constant folding.
set(ADM_TEST_EXTRA_INCLUDES_test_granule        ${PROJECT_SOURCE_DIR}/src)
set(ADM_TEST_EXTRA_INCLUDES_test_granule_poison ${PROJECT_SOURCE_DIR}/src)
# test_thread_request builds the batch and r2r plan bodies of src/cpp_api.hpp.
set(ADM_TEST_EXTRA_INCLUDES_test_thread_request        ${PROJECT_SOURCE_DIR}/src)
set(ADM_TEST_EXTRA_INCLUDES_test_thread_request_poison ${PROJECT_SOURCE_DIR}/src)

# clang's default constant-evaluation budgets cap library code, not whole-lattice test
# sweeps: test_ct_root folds an 8-chunk 512-den lattice at namespace scope (clang 19:
# "constexpr evaluation hit maximum step limit", default -fconstexpr-steps=1048576) and
# test_dag_census folds a 405-argument push_turn comma chain ("use -fbracket-depth=N",
# default 256). gcc's defaults cover the same TUs unaided. Carrying the two flags on the
# targets covers every preset. 1024 is 2.5x the largest fold (dens<...> max 405).
# clang-cl reads GNU-style -f options only behind the /clang: escape, so excluding Windows
# left clang-cl on the default budgets and it fails both TUs there.
if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    set(adm_clang_arg "")
    if(CMAKE_CXX_COMPILER_FRONTEND_VARIANT STREQUAL "MSVC")
        set(adm_clang_arg "/clang:")
    endif()
    set(ADM_TEST_EXTRA_OPTIONS_test_ct_root ${adm_clang_arg}-fconstexpr-steps=100000000)
    set(ADM_TEST_EXTRA_OPTIONS_test_dag_census ${adm_clang_arg}-fbracket-depth=1024)
    # The poison twins fold the same constructs, so they need the same budgets.
    set(ADM_TEST_EXTRA_OPTIONS_test_ct_root_poison ${ADM_TEST_EXTRA_OPTIONS_test_ct_root})
    set(ADM_TEST_EXTRA_OPTIONS_test_dag_census_poison ${ADM_TEST_EXTRA_OPTIONS_test_dag_census})
    unset(adm_clang_arg)
elseif(CMAKE_CXX_COMPILER_ID STREQUAL "MSVC")
    # The lattice fold busts cl's constexpr step limit too (cl 19.45, C2131); clang's budget.
    set(ADM_TEST_EXTRA_OPTIONS_test_ct_root /constexpr:steps100000000)
    set(ADM_TEST_EXTRA_OPTIONS_test_ct_root_poison ${ADM_TEST_EXTRA_OPTIONS_test_ct_root})
endif()

# The three poison twins and the first three entries of ADM_TEST_SOURCES are the six longest
# TUs in the suite; on the cold windows cells they run 150-650 s each. Ninja dispatches ready
# edges in declaration order, so declared last they compile alone after everything else has
# drained, and the job's wall clock is their sum. Declared first they overlap the rest.

# Registers one test binary: the executable, the per-name ADM_TEST_EXTRA_*_<name>
# includes/options/libs (set above), the Catch2 includes, and the optional
# project_warnings linkage. A plain test is registered through
# catch_discover_tests. POISON <def> instead compiles a positive-control twin with
# -D<def>=1 and registers the whole binary through add_test with WILL_FAIL TRUE: the
# poisoned invariant makes the binary exit nonzero, so a poison build that PASSES
# proves the guarded check cannot fail and the control goes red. ARCH_GATE registers
# the poison only where the dialect it guards exists.
function(adm_add_test name source)
    cmake_parse_arguments(ADM_T "ARCH_GATE" "POISON" "" ${ARGN})

    add_executable(${name} ${source} ${CMAKE_CURRENT_SOURCE_DIR}/tier_select.cpp)
    target_include_directories(${name} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}
        ${ADM_TEST_EXTRA_INCLUDES_${name}})
    if(ADM_T_POISON)
        target_compile_definitions(${name} PRIVATE ${ADM_T_POISON}=1)
    endif()
    target_compile_options(${name} PRIVATE ${ADM_TEST_EXTRA_OPTIONS_${name}})
    if(ADM_DISPATCH)
        target_compile_definitions(${name} PRIVATE ADM_DISPATCH)
        target_include_directories(${name} PRIVATE ${PROJECT_SOURCE_DIR}/src)
    endif()

    target_link_libraries(${name}
        PRIVATE
            admiral_internal
            ${ADM_TEST_EXTRA_LIBS_${name}}
            $<BUILD_INTERFACE:Catch2::Catch2WithMain>
    )

    if(CATCH2_INCLUDE_DIRS)
        target_include_directories(${name} SYSTEM PRIVATE ${CATCH2_INCLUDE_DIRS})
    endif()

    if(TARGET project_warnings)
        target_link_libraries(${name} PRIVATE project_warnings)
    endif()

    if(ADM_T_POISON)
        if(ADM_T_ARCH_GATE)
            # The control exists only where the dialect does: at v2-and-below the family
            # compiles out and this binary's checks are all skipped, so a WILL_FAIL entry
            # would mis-assert on a healthy build. The arch string is the configure-time
            # proxy for kGranuleFmaddsub. `native' only counts on x86: on ARM/Power it
            # never carries FMA3, so the dialect (XSIMD_WITH_FMA3_SSE/_AVX) compiles out
            # there too and the poison twin trivially exits 0.
            if(ADM_TARGET_ARCH MATCHES "^(native|x86-64-v3|x86-64-v4)$" AND
               CMAKE_SYSTEM_PROCESSOR MATCHES "^([xX]86|AMD64|amd64)")
                add_test(NAME ${name} COMMAND ${name})
                set_tests_properties(${name} PROPERTIES WILL_FAIL TRUE)
            endif()
        else()
            add_test(NAME ${name} COMMAND ${name})
            set_tests_properties(${name} PROPERTIES WILL_FAIL TRUE)
        endif()
        return()
    endif()

    # Catch2 tags become ctest labels. qemu and valgrind skip the emu-skip label.
    # The probe-smoke case reads up to 23.4 s under sanitizers, valgrind and sde; 90 s bounds it.
    # Under qemu-user the same probe measured 66.5 s solo on s390x with xsimd::emulated, and ctest
    # -j2 contention carries it past 90 s; 600 s bounds it there.
    if(name STREQUAL "test_route_forced")
        if(CMAKE_CROSSCOMPILING)
            catch_discover_tests(${name} ADD_TAGS_AS_LABELS PROPERTIES TIMEOUT 600)
        else()
            catch_discover_tests(${name} ADD_TAGS_AS_LABELS PROPERTIES TIMEOUT 90)
        endif()
    elseif(name STREQUAL "test_threads" AND CMAKE_SYSTEM_NAME STREQUAL "Linux"
           AND NOT CMAKE_SYSTEM_PROCESSOR STREQUAL "wasm32")
        # The [spin] cases time the workers against the clock, so no other test runs beside them.
        # Only Linux has them (emcc sets the system name Linux too, but builds without threads),
        # and a discovery that finds no case fails.
        catch_discover_tests(${name} ADD_TAGS_AS_LABELS TEST_SPEC "~[spin]")
        catch_discover_tests(${name} ADD_TAGS_AS_LABELS TEST_SPEC "[spin]" PROPERTIES RUN_SERIAL TRUE)
    else()
        catch_discover_tests(${name} ADD_TAGS_AS_LABELS)
    endif()
endfunction()

# Positive control for the granule constant folding. Under ADM_GRANULE_TEST_POISON every
# check that routes a radix-3 stage (N in {9, 12, 15, 24}) fails its direct-DFT gate, so
# the binary exits nonzero; WILL_FAIL makes that the asserted outcome. A poison build
# that PASSES would prove the folding cannot fail and this control would go red.
# The arch gate is inside adm_add_test.
adm_add_test(test_granule_poison kernels/test_granule.cpp
    POISON ADM_GRANULE_TEST_POISON ARCH_GATE)

# Positive control for the root-form classifier. Under ADM_CT_ROOT_POISON the classifier
# swaps the two diagonal classes, so the lattice's fold-agreement check fails and the binary
# exits nonzero; WILL_FAIL makes that the asserted outcome. No arch gate: classification is
# ISA-free integer arithmetic, so the dialect's v3+ gate for the granule control does not
# apply here.
adm_add_test(test_ct_root_poison kernels/test_ct_root.cpp POISON ADM_CT_ROOT_POISON)

# Positive control for the DAG census comparator. Under ADM_DAG_TEST_POISON the
# expected-count helper returns its oracle biased by +1, so the census REQUIREs fail and
# the binary exits nonzero; WILL_FAIL makes that the asserted outcome. No arch gate: the
# sym dialect records nodes identically at every ISA, and the oracle bias is ISA-free.
adm_add_test(test_dag_census_poison kernels/test_dag_census.cpp POISON ADM_DAG_TEST_POISON)

# Positive control for the Bluestein band ceiling. Under ADM_BAND_TEST_POISON the test applies
# the `<=` rule of fits_l3, so the edge at three pads == L3 fails and the binary exits nonzero;
# WILL_FAIL makes that the asserted outcome. No arch gate: the rule is integer arithmetic.
adm_add_test(test_bluestein_band_poison transforms/test_bluestein_band.cpp
    POISON ADM_BAND_TEST_POISON)

# Positive control for the explicit thread count. Under ADM_THREAD_REQUEST_POISON the test
# expects the pools of the other build (threaded or serial), so its pool checks fail and the
# binary exits nonzero; WILL_FAIL makes that the asserted outcome.
adm_add_test(test_thread_request_poison transforms/test_thread_request.cpp
    POISON ADM_THREAD_REQUEST_POISON)

foreach(test_src IN LISTS ADM_TEST_SOURCES)
    get_filename_component(test_name ${test_src} NAME_WE)
    adm_add_test(${test_name} ${test_src})
endforeach()

# The engine's fast-math flag set on one test TU: on the narrow long double cells the engine
# compiles sincos_turns_fold_dbl under fast math, and this build runs the fold in that codegen
# on every platform. The TU carries no libm reference (its dd reference is pinned itself), so
# reference.hpp's no-fast-math guard does not apply there. With ADM_USE_FAST_MATH off the
# flags are empty and the case degenerates to the precise check: still correct, no pin test.
add_executable(test_fold_fast kernels/test_fold_fast.cpp ${CMAKE_CURRENT_SOURCE_DIR}/tier_select.cpp)
target_include_directories(test_fold_fast PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(test_fold_fast
    PRIVATE
        admiral_internal
        admiral_fast_math_flags
        $<BUILD_INTERFACE:Catch2::Catch2WithMain>
    )
if(CATCH2_INCLUDE_DIRS)
    target_include_directories(test_fold_fast SYSTEM PRIVATE ${CATCH2_INCLUDE_DIRS})
endif()
if(TARGET project_warnings)
    target_link_libraries(test_fold_fast PRIVATE project_warnings)
endif()
catch_discover_tests(test_fold_fast ADD_TAGS_AS_LABELS)

# The circle bit test under the engine's fast-math flags: the series fold must fold
# to the same bits there, so one flipped flag or table bit fails this twin too.
add_executable(test_twiddle_circle_fast kernels/test_twiddle_circle.cpp ${CMAKE_CURRENT_SOURCE_DIR}/tier_select.cpp)
target_include_directories(test_twiddle_circle_fast PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(test_twiddle_circle_fast
    PRIVATE
        admiral_internal
        admiral_fast_math_flags
        $<BUILD_INTERFACE:Catch2::Catch2WithMain>
    )
if(CATCH2_INCLUDE_DIRS)
    target_include_directories(test_twiddle_circle_fast SYSTEM PRIVATE ${CATCH2_INCLUDE_DIRS})
endif()
if(TARGET project_warnings)
    target_link_libraries(test_twiddle_circle_fast PRIVATE project_warnings)
endif()
catch_discover_tests(test_twiddle_circle_fast ADD_TAGS_AS_LABELS)

# The run-time tier pick: ADM_EXPECT_TIER names the arch the library's own dispatch must
# choose. CI runs it under the SDE models. Plain add_test: its own main must not be probed by
# catch_discover_tests.
if(ADM_DISPATCH)
    add_executable(test_dispatch api/test_dispatch.cpp ${CMAKE_CURRENT_SOURCE_DIR}/tier_select.cpp)
    target_include_directories(test_dispatch PRIVATE ${PROJECT_SOURCE_DIR}/src)
    target_compile_definitions(test_dispatch PRIVATE ADM_DISPATCH)
    target_link_libraries(test_dispatch PRIVATE admiral_internal)
    add_test(NAME test_dispatch COMMAND test_dispatch)
    set_tests_properties(test_dispatch PROPERTIES SKIP_RETURN_CODE 2)
endif()

# Binding rule 4 sweep: the nondet2 `align_sweep.cpp` protocol, one run per dispatch tier of
# this build. Every (in_off, out_off) in {0..120 step 8}^2 must give bit-identical output and
# any differing cell exits non-zero. ADM_TEST_TIER pins the tier through tier_select.cpp; a
# tier the runner lacks exits 2 and that entry skips. Its own main: not a Catch2 TU (the
# test_dispatch rule).
add_executable(test_align_sweep transforms/test_align_sweep.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/tier_select.cpp)
target_include_directories(test_align_sweep PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
if(ADM_DISPATCH)
    target_compile_definitions(test_align_sweep PRIVATE ADM_DISPATCH)
    target_include_directories(test_align_sweep PRIVATE ${PROJECT_SOURCE_DIR}/src)
endif()
target_link_libraries(test_align_sweep PRIVATE admiral_internal)
if(TARGET project_warnings)
    target_link_libraries(test_align_sweep PRIVATE project_warnings)
endif()
add_test(NAME test_align_sweep COMMAND test_align_sweep)
set_tests_properties(test_align_sweep PROPERTIES LABELS emu-skip)
if(ADM_DISPATCH)
    foreach(tag IN LISTS ADM_TIER_TAGS)
        add_test(NAME test_align_sweep.${tag} COMMAND test_align_sweep)
        set_tests_properties(test_align_sweep.${tag} PROPERTIES
            ENVIRONMENT "ADM_TEST_TIER=${tag}" SKIP_RETURN_CODE 2)
    endforeach()
endif()

# Bit-identity digest driver (test/digest). scripts/validate.sh's `digest` arm builds
# this target in two builds -- shipped and ADM_USE_FAST_MATH=OFF -- and diffs both
# against the committed goldens in test/digest/golden. It registers NO ctest test: the
# gate is the two-build comparison the arm performs, and a ctest entry has no second
# build to compare against. Public API only, so it links the shipped surface.
add_executable(admiral_digest digest/digest.cpp)
target_link_libraries(admiral_digest PRIVATE admiral::admiral)
# The planner reads the host cache sizes. pin_host.cpp gives the golden host values on Linux.
# It binds through the dynamic linker (dlsym, memfd_create, glibc names), which Emscripten lacks.
if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND NOT CMAKE_SYSTEM_PROCESSOR MATCHES "^wasm")
    set(ADM_PIN_HOST ON)
endif()
if(ADM_PIN_HOST)
    target_sources(admiral_digest PRIVATE digest/pin_host.cpp)
    # A sanitizer runtime calls sysconf while it starts, before instrumented code can run.
    set_source_files_properties(digest/pin_host.cpp PROPERTIES COMPILE_OPTIONS -fno-sanitize=all)
    target_link_libraries(admiral_digest PRIVATE ${CMAKE_DL_LIBS})
    set_target_properties(admiral_digest PROPERTIES ENABLE_EXPORTS ON)
    add_executable(test_pin_host digest/pin_host_check.cpp digest/pin_host.cpp)
    target_link_libraries(test_pin_host PRIVATE ${CMAKE_DL_LIBS})
    add_test(NAME test_pin_host COMMAND test_pin_host)
endif()
if(TARGET project_warnings)
    target_link_libraries(admiral_digest PRIVATE project_warnings)
endif()

# ELF only: `nm -D` reads a dynamic symbol table, which a PE DLL does not have, and the
# patterns below are Itanium mangling. On Windows llvm-nm reports
# `File format has no dynamic symbol table` and the gate fails on a healthy library. A wasm
# object (Emscripten's emulated shared library) has no such table either.
find_program(ADM_NM NAMES ${CMAKE_NM} nm)
if(ADM_NM AND ADM_HAVE_VERSION_SCRIPT AND NOT WIN32 AND NOT CMAKE_SYSTEM_PROCESSOR MATCHES "^wasm")
    foreach(row
        "admiral;^_Z[A-Z]+7admiral(4plan|5error|7forward|7inverse|8plan_r2[cr]|9axis_plan|10size_error|12strides_plan|14internal_error|17unsupported_error);_ZN7admiral7forwardI|_ZN7admiral7inverseI|_ZN7admiral4planI|_ZN7admiral9axis_planI|_ZN7admiral12strides_planI|_ZN7admiral8plan_r2cI|_ZN7admiral8plan_r2rI|_ZTIN7admiral5error|_ZTIN7admiral10size_error|_ZTIN7admiral14internal_error|_ZTIN7admiral17unsupported_error"
        "admiral_c;^(adm|admf)_;adm_plan_nd|adm_plan_execute_forward|adm_r2c_nd|admf_plan_nd|admf_plan_execute_forward"
        "admiral_fftw;^fftw[f]?_;fftw_plan_dft_1d|fftw_execute|fftwf_plan_dft_1d")
        list(GET row 0 lib)
        list(GET row 1 pattern)
        list(GET row 2 required)
        add_test(NAME exported_symbols.${lib}
            COMMAND ${CMAKE_COMMAND}
                -DNM=${ADM_NM}
                -DLIB=$<TARGET_FILE:${lib}>
                -DPATTERN=${pattern}
                -DREQUIRED=${required}
                -P ${PROJECT_SOURCE_DIR}/cmake/CheckExportedSymbols.cmake)
    endforeach()
else()
    message(STATUS "ABI export gate: SKIPPED (nm=${ADM_NM}, version-script=${ADM_HAVE_VERSION_SCRIPT}, "
                   "win32=${WIN32})")
endif()

# Route census: the planner decision for n = 2..4096 and the large sizes, against the committed
# golden of this register width. pin_host.cpp fixes the host cache inputs, as in the digest.
# Each cache view of pin_host.cpp is one more process (the planner reads the caches once) that
# runs the route census case with ADM_PIN_VIEW=<view>.
# Batch census: the pool width of the batch plans. ADM_PIN_THREADS also fixes the thread topology.
# Positive controls: each poison twin moves one input of a census. The twin passes only when the
# golden compare of that census reports differing lines. Only x86_64 must have goldens, and a
# trimmed catalog (sanitizers) skips the compare, so no twin runs there.
if(ADM_PIN_HOST)
    set(adm_census_targets test_route_census)
    adm_add_test(test_route_census transforms/test_route_census.cpp)
    if(NOT ADM_CODELET_CATALOG_TRIMMED AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$")
        set(adm_census_poisons route)
        if(ADM_ENABLE_THREADS)
            list(APPEND adm_census_poisons batch)
        endif()
        foreach(kind ${adm_census_poisons})
            string(TOUPPER ${kind} KIND)
            adm_add_test(test_route_census_poison_${kind} transforms/test_route_census.cpp
                POISON ADM_CENSUS_POISON_${KIND})
            set_tests_properties(test_route_census_poison_${kind} PROPERTIES WILL_FAIL FALSE
                PASS_REGULAR_EXPRESSION "${kind}_census[^ ]* differing lines: [1-9]")
            list(APPEND adm_census_targets test_route_census_poison_${kind})
        endforeach()
    endif()
    foreach(census_target ${adm_census_targets})
        target_sources(${census_target} PRIVATE digest/pin_host.cpp)
        # The batch census builds the batch, strides and r2r bodies of src/cpp_api.hpp.
        target_include_directories(${census_target} PRIVATE ${PROJECT_SOURCE_DIR}/src)
        target_link_libraries(${census_target} PRIVATE ${CMAKE_DL_LIBS})
        target_compile_definitions(${census_target} PRIVATE ADM_PIN_THREADS
            ADM_CENSUS_GOLDEN_DIR="${CMAKE_CURRENT_SOURCE_DIR}/transforms/census")
        if(ADM_CODELET_CATALOG_TRIMMED)
            target_compile_definitions(${census_target} PRIVATE ADM_CENSUS_TRIMMED_CATALOG=1)
        endif()
    endforeach()
    # Under qemu a view costs minutes, and only x86_64 and aarch64 have view goldens.
    if(NOT CMAKE_CROSSCOMPILING AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64|aarch64|arm64)$")
        foreach(view l3_8m l3_32m l2_512k)
            add_test(NAME test_route_census.view.${view}
                COMMAND test_route_census "route census equals the golden table")
            set_tests_properties(test_route_census.view.${view} PROPERTIES
                ENVIRONMENT ADM_PIN_VIEW=${view} LABELS "plan;census" SKIP_RETURN_CODE 4)
        endforeach()
        # The base view runs this case too, with an L1D of 48 KiB in place of 32 KiB.
        add_test(NAME test_route_census.l1d_32k
            COMMAND test_route_census "the in-place join reads the L1D size")
        set_tests_properties(test_route_census.l1d_32k PROPERTIES
            ENVIRONMENT ADM_PIN_VIEW=l2_512k LABELS "plan;census")
    endif()
endif()


# The shipped catalog: a straight-line codelet per N in [2, 64], plus the production extras
# below (each a receipted size). Shape the catalog here against a receipt; a -D at configure
# time has no channel in.
set(ADM_CODELET_MAX_N 64)
set(ADM_CODELET_EXTRA_SIZES "120;65;85;143;100;360")

if(CMAKE_CXX_FLAGS MATCHES "fsanitize")
    # A sanitized TU costs ~3 GB and minutes, so the catalog is trimmed. 45 stays in it because
    # the batched leaves roll their block loop only from kManyRollMinBlocks blocks up
    # (include/admiral/detail/codelet.hpp), and 2..16 never reaches that at float: without 45 no
    # sanitizer ever executes the rolled body. 45 rolls with a non-empty remainder block in both
    # precisions at x86-64-v2 (11 + 1 at float, 22 + 1 at double) and still rolls at x86-64-v3.
    set(ADM_CODELET_MAX_N 16)
    set(ADM_CODELET_EXTRA_SIZES "45")
endif()

set(ADM_CODELET_RANGE_SIZES "")
foreach(CODELET_N RANGE 2 ${ADM_CODELET_MAX_N})
    list(APPEND ADM_CODELET_RANGE_SIZES ${CODELET_N})
endforeach()

set(ADM_CODELET_SIZES ${ADM_CODELET_RANGE_SIZES} ${ADM_CODELET_EXTRA_SIZES})
list(REMOVE_DUPLICATES ADM_CODELET_SIZES)
list(SORT ADM_CODELET_SIZES COMPARE NATURAL)
list(GET ADM_CODELET_SIZES -1 ADM_CODELET_MAX)
list(LENGTH ADM_CODELET_SIZES ADM_CODELET_COUNT)
string(REPLACE ";" ", " ADM_CODELET_SIZE_CSV "${ADM_CODELET_SIZES}")
string(REPLACE ";" ", " ADM_CODELET_RANGE_CSV "${ADM_CODELET_RANGE_SIZES}")
set(ADM_CODELET_SEQUENCE "std::integer_sequence<std::size_t, ${ADM_CODELET_RANGE_CSV}>")

set(ADM_CODELET_EXTRA_DISPATCH "")
set(ADM_CODELET_EXTRA_FN "")
set(ADM_CODELET_EXTRA_DISPATCH_MANY "")
set(ADM_CODELET_EXTRA_DISPATCH_MANY_OOP "")
set(ADM_CODELET_EXTRA_DISPATCH_COL "")
set(ADM_CODELET_EXTRA_DISPATCH_TILE "")
foreach(CODELET_N IN LISTS ADM_CODELET_EXTRA_SIZES)
    if(NOT CODELET_N IN_LIST ADM_CODELET_RANGE_SIZES)
        string(APPEND ADM_CODELET_EXTRA_DISPATCH
            "    if (N == ${CODELET_N}) {\n"
            "        codelet_apply<${CODELET_N}, T, Forward>(in, out);\n"
            "        return;\n"
            "    }\n")
        string(APPEND ADM_CODELET_EXTRA_FN
            "    if (N == ${CODELET_N}) return &codelet_apply<${CODELET_N}, T, Forward>;\n")
        string(APPEND ADM_CODELET_EXTRA_DISPATCH_MANY
            "    if (N == ${CODELET_N}) {\n"
            "        codelet_apply_many<${CODELET_N}, T, Forward>(data, nlines, stride, fct);\n"
            "        return;\n"
            "    }\n")
        string(APPEND ADM_CODELET_EXTRA_DISPATCH_MANY_OOP
            "    if (N == ${CODELET_N}) {\n"
            "        codelet_apply_many_oop<${CODELET_N}, T, Forward>(in, out, nlines, in_stride, out_stride, fct);\n"
            "        return;\n"
            "    }\n")
        if(NOT CODELET_N GREATER 64)
            # The col catalog caps at 64: an extra past it has no col_codelet_apply
            # instantiation, so it gets no arm here; the col route never asks for one
            # (make_nd_axis_state gates at kFourStepLeafMax).
            string(APPEND ADM_CODELET_EXTRA_DISPATCH_COL
                "    if (N == ${CODELET_N}) {\n"
                "        if (forward) col_codelet_apply<${CODELET_N}, T, true >(in, in_inner, out, out_inner, ncols, scale);\n"
                "        else         col_codelet_apply<${CODELET_N}, T, false>(in, in_inner, out, out_inner, ncols, scale);\n"
                "        return;\n"
                "    }\n")
            string(APPEND ADM_CODELET_EXTRA_DISPATCH_TILE
                "    if (N == ${CODELET_N}) {\n"
                "        tile_codelet_apply<${CODELET_N}, T>(xre, xim, yre, yim);\n"
                "        return;\n"
                "    }\n")
        endif()
    endif()
endforeach()

set(ADM_GENERATED_INCLUDE_DIR ${CMAKE_CURRENT_BINARY_DIR}/generated/include)
set(ADM_GENERATED_INCLUDE_DIR ${ADM_GENERATED_INCLUDE_DIR} PARENT_SCOPE)
configure_file(
    ${CMAKE_CURRENT_SOURCE_DIR}/codelet_max.hpp.in
    ${ADM_GENERATED_INCLUDE_DIR}/admiral/detail/codelet_max.hpp
    @ONLY)

if(ADM_ENABLE_THREADS)
    set(ADM_THREADS_01 1)
    find_package(Threads REQUIRED)
    set(ADM_THREADS_LIB Threads::Threads)
else()
    set(ADM_THREADS_01 0)
    set(ADM_THREADS_LIB "")
endif()
configure_file(
    ${CMAKE_CURRENT_SOURCE_DIR}/config.hpp.in
    ${ADM_GENERATED_INCLUDE_DIR}/admiral/detail/config.hpp
    @ONLY)

set(ADM_CODELET_GENERATED "")
set(ADM_CODELET_EXTERN "")
foreach(CODELET_N IN LISTS ADM_CODELET_SIZES)
    set(CODELET_COL_INST "")
    set(CODELET_TILE_INST "")
    if(NOT CODELET_N GREATER 64)
        # One string, not four: `set()` with four arguments builds a LIST, and substituting a
        # list into the template joins it with `;`, which clang rejects under -Wextra-semi.
        string(CONCAT CODELET_COL_INST
            "template void col_codelet_apply<${CODELET_N}, float,  true >(const std::complex<float>*, std::size_t, std::complex<float>*, std::size_t, std::size_t, float);\n"
            "template void col_codelet_apply<${CODELET_N}, float,  false>(const std::complex<float>*, std::size_t, std::complex<float>*, std::size_t, std::size_t, float);\n"
            "template void col_codelet_apply<${CODELET_N}, double, true >(const std::complex<double>*, std::size_t, std::complex<double>*, std::size_t, std::size_t, double);\n"
            "template void col_codelet_apply<${CODELET_N}, double, false>(const std::complex<double>*, std::size_t, std::complex<double>*, std::size_t, std::size_t, double);\n")
        string(CONCAT CODELET_TILE_INST
            "template void tile_codelet_apply<${CODELET_N}, float >(const xsimd::batch<float>*, const xsimd::batch<float>*, xsimd::batch<float>*, xsimd::batch<float>*);\n"
            "template void tile_codelet_apply<${CODELET_N}, double>(const xsimd::batch<double>*, const xsimd::batch<double>*, xsimd::batch<double>*, xsimd::batch<double>*);\n")
    endif()
    configure_file(
        ${CMAKE_CURRENT_SOURCE_DIR}/codelet_instance.cpp.in
        ${CMAKE_CURRENT_BINARY_DIR}/codelet_${CODELET_N}.cpp
        @ONLY)
    list(APPEND ADM_CODELET_GENERATED
         ${CMAKE_CURRENT_BINARY_DIR}/codelet_${CODELET_N}.cpp)
        string(APPEND ADM_CODELET_EXTERN
            "extern template void codelet_apply<${CODELET_N}, float,  true >(const std::complex<float>*, std::complex<float>*);\n"
            "extern template void codelet_apply<${CODELET_N}, float,  false>(const std::complex<float>*, std::complex<float>*);\n"
            "extern template void codelet_apply<${CODELET_N}, double, true >(const std::complex<double>*, std::complex<double>*);\n"
            "extern template void codelet_apply<${CODELET_N}, double, false>(const std::complex<double>*, std::complex<double>*);\n"
            "extern template void codelet_apply<${CODELET_N}, float,  false>(const std::complex<float>*,  std::complex<float>*,  float);\n"
            "extern template void codelet_apply<${CODELET_N}, double, false>(const std::complex<double>*, std::complex<double>*, double);\n"
            "extern template void codelet_apply_many<${CODELET_N}, float,  true >(std::complex<float>*,  std::size_t, std::size_t, float);\n"
            "extern template void codelet_apply_many<${CODELET_N}, float,  false>(std::complex<float>*,  std::size_t, std::size_t, float);\n"
            "extern template void codelet_apply_many<${CODELET_N}, double, true >(std::complex<double>*, std::size_t, std::size_t, double);\n"
            "extern template void codelet_apply_many<${CODELET_N}, double, false>(std::complex<double>*, std::size_t, std::size_t, double);\n"
            "extern template void codelet_apply_many_oop<${CODELET_N}, float,  true >(const std::complex<float>*,  std::complex<float>*,  std::size_t, std::size_t, std::size_t, float);\n"
            "extern template void codelet_apply_many_oop<${CODELET_N}, float,  false>(const std::complex<float>*,  std::complex<float>*,  std::size_t, std::size_t, std::size_t, float);\n"
            "extern template void codelet_apply_many_oop<${CODELET_N}, double, true >(const std::complex<double>*, std::complex<double>*, std::size_t, std::size_t, std::size_t, double);\n"
            "extern template void codelet_apply_many_oop<${CODELET_N}, double, false>(const std::complex<double>*, std::complex<double>*, std::size_t, std::size_t, std::size_t, double);\n")
    if(NOT CODELET_N GREATER 64)
        string(APPEND ADM_CODELET_EXTERN
            "extern template void col_codelet_apply<${CODELET_N}, float,  true >(const std::complex<float>*, std::size_t, std::complex<float>*, std::size_t, std::size_t, float);\n"
            "extern template void col_codelet_apply<${CODELET_N}, float,  false>(const std::complex<float>*, std::size_t, std::complex<float>*, std::size_t, std::size_t, float);\n"
            "extern template void col_codelet_apply<${CODELET_N}, double, true >(const std::complex<double>*, std::size_t, std::complex<double>*, std::size_t, std::size_t, double);\n"
            "extern template void col_codelet_apply<${CODELET_N}, double, false>(const std::complex<double>*, std::size_t, std::complex<double>*, std::size_t, std::size_t, double);\n")
    endif()
endforeach()

configure_file(
    ${CMAKE_CURRENT_SOURCE_DIR}/codelet_dispatch.cpp.in
    ${CMAKE_CURRENT_BINARY_DIR}/codelet_dispatch.cpp
    @ONLY)

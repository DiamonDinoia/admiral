
# The shipped catalog: a straight-line codelet per N in [2, 64], plus the production extras
# below (each a receipted size). Shape the catalog here against a receipt; a -D at configure
# time has no channel in.
# Elements. measured: Genoa, 2026-08-13.
set(ADM_CODELET_MAX_N 64)
set(ADM_CODELET_EXTRA_SIZES "120;65;85;143;100;360")

set(ADM_CODELET_CATALOG_TRIMMED OFF)
if(CMAKE_CXX_FLAGS MATCHES "fsanitize")
    set(ADM_CODELET_CATALOG_TRIMMED ON)
    # A sanitized TU costs ~3 GB and minutes, so the catalog is trimmed. 45 stays in it because
    # the batched leaves roll their block loop only from kManyRollMinBlocks blocks up
    # (include/admiral/detail/codelet.hpp), and 2..16 never reaches that at float: without 45 no
    # sanitizer ever executes the rolled body. 45 rolls with a non-empty remainder block in both
    # precisions at x86-64-v2 (11 + 1 at float, 22 + 1 at double) and still rolls at x86-64-v3.
    set(ADM_CODELET_MAX_N 16)
    set(ADM_CODELET_EXTRA_SIZES "45")
endif()
# test/CMakeLists.txt reads it: a trimmed catalog changes the routes of the census.
set(ADM_CODELET_CATALOG_TRIMMED ${ADM_CODELET_CATALOG_TRIMMED} PARENT_SCOPE)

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

# The extras outside the dense range, in the order codelet_dispatch.cpp tests them.
set(ADM_CODELET_EXTRAS ${ADM_CODELET_EXTRA_SIZES})
list(REMOVE_ITEM ADM_CODELET_EXTRAS ${ADM_CODELET_RANGE_SIZES})
list(TRANSFORM ADM_CODELET_EXTRAS PREPEND ", ")
list(JOIN ADM_CODELET_EXTRAS "" ADM_CODELET_EXTRAS)
set(ADM_CODELET_EXTRAS_SEQUENCE "std::integer_sequence<std::size_t${ADM_CODELET_EXTRAS}>")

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

# One TU per catalog size.
set(ADM_CODELET_GENERATED "")
foreach(CODELET_N IN LISTS ADM_CODELET_SIZES)
    configure_file(codelet_instance.cpp.in codelet_${CODELET_N}.cpp @ONLY)
    list(APPEND ADM_CODELET_GENERATED ${CMAKE_CURRENT_BINARY_DIR}/codelet_${CODELET_N}.cpp)
endforeach()

configure_file(
    ${CMAKE_CURRENT_SOURCE_DIR}/codelet_dispatch.cpp.in
    ${CMAKE_CURRENT_BINARY_DIR}/codelet_dispatch.cpp
    @ONLY)

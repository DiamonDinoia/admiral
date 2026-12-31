# scikit-build-core sets SKBUILD_SABI_* for a wheel with the stable ABI (wheel.py-api).
find_package(Python 3.10 REQUIRED COMPONENTS Interpreter Development.Module NumPy
    ${SKBUILD_SABI_COMPONENT})

if(SKBUILD_SABI_VERSION)
    set(_adm_sabi USE_SABI ${SKBUILD_SABI_VERSION})
endif()
Python_add_library(admiral_python MODULE WITH_SOABI ${_adm_sabi} admiral.cpp)
set_target_properties(admiral_python PROPERTIES OUTPUT_NAME admiral)
target_include_directories(admiral_python PRIVATE ${ADM_GENERATED_INCLUDE_DIR})
target_compile_definitions(admiral_python PRIVATE ADM_PYTHON_VERSION="${PROJECT_VERSION}")
target_link_libraries(admiral_python PRIVATE admiral::admiral_static xsimd poet::poet Python::NumPy)
adm_apply_build_profile(admiral_python)
adm_restrict_exports(admiral_python admiral.map)

# The interpreter can load an older libstdc++ than the one of this compiler before the module.
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    check_linker_flag(CXX "-static-libstdc++" ADM_HAVE_STATIC_LIBSTDCXX)
    if(ADM_HAVE_STATIC_LIBSTDCXX)
        target_link_options(admiral_python PRIVATE -static-libstdc++ -static-libgcc)
    endif()
endif()

install(TARGETS admiral_python LIBRARY DESTINATION . COMPONENT python)
install(DIRECTORY admiral-stubs DESTINATION . COMPONENT python)

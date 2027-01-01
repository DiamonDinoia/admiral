# scikit-build-core sets SKBUILD_SABI_* for a wheel with the stable ABI (wheel.py-api).
find_package(Python 3.10 REQUIRED COMPONENTS Interpreter Development.Module NumPy
    ${SKBUILD_SABI_COMPONENT})

if(SKBUILD_SABI_VERSION)
    set(_adm_sabi USE_SABI ${SKBUILD_SABI_VERSION})
endif()
# The stub file holds the docstrings, for the module, for editors and for the manual.
set(_adm_doc ${CMAKE_CURRENT_BINARY_DIR}/docstrings.hpp)
set(_adm_stub ${CMAKE_CURRENT_SOURCE_DIR}/admiral-stubs/__init__.pyi)
add_custom_command(OUTPUT ${_adm_doc}
    COMMAND Python::Interpreter ${CMAKE_CURRENT_SOURCE_DIR}/docstrings.py ${_adm_stub} ${_adm_doc}
    DEPENDS docstrings.py ${_adm_stub}
    VERBATIM)
Python_add_library(admiral_python MODULE WITH_SOABI ${_adm_sabi} admiral.cpp ${_adm_doc})
set_target_properties(admiral_python PROPERTIES OUTPUT_NAME admiral)
target_include_directories(admiral_python PRIVATE ${ADM_GENERATED_INCLUDE_DIR}
    ${CMAKE_CURRENT_BINARY_DIR})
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
    # Drops the template copies that the module never calls.
    target_link_options(admiral_python PRIVATE LINKER:--gc-sections)
endif()

install(TARGETS admiral_python LIBRARY DESTINATION . COMPONENT python)
install(DIRECTORY admiral-stubs DESTINATION . COMPONENT python)

# The module contains code of these libraries, and their licenses require the text in the wheel.
if(SKBUILD)
    foreach(_dep xsimd poet snmalloc)
        install(FILES ${${_dep}_SOURCE_DIR}/LICENSE
            DESTINATION ${SKBUILD_METADATA_DIR}/licenses/${_dep} COMPONENT python)
    endforeach()
endif()

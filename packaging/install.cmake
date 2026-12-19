# Keep the application component separate from ggml's development install.
# Installing the targets preserves Linux SONAME links and fixes their RPATHs.
target_compile_definitions(pf PRIVATE PF_PORTABLE_LAYOUT)
set_target_properties(pf-cli PROPERTIES INSTALL_RPATH "$ORIGIN/lib")
set_target_properties(ggml PROPERTIES INSTALL_RPATH "$ORIGIN")
install(TARGETS pf-cli ggml ggml-base
    RUNTIME DESTINATION . COMPONENT app
    LIBRARY DESTINATION lib COMPONENT app NAMELINK_SKIP)

get_property(cpu_modules DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/ggml/src" PROPERTY BUILDSYSTEM_TARGETS)
list(FILTER cpu_modules INCLUDE REGEX "^ggml-cpu-")
foreach(module IN LISTS cpu_modules)
    get_target_property(kind ${module} TYPE)
    if (kind STREQUAL "MODULE_LIBRARY")
        set_target_properties(${module} PROPERTIES INSTALL_RPATH "$ORIGIN")
        install(TARGETS ${module} LIBRARY DESTINATION lib COMPONENT app)
    endif()
endforeach()

if (WIN32)
    install(TARGETS privacy-filter-jp RUNTIME DESTINATION . COMPONENT app)
    if (MSVC)
        set(CMAKE_INSTALL_OPENMP_LIBRARIES TRUE)
        set(CMAKE_INSTALL_SYSTEM_RUNTIME_DESTINATION ".")
        set(CMAKE_INSTALL_SYSTEM_RUNTIME_COMPONENT app)
        include(InstallRequiredSystemLibraries)
    endif()
endif()

configure_file(packaging/START.txt.in generated/START.txt @ONLY)
install(FILES "${CMAKE_CURRENT_BINARY_DIR}/generated/START.txt" packaging/model.json
    packaging/sample.txt packaging/scan_doc_ja.txt DESTINATION . COMPONENT app)
install(FILES LICENSE DESTINATION licenses COMPONENT app)
install(FILES ggml/LICENSE DESTINATION licenses RENAME ggml.txt COMPONENT app)
install(FILES third_party/json11/LICENSE.txt DESTINATION licenses RENAME json11.txt COMPONENT app)

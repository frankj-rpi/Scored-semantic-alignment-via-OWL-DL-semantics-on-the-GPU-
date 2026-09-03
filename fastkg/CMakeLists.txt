cmake_minimum_required(VERSION 3.24)
project(fastkg LANGUAGES CXX C)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(PYBIND11_FINDPYTHON ON)
find_package(pybind11 CONFIG REQUIRED)


# ---------------------------------------------------------------------------
# Raptor2
# ---------------------------------------------------------------------------

if(WIN32)

    # Vendored MSVC/x64 build of Raptor2.
    set(RAPTOR2_ROOT "${CMAKE_CURRENT_SOURCE_DIR}")

    add_library(Raptor2::Raptor2 SHARED IMPORTED)

    set_target_properties(Raptor2::Raptor2 PROPERTIES
        IMPORTED_IMPLIB
            "${RAPTOR2_ROOT}/lib/windows-x64/raptor2.lib"

        IMPORTED_LOCATION
            "${RAPTOR2_ROOT}/lib/windows-x64/raptor2.dll"

        INTERFACE_INCLUDE_DIRECTORIES
            "${RAPTOR2_ROOT}/include"
    )

else()

    # Unix-like systems: use the installed raptor2 pkg-config package.
    find_package(PkgConfig REQUIRED)
    pkg_check_modules(RAPTOR2 REQUIRED IMPORTED_TARGET raptor2)

    add_library(Raptor2::Raptor2 ALIAS PkgConfig::RAPTOR2)

endif()


# ---------------------------------------------------------------------------
# Python extension
# ---------------------------------------------------------------------------

pybind11_add_module(_fastkg
    src/fastkg.cpp
    src/raptor_loader.cpp
)

target_include_directories(_fastkg PRIVATE
    src
)

target_link_libraries(_fastkg PRIVATE
    Raptor2::Raptor2
)


# ---------------------------------------------------------------------------
# Python package installation
# ---------------------------------------------------------------------------

install(TARGETS _fastkg
    LIBRARY DESTINATION fastkg
    RUNTIME DESTINATION fastkg
)


# ---------------------------------------------------------------------------
# Windows runtime DLLs
# ---------------------------------------------------------------------------

if(WIN32)

    install(FILES
        "${RAPTOR2_ROOT}/lib/windows-x64/raptor2.dll"
        "${RAPTOR2_ROOT}/lib/windows-x64/libxml2.dll"
        "${RAPTOR2_ROOT}/lib/windows-x64/iconv-2.dll"
        "${RAPTOR2_ROOT}/lib/windows-x64/z.dll"
        DESTINATION fastkg
    )

endif()
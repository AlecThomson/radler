# SPDX-License-Identifier: LGPL-3.0-only

# CMake function to keep directory structure when installing headers.
function(install_headers_with_directory HEADER_LIST)
  foreach(HEADER ${HEADER_LIST})
    string(REGEX MATCH ".*\/" DIR ${HEADER})
    install(FILES ${HEADER}
            DESTINATION ${CMAKE_INSTALL_PREFIX}/include/radler/${DIR})
  endforeach(HEADER)
endfunction(install_headers_with_directory)

set(RADLER_FILES
    component_list.cc
    image_set.cc
    make_algorithm.cc
    radler.cc
    work_table.cc
    algorithms/asp_algorithm.cc
    algorithms/deconvolution_algorithm.cc
    algorithms/generic_clean.cc
    algorithms/iuwt_deconvolution_algorithm.cc
    algorithms/ls_deconvolution.cc
    algorithms/more_sane.cc
    algorithms/ms_rm_deconvolution.cc
    algorithms/multiscale_algorithm.cc
    algorithms/parallel_deconvolution.cc
    algorithms/python_deconvolution.cc
    algorithms/rm_deconvolution.cc
    algorithms/simple_clean.cc
    algorithms/subminor_loop.cc
    algorithms/threaded_deconvolution_tools.cc
    algorithms/iuwt/image_analysis.cc
    algorithms/iuwt/iuwt_decomposition.cc
    algorithms/iuwt/iuwt_mask.cc
    algorithms/multiscale/multiscale_transforms.cc
    algorithms/rm/rm_operations.cc
    math/dijkstra_splitter.cc
    math/fft_convolver.cc
    math/peak_finder.cc
    math/component_optimization.cc
    math/rms_image.cc
    utils/casa_mask_reader.cc
    utils/compressed_mask.cc)

# A number of files perform the 'core' high-performance floating point
# operations. In these files, NaNs are avoided and thus -ffast-math is allowed.
# Note that visibilities can be NaN hence this can not be turned on for all
# files.
set_source_files_properties(
  image_set.cc
  algorithms/generic_clean.cc
  algorithms/multiscale_algorithm.cc
  algorithms/threaded_deconvolution_tools.cc
  algorithms/simple_clean.cc
  algorithms/subminor_loop.cc
  algorithms/multiscale/multiscale_transforms.cc
  PROPERTIES COMPILE_FLAGS -ffast-math)

# These flags let the compiler vectorise the loops of the local RMS image (e.g.
# std::sqrt and a division that skips zeros) without changing the results:
# nothing reads errno or the floating-point exception flags.
set_source_files_properties(
  math/rms_image.cc PROPERTIES COMPILE_FLAGS
                               "-fno-math-errno -fno-trapping-math")

# Using pybind11 requires using -fvisibility=hidden. See
# https://pybind11.readthedocs.io/en/stable/faq.html
set_source_files_properties(algorithms/python_deconvolution.cc
                            PROPERTIES COMPILE_FLAGS -fvisibility=hidden)

# 'radler-object' is a common target for both the plain C++ library ('radler')
# and the library with the Python bindings for Radler ('pyradler'). This way,
# 'radler' can link to the (shared) schaapthreading library and 'pyradler' can
# link to schaapthreading_static.
add_library(radler-object OBJECT ${RADLER_FILES})
set_target_properties(radler-object PROPERTIES POSITION_INDEPENDENT_CODE True)

target_include_directories(radler-object SYSTEM
                           PUBLIC ${RADLER_TARGET_INCLUDE_DIRS})
# Allows including the paths relative to base algorithm, in line with Google
# style
# https://google.github.io/styleguide/cppguide.html#Names_and_Order_of_Includes
target_include_directories(
  radler-object PRIVATE $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}>)

target_compile_options(radler-object PRIVATE -O3 -Wall
                                             -Wzero-as-null-pointer-constant)
target_link_libraries(radler-object ${RADLER_TARGET_LIBS})

add_library(radler STATIC "")
target_link_libraries(radler radler-object schaapthreading)

if(NOT COMPILE_AS_EXTERNAL_PROJECT)
  include(GNUInstallDirs)
  install(TARGETS radler ARCHIVE DESTINATION ${CMAKE_INSTALL_FULL_LIBDIR})
  # Since the static Radler library does not include schaapcommon, install
  # schaapcommon as well.
  install(TARGETS schaapcommon ARCHIVE DESTINATION ${CMAKE_INSTALL_FULL_LIBDIR})
else()
  install(TARGETS radler ARCHIVE DESTINATION ${CMAKE_INSTALL_PREFIX}/lib)
endif()

set(PUBLIC_HEADERS
    component_list.h
    image_set.h
    psf_offset.h
    radler.h
    settings.h
    work_table.h
    work_table_entry.h)

install_headers_with_directory("${PUBLIC_HEADERS}")

if(NOT COMPILE_AS_EXTERNAL_PROJECT)
  configure_file(${PROJECT_SOURCE_DIR}/cmake/config/radler-config.cmake.in
                 ${PROJECT_BINARY_DIR}/CMakeFiles/radler-config.cmake @ONLY)
  configure_file(
    ${PROJECT_SOURCE_DIR}/cmake/config/radler-config-version.cmake.in
    ${PROJECT_BINARY_DIR}/CMakeFiles/radler-config-version.cmake @ONLY)

  # Install configuration files
  install(FILES ${PROJECT_BINARY_DIR}/CMakeFiles/radler-config.cmake
                ${PROJECT_BINARY_DIR}/CMakeFiles/radler-config-version.cmake
          DESTINATION ${CMAKE_INSTALL_PREFIX}/share/radler)
endif()

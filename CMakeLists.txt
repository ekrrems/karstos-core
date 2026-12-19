cmake_minimum_required(VERSION 3.20)
project(karstos_core VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

option(KARSTOS_BUILD_TESTS "Build unit tests" ON)

# Works with Conan (CMakeDeps) and with system packages (brew/apt).
find_package(Eigen3 REQUIRED)
find_package(OpenCV REQUIRED)
find_package(Ceres REQUIRED)

set(KARSTOS_OPENCV_LIBS opencv_core opencv_imgproc opencv_imgcodecs opencv_features2d opencv_flann opencv_calib3d)

add_library(karstos_core
  src/dataset.cpp
  src/geometry.cpp
  src/synth.cpp
  src/features.cpp
  src/manhattan.cpp
  src/bundle.cpp
  src/sfm.cpp
  src/twin.cpp
  src/eval.cpp
  src/report.cpp
  src/live.cpp
  src/explore.cpp
  src/clean.cpp
  src/focal.cpp
  src/dense.cpp
)
add_library(karstos::core ALIAS karstos_core)
target_include_directories(karstos_core PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>)
target_link_libraries(karstos_core PUBLIC Eigen3::Eigen ${KARSTOS_OPENCV_LIBS} Ceres::ceres)
find_package(Threads REQUIRED)
target_link_libraries(karstos_core PUBLIC Threads::Threads)

foreach(app karstos_synth karstos_map karstos_eval)
  add_executable(${app} apps/${app}.cpp)
  target_link_libraries(${app} PRIVATE karstos_core)
endforeach()

# Live simulator with a browser UI. Needs the header-only cpp-httplib; skipped if it is missing.
set(KARSTOS_APPS karstos_synth karstos_map karstos_eval)
find_package(httplib QUIET)
if(NOT TARGET httplib::httplib)
  find_path(HTTPLIB_INCLUDE_DIR httplib.h)
  if(HTTPLIB_INCLUDE_DIR)
    add_library(httplib::httplib INTERFACE IMPORTED)
    target_include_directories(httplib::httplib INTERFACE ${HTTPLIB_INCLUDE_DIR})
  endif()
endif()
if(TARGET httplib::httplib)
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS apps/live/index.html)
  file(READ apps/live/index.html KARSTOS_LIVE_HTML)
  configure_file(apps/live/live_page.hpp.in generated/live_page.hpp @ONLY)
  add_executable(karstos_live apps/karstos_live.cpp)
  target_include_directories(karstos_live PRIVATE ${CMAKE_CURRENT_BINARY_DIR}/generated)
  target_link_libraries(karstos_live PRIVATE karstos_core httplib::httplib)
  list(APPEND KARSTOS_APPS karstos_live)
else()
  message(STATUS "cpp-httplib not found: karstos_live will not be built")
endif()

if(KARSTOS_BUILD_TESTS)
  enable_testing()
  add_executable(karstos_tests tests/test_core.cpp)
  target_link_libraries(karstos_tests PRIVATE karstos_core)
  add_test(NAME karstos_tests COMMAND karstos_tests)
endif()

install(TARGETS karstos_core ${KARSTOS_APPS}
  ARCHIVE DESTINATION lib LIBRARY DESTINATION lib RUNTIME DESTINATION bin)
install(DIRECTORY include/ DESTINATION include)

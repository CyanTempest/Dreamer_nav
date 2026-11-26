cmake_minimum_required(VERSION 3.16)
project(m1_dreamer_sdk_bridge LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(M1_SDK_ROOT "$ENV{HOME}/atec_m1" CACHE PATH "Path to M1 Robot SDK root")

add_executable(m1_dreamer_sdk_bridge m1_dreamer_sdk_bridge.cpp)
target_include_directories(m1_dreamer_sdk_bridge PRIVATE
  "${M1_SDK_ROOT}/include"
)
target_link_directories(m1_dreamer_sdk_bridge PRIVATE
  "${M1_SDK_ROOT}/lib/aarch64"
)
target_link_libraries(m1_dreamer_sdk_bridge PRIVATE
  robot_sdk
  pthread
)
set_target_properties(m1_dreamer_sdk_bridge PROPERTIES
  BUILD_RPATH "${M1_SDK_ROOT}/lib/aarch64"
  INSTALL_RPATH "${M1_SDK_ROOT}/lib/aarch64"
)

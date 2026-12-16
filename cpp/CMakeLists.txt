cmake_minimum_required(VERSION 3.20)
project(deepcore_runner LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_executable(deepcore_runner deepcore_runner.cpp)
if(UNIX)
  target_link_libraries(deepcore_runner PRIVATE dl)
endif()

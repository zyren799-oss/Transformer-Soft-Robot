cmake_minimum_required(VERSION 3.16)
project(cosserat_dataset_cpp LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(Eigen3 3.3 REQUIRED NO_MODULE)
find_package(OpenMP REQUIRED)
find_package(Threads REQUIRED)

add_executable(cosserat_dataset_cpp cosserat_dataset.cpp)
add_executable(cosserat_dynamics_dataset_cpp cosserat_dynamics_dataset.cpp)
target_link_libraries(
  cosserat_dataset_cpp
  PRIVATE Eigen3::Eigen OpenMP::OpenMP_CXX Threads::Threads
)
target_link_libraries(
  cosserat_dynamics_dataset_cpp
  PRIVATE Eigen3::Eigen OpenMP::OpenMP_CXX Threads::Threads
)
target_compile_options(
  cosserat_dataset_cpp
  PRIVATE $<$<CONFIG:Release>:-O3;-march=native;-DNDEBUG>
)
target_compile_options(
  cosserat_dynamics_dataset_cpp
  PRIVATE $<$<CONFIG:Release>:-O3;-march=native;-DNDEBUG>
)

include(CheckIPOSupported)
check_ipo_supported(RESULT IPO_SUPPORTED OUTPUT IPO_ERROR)
if(IPO_SUPPORTED)
  set_property(TARGET cosserat_dataset_cpp PROPERTY INTERPROCEDURAL_OPTIMIZATION_RELEASE TRUE)
  set_property(TARGET cosserat_dynamics_dataset_cpp PROPERTY INTERPROCEDURAL_OPTIMIZATION_RELEASE TRUE)
endif()

cmake_minimum_required(VERSION 3.20)
project(inference-hooks CXX)

set(LLAMA_CPP "" CACHE PATH "llama.cpp folder, built in its build folder")
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()
set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
add_compile_options(-march=native -Wall -Wextra)

find_package(OpenMP REQUIRED)
foreach(lib llama ggml ggml-base)
    find_library(${lib}_LIB ${lib} HINTS ${LLAMA_CPP}/build/bin NO_DEFAULT_PATH REQUIRED)
endforeach()

add_library(hooks STATIC src/tokens.cpp src/taps.cpp src/output.cpp src/state.cpp)
target_include_directories(hooks PUBLIC ${LLAMA_CPP}/include ${LLAMA_CPP}/ggml/include)
target_link_libraries(hooks PUBLIC ${llama_LIB} ${ggml_LIB} ${ggml-base_LIB} OpenMP::OpenMP_CXX)

add_executable(capture src/capture.cpp)
target_link_libraries(capture hooks)

enable_testing()
add_executable(hooks-test src/test.cpp)
target_link_libraries(hooks-test hooks)
add_test(NAME hooks COMMAND hooks-test)

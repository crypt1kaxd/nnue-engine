cmake_minimum_required(VERSION 3.16)
project(chess_engine LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_executable(chess_engine
    src/bitboard.cpp
    src/position.cpp
    src/movegen.cpp
    src/eval.cpp
    src/tt.cpp
    src/search.cpp
    src/datagen.cpp
    src/uci.cpp
    src/main.cpp
)

find_package(Threads REQUIRED)

target_include_directories(chess_engine PRIVATE src)
target_link_libraries(chess_engine PRIVATE Threads::Threads)

if(MSVC)
    target_compile_options(chess_engine PRIVATE /O2 /arch:AVX2 /W4)
else()
    target_compile_options(chess_engine PRIVATE -O3 -march=native -Wall -Wextra -Wpedantic)
endif()

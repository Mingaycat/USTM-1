cmake_minimum_required(VERSION 3.15)
project(tsunchat C)

include(GenerateG1A)
find_package(Gint 2.9 REQUIRED)

set(SOURCES
  src/main.c
  src/calcseek_engine.c
  src/calcseek_weights.c
)

add_executable(tsunchat ${SOURCES})
target_compile_options(tsunchat PRIVATE -Wall -Wextra -O2 -flto=auto)
target_link_libraries(tsunchat Gint::Gint m)

generate_g1a(TARGET tsunchat OUTPUT "TSUNCHAT.g1a"
  NAME "TSUNCHAT" ICON assets-fx/icon.png)

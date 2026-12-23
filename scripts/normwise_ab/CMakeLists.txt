# The driver of scripts/normwise_ab.py, built against the admiral source tree ADM_SRC.
# usage: cmake -S scripts/normwise_ab -B BUILD -DADM_SRC=TREE [admiral options]; driver BUILD/normwise
cmake_minimum_required(VERSION 3.25)
project(admiral_normwise CXX)
set(ADM_SRC "" CACHE PATH "admiral source tree under test")
add_subdirectory(${ADM_SRC} admiral)
add_executable(normwise driver.cpp)
target_link_libraries(normwise PRIVATE admiral::admiral)

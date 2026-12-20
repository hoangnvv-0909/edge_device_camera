cmake_minimum_required(VERSION 3.16)
set(PROJECT_VER "1.0")  # tránh IDF gọi git describe (lỗi khi nằm trong repo git khác)
include($ENV{IDF_PATH}/tools/cmake/project.cmake)
project(three_models)

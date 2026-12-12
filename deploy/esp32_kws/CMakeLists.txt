# Milestone 1 (docs/ONCHIP.md): BC-ResNet-8 int8 on the plain ESP32, fed baked-in log-mels.
cmake_minimum_required(VERSION 3.16)

include($ENV{IDF_PATH}/tools/cmake/project.cmake)
# The component manager writes the build target into the lock file; give the ESP32-S3
# (board 2) its own so its builds do not rewrite board 1's dependencies.lock.
if(IDF_TARGET STREQUAL "esp32s3")
    idf_build_set_property(DEPENDENCIES_LOCK ${CMAKE_CURRENT_LIST_DIR}/dependencies.lock.esp32s3)
endif()
project(esp32_kws)

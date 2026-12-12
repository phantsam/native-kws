idf_build_get_property(component_targets __COMPONENT_TARGETS)
if ("___idf_espressif__esp-dl" IN_LIST component_targets)
   idf_component_get_property(espdl_dir espressif__esp-dl COMPONENT_DIR)
elseif("___idf_esp-dl" IN_LIST component_targets)
   idf_component_get_property(espdl_dir esp-dl COMPONENT_DIR)
endif()
set(cmake_dir ${espdl_dir}/fbs_loader/cmake)
include(${cmake_dir}/utilities.cmake)

# Milestone 2 (docs/ONCHIP.md): -DKWS_APP=eval builds the UART evaluation server
# (app_eval.cpp, this board's version of deploy/onchip/eval_firmware/app_eval.cpp) in
# place of app_main.cpp. Give it its own build directory:
#   idf.py -B build_eval -DKWS_APP=eval build
if(KWS_APP STREQUAL "eval")
    set(app_src app_eval.cpp)
elseif(KWS_APP STREQUAL "live")  # ESP32-S3-EYE microphone demo
    set(app_src app_live.cpp)
else()
    set(app_src app_main.cpp)
endif()

idf_component_register(SRCS ${app_src}
                       INCLUDE_DIRS . ../../onchip/bcresnet-2
                       REQUIRES esp-dl esp_timer esp_driver_uart esp_driver_usb_serial_jtag
                                esp_driver_i2s esp_driver_gpio esp_wifi esp_netif esp_event nvs_flash)

# Model stays in flash .rodata (symbol _binary_model_espdl_start). Each chip gets a model
# quantized for its own esp-ppq target: models/ is board 1's (target "c", plain ESP32),
# models_s3/ is the ESP32-S3's (--target esp32s3).
if(IDF_TARGET STREQUAL "esp32s3")
    set(model_dir models_s3)
else()
    set(model_dir models)
endif()
target_add_aligned_binary_data(${COMPONENT_LIB} ${CMAKE_CURRENT_SOURCE_DIR}/${model_dir}/model.espdl BINARY)

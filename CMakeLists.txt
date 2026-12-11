cmake_minimum_required(VERSION 3.16)
project(khmer-roman-ime VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()
include(GNUInstallDirs)

find_path(ORT_INCLUDE_DIR onnxruntime_cxx_api.h PATH_SUFFIXES onnxruntime REQUIRED)
find_library(ORT_LIBRARY onnxruntime REQUIRED)

# Where the installed engines look for the model.
set(KHMER_MODEL_INSTALL_DIR "${CMAKE_INSTALL_FULL_DATADIR}/khmer-roman-ime/model")

add_library(khmer_core STATIC core/samdei_decoder.cpp)
set_target_properties(khmer_core PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_include_directories(khmer_core PUBLIC core PRIVATE third_party ${ORT_INCLUDE_DIR})
target_link_libraries(khmer_core PUBLIC ${ORT_LIBRARY})

add_executable(khmer-roman core/cli.cpp)
target_link_libraries(khmer-roman PRIVATE khmer_core)
target_compile_definitions(khmer-roman PRIVATE KHMER_MODEL_DIR="${KHMER_MODEL_INSTALL_DIR}")

enable_testing()
add_executable(test_golden tests/test_golden.cpp)
target_include_directories(test_golden PRIVATE third_party)
target_link_libraries(test_golden PRIVATE khmer_core)
add_test(NAME golden COMMAND test_golden ${CMAKE_SOURCE_DIR}/model ${CMAKE_SOURCE_DIR}/tests/golden.json)

install(TARGETS khmer-roman)
install(FILES model/encoder_kv.int8.onnx model/decoder_step.int8.onnx model/vocab.json model/LICENSE model/NOTICE
        DESTINATION ${KHMER_MODEL_INSTALL_DIR})

if(UNIX AND NOT APPLE)
    option(ENABLE_FCITX5 "Build the fcitx5 input method" ON)
    if(ENABLE_FCITX5)
        add_subdirectory(linux/fcitx5)
    endif()
endif()

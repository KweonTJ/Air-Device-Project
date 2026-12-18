cmake_minimum_required(VERSION 3.18)
project(AirDeviceProject LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

# ---- LibTorch ----
# Torch_DIR을 지정하지 않으면 설치된 PyTorch(pip)의 CMake 경로를 자동으로 사용
if(NOT Torch_DIR AND NOT DEFINED ENV{Torch_DIR})
    find_package(Python3 COMPONENTS Interpreter REQUIRED)
    execute_process(
        COMMAND ${Python3_EXECUTABLE} -c "import torch; print(torch.utils.cmake_prefix_path)"
        OUTPUT_VARIABLE TORCH_CMAKE_PREFIX OUTPUT_STRIP_TRAILING_WHITESPACE)
    list(APPEND CMAKE_PREFIX_PATH "${TORCH_CMAKE_PREFIX}")
endif()
find_package(Torch REQUIRED)

# ---- OpenCV / X11 ----
find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs highgui videoio)
find_package(X11 REQUIRED)
if(NOT X11_XTest_FOUND)
    message(FATAL_ERROR "libXtst 가 필요합니다: sudo apt install libxtst-dev")
endif()

# ---- 공통 라이브러리 (인식 + 가상 입력) ----
add_library(airdevice_core STATIC
    Source/GestureRecognizer.cpp
    Source/VirtualDevice.cpp
)
target_include_directories(airdevice_core PUBLIC Source ${OpenCV_INCLUDE_DIRS})
target_link_libraries(airdevice_core PUBLIC ${TORCH_LIBRARIES} ${OpenCV_LIBS} X11::X11 X11::Xtst)
target_compile_definitions(airdevice_core PUBLIC PROJECT_ROOT="${CMAKE_CURRENT_SOURCE_DIR}")
target_compile_options(airdevice_core PUBLIC ${TORCH_CXX_FLAGS})

# ---- 실행 파일 ----
add_executable(AirDevice Source/main.cpp)
target_link_libraries(AirDevice PRIVATE airdevice_core)

# ---- 테스트 ----
enable_testing()
add_executable(Test_Model Tests/test_model.cpp)
target_link_libraries(Test_Model PRIVATE airdevice_core)
add_test(NAME Model_Accuracy_Test COMMAND Test_Model)

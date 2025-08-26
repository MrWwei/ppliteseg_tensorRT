cmake_minimum_required(VERSION 3.5)
project(Detect_SDK_TRT_V1.2)

option(CUDA_USE_STATIC_CUDA_RUNTIME OFF)
set(CMAKE_CXX_STANDARD 11)
# 设置项目语言类型
enable_language(CUDA)


set(CUDA_ARCHITECTURES "75-real;86-real")  # 多架构
set(CMAKE_EXE_LINKER_FLAGS "${CMAKE_EXE_LINKER_FLAGS} -Wl,--allow-shlib-undefined")
set(CMAKE_CXX_FLAGS  "${CMAKE_CXX_FLAGS} -std=c++11 -Wall -fPIC -O0 -Wfatal-errors -pthread -w -g")
set(CUDA_NVCC_FLAGS "${CUDA_NVCC_FLAGS} -std=c++11 -O0 -Xcompiler -fPIC -g -w ${CUDA_GEN_CODE}")

set(ThirdParty /home/ubuntu/ThirdParty)

set(CUDA_TOOLKIT_ROOT_DIR "/usr/local/cuda")
include_directories(${CUDA_TOOLKIT_ROOT_DIR}/include)
link_directories(${CUDA_TOOLKIT_ROOT_DIR}/lib64)
# opencv
include_directories(${ThirdParty}/opencv-4.5.4/build/install/include/opencv4)
link_directories(${ThirdParty}/opencv-4.5.4/build/install/lib)
include_directories(${ThirdParty}/cryptopp-CRYPTOPP_8_7_0/install/include)
# aes getkey
add_library(aes_key SHARED IMPORTED)
set_target_properties( aes_key PROPERTIES IMPORTED_LOCATION ${ThirdParty}/aes_key/lib/libEncry.so )
include_directories(${ThirdParty}/aes_key/include)
# tensorRT
set(tensorRT_libs_DIR ${ThirdParty}/TensorRT-8.5.1.7/lib)
set(tensorRT_headers_DIR ${ThirdParty}/TensorRT-8.5.1.7/include)
include_directories( ${tensorRT_headers_DIR} )
link_directories(${tensorRT_libs_DIR})

include_directories(${CMAKE_SOURCE_DIR}/common)

aux_source_directory(${PROJECT_SOURCE_DIR}/common SRC_DIR)

include_directories(${CMAKE_SOURCE_DIR}/include)

set(sdk_name road_seg_SDK_V1.0)
add_library(${sdk_name} SHARED 
            src/trt_seg_model.cpp 
            src/model_builder.cpp
            src/preprocessor.cpp
            src/postprocessor.cpp
            src/preprocess_kernel.cu 
            ${SRC_DIR})
target_link_libraries(${sdk_name}
                    opencv_img_hash 
                    opencv_world 
                    nvinfer 
                    nvonnxparser 
                    nvinfer_plugin 
                    cublas 
                    cudart 
                    cuda
                    aes_key 
                    pthread
)
add_executable(main main.cpp 
                 )
target_link_libraries(main 
${sdk_name}
)



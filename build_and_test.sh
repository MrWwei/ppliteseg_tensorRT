#!/bin/bash

echo "Building optimized preprocessor with thread pool..."

# 创建build目录
mkdir -p build
cd build

# 编译项目
cmake ..
make -j$(nproc)

if [ $? -eq 0 ]; then
    echo "Build successful!"
    
    # 运行线程池测试
    echo "Running thread pool optimization test..."
    ./thread_pool_test
    
    echo ""
    echo "Running preprocessor benchmark..."
    ./preprocessor_benchmark
    
    # 运行原始主程序进行对比
    echo "Running main program for comparison..."
    cd ..
    # ./build/main test.jpg  # 取消注释以运行主程序
else
    echo "Build failed!"
    exit 1
fi

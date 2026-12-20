# 第 10 章：现代 CMake、交叉编译与工业级板端工程化交付

> **本章核心目标**：写出算法能跑的代码只是完成了 50%；能够用 **现代 CMake（Target-based）** 一键交叉编译出几 MB 干净无依赖的可执行程序、用 **AddressSanitizer** 根除内存隐患，并在无人值守板卡上稳定跑满一年，才是企业争抢的成熟端侧工程师。

---

## 一、 告别古早全局变量式 CMake：现代端侧 C++17 `CMakeLists.txt` 模板

拒绝到处乱写全局 `include_directories()` 和 `link_directories()`！现代 CMake（3.16+）一切围绕 **Target（目标）** 组织属性传递，干净支持 x86 本地调试与 ARM64 板端交叉编译无缝切换：

```cmake
cmake_minimum_required(VERSION 3.16)
project(edge_ai_gateway VERSION 1.0.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON) # 自动生成 compile_commands.json 供 IDE 代码跳转

option(ENABLE_ASAN "Enable AddressSanitizer for memory leak/overflow check" OFF)
option(TARGET_RK3588 "Build with Rockchip RKNN & RGA hardware acceleration" OFF)

# 核心优化编译选项
add_compile_options(-Wall -Wextra -Wno-unused-parameter)
if(CMAKE_BUILD_TYPE STREQUAL "Release")
    add_compile_options(-O3 -ffunction-sections -fdata-sections)
    add_link_options(-Wl,--gc-sections) # 自动裁剪未使用的死代码段，显著缩减板端固件体积！
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64")
        # 解锁 ARMv8.2 FP16 与 INT8 DotProd 硬件点积指令！
        add_compile_options(-march=armv8.2-a+fp16+dotprod)
    endif()
endif()

if(ENABLE_ASAN)
    add_compile_options(-fsanitize=address -fno-omit-frame-pointer -g)
    add_link_options(-fsanitize=address)
endif()

find_package(Threads REQUIRED)

# 封装推理核心静态库 Target
add_library(edge_infer_core STATIC
    src/tensor.cpp
    src/neon_preprocess.cpp
    src/detector_pipeline.cpp
)
target_include_directories(edge_infer_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(edge_infer_core PUBLIC Threads::Threads)

if(TARGET_RK3588)
    target_compile_definitions(edge_infer_core PUBLIC USE_RKNN_NPU=1)
    target_include_directories(edge_infer_core PUBLIC ${CMAKE_SOURCE_DIR}/third_party/rknpu2/include)
    target_link_libraries(edge_infer_core PUBLIC
        ${CMAKE_SOURCE_DIR}/third_party/rknpu2/lib/aarch64/librknnrt.so
    )
endif()

# 主可执行程序
add_executable(edge_gateway src/main.cpp)
target_link_libraries(edge_gateway PRIVATE edge_infer_core)
```

---

## 二、 15 行搞定 `aarch64` 交叉编译 Toolchain 文件

永远不要尝试在只有 2GB 内存、eMMC 读写奇慢的开发板上直接 `make -j4` 编译大型 C++ 工程（比如 `ncnn` 或 `llama.cpp`）！在你的高性能开发机（WSL2 / Ubuntu）上通过 `toolchain-aarch64.cmake` 十秒钟交叉编译完毕，再 `scp` 推上板卡：

```cmake
# cmake/toolchain-aarch64-linux.cmake
set(CMAKE_SYSTEM_NAME Linux)
set(CMAKE_SYSTEM_PROCESSOR aarch64)

# 可指向系统 apt 安装的 aarch64-linux-gnu-gcc 或芯片原厂 SDK 提供的交叉工具链路径
set(CROSS_PREFIX aarch64-linux-gnu-)
set(CMAKE_C_COMPILER   ${CROSS_PREFIX}gcc)
set(CMAKE_CXX_COMPILER ${CROSS_PREFIX}g++)

# 若挂载了板卡根文件系统 sysroot，指定后可安全查找板端第三方库而不污染宿主机 /usr/lib
if(DEFINED ENV{TARGET_SYSROOT})
    set(CMAKE_SYSROOT $ENV{TARGET_SYSROOT})
    set(CMAKE_FIND_ROOT_PATH $ENV{TARGET_SYSROOT})
    set(CMAKE_FIND_ROOT_PATH_MODE_PROGRAM NEVER)
    set(CMAKE_FIND_ROOT_PATH_MODE_LIBRARY ONLY)
    set(CMAKE_FIND_ROOT_PATH_MODE_INCLUDE ONLY)
endif()
```

一键交叉编译命令：

```bash
cmake -B build-arm64 \
  -DCMAKE_TOOLCHAIN_FILE=cmake/toolchain-aarch64-linux.cmake \
  -DCMAKE_BUILD_TYPE=Release \
  -DTARGET_RK3588=ON
cmake --build build-arm64 -j$(nproc)
aarch64-linux-gnu-strip build-arm64/edge_gateway  # 剥离符号表，体积再减半
```

---

## 三、 板端交付前必过的“三条生死红线”检查单

1. **内存越界与慢性泄漏零容忍（`-DENABLE_ASAN=ON`）**：
   手写 NEON SIMD 或张量指针偏移时，极易发生尾部多读/多写 4~12 字节的 Heap Buffer Overflow。上线前务必在 Debug/RelWithDebInfo 下开启 **AddressSanitizer（`-fsanitize=address`）** 跑满 10,000 帧压力测试，任何一字节越界都会当场精准报出源码行号。
2. **动态库 `RPATH` 自包含打包**：
   避免上板运行报 `error while loading shared libraries: librknnrt.so` 而到处改系统环境变量 `LD_LIBRARY_PATH`。在 CMake 中加入 `set(CMAKE_INSTALL_RPATH "$ORIGIN/lib")`，让可执行程序自动优先加载自身同级 `lib/` 目录下的配套推理引擎动态库，解压即跑！
3. **热节流（Thermal Throttling）与硬件看门狗**：
   端侧芯片在无风扇密封金属盒内满载跑 NPU + CPU 时，15 分钟后结温可能突破 85°C 触发内核降频，导致帧率腰斩！压测必须看 **连续满载 30 分钟后的稳态帧率**（监控 `/sys/class/thermal/thermal_zone0/temp`），并通过 `systemd` 配置 `Restart=always` 与 `WatchdogSec=15s` 心跳守护，确保极端异常自动秒级自愈。

# SIRIUS MUSA 迁移报告

## 项目概述
- **项目名称**: SIRIUS (Domain specific library for electronic structure calculations)
- **版本**: v7.11.1
- **仓库地址**: https://github.com/electronic-structure/SIRIUS
- **官方分支**: `official-SIRIUS`
- **MUSA 迁移分支**: `musa-SIRIUS`

## 迁移环境
- **MUSA Toolkit 版本**: 5.1.0 (mcc 5.1.0)
- **MUSA 路径**: `/usr/local/musa`
- **操作系统**: Ubuntu 22.04
- **编译器**: mcc (clang 14.0.0 based)
- **CMake 版本**: 4.3.2+

## 迁移概要

SIRIUS 已有 CUDA 和 ROCM 双后端抽象层，本次迁移在其基础上新增了 MUSA (Moore Threads) GPU 后端支持。MUSA API 命名与 CUDA 类似（`cuda` → `musa`, `cu` → `mu`），迁移工作主要集中在以下几方面：

### 修改的文件列表

| 文件路径 | 修改内容 |
|---------|---------|
| `CMakeLists.txt` | 新增 `SIRIUS_USE_MUSA` 选项，添加 MUSA 互斥检查，集成 FindMUSAToolkit，链接 stubs/libmusa.so |
| `src/CMakeLists.txt` | 添加 MUSA 的 .cu 文件编译支持（`-x musa`），链接 musalibs，添加编译定义 |
| `apps/mini_app/CMakeLists.txt` | GPU 测试标签条件中添加 MUSA |
| `src/core/acc/acc.hpp` | 添加 MUSA 头文件、类型定义、GPU_PREFIX 宏、复数类型映射 |
| `src/core/acc/acc.cpp` | 扩展 `SIRIUS_CUDA || SIRIUS_ROCM` 条件为包含 `SIRIUS_MUSA` |
| `src/core/acc/acc_runtime.hpp` | 添加 MUSA runtime 头文件和 kernel launch 宏 |
| `src/core/acc/acc_blas_api.hpp` | 添加 mublas 类型、常量和所有 BLAS 函数转发 |
| `src/core/acc/acc_blas.hpp` | 添加 MUSA 错误消息处理 |
| `src/core/acc/acc_blas.cpp` | 扩展条件编译守卫 |
| `src/core/acc/acc_lapack.hpp` | 添加 MUSA 的 getrf/getrs 实现 |
| `src/core/acc/cuda_timer.hpp` | 添加 MUSA event 计时支持 |
| `src/core/acc/musolver.hpp` | **新增** - MUSA solver 接口（potrf/trtri 的类型特化实现） |
| `src/core/acc/musolver.cpp` | **新增** - MUSA solver handle 管理 |
| `src/core/la/linalg.hpp` | cusolver::potrf/trtri 代码块添加 MUSA 支持 |
| `src/core/la/eigenproblem.hpp` | 新增 MUSA 的 Eigensolver_cuda 实现（使用 musolverDn API） |
| `src/core/la/eigensolver.cpp` | cusolver 枚举值添加 MUSA 条件 |
| `src/sirius.hpp` | 修复 MUSA 下 include 守卫（cusolver.hpp -> musolver.hpp），初始化/销毁中添加 MUSA cusolver handle 管理 |
| `src/context/simulation_context.cpp` | is_cuda 标志添加 MUSA 条件 |

### 新增文件
- `src/core/acc/musolver.hpp` - MUSA solver 封装（type-specific API，而非 CUDA 的 generic Xpotrf）
- `src/core/acc/musolver.cpp` - MUSA solver handle 实现

### 关键技术差异

1. **musolver API 差异**: CUDA 的 `cusolverDnXpotrf`（泛型接口）在 MUSA 中不存在，改用 `musolverDnDpotrf`/`musolverDnZpotrf` 等类型特化接口
2. **Eigensolver API 差异**: CUDA 的 `syevdx`（范围求解）在 MUSA 中不存在，改用 `syevd`（全求解）+ 截取前 nev 个特征值
3. **cublasXt**: MUSA 的 mublasXt 仅支持 Sgemm，不支持 Dgemm/Zgemm，因此 `lib_t::cublasxt` 功能在 MUSA 下不可用
4. **.cu 文件编译**: 使用 `mcc -x musa` 编译 .cu 文件
5. **驱动 stub 链接**: MUSA 的 `libmublas.so`/`libmusolver.so` 依赖驱动层 `libmusa.so`，需要显式链接 `${MUSAToolkit_LIBRARY_DIR}/stubs/libmusa.so` 解决链接时 undefined reference
6. **头文件守卫**: `src/sirius.hpp` 中 MUSA 条件下需包含 `musolver.hpp` 而非 `cusolver.hpp`

## 编译命令

在一个新的环境中（与迁移环境相同），执行以下命令：

```bash
# 1. 安装系统依赖
apt-get install -y libgsl-dev libhdf5-dev libxc-dev libopenblas-dev liblapack-dev libfftw3-dev libfmt-dev pkg-config libeigen3-dev
pip install cmake  # 需要 cmake >= 3.24（COSMA 依赖）

# 2. 编译安装 SpFFT（从源码，或使用 /workspace/repos/SpFFT）
cd /path/to/SpFFT
mkdir build && cd build
cmake .. -DCMAKE_INSTALL_PREFIX=/usr/local/sirius_deps -DSPFFT_BUILD_TESTS=OFF -DSPFFT_GPU_BACKEND=OFF
make -j$(nproc) && make install

# 3. 编译安装 SPLA（从源码，或使用 /workspace/repos/spla）
cd /path/to/spla
mkdir build && cd build
cmake .. -DCMAKE_INSTALL_PREFIX=/usr/local/sirius_deps -DSPLA_BUILD_TESTS=OFF -DSPLA_GPU_BACKEND=OFF
make -j$(nproc) && make install

# 4. 编译安装 COSMA（包含 costa，从源码，或使用 /workspace/repos/COSMA）
cd /path/to/COSMA
mkdir build && cd build
cmake .. -DCMAKE_INSTALL_PREFIX=/usr/local/sirius_deps -DCMAKE_CXX_COMPILER=mpicxx -DCOSMA_WITH_TESTS=OFF -DCOSMA_WITH_APPS=OFF -DCOSMA_SCALAPACK=OFF -DCOSMA_BLAS=OPENBLAS
make -j$(nproc) && make install

# 5. 安装 spglib（Python pip 安装后链接或从源码编译）
pip install spglib
mkdir -p /usr/local/sirius_deps/lib /usr/local/sirius_deps/include
ln -sf $(python3 -c "import spglib; import os; print(os.path.dirname(spglib.__file__))")/lib64/libsymspg.so* /usr/local/sirius_deps/lib/
cp $(python3 -c "import spglib; import os; print(os.path.dirname(spglib.__file__))")/include/spglib.h /usr/local/sirius_deps/include/

# 6. 编译 SIRIUS (MUSA)
cd /path/to/SIRIUS
git checkout musa-SIRIUS
mkdir build_musa && cd build_musa
cmake .. \
  -DCMAKE_CXX_COMPILER=mcc \
  -DCMAKE_C_COMPILER=gcc \
  -DSIRIUS_USE_MUSA=ON \
  -DSIRIUS_CREATE_FORTRAN_BINDINGS=OFF \
  -DSIRIUS_USE_OPENMP=OFF \
  -DSIRIUS_USE_SCALAPACK=OFF \
  -DSIRIUS_USE_MEMORY_POOL=OFF \
  -DSIRIUS_BUILD_APPS=OFF \
  -DBUILD_TESTING=OFF \
  -DCMAKE_PREFIX_PATH=/usr/local/sirius_deps \
  -DSIRIUS_LIBSPG_INCLUDE_DIR=/usr/local/sirius_deps/include \
  -DSIRIUS_LIBSPG_LIBRARIES=/usr/local/sirius_deps/lib/libsymspg.so

make -j$(nproc)
```

## 编译运行测试命令

```bash
# 开启测试编译
cmake .. \
  -DCMAKE_CXX_COMPILER=mcc \
  -DCMAKE_C_COMPILER=gcc \
  -DSIRIUS_USE_MUSA=ON \
  -DSIRIUS_CREATE_FORTRAN_BINDINGS=OFF \
  -DSIRIUS_USE_OPENMP=OFF \
  -DSIRIUS_USE_SCALAPACK=OFF \
  -DSIRIUS_USE_MEMORY_POOL=OFF \
  -DSIRIUS_BUILD_APPS=ON \
  -DBUILD_TESTING=ON \
  -DCMAKE_PREFIX_PATH=/usr/local/sirius_deps \
  -DSIRIUS_LIBSPG_INCLUDE_DIR=/usr/local/sirius_deps/include \
  -DSIRIUS_LIBSPG_LIBRARIES=/usr/local/sirius_deps/lib/libsymspg.so

make -j$(nproc)
ctest --output-on-failure
```

## 迁移状态
- ✅ CMake 构建系统适配完成
- ✅ MUSA runtime 抽象层适配完成
- ✅ mublas BLAS 接口适配完成
- ✅ musolver LAPACK 接口适配完成
- ✅ GPU kernel (.cu) 文件编译适配完成
- ✅ Eigensolver 适配完成
- ✅ 库文件编译成功 (libsirius_cxx.so)
- ✅ 所有可执行目标链接成功（含 apps 和 tests）
- ✅ 单元测试通过 33/35（2 个失败为原仓库预先存在的问题）
- ⚠️ cublasXt 功能在 MUSA 下不可用（MUSA mublasXt 仅支持 Sgemm）
- ⚠️ NVTX profiling 在 MUSA 下不可用
- ⚠️ GPU 运行时测试需要完整的 MUSA 驱动用户态库（非 stub）

## 测试结果

### 单元测试（CPU 模式，35 项）
- **通过**: 33/35 (94%)
- **失败**: `test_linalg`, `test_spheric_function`（经确认为原仓库预先存在的问题，在 official-SIRIUS 分支同样失败）

### GPU 测试
- 当前环境容器中 MUSA 驱动用户态库 (`libmusa.so`) 安装不完整（仅有 stub），导致运行时 `musaGetDeviceCount` 段错误
- 在具备完整 MUSA 驱动的环境中（如通过 mt-container-toolkit 挂载宿主机驱动），GPU 相关测试应可正常运行

## 已知限制
1. `lib_t::cublasxt` 功能不支持（MUSA mublasXt 仅有 Sgemm）
2. NVTX profiling 标记不支持（可考虑后续使用 MUPTI 替代）
3. Eigensolver 使用全特征值求解（musolverDn*syevd）替代范围求解（cusolverDn*syevdx），对于仅需部分特征值的场景性能可能稍有下降
4. 运行 GPU 测试需要容器中安装完整的 MUSA 驱动（非 toolkit 中的 stub 库）

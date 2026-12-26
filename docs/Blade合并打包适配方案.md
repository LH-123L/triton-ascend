# Blade 合并打包适配方案（triton-ascend × Blade-private）

> 分支：`feature/bundle-blade`（基于 `origin/main-dev` @ `86b79f381`），提交 `e72122371`
> 原则：**只合并打包，不做代码融合**；打包方式与 `TRITON_BUILD_TD`（Triton-Distributed）同构。

## 1. 目标与范围

- 把 Blade-private（BladeRT）的 Python 包与原生产物合并进 `triton_ascend` wheel，用户安装一个 wheel 即可 `import bladert`。
- 不修改 Blade 源码、不改 `bladert` 包名、不把 Blade 的 CMake 工程并入 triton 的 CMake 树。
- 开关 `TRITON_BUILD_BLADE`，默认 `OFF`，对现有 TA（triton-ascend）构建零影响。

## 2. 总体方案

### 2.1 构建流程（`TRITON_BUILD_BLADE=ON`）

```
source /path/to/cann/set_env.sh            # CANN（Blade 构建硬依赖）
TRITON_BUILD_BLADE=ON python3 setup.py bdist_wheel
  │
  ├─ prepare()             setup_patch.py：默认 OFF；ON 时准备 third_party/ascend/Blade-private 源码（固定 commit）
  │
  ├─ build_ext             TA 自己的 CMake configure / ninja
  │     └─ ExternalProject(bladert)   → bash Blade-private/scripts/build.sh
  │           cmake configure → 编译 → install 到 Blade-private/output/
  │           （lib/、share/Ascend-aicpu_pk.tar.gz）
  │
  ├─ build_py              复制 triton 包 → 调用 Blade 自身 setup.py bdist_wheel 生成临时 wheel
  │     └─ 解包合并进 build_lib（丢弃 bladert-*.dist-info）
  │
  └─ bdist_wheel           产出 triton_ascend-<ver>-cp3xx-...whl（含 bladert payload）
```

### 2.2 代码改动（3 个文件）

| 文件 | 改动 |
|---|---|
| `CMakeLists.txt` | 新增 `option(TRITON_BUILD_BLADE ... OFF)` |
| `third_party/ascend/CMakeLists.txt` | `if(TRITON_BUILD_BLADE)`：校验源码与 `ASCEND_TOOLKIT_HOME`，`ExternalProject_Add(bladert)` 调用 Blade 的 `scripts/build.sh`，`PYTHON` 固定为 TA 构建解释器 |
| `third_party/ascend/build/setup_patch.py` | 与 TD 同构的钩子：默认值、`_ensure_blade_submodule()`、`-DTRITON_BUILD_BLADE` 透传、`bladert` 包注册、`_bundle_blade_payload()`、entry_points 合并 |

与 TD 的对应关系：

| TD（`TRITON_BUILD_TD`） | Blade（`TRITON_BUILD_BLADE`） |
|---|---|
| `_ensure_distributed_submodule()` 克隆并固定 commit | `_ensure_blade_submodule()` 同样（commit `d7ef289`，私有仓库） |
| CMake `add_subdirectory` 编译 C++ 插件 | CMake `ExternalProject` 调 Blade 独立构建（不融合） |
| `get_package_dirs()` 映射 `triton_dist` | 映射 `bladert` 及 `graph` 子包，并 `exclude_package_data` |
| `AscendBuildPy` 复制 bishengir payload | `AscendBuildPy` 解包 Blade wheel payload |
| develop 模式软链 `python/triton_dist` | 软链 `python/bladert`、`python/bladert_skills.py` |

## 3. Blade 的编译依赖

### 3.1 构建期依赖（TA 原构建不需要，开启后新增）

| 依赖 | 用途 | 说明 |
|---|---|---|
| CANN Toolkit（`ASCEND_TOOLKIT_HOME`） | `ccec`、`ld.lld`、`libascendcl.so`/`libruntime.so`/`libc_sec.so` 等 | 必须 `source set_env.sh`；缺失时 CMake configure 阶段 `FATAL_ERROR` |
| **torch（含 CMake 配置）+ torch_npu** | Blade CMake `find_package(Torch CONFIG REQUIRED)`，并探测 `torch`/`torch_npu` 模块 | 构建期硬依赖，需在 TA 构建解释器中安装 |
| CMake ≥ 3.15 | Blade 自身 CMake | TA 要求 ≥ 3.20，已覆盖 |
| C++17 主机编译器、HCC AArch64 交叉编译器 | 主机库、AICPU 包 | 来自 CANN |
| Python ≥ 3.8 + 开发头文件 | pybind11 扩展 | 由 ExternalProject 固定为 TA 的解释器 |
| `pybind11` / `setuptools` / `wheel` | 扩展编译、打包 | `pip install pybind11 setuptools wheel` |
| Blade-private 源码 | 固定 commit `d7ef289` | 私有仓库：无 checkout 时自动克隆需要 gitcode 凭据，也可预先放置目录 |

目标平台固定为 **A5（Ascend 950，`AICORE_ARCH=c310`）**。

### 3.2 构建产物（`Blade-private/output/`）

- `lib/`：`libbladert.so`、`libbladert_builder.so`、`_bladert*.so`、`_bladert_cann_compile*.so`、`native_runtime/*.o`、`*_callback.so`
- `share/Ascend-aicpu_pk.tar.gz`：PK 调度组件安装包（`mk-install-cann` 使用）

### 3.3 运行期依赖

- 与驱动/CANN 匹配的 `torch`、`torch_npu`（合并 wheel **不声明**该依赖）。
- `bladert.graph.ops` 需要项目定制版 `triton_ascend 3.2.2`（见 Blade `INSTALL.md`）；与本仓库 3.6.0 的兼容性需单独确认。

## 4. 对 TA 现有编译的影响

### 4.1 默认关闭（`OFF`）

- 仅向 CMake 多传一个 `-DTRITON_BUILD_BLADE=OFF`；不拉源码、不生成 CMake 目标、不注册包、wheel 内容不变。

### 4.2 开启后（`ON`）

| 维度 | 影响 |
|---|---|
| 构建环境 | 新增 CANN + torch/torch_npu 硬依赖；缺失时报错并给出提示 |
| 构建流程 | `cmake --build` 阶段多一个串行目标 `bladert`（ninja console pool），执行 Blade 的 configure → 编译 → install |
| 重复执行 | `BUILD_ALWAYS TRUE`：TA 的 `setup.py` 会调用两次 `cmake --build`，每次都会重跑 Blade 的增量构建（含重新 configure、清理 `kernel_cache/`） |
| 构建时长 | 首次增加 Blade 完整编译时间，之后为增量 |
| 磁盘 | Blade 源码目录内生成 `build/`、`output/`、`bladert.egg-info`；wheel 增加约 5.3 MB（224 个文件） |
| 源码管理 | `third_party/ascend/Blade-private` 未被 `.gitignore` 忽略，提交时注意不要误加 |
| Python ABI | Blade 扩展与 TA 共用同一解释器，`.so` 的 cp 标签一致 |
| 版本锁定 | checkout 不是固定 commit 直接失败（与 TD 行为一致）；在 git worktree 中 `.git` 是文件，`_is_git_repo()` 为 False，会跳过 fetch/checkout（TD 既有行为） |
| 打包顺序 | payload 在 `build_py` 阶段合并，依赖 `build_ext` 先完成；单独执行 `setup.py build_py` 会报 "BladeRT artifacts not found" |
| manylinux | Blade 的 `.so` 依赖 CANN 库，`auditwheel repair` 会报错，需要在 CI 中 `--exclude` 或不启用 Blade |
| setuptools | `exclude_package_data` 需要 setuptools ≥ 62.3（TA 实际构建环境已满足；`pyproject.toml` 的最低声明仍是 40.8） |

## 5. 最终包形态与单独编译的差异

### 5.1 单独编译 Blade

```
bash scripts/build.sh [--install]     # 产出 output/ 与 dist/bladert-0.3.2-cp311-cp311-<plat>.whl
```

wheel 内容：`bladert/`（Python 模块 + `lib/` + `builder/include` + `runtime/include` + `runtime/src/inc` + `cmake/` + `cann/` + `operator_project/`）、`bladert_skills.py`、`skills/`、`.agents/`、`.claude/`、`tools/profile/`，以及 `bladert-0.3.2.dist-info`。

### 5.2 合并打包

单一 wheel `triton_ascend-<ver>-cp3xx-cp3xx-linux_<arch>.whl` = triton 原有内容 + 上述 Blade payload（文件集合与单独 wheel 一致，已实测 224/224）。

| 维度 | 单独编译 | 合并打包 |
|---|---|---|
| 包元数据 | 自带 `bladert-0.3.2.dist-info` | 无 bladert dist-info，版本随 `triton_ascend` |
| 依赖声明 | `install_requires=["torch"]` | 不声明 torch，运行时需自行安装 `torch`/`torch_npu` |
| 入口点 | `mk-skills`、`mk-env`、`mk-install-cann` | 相同命令名，并入 `triton_ascend` 的 `console_scripts` |
| 许可证文件 | dist-info 内携带 `LICENSE`、`NOTICE` | 不随 wheel 携带（MulanPSL-2.0 的 NOTICE 需另行处理） |
| 安装/卸载/升级 | `pip install/uninstall bladert` 独立 | 随 `triton_ascend`；**不能**再同时安装单独 bladert wheel（文件互相覆盖） |
| 版本查询 | `pip show bladert` | `pip show triton_ascend`；`bladert.__version__` 仍返回 0.3.2 |
| 平台标签 | `--plat-name` 自定义 | 跟随 triton_ascend wheel |
| 构建解释器 | `PYTHON` 环境变量指定 | 固定为 TA 构建解释器 |
| develop / editable | 在 Blade 源码目录使用 `output/` | `python/bladert` 软链到 Blade 源码，原生库仍从 Blade `output/lib` 解析 |
| 验证 | `--smoke` 运行 `tests/wheel/run_smoke.py` | 未接入 smoke 测试 |

运行时行为不变：`eval "$(python3 -m bladert.env)"` 把 `bladert/lib` 加入 `LD_LIBRARY_PATH`，`mk-install-cann` 可用。

## 6. 使用方式

```bash
source /path/to/cann/set_env.sh
python3 -m pip install pybind11 setuptools wheel   # 构建解释器中还需 torch、torch_npu
TRITON_BUILD_BLADE=ON python3 setup.py bdist_wheel
# 或在本地 build_main.sh 的环境变量块中增加 TRITON_BUILD_BLADE=ON
```

源码也可手工放置：`git clone https://gitcode.com/Ascend/Blade-private.git third_party/ascend/Blade-private`（需处于 commit `d7ef289`），或通过 CMake 变量 `TRITON_BLADE_SRC_DIR` 指向其他位置。

## 7. 已知限制与后续建议

1. **许可证**：合并后不再携带 Blade 的 `LICENSE`/`NOTICE`，发布前需补充 NOTICE 声明。
2. **manylinux CI**：`auditwheel repair` 需对 CANN 库做 `--exclude`。
3. **smoke 测试**：可把 Blade 的 `run_smoke.py` 接入 TA 的 wheel 校验。
4. **torch 依赖**：构建环境需要 torch/torch_npu；是否在 wheel 中声明运行依赖待定。
5. **版本兼容**：Blade 文档要求定制版 `triton_ascend 3.2.2`，合并进 3.6.0 后 `bladert.graph.ops` 的兼容性需验证。
6. **commit 升级**：更新 Blade 版本时修改 `_BLADE_COMMIT_ID`。

## 8. 验证记录

- CMake 块独立验证：`OFF` 无影响；缺源码 / 缺 CANN 均 `FATAL_ERROR`；生成命令 `cmake -E env PYTHON=<解释器> bash scripts/build.sh`。
- `_bundle_blade_payload` 基于现有 `output/` 实跑：224 个文件全部合并，dist-info 已丢弃，`.so`/`install.sh` 权限保留，`import bladert` 正常（0.3.2）。
- 包注册、`exclude_package_data`、entry_points、develop 软链单测通过；`OFF` 时不产生任何变化。
- 未执行完整的 TA + Blade 联合构建。

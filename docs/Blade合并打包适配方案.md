# Blade 合并打包适配方案（triton-ascend × Blade-private）

> 分支：`feature/bundle-blade`（基于 `origin/main-dev` @ `86b79f381`），提交 `e72122371`
> 原则：**只合并打包，不做代码融合**；打包方式与 `TRITON_BUILD_TD`（Triton-Distributed）同构。

关键结论：
blade_rt包能否集成到TA包中---可行,通过TRITON_BUILD_BLADE开关控制是否构建blade

问题点：
1. 构建方面--依赖CANN\torch ，TA原有构建不依赖
2. blade 目前只支持A5 ,TA 包不区分芯片
3. Blade 目前pip show 查不到，ladert.__version__ 版本号回落到0.0.0
4. TA whl总体增加2M左右，解压后增加5MB左右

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

### 2.2 代码改动（2 个文件）

根目录 `CMakeLists.txt`、`setup.py` 等上游文件在构建时会被 `third_party/ascend/patch/*.patch` 整体打补丁，不能直接修改（否则 `git apply` 因上下文不匹配而失败），因此开关声明放在 triton-ascend 自己的 `third_party/ascend/CMakeLists.txt` 中。

| 文件 | 改动 |
|---|---|
| `third_party/ascend/CMakeLists.txt` | 声明 `option(TRITON_BUILD_BLADE ... OFF)`；`if(TRITON_BUILD_BLADE)`：校验源码与 `ASCEND_TOOLKIT_HOME`，`ExternalProject_Add(bladert)` 调用 Blade 的 `scripts/build.sh`，`PYTHON` 固定为 TA 构建解释器 |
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

## 4. 引入 Blade 对 TA 的影响

### 4.1 默认关闭（`OFF`）：无影响

- 仅向 CMake 多传一个 `-DTRITON_BUILD_BLADE=OFF`；不拉源码、不生成 CMake 目标、不注册包、不新增依赖，wheel 内容与大小不变。

### 4.2 开启后（`ON`）的影响总览

| 影响项 | 引入前（仅 TA） | 引入后（开启 Blade） |
|---|---|---|
| **打包对 CANN 的依赖** | **不依赖**：TA 构建只需预编译 LLVM、ninja、pybind11 等；bishengir 以预编译 payload 随包分发，构建期不调用 CANN 工具链 | **依赖**：CMake configure 阶段校验 `ASCEND_TOOLKIT_HOME`，缺失直接 `FATAL_ERROR`；构建机/镜像必须安装 CANN 并先 `source set_env.sh` |
| 对 torch 的依赖 | 不依赖 | 依赖 `torch`（含 CMake 配置）和 `torch_npu`，需安装在 TA 的构建解释器中 |
| 构建步骤 | 仅 TA 自身 CMake 工程 | 多一个串行目标 `bladert`（ninja console pool）：Blade configure → 编译（`-j 1`）→ install 到 `output/` |
| 构建时长 | — | 首次增加 Blade 全量编译；之后为增量，但 TA 每次 `cmake --build`（`setup.py` 调用两次）都会重跑 Blade 的 configure 与增量编译 |
| **wheel 大小** | 压缩 409 MB / 解压 1.35 GB（含 bishengir 编译器）；不含编译器时 114 MB / 359 MB | **+1.8 MB**（压缩后，约 0.4%）；安装后增加 4.2 MB、224 个文件 |
| wheel 顶层内容 | `triton/`、`triton_*.dist-info` | 新增 `bladert/`、`bladert_skills.py`、`skills/`、`.agents/`、`.claude/`、`tools/profile/` |
| 包元数据 | — | `console_scripts` 新增 `mk-skills`、`mk-env`、`mk-install-cann`；不新增 dist-info，不新增 `install_requires` |
| CI | 现有 workflow 无需 CANN | 默认 `OFF` 不受影响；开启后需 CANN + torch，manylinux 流水线的 `auditwheel repair` 需对 CANN 库 `--exclude` |
| 源码 | — | 新增 `third_party/ascend/Blade-private`（私有仓库、固定 commit、未被 `.gitignore` 忽略） |
| 运行期 | — | 不 `import bladert` 则无变化；`import bladert` 时按 Blade 既有逻辑执行 `ensure_registered()` |
| 开发模式 | — | `pip install -e` 后 `python/` 下新增 `bladert` 软链（与 TD 的 `triton_dist` 一致） |

### 4.3 CANN 依赖的由来与边界

- **TA 原本不需要 CANN**：TA 的 C++ 构建只依赖预编译 LLVM；Ascend 侧编译器 bishengir 以预编译 payload 形式随 wheel 分发，构建期不使用 CANN 的编译器与库。
- **Blade 需要 CANN**：其 CMake 用 `ccec`、`ld.lld` 编译设备代码，链接 `libascendcl.so`、`libruntime.so`、`libc_sec.so` 并依赖 CANN 头文件；`scripts/build.sh` 自身在 `ASCEND_TOOLKIT_HOME` 未设置时也会退出。
- **检查时机**：TA 的 CMake configure（本方案新增）→ Blade `build.sh` → Blade CMake，三处任一缺失都会终止构建并给出提示。
- **不需要 CANN 的步骤**：`build_py` 阶段的 payload 合并（`_bundle_blade_payload`）只读取 `output/` 并调用 Blade 的 `setup.py bdist_wheel`，前提是 `output/` 已由 CMake 阶段生成。
- **运行期**：Blade 运行本就需要 CANN（`eval "$(python3 -m bladert.env)"`），与是否合并无关。

### 4.4 其他细节

- **上游文件不可直接修改**：构建时 `_apply_triton_ascend_patch()` 会先 `git checkout --` 还原所有被 `third_party/ascend/patch/*.patch` 覆盖的文件（根目录 `CMakeLists.txt`、`setup.py`、`python/triton/...` 等）再打补丁，因此这些文件上的未提交修改会被丢弃，已提交的修改也会让 `git apply` 失败。Blade 相关改动全部放在 triton-ascend 自有文件（`third_party/ascend/CMakeLists.txt`、`third_party/ascend/build/setup_patch.py`）中。
- 版本锁定：checkout 不是固定 commit 直接失败（与 TD 一致）；在 git worktree 中 `.git` 是文件，`_is_git_repo()` 为 False，会跳过 fetch/checkout（TD 既有行为）。
- 打包顺序：payload 在 `build_py` 阶段合并，依赖 `build_ext` 先完成；单独执行 `setup.py build_py` 会报 "BladeRT artifacts not found"。
- 磁盘：Blade 源码目录内生成 `build/`、`output/`、`bladert.egg-info`；每次构建清理 `kernel_cache/`。
- Python ABI：Blade 扩展与 TA 共用同一解释器，`.so` 的 cp 标签一致。
- setuptools：`exclude_package_data` 需要 setuptools ≥ 62.3（实际构建环境已满足；`pyproject.toml` 的最低声明仍为 40.8）。

## 5. 最终包形态与单独编译的差异

### 5.1 单独编译 Blade

```
bash scripts/build.sh [--install]     # 产出 output/ 与 dist/bladert-0.3.2-cp311-cp311-<plat>.whl
```

wheel 内容：`bladert/`（Python 模块 + `lib/` + `builder/include` + `runtime/include` + `runtime/src/inc` + `cmake/` + `cann/` + `operator_project/`）、`bladert_skills.py`、`skills/`、`.agents/`、`.claude/`、`tools/profile/`，以及 `bladert-0.3.2.dist-info`。

### 5.2 合并打包

单一 wheel `triton_ascend-<ver>-cp3xx-cp3xx-linux_<arch>.whl` = triton 原有内容 + 上述 Blade payload（文件集合与单独 wheel 一致，已实测 224/224）。

| 维度 | 单独编译 | 合并打包 | 举例 |
|---|---|---|---|
| 包元数据 | 自带 `bladert-0.3.2.dist-info` | 无 bladert dist-info，版本随 `triton_ascend` | `pip list` 单独编译显示 `bladert 0.3.2`；合并打包只有 `triton_ascend 3.6.0...`，看不到 bladert |
| 依赖声明 | `install_requires=["torch"]` | 不声明 torch，运行时需自行安装 `torch`/`torch_npu` | `pip install bladert-*.whl` 会自动安装 torch（可能装成 CUDA 版）；`pip install triton_ascend-*.whl` 不会，需另行 `pip install torch torch_npu` |
| 入口点 | `mk-skills`、`mk-env`、`mk-install-cann` | 相同命令名，并入 `triton_ascend` 的 `console_scripts` | 两种方式 `mk-env` 都可用；合并后命令记录在 `triton_ascend-*.dist-info/entry_points.txt`，卸载 triton_ascend 会一并删除 |
| 许可证文件 | dist-info 内携带 `LICENSE`、`NOTICE` | 不随 wheel 携带（MulanPSL-2.0 的 NOTICE 需另行处理） | 单独编译安装后存在 `site-packages/bladert-0.3.2.dist-info/LICENSE`；合并后 wheel 内没有该文件，需从 Blade 仓库另行附带 |
| 安装/卸载/升级 | `pip install/uninstall bladert` 独立 | 随 `triton_ascend`；**不能**再同时安装单独 bladert wheel（文件互相覆盖） | 合并后 `pip uninstall triton_ascend` 会同时移除 `bladert/`；升级 Blade 需重新构建整个 triton_ascend wheel；再装 `bladert-*.whl` 会覆盖 `bladert/`，卸载任一方都会破坏另一方 |
| 版本查询 | `pip show bladert` | `pip show triton_ascend`；`bladert.__version__` 退化为 **0.0.0** | 合并后 `pip show bladert` 提示 not found，`importlib.metadata.version("bladert")` 抛 `PackageNotFoundError`；`python -c "import bladert; print(bladert.__version__)"` 输出 `0.0.0`（单独编译输出 `0.3.2`） |
| 平台标签 | `--plat-name` 自定义 | 跟随 triton_ascend wheel | 单独编译：`bladert-0.3.2-cp311-cp311-manylinux_2_39_x86_64.whl`；合并打包：`triton_ascend-3.6.0-cp311-cp311-linux_x86_64.whl` |
| 构建解释器 | `PYTHON` 环境变量指定 | 固定为 TA 构建解释器 | 单独编译 `PYTHON=python3.10` 生成 `_bladert.cpython-310-*.so`；合并打包由 TA 的解释器决定，TA 用 3.11 则生成 `_bladert.cpython-311-*.so`，与 `triton/_C` 同 ABI |
| develop / editable | 在 Blade 源码目录使用 `output/` | `python/bladert` 软链到 Blade 源码，原生库仍从 Blade `output/lib` 解析 | 合并后 `pip install -e` triton-ascend，修改 Blade 的 `.py` 即时生效；改动 C++ 仍需在 Blade 目录执行 `bash build.sh` 更新 `output/lib` |
| 验证 | `--smoke` 运行 `tests/wheel/run_smoke.py` | 未接入 smoke 测试 | 单独编译 `bash scripts/build.sh --smoke` 自动校验 wheel；合并打包需自行执行 `eval "$(python3 -m bladert.env)"` 和导入检查 |

运行时行为基本不变：`eval "$(python3 -m bladert.env)"` 把 `bladert/lib` 加入 `LD_LIBRARY_PATH`，`mk-install-cann` 可用。唯一的差异是 `bladert.__version__`：Blade 通过 `importlib.metadata.version("bladert")` 取版本，合并后没有 bladert 的 dist-info，回退为 `0.0.0`。

### 5.3 引入前后的目录变化（安装到 site-packages）

```
site-packages/
├── triton/                                   ← TA 原有，内容不变
│   ├── backends/ascend/                      bishengir/、bin/、lib/ 等
│   └── tools/                                ← TA 原有，与下方 Blade 的顶层 tools/ 无关
├── triton-3.6.0.dist-info/                   ← TA 原有
├── triton_ascend-<ver>.dist-info/            ← TA 原有；entry_points.txt 新增 3 个 mk-* 命令
│
│   ── 以下为引入 Blade 后新增 ──
├── bladert/                                  150 个文件，3.8 MB
│   ├── graph/  runtime/  builder/            Python 模块，以及 runtime/include、builder/include 头文件
│   ├── lib/                                  libbladert.so、libbladert_builder.so、_bladert*.so、*_callback.so、native_runtime/*.o
│   ├── cann/install.sh                       mk-install-cann 使用的安装脚本
│   └── cmake/  operator_project/
├── bladert_skills.py                         mk-skills 的入口模块
├── skills/                                   SKILL.md、mk-operator-development/、mk-native-operator-development/
├── .agents/skills/                           指向 skills 的 agent 配置
├── .claude/skills/
└── tools/profile/                            性能分析脚本
```

| 路径 | 引入前 | 引入后 | 说明 |
|---|---|---|---|
| `triton/` | 有 | 不变 | TA 主体，不做任何修改 |
| `triton_ascend-*.dist-info/entry_points.txt` | 仅 TA 命令 | 新增 `mk-skills`、`mk-env`、`mk-install-cann` | 唯一被修改的既有文件（RECORD 除外） |
| `bladert/` | 无 | 新增，150 个文件 / 3.8 MB | Blade 包与原生产物 |
| `bladert_skills.py`、`skills/`、`.agents/`、`.claude/` | 无 | 新增，70 个文件 / 0.4 MB | Blade 的 skills 组件 |
| `tools/profile/` | 无 | 新增，4 个文件 | 顶层通用目录名，不属于 `triton/tools/` |
| `<venv>/bin/` | TA 命令 | 新增 `mk-skills`、`mk-env`、`mk-install-cann` 脚本 | 分别指向 `bladert_skills:main`、`bladert.env:main`、`bladert.graph.install:main` |
| `bladert-0.3.2.dist-info/` | 仅单独安装时有 | 无 | 合并后不再出现，版本信息只在 triton_ascend 的元数据中 |

说明：

- 与 TA 现有顶层目录没有重名冲突；`skills/`、`tools/`、`.agents/`、`.claude/` 是通用目录名，若环境中其他包也安装同名顶层目录会相互覆盖（单独安装 Blade 时同样存在）。
- 卸载 triton_ascend 时，上述新增目录随 RECORD 一并移除。
- 源码仓库侧：新增 `third_party/ascend/Blade-private/`（不纳入版本管理，构建后含 `build/`、`output/`、`dist/`）；`pip install -e` 开发模式下额外生成 `python/bladert` 和 `python/bladert_skills.py` 两个软链。

## 6. 使用方式

```bash
source /path/to/cann/set_env.sh
python3 -m pip install pybind11 setuptools wheel   # 构建解释器中还需 torch、torch_npu
TRITON_BUILD_BLADE=ON python3 setup.py bdist_wheel
# 或在本地 build_main.sh 的环境变量块中增加 TRITON_BUILD_BLADE=ON
```

源码也可手工放置：`git clone https://gitcode.com/Ascend/Blade-private.git third_party/ascend/Blade-private`（需处于 commit `d7ef289`），或通过 CMake 变量 `TRITON_BLADE_SRC_DIR` 指向其他位置。

构建环境注意事项（实测）：

- **LLVM 必须包含 HiF8 定义**：`main-dev` 锁定的 AscendNPU-IR 和 triton-ascend 补丁都引用 `mlir::HiFloat8Type`，仅 tablegen 可用不够，还需要生成的 `BuiltinTypes.h.inc`。本机可用的是 `/data/shared/llvm/llvm-f6ded0be-0886b17f-ubuntu-x64-full-7fa1650e`；`~/.triton/llvm/llvm-ubuntu-x64` 当前指向的 `packages/llvm-f6ded0be-3f5016d1-ubuntu24.04-x64` 不含该定义。
- **不要把 `CXX=/usr/bin/clang-18` 导出到合并构建**：TA 自身不受影响（`setup.py` 显式指定 `clang++`），但 Blade 的独立构建会继承该变量，用 C 驱动链接 C++ 可执行文件（`tools/fake/sha256sum`）时缺少 libstdc++ 而失败。
- **子模块**：worktree 需要先初始化 `third_party/ascend/AscendNPU-IR`，否则 CMake configure 在 `add_subdirectory` 处失败。
- **bishengir 编译器**：TA 只在设置 `TRITON_ASCEND_BISHENGIR_PATH`（指向含 `bin/bishengir-compile`、`bin/bishengir-opt`、`lib/` 的目录）或 `TRITON_BUILD_NPUIR=ON` 时才把编译器打进 wheel；否则产出的 wheel 无法独立编译 kernel。
- **Blade 子构建以 `-j 1` 串行执行**：Blade 开启了 `-flto`，其 `cmake --build` 在 ninja 下运行时，GNU make 的 jobserver 会触发 gcc-13 `lto-wrapper` 的内部错误（`jobserver_info::get_token`）；`-j 1` 让 make 不创建 jobserver，单独执行 `build.sh` 时不存在该问题。实测串行构建约 1 分钟。

## 7. 已知限制与后续建议

1. **版本号**：合并后 `bladert.__version__` 为 `0.0.0`；如需保留真实版本，可在合并 payload 时用 Blade wheel 元数据中的版本改写 `bladert/__version__.py`（会改动 Blade 文件内容，当前未做）。
2. **许可证**：合并后不再携带 Blade 的 `LICENSE`/`NOTICE`，发布前需补充 NOTICE 声明。
3. **manylinux CI**：`auditwheel repair` 需对 CANN 库做 `--exclude`。
4. **smoke 测试**：可把 Blade 的 `run_smoke.py` 接入 TA 的 wheel 校验。
5. **torch 依赖**：构建环境需要 torch/torch_npu；是否在 wheel 中声明运行依赖待定。
6. **版本兼容**：Blade 文档要求定制版 `triton_ascend 3.2.2`，合并进 3.6.0 后 `bladert.graph.ops` 的兼容性需验证。
7. **commit 升级**：更新 Blade 版本时修改 `_BLADE_COMMIT_ID`。

## 8. 验证记录

- CMake 块独立验证：`OFF` 无影响；缺源码 / 缺 CANN 均 `FATAL_ERROR`；生成命令 `cmake -E env PYTHON=<解释器> bash scripts/build.sh`。
- `_bundle_blade_payload` 基于现有 `output/` 实跑：224 个文件全部合并，dist-info 已丢弃，`.so`/`install.sh` 权限保留，`import bladert` 正常（0.3.2）。
- 包注册、`exclude_package_data`、entry_points、develop 软链单测通过；`OFF` 时不产生任何变化。
- 包大小实测：Blade payload 压缩后 1.8 MB、解压后 5.3 MB（224 个文件）；本机 TA 3.6.0 cp311 wheel 为 357–394 MB。
- Blade 实际构建：在 `third_party/ascend/Blade-private` 以 ExternalProject 使用的方式执行 `PYTHON=<解释器> bash scripts/build.sh`，29 秒完成，产出 `output/` 与 `dist/bladert-*.whl`。
- 安装对比：把合并 payload 包装成 triton_ascend 风格的 wheel，与单独 bladert wheel 分别装入两个隔离 venv。文件列表一致；`python -m bladert.env`、`mk-env`、`bladert/lib` 解析、`bladert/cann/install.sh` 定位、三个入口命令均一致；差异只有 `bladert.__version__`（0.0.0 vs 0.3.2）和 `pip show bladert`。
- **完整联合构建**（`main-dev` @ `86b79f381` + 本方案，`TRITON_BUILD_BLADE=ON`，CANN 9.3.0.beta.1）：成功产出 `triton_ascend-3.6.0.post0+gitfe6f9727-cp311-cp311-linux_x86_64.whl`，压缩 409 MB、解压 1.35 GB、586 个文件。其中 `triton/` 356 个文件（含 bishengir 编译器 987.5 MB、`triton/_C` 333 MB），Blade payload 224 个文件 / 4.2 MB，dist-info 仅 `triton_ascend` 一个，`entry_points` 含 3 个 `mk-*` 命令。
- 不设置 `TRITON_ASCEND_BISHENGIR_PATH`（且 `TRITON_BUILD_NPUIR=OFF`）时，TA 自身不会把 bishengir 编译器打进 wheel（114 MB），这是 TA 既有规则，与 Blade 无关。

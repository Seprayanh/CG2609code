# SCPS 表 1–3 实验材料（中文说明）

> 本目录来自组员提交的"代码与表 1–3 全量统计补充包"。英文说明、目录与原实验机路径的对应关系、以及批量脚本使用的环境变量见 [README.md](README.md)。下文命令均在仓库根目录运行。

本补充包专门补齐交接核查中指出的两部分缺失代码与统计材料（全部文件已统一为 LF 换行、无 UTF-8 BOM）：

1. **`experiments/gpu_ablation/` —— 图 3（表 3）GPU 核函数消融版本 `G1`、`G2` 的完整 CUDA 源码、补丁、一键构建脚本与资源验证记录**
2. **`experiments/table1/` —— 论文大表（表 1 景深 DoF16 + 运动模糊 MBcam48，兼含表 2/表 3）的全量模型清单（7 个数据集）、批量任务生成与调度脚本、官方基线运行脚本（`DOF-GS`、`DoF-Gaussian`）、均值汇总脚本及逐例原始得分表**

---

## 一、快速验证入口（队友 / 导师拿到后 1 分钟内即可核验）

### 1. 一键复算并核对论文表 1、表 2、表 3 全部均值（纯 Python 标准库，1 秒出结果）

```bash
python3 experiments/table1/recompute_paper_tables.py
```

该脚本直接读取 `experiments/table1/aggregation_and_records/records/` 下的归档评分记录，并对论文表 1、表 2、表 3 **每一行每一列**做严格的 `assert` 数值核验：
- **输入粒度说明（与脚本实际逻辑严格一致）**：
  - **表 1（DoF16 / MBcam48）与表 2（采样消融）**：脚本从**已按随机种子与视角聚合好的逐模型（case-level）均值文件**出发（`scene_means.json`、`object_scene_means.json`、`next_cohort_scene_means/`、`mbcam48_means.json`、`sampling_case_metrics.json`，其中表 2 同步存有 `mean_by_seed_over_views` 逐种子均值），对所有模型做等权平均复算总表；完整的“逐种子 → 逐视角 → 逐模型”上游评分逻辑位于 `batch_runners/` 中的 `run_cohort.py`、`run_motion.py` 与 `ablations.py`。
  - **表 3（GPU 消融）**：脚本直接从**逐视角明细表** `gpu_per_view.csv`（每个变体 135 行）出发，先算每个模型的视角平均一致率，再对 65 个模型等权平均复算论文表 3 的 `Match`（并同步打印按 135 视角直接统计的对照值）。

脚本断言核对的全部论文发表数值如下：
- **表 1 左（DoF16，5 方法共同覆盖 167 个模型：80 真实场景 + 87 物体）**：
  - `3DGS`: `36.28 / 0.908 / 0.165 / 0.064`
  - `GPS`: `34.90 / 0.886 / 0.276 / 0.074`
  - `DoF-Gaussian`: `32.88 / 0.982 / 0.057 / 0.043`
  - `DOF-GS`: `30.06 / 0.936 / 0.139 / 0.113`
  - `SCPS (Ours)`: **`43.76 / 0.960 / 0.254 / 0.028`**
- **表 1 右（MBcam48，3 方法共同覆盖 30 个真实场景 / 90 视角）**：
  - `3DGS`: `19.70 / 0.714 / 0.438 / 0.277`
  - `GPS`: `19.52 / 0.673 / 0.602 / 0.284`
  - `SCPS (Ours)`: **`37.30 / 0.922 / 0.479 / 0.067`**
- **表 2（采样策略消融，65 个模型：35 真实场景 + 30 物体）**：
  - `(a) Frame-wide, random (S1)`: `37.85 / 42.32 / 0.033 / 0.0119`
  - `(b) Interleaved, random (S2)`: `38.91 / 44.17 / 0.026 / 0.0099`
  - `(c) Interleaved, LD (S3)`: **`39.10 / 44.44 / 0.024 / 0.0095`**
- **表 3（GPU 核函数消融，65 个模型 / 135 视角）**：
  - `(d) Full SCPS (G0)`: `Reg=52, Local=64 B`
  - `(e) w/o kernel specialization (G1)`: `Reg=61, Local=240 B, Match=93.33%`（按 65 模型等权；若按 135 视角直接统计为 `122/135 = 90.37%`）
  - `(f) w/o early class testing (G2)`: `Reg=51, Local=64 B, Match=100%`（`135/135`）
  - `(g) w/o warp compaction (G3)`: `Reg=46, Local=64 B, Match=100%`（`135/135`）

### 2. 一键从 `Graphics` 仓库源码编译 `gps_headless_ablation`（含 G0 / G1 / G2 / G3）

前提：已按 `deploy/`（部署包）编译好标准版 `Graphics/build/gps/build/gps_headless`。随后在 `gps` 编译环境中运行（注意 `gps` 环境纯 C++/CUDA 无 Python，直接调用 `gpsref` 或系统 `python3` 驱动 `ninja` 即可）：

```bash
conda activate gps
python3 experiments/gpu_ablation/build_ablation.py \
  --graphics-dir /path/to/Graphics \
  --out-dir ./build_ablation
```

- **兼容性**：`build_ablation.py` 基于纯 C++/CUDA 语法锚点生成消融源码并复用 `ninja -t commands gps_headless` 的精确编译参数，**同时兼容 `Graphics` 主分支 `a77c000`（5 个模块补丁）与合并前分支 `cbccd83`（10 个补丁）**，不会改动原有的 `gps_headless`。
- 编译输出：
  - `./build_ablation/gps_headless_ablation`：图 3 消融可执行程序
  - `./build_ablation/ptxas.log`：`nvcc -Xptxas=-v` 寄存器与局部内存编译日志

---

## 二、第 1 项补充详情：图 3 GPU 消融（`experiments/gpu_ablation/`）

| 文件 | 作用说明 |
|---|---|
| `gpu_ablation.patch` | **直接基于当前 `Graphics` `main` (`a77c000`) 生成**的 `src/core/rendering/passes/gaussian_point_splatting.cu` unified diff 补丁，清晰展示 `G1` 与 `G2` 的全部代码改动（另附历史分支备份 `gpu_ablation_cbccd83.patch`） |
| `gaussian_point_splatting.cu` | 基于 `Graphics` `main` (`a77c000`) 打上消融补丁后的完整 CUDA 源文件（可直接对照阅读） |
| `build_ablation.py` | 便携版一键构建脚本（支持 `--graphics-dir` 与 `--out-dir`，已在 `main` `a77c000` 上实测编译通过） |
| `verification_a77c000.json` | **最新在 `Graphics` `main` (`a77c000eaf082582a74abe1dc17de5fb61ceaf74`) 上的实测验证报告**：包含 `a77c000` 标准版 `gps_headless`、`cbccd83` 旧标准版及 `a77c000` 消融版 `G0`–`G3` 的二进制哈希、运行时寄存器/局部内存（52/64, 61/240, 51/64, 46/64）以及 `column_base` / `auditorium` 多视角 PFM **100% SHA-256 逐字节一致**证明 |
| `ptxas_a77c000.log` | 在 `Graphics` `main` (`a77c000`) 上编译 `gps_headless_ablation` 产出的 `nvcc -Xptxas=-v` 原始编译日志 |
| `build_ablation_original.py` | 实验机原始构建脚本备份（原路径 `11_gpu_ablation_five_scenes_2026-12-10/protocol/build_ablation.py`） |
| `run_gpu_ablation.py` | 初始 5 场景 G0–G3 渲染、运行时 `cudaFuncGetAttributes` 资源采集与 PFM SHA-256 逐字节一致性比对脚本 |
| `compiler_resources.json` | `ptxas` 与 CUDA 运行时交叉核对的 `G0`–`G3` 寄存器（52 / 61 / 51 / 46）与局部内存（64 / 240 / 64 / 64 B）记录 |
| `summary.json` / `repeatability.json` | 初始 5 场景消融汇总与 `G1` 重复性记录 |

### G0–G3 四个变体在代码中的精确实现与运行方式

1. **`G0`（Full SCPS）**：默认不设 `GPS_GPU_ABLATION`，JSON 配置 `"interleave_compaction": true`（与原版 `gps_headless` 输出逐字节 100% 相同）。
2. **`G1`（w/o kernel specialization）**：运行时设置环境变量 `GPS_GPU_ABLATION=G1`，JSON `"interleave_compaction": true`。代码走 `gpuAblationPreprocessUnified` 与 `gpuAblationSplatUnified`，将编译期模板拆分的 pinhole / interleaved / motion / DoF 分支合并进单一巨型核函数走运行时分派（导致每线程寄存器从 52 升至 61，局部内存溢出从 64 B 升至 240 B）。
3. **`G2`（w/o early class testing）**：运行时设置环境变量 `GPS_GPU_ABLATION=G2`，JSON `"interleave_compaction": true`。代码走 `splatGaussianPointsKernelInterleaved<2, false, true, /*EARLY_CLASS_TEST=*/false>`，抽样阶段不做 `class_hit` 提前过滤（`accepted = (1u << N) - 1u` 全部进入 warp 压缩队列），在消费端完成 `class_splat` 投影后再执行 `class_hit` 判定。
4. **`G3`（w/o warp compaction）**：不设 `GPS_GPU_ABLATION`，JSON 配置 `"interleave_compaction": false`。代码走 `COMPACT = false` 分支，关闭跨 lane 的 warp 前缀和压缩队列。

### 表 3 中 `G1` 的 `Match = 93.33%` 统计口径与 13 个非逐字节一致视角说明

1. **统计口径（统一采用模型等权）**：
   - 表 3 报告的 **`93.33%`** 为**按模型等权均值（case-weighted mean）**：先计算每个模型的一致率（35 个真实场景各有 3 个视角，30 个物体各有 1 个视角），再对全部 65 个模型取等权平均（与论文表 1、表 2 的模型等权口径保持一致）。
   - 若直接按全部 135 个视角等权统计（view-weighted mean），结果为 **`122 / 135 = 90.37%`**（因为 13 个非逐字节一致的视角全部出现在 3 视角的真实场景中，30 个物体 100% 逐字节一致）。`recompute_paper_tables.py` 已同时核验并打印这两种口径。
2. **为什么 `G1` 有 13 个视角不是逐字节相同？**
   - `G1` 将不同模式的核函数合并为统一大核，导致寄存器占用上升并发生局部内存溢出（`splat` 局部内存 64 B → 240 B，`preprocess` 64 B → 528 B），从而引起编译器指令调度与浮点运算（FMA/舍入）顺序的极微小差异；而 `G2`、`G3` 均达到 100%（135/135）逐字节一致。
   - 在全部 13 个非逐字节一致的视角中，**全局最大绝对 RGB 像素误差仅为 `0.000735`**（约 `0.19 / 255`，远小于 8-bit 图像单级量化步长 `1/255 ≈ 0.00392`），即差异小于一个 8 位灰度级（存为 8 位 PNG 时，落在量化边界上的像素最多相差 1 级）；其中 10 个视角的差异像素数少于 1,000 个（最少仅 2 个像素，误差低至 `1.53e-5` 浮点舍入量级）。
   - **关于 `historic_main_street`（`c023`，`1920 × 1920`）的单独说明**：该视角出现 `261,239` 个差异像素（占全图 `3,686,400` 像素的 `7.09%`），但最大绝对像素误差仍仅有 **`0.000291`**（约 `0.074 / 255`）。推测原因是室外大场景中存在大面积散焦高斯的宽 CoC 重叠区，浮点舍入边界上的极微弱差异会随散焦足迹扩散到较多像素（未单独验证）；差异幅值保持在 `3×10⁻⁴` 以下，属于浮点舍入效应，不影响渲染结果的正确性。

---

## 三、第 2 项补充详情：表 1（及表 2/3）模型清单、批量脚本、汇总脚本与基线脚本（`experiments/table1/`）

### 关于模型数量与 7 个数据集的口径说明
全部实验模型来自 **7 个公开数据集**：`Mip-NeRF 360`、`Tanks and Temples`、`Deep Blending`、`SeaThru-NeRF`、`Wanderland`、`NeRF Synthetic (Blender)`、`Met Splats`：
- **阶段批次演进**：本地早期先有初始 17 例（10 真实场景 + 7 Blender 物体），随后扩充了 `50 真实场景 + 50 物体 = 100 模型` 批次（见 `manifests/dof16_cohort_plan_41.json` + `dof16_remaining_cohort_plan_59.json`），最后又增补了平衡扩展批次 `30 真实场景 + 30 物体 = 60 模型`（见 `manifests/dof16_extension_cases_60.json`），总计 **177 个 DoF16 模型**（其中 10 个真实场景早期仅配置了 3 种景深方法，故 5 种方法共同覆盖 **167 个模型**，即论文表 1 左半部分均值来源）。
- **表 1 右半部分（MBcam48 运动模糊）**：共跑了 60 个真实场景（见 `manifests/mbcam48_cases_60.json`），其中前 **30 个真实场景**共同跑齐 `3DGS`、`GPS`、`SCPS (Ours)` 三种方法（即论文表 1 右半部分均值来源）。

### 1. 模型清单与逐视角光学参数（`manifests/`）
- `cases.csv`：**全量模型总表**（列出每个模型所属数据集、真实场景/物体类别、各实验/基线方法覆盖情况及选定相机索引）。
- `view_configs.json` & `views_and_reference_checks.csv`：**全部视角的精确光学与运动参数**（焦距 `focus_distance`、光圈半径 `aperture_radius`、快门起点位姿 `shutter_open_camera`、对焦锚点 `anchor_uv`、裁剪框及 Sobol 真值半数/全数样本收敛 PSNR）。
- `real_scenes_manifest.json` & `objects_manifest.json`：真实场景与 Met Splats 物体资产的上游来源与哈希清单。
- `dof16_cohort_plan_41.json`、`dof16_remaining_cohort_plan_59.json`、`dof16_extension_cases_60.json`、`mbcam48_cases_60.json`：各批次冻结的场景与相机选择清单。
- `template_jobs_gps.json`：批量生成 `gps_headless` 任务的基准模板。

### 2. 官方基线方法运行适配器脚本（`baselines/`）
> 可直接拷入 `Graphics/eval/baselines/` 目录使用，依赖环境对应 `experiments/table1/baselines/requirements_*.txt`。

- `dofgs_official.py`：调用官方 **DOF-GS** (`cfd635c7...`) CUDA 光栅化器在固定 3DGS `.ply` 和匹配薄透镜参数（$F = z_f, K_{\text{apert}} = 2 f_y^{\text{internal}} A$，2×2 超采样后盒式下采样）下渲染景深图，内置 `--calibrate` 单高斯 CoC 几何标定自检。
- `dof_gaussian_official.py`：调用官方 **DoF-Gaussian** (`a33dda66...`) 分两步（`rasterize` 渲染 RGB 与归一化深度 $D/\alpha$ 并按共享薄透镜参数计算有符号 CoC；`scatter` 调用官方 CuPy `ModuleRenderScatter` 圆形散射核与 $\gamma=2$ 合成虚化后下采样），同样内置 `--calibrate` 标定自检。
- `dof-gaussian-cupy-compat.patch`：DoF-Gaussian 在 CuPy 13.6 下的兼容补丁。
- 注：`3DGS` 针孔基线由 `gsplat 1.5.3` classic 模式直接光栅化（见 `run_cohort.py` / `run_motion.py`）；`GPS` 针孔基线由 `gps_headless` 去除 `dof` / `motion` / `interleave` 字段累积 64 帧生成。

### 3. 批量生成任务文件与调度运行脚本（`batch_runners/`）
- `dof16_cohort/run_cohort.py`：**表 1 左（DoF16）核心批量生成与运行脚本**。自动读取模型清单与 `cameras.json`，计算可见表面焦点深度 $z_f$ 与匹配 DoF16 光圈 $A = 16 z_f / [f_y (1 - 1/3)]$，冻结写出 `jobs_dof16.json` 与 `jobs_gps.json`，依次调度 256 样本 Sobol 薄透镜参考图、`3DGS`、`Official DOF-GS`、`Official DoF-Gaussian`、`GPS` 与 `SCPS (Ours)`（真实场景种子 `17, 29, 43`，物体种子 `17`），并用 `eval/metrics.py` 评分写出逐场景均值 `*_scene_mean.json`。
- `dof16_extension_and_ablations/`（`select_cases.py`, `extension.py`, `ablations.py`, `run_all.sh`）：60 例平衡扩展批次的选景、5 方法评测以及配对同视角的表 2 采样消融（`S1`–`S4`）与表 3 GPU 消融（`G0`–`G3`）批量调度脚本。
- `mbcam48_motion_blur/`（`select_scenes.py`, `run_motion.py`, `run_batch.sh`）：**表 1 右（MBcam48）核心批量生成与运行脚本**。按每个视角可见高斯不透明度加权中位深度 $z_{\text{ref}}$ 计算 48 像素相机横移轨迹，冻结写出 `jobs_mbcam48.json` 与 `jobs_gps.json`，调度 128 样本 Sobol 快门参考图、`3DGS`、`GPS` 与 `SCPS (Ours)` 并评分写出 `scene_means.json`。
- `historical_protocols/`：打包了上述脚本引用的全部早期批次底层协议模块（`prepare_cohort_references.py`、`refine_reference_focus.py`、`finish_ours_dof_comparison.py`、`run_five_method.py`、`score_sampling.py` 等），避免脱离原实验机 `D:/CG-Experiments/runs` 后找不到历史模块。

### 4. 汇总平均值脚本与全量逐例得分表（`aggregation_and_records/`）
- `recompute_paper_tables.py`（位于上一级目录）：**零外部路径依赖的一键复算与断言核验脚本**。
- `aggregate.py` & `publish_tables.py`：实验机原始汇总脚本（汇总全部 DoF16 167/177 例、采样消融 65 例、GPU 消融 65 例/135 视角，生成 `tables_1_to_3.json`）。
- `publish_motion.py`：实验机 MBcam48 原始审计与汇总脚本（汇总 60 场景与共同 30 场景，生成 `mbcam48_means.json`）。
- `experiment_details.md`：完整的实验协议、7 大数据集分布表、光学/快门标定公式与统计口径总说明。
- `records/`：全量逐例/逐视角评分归档（`dof16_case_metrics.csv`、`mbcam48_means.json`、`sampling_case_metrics.json`、`gpu_per_view.csv`、`gpu_timings.csv`、`tables_1_to_3.json` 及 `aggregate.py` 读取的全部 `*_scene_mean.json`）。

---

## 四、若需合入 `Graphics` 主仓库的对应目录映射

如果队友希望将这批脚本直接提交进 `Graphics` 仓库，可按原实验机目录结构对应放入：
- `experiments/table1/baselines/{dofgs_official.py, dof_gaussian_official.py}` → `Graphics/eval/baselines/`
- `experiments/gpu_ablation/*` → `Graphics/results/dof16/gpu_ablation_g0_g3/`
- `experiments/table1/batch_runners/dof16_cohort/*` → `Graphics/results/dof16/next_cohort_protocol/`
- `experiments/table1/batch_runners/dof16_extension_and_ablations/*` + `aggregate.py` → `Graphics/results/dof16/extension_experiment/`
- `experiments/table1/batch_runners/mbcam48_motion_blur/*` + `publish_motion.py` → `Graphics/results/motion_blur/`

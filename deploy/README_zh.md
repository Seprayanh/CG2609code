# SCPS 实验环境部署包（ArtGS 风格）

本文件夹打包了论文 **SCPS: Subpixel-Consistent Point Splatting for Depth of Field and Motion Blur** 全部实验（表 1–4、采样消融、GPU 消融、大规模性能与参考图评测）的完整运行环境规范、版本号清单、一键部署脚本与环境锁文件，确保在任意具备 NVIDIA GPU 的 Linux 或 Windows WSL2 机器上可精确复现。

---

## 1. 核心环境版本速查表

| 环境名称 | 用途 | Python | CUDA 工具链 | PyTorch / 核心库 | NumPy 版本 |
|---|---|---|---|---|---|
| **`gps`** | 编译 SCPS (Ours) 与 GPS C++/CUDA 无头渲染器 `gps_headless` | — (纯 C++/CUDA) | `12.6.85` (`cmake 3.31.11`, `ninja 1.13.2`, `gcc/g++ 13.4.0`) | `cuda-cccl 12.6.77`, `libcublas-dev 12.6.4.1`, `libcurand-dev 10.3.7.77` | — |
| **`gpsref`** | **主实验 Python 环境**：薄透镜/快门参考图生成、`3DGS` 针孔基线、PSNR/SSIM/LPIPS/FLIP 评测与批量调度 | `3.10.22` | `12.4.131` (PyTorch `cu124` 轮子) | `torch==2.4.1+cu124`, `torchvision==0.19.1+cu124`, `gsplat==1.5.3`, `lpips==0.1.4`, `flip-evaluator==1.7`, `scipy==1.15.3`, `scikit-image==0.24.0` | **`1.26.4`** |
| **`dof-gaussian`** | 外部官方基线 `DoF-Gaussian` (CVPR 2025) | `3.9.23` | `12.1.105` | `torch==2.4.1+cu121`, `cupy-cuda12x==13.6.0`, `open3d==0.19.0`, `plyfile==1.1.3` | **`1.26.4`** |
| **`dofgs`** | 外部官方基线 `DOF-GS` | `3.9.23` | `11.8.89` | `torch==2.0.1+cu118`, `kornia==0.6.12`, `torch-cluster==1.6.3+pt20cu118`, `plyfile==0.8.1` | **`1.24.1`** |

### 代码仓库固定 Commit（确保逐字节可复现）
- **操作系统与显卡验证环境**：`Ubuntu 22.04.5 LTS`（Linux x86_64 / WSL2），NVIDIA RTX 3060 (12 GB, Driver `610.88`) 及 NVIDIA A100-SXM4-80GB (Driver `535.129.03`)。
- **Graphics 仓库**：`main` 分支 `a77c000`（PR #1 合并后），补丁集 `patches/0001`–`0005`，每个补丁对应一个模块。
  - `lockfiles/environment-check.txt` 是在合并前的 `cbccd83`（YJZ 分支，旧补丁 `0001`–`0010`）上实测记录的。新的 5 个补丁由旧的 10 个按模块重新整理而来，去掉注释后两者生成的 CUDA/C++ 代码逐字相同（只改了日志前缀和一个菜单文字），所以实测结论同样适用于 `a77c000`。
- **GPS 上游子模块** (`JorisAR/gaussian-point-splatting`)：`54d1308ede68662c9129db5b4af61c26f69499a6`。
- **DoF-Gaussian 官方仓库**：`a33dda66b4824121eac4127aa86452ebcd2f5771`（需打 `experiments/table1/baselines/dof-gaussian-cupy-compat.patch` 兼容 CuPy 13.6）。
- **DOF-GS 官方仓库**：`cfd635c7d215eec1cbb104c6f6d139b29278ece7`。

---

## 2. 目录文件说明

```text
deploy/
├── README_zh.md                           # 本部署与运行指南（仓库根目录的 requirements.txt 是 ArtGS 风格主环境依赖清单）
├── environment_scps.yml                   # gpsref 主评测/参考图 Conda 环境定义
├── environment_gps_build.yml              # gps CUDA C++ 渲染器编译 Conda 环境定义
├── deploy_env.sh                          # Linux / WSL2 一键建环境 + 编译 gps_headless + 自检脚本
├── verify_env.py                          # 环境版本号、CUDA、评测指标库与二进制完整性校验脚本
└── lockfiles/
    ├── environment-check.txt              # 实验机实测通过日志与上游 commit 记录
    ├── gps-conda-explicit.txt             # gps 编译环境 conda 精确包 URL 锁文件
    ├── gpsref-conda-explicit.txt          # gpsref 运行环境 conda 精确包 URL 锁文件
    ├── gpsref-pip-freeze.txt              # gpsref 运行环境完整 pip freeze 列表
    └── requirements-full-pins.txt         # 原 41 项全量固定版本清单（含间接依赖）
```

---

## 3. 在其他电脑上的部署步骤（模仿 ArtGS 标准流程）

### 方式 A：一键自动部署（推荐，Linux / WSL2）

在仓库根目录执行：

```bash
bash deploy/deploy_env.sh
```

（也可以指定另一份仓库：`bash deploy/deploy_env.sh /path/to/Graphics`。）以下方式 B 的命令都在 `deploy/` 目录内执行。

> 没有 NVIDIA 显卡的机器也能运行此脚本来检查安装是否顺利：脚本检测不到显卡时，会自动按 7.5 / 8.6 / 8.9 架构编译 gsplat 和 `gps_headless`，自检显示 `GPU available: False` 属正常。渲染和评测仍需要 GPU。

### 方式 B：手动分步部署（ArtGS 风格命令行）

#### 第 1 步：配置并安装主 Python 实验环境 (`gpsref`)
```bash
conda env create -f environment_scps.yml     # Python 3.10 + nvcc 12.4（gsplat 首次使用时需要现场编译 CUDA 内核）
conda activate gpsref
export CUDA_HOME=$CONDA_PREFIX
export CPATH=$CONDA_PREFIX/targets/x86_64-linux/include:$CPATH

# 1. 安装 PyTorch 2.4.1 (CUDA 12.4) 与 gsplat 1.5.3（PyPI 版，与实验机一致）
pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu124
pip install gsplat==1.5.3
python -c "from gsplat.cuda._backend import _C"   # 预编译 gsplat 的 CUDA 内核（一次，约 3–5 分钟）

# 2. 安装 requirements.txt 中的直接依赖 (numpy==1.26.4, lpips==0.1.4, flip-evaluator==1.7 等)
#    需要逐个包精确复现时改用：pip install -r lockfiles/requirements-full-pins.txt
pip install -r ../requirements.txt
```

#### 第 2 步：配置 CUDA 编译环境 (`gps`) 并编译 SCPS 渲染器 (`gps_headless`)
```bash
conda env create -f environment_gps_build.yml
conda activate gps

cd ..
bash scripts/apply_patches.sh --force
bash scripts/build_gps.sh
# 编译产物位于: build/gps/build/gps_headless
```

#### 第 3 步：运行环境自检
```bash
conda activate gpsref
python verify_env.py ..
```

---

## 4. 在部署好的环境中运行单个样例验证 Ours 数据

假设要验证 `优秀实验样例包_SCPS` 中的任意样例（例如 `long_snouted_animal` 或 `playroom`）。该样例包不在本部署包里，需另外获取；每个样例目录应包含 `point_cloud/iteration_30000/point_cloud.ply`、`cameras.json` 和 `jobs_scps_ours.json`。

两条渲染命令的输出宽度必须一致（都是 1920），否则 `metrics.py` 会因图片尺寸不同而报错：`gps_headless` 不读任务文件里的宽度，必须在命令行加 `--set-target-width 1920`。

```bash
# 1. 使用 SCPS (Ours, R=2, 64 frames, seed=17, ld_fixed_jitter) 渲染测试图 (.pfm / .png)
../build/gps/build/gps_headless \
  --model-path <样例目录>/point_cloud/iteration_30000/point_cloud.ply \
  --camera-path <样例目录>/cameras.json \
  --set-target-width 1920 --samples-per-pixel 1 \
  --jobs <样例目录>/jobs_scps_ours.json \
  --out-dir ./verify_out

# 2. 激活 gpsref 生成参考图并计算 PSNR / SSIM / LPIPS / FLIP
#    景深样例用 --samples 256，运动模糊样例用 --samples 128；
#    不写 --samples 时取任务文件里 job["reference"]["samples"]，没有就是 256
conda activate gpsref
export CUDA_HOME=$CONDA_PREFIX
export CPATH=$CONDA_PREFIX/targets/x86_64-linux/include:$CPATH
python ../reference/render_reference.py \
  --model-path <样例目录>/point_cloud/iteration_30000/point_cloud.ply \
  --camera-path <样例目录>/cameras.json \
  --jobs <样例目录>/jobs_scps_ours.json \
  --width 1920 --samples 256 \
  --out-dir ./verify_ref

python ../eval/metrics.py \
  --ref ./verify_ref/<job_name>.pfm \
  --test ./verify_out/<job_name>.pfm
```

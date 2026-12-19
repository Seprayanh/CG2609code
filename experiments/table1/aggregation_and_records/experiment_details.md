# SCPS 实验细节与材料索引

依据 2026 年 12 月工作区已完成的渲染作业、评测脚本和归档报告整理。本文的表 1–3 对应 [最新版实验表](../Graphics/docs/experiment_supplement_plan.md)。本次只读取已有结果并汇总，未重新渲染或训练。

## 1. Datasets 与实验单位

每个 **case** 是一个固定的重建场景或独立物体在某项实验中的实例。一个 **view** 是该场景或物体的一台选定相机及其效果参数。每个真实场景取 3 个视角，每个物体取 1 个视角。一个 view 下可有多个随机种子，每个种子各自累积多帧。以下计数为案例数 / 视角数，同一场景可在不同实验列重复出现。

| 数据来源 | DoF16 | Mbcam48 | 采样消融 | GPU 消融 |
|---|---:|---:|---:|---:|
| [Mip-NeRF 360](https://jonbarron.info/mipnerf360/) | 8 / 24 | 7 / 21 | 5 / 15 | — |
| [Tanks and Temples](https://www.tanksandtemples.org/) | 14 / 42 | 11 / 33 | — | 3 / 9 |
| [Deep Blending for Free-Viewpoint Image-Based Rendering 的 3DGS 输入归档](https://github.com/graphdeco-inria/gaussian-splatting#cloning-the-repository) | — | 2 / 6 | — | 2 / 6 |
| [SeaThru-NeRF](https://sea-thru-nerf.github.io/) | 3 / 9 | — | — | — |
| [Wanderland](https://huggingface.co/datasets/ai4ce/wanderland) | 65 / 195 | 40 / 120 | 30 / 90 | 30 / 90 |
| [NeRF Synthetic（Blender）](https://www.matthewtancik.com/nerf) | 7 / 7 | — | — | — |
| [Met Splats（Met Open Access 单图生成的 3DGS）](https://huggingface.co/datasets/cfahlgren1/met-splats-ply/tree/main) | 80 / 80 | — | 30 / 30 | 30 / 30 |
| **合计** | **177 / 357** | **60 / 180** | **65 / 135** | **65 / 135** |

所有实验使用数据集子集和固定的已有 Gaussian PLY。Mip-NeRF 360、Tanks and Temples、Deep Blending、SeaThru-NeRF 和 NeRF Synthetic 使用已训练的 3DGS 检查点。Wanderland 使用公开预训练 splats 与 COLMAP 来源相机，Met Splats 使用公开的 32K 单图资产和本地生成的虚拟环绕相机。各方法复用同一案例的 PLY。已有新版运行未记录额外训练或微调。部分 Wanderland 老批次使用居中 90° 相机协议，新增批次使用清单所载转换相机。相机选择、换字段与镜头适配均属于渲染输入准备。[来源清单](../Graphics/data/models/real_scenes/manifest.json) · [物体来源](../Graphics/data/models/objects/manifest.json) · [相机协议](../Graphics/results/dof16/next_cohort_protocol/README.md)

| 效果图 | 实际来源及运行 ID |
|---|---|
| Church、Horse Statue、Meeting Room | Tanks and Temples，`church`、`horse_statue`（上游 `horse`）、`meetingroom` |
| Bicycle、Bonsai、Room | Mip-NeRF 360，`bicycle`、`bonsai`、`room` |
| Japanese Gardens Reef | SeaThru-NeRF，`japanese_gardens_reef`（上游归档 `japanese-gradens`） |
| Tree Lined Parking Lot | Wanderland，`tree_lined_parking_lot` |
| Chair、Mic、Ficus、Drums、Ship | NeRF Synthetic，`chair`、`mic`、`ficus`、`drums`、`ship` |
| Gold Neck Ring、Antonius Violin、Saint George | Met Splats，`gold_neck_ring`（476552）、`antonius_violin`（503008）、`saint_george_and_dragon`（466050） |

- **景深覆盖。** 90 个真实场景和 87 个物体。早期扩展批次给以下 10 个真实场景配置了三种景深方法，因此缺 3DGS 与 GPS 两项针孔基线。名单为 `blue_library_reading_room`、`brick_restaurant_storefront`、`fenced_sports_court`、`highrise_indoor_garden`、`m60_outdoor_display`、`mountain_lodge_lawn`、`palace`、`recreation_room_foosball`、`shuttered_shop_stairway`、`woodland_curve`。已有计划记录的是覆盖分配，未给出这 10 例各自只跑三方法的更具体原因。[批次计划](../Graphics/results/dof16/next_cohort_protocol/README.md)
- **运动覆盖。** 冻结清单前 30 场景各跑 3DGS、GPS、Ours，后 30 只跑 Ours。两个分组在作业生成时已确定。共同样本是 30 场景 / 90 视角。[运动清单](../Graphics/results/motion_blur/cases.json)
- **消融覆盖。** 两张表各用五个起始真实场景，加 30 个 Wanderland 场景和 30 个 Met 物体，均为 35 × 3 + 30 × 1 = 135 视角。表 2 和表 3 选用不同的五个起始场景，见 §7。[两表案例与相机清单](experiment_data/ablation_cases.csv) · [扩展作业清单](../Graphics/results/dof16/extension_experiment/cases.json)
- **视角选择。** 早期真实场景及扩展场景选景用低分辨率针孔预览，综合有效覆盖、图像细节和深度跨度选首视角，再考虑位置及朝向差异选两个补充视角。固定并复用已审核的相机索引。新增物体在 320 px 环绕预览中选前景面积与水平灰度边缘评分最高的视角，以前景位置中位数作对焦锚点。早期物体按发布的具体相机选择。运动批次复用已审核的三视角。[相机选择脚本](<D:/CG-Experiments/runs/04_thin_lens_references_20_scenes_2026-12-10/protocol/prepare_cohort_references.py>) · [新增案例脚本](../Graphics/results/dof16/extension_experiment/select_cases.py)

[全量案例 CSV](experiment_data/cases.csv) 包含未展示的案例、各方法覆盖情况及相机索引。[逐视角参数与收敛 CSV](experiment_data/views_and_reference_checks.csv) 和 [视角配置 JSON](experiment_data/view_configs.json) 提供实际光学参数。表 3 初始 5 个 GPU 案例的名称与逐视角数据以 [GPU CSV](experiment_data/gpu_per_view.csv) 为准。

## 2. Implementation Details

### 硬件与配置

12 月新版工作站环境记录为 **NVIDIA GeForce RTX 3060，12,288 MiB，SM 8.6，驱动 610.88，Ubuntu 22.04.5 / WSL**。表 3 编译及资源记录直接标识该设备。表 1 和表 2 的本地作业沿用同一套工作站环境与运行目录。部分逐图报告不单列 GPU 型号，设备归属来自批次环境；旧 A100 实验使用独立环境。编译工具链为 GPS/SCPS CUDA 12.6.85、参考及 3DGS CUDA 12.4.131、DOF-GS CUDA 11.8.89、DoF-Gaussian CUDA 12.1.105。SCPS 直接扩展 GPS CUDA 渲染器；针孔 3DGS 与参考使用 PyTorch 2.4.1+cu124 和 gsplat 1.5.3。[环境记录](<D:/CG-Experiments/setup-logs/environment-check.txt>) · [Python 软件包](<D:/CG-Experiments/setup-logs/gpsref-pip-freeze.txt>) · [编译日志](../Graphics/results/dof16/gpu_ablation_g0_g3/ptxas.log)

输出宽 1920，高度按各模型 `cameras.json` 第一台相机的宽高比取整。例为 Bicycle 1920 × 1276、Bonsai 1920 × 1280、方形物体 1920 × 1920。3DGS 针孔与参考直接在输出尺寸光栅化。GPS、SCPS、DOF-GS、DoF-Gaussian 用 2×2 内部超采样，再回到输出尺寸。GPS/SCPS 按质量作业关闭遮挡剔除，保留层次剔除、点数缩减和 unbiased 2D splatting，`samples-per-pixel=1`。主表未启用额外降噪或色调映射；DoF-Gaussian 的官方 scatter 流程使用内部 gamma 2 并逆变换后下采样。[代表性作业](../Graphics/results/dof16/extension_experiment/run/real_scenes/industrial_pipework/jobs_gps.json) · [适配器](../Graphics/eval/baselines/dof_gaussian_official.py)

| SCPS 参数 | 实跑值 |
|---|---|
| 类别阶数 | `R=2`，每帧四类，S1 除外 |
| 点数分组、压缩批量 | `K=SS²=4`，`B=2` 个标准正态坐标对 / lane / 批次 |
| Opacity cutoff、截断 | 类内沿用针孔 `1/255` 阈值和 3σ 支持范围 |
| 镜头与快门 | 镜头在方形域分层，Shirley–Chiu 同心映射到均匀圆盘。快门在归一化时间分层并置换分配到类 |
| 跨帧 | 默认 `ld_fixed_jitter`，见 §6 |
| CoC、motion clamp | `coc_max_px=0`、`motion_max_px=0`，关闭上限 |
| 主表累积 | GPS 与 Ours 每种子 64 个有效帧。常用 4 帧预热不计入累积 |
| 种子 | 真实场景的 GPS / Ours 为 17、29、43，物体为 17。表 2 同此，表 3 为 17。参考 seed 0 |

[采样和 GPU 数学细节](../Graphics/docs/math.md) · [GPS/SCPS patches](../Graphics/patches)

### DoF16

沿用旧版定义。在深度 $3z_f$ 处，CoC **半径**为 16 个输出像素。以输出像素单位的 $f_y$ 计算 $r(z)=f_y A |1/z-1/z_f|$，故 $A=16 z_f/[f_y(1-1/3)]=24z_f/f_y$。在 2×2 渲染内部，该位置的 CoC 半径是 32 subpixels。焦面每个视角选一次，比较方法共用 $z_f,A$，针孔基线保持零光圈。较新的作业用对焦锚区可见表面的 alpha 加权深度，锚区无效则使用可见 Gaussians 的不透明度加权中位深度。真实景遇到大范围失焦时，在预览深度分布上复核，必要时将焦平面移到可见前景或中层。早期与物体批次的锚点及修订记录各自保存。CoC 标定规则统一，具体焦面选择存在批次差异。[光学作业生成](../Graphics/results/dof16/next_cohort_protocol/run_cohort.py) · [逐视角配置](experiment_data/view_configs.json)

### Mbcam48

零光圈。令 $z_{ref}$ 为可见 Gaussians 按 opacity 加权的中位深度，在这个标定深度处的 **端到端投影位移**为 48 个输出像素。轨迹从中心位置 $C_{close}+ (48z_{ref}/f_x)\,\hat{x}_{cam}$ 线性移到 $C_{close}$，姿态旋转保持固定。快门 $t\in[0,1]$，0 是开启，1 是关闭。纯运动批次和 S4 都使用相机平移。独立物体运动已有旧版 Bicycle `mbobj32` 图和运行记录，未进入新版三张表。[运动作业](../Graphics/results/motion_blur/run_motion.py) · [旧版物体运动素材](../paper_materials_2026-12-10/02_part3/static_sources.md)

## 3. Baselines 与配对比较

| 方法 | 实际代码与版本 | 运行适配 |
|---|---|---|
| 3DGS | [gsplat](https://github.com/nerfstudio-project/gsplat) 1.5.3，classic rasterization，`eps2d=0.3`。原论文 [Graphdeco 3DGS](https://github.com/graphdeco-inria/gaussian-splatting) | 用项目 PLY 和相机 loader 直接渲染一张针孔 RGB，背景按 alpha 合成 |
| GPS | [Gaussian Point Splatting](https://github.com/JorisAR/gaussian-point-splatting) 上游 `54d1308ede68662c9129db5b4af61c26f69499a6` | 使用 patched headless 的原始针孔路径，移除镜头、运动与 interleaved 作业参数，64 帧 |
| DOF-GS | [作者实现](https://github.com/rongduo/DOFGS_implementation)，`cfd635c7d215eec1cbb104c6f6d139b29278ece7` | 直接向官方 CUDA rasterizer 提供 PLY 解码后的高斯属性、统一投影和焦距，`F=z_f`、`K_apert=2f_y^{internal}A`，`kernel_size=0.1`、`band_limit=False`。每视角一次渲染后下采样 |
| DoF-Gaussian | [作者实现](https://github.com/leoShen917/DoF-Gaussian)，`a33dda66b4824121eac4127aa86452ebcd2f5771` | 官方 RGB/depth rasterization，深度按 $D/\alpha$ 还原，根据共享光学参数生成 signed CoC，再用官方 scatter bokeh 和 gamma 2 得到最终图。每视角一次 RGB/depth + scatter |
| SCPS | [Graphics](https://github.com/GuanChenhao323/Graphics) 本地基线 `cbccd835f7e3948190123c8b6bacf08cd881a1da`，GPS patches 0001–0010；GPU 消融使用另存 patch 和二进制哈希 | 交错镜头/快门和低差异采样，64 帧。无需针对场景再优化 |

官方两种 DoF 方法均复用既有模型，以固定输入做渲染比较，跳过各自训练时的学习流程。所有配对使用同一 PLY、相机位姿、基础投影、背景及输出尺寸。主要协议差异是针孔基线未模拟曝光效果、3DGS/参考直接在输出分辨率渲染、景深官方方法有自身的滤波与合成流程、随机方法按帧累积。两种官方方法在本批只接入可控景深，纯相机运动列标 N/A。10 个景深及 30 个运动覆盖缺口见 §1。扩展流程有自动重试、文件与配置校验，发布后记录覆盖齐全；未见因报错另行从这些发布组排除的案例列表。[官方适配器和运行入口](../Graphics/eval/baselines) · [主表汇总代码](../Graphics/results/dof16/extension_experiment/aggregate.py)

**共同案例均值**，每格按 PSNR / SSIM / LPIPS / FLIP 给出。主表原有各方法可用范围的数值保留于原 JSON。

| 方法 | DoF16，共同 167 cases | Mbcam48，共同 30 scenes |
|---|---|---|
| 3DGS | 36.28 / 0.908 / 0.165 / 0.064 | 19.70 / 0.714 / 0.438 / 0.277 |
| GPS | 34.90 / 0.886 / 0.276 / 0.074 | 19.52 / 0.673 / 0.602 / 0.284 |
| DOF-GS | 30.06 / 0.936 / 0.139 / 0.113 | N/A |
| DoF-Gaussian | 32.88 / 0.982 / 0.057 / 0.043 | N/A |
| Ours | 43.76 / 0.960 / 0.254 / 0.028 | 37.30 / 0.922 / 0.479 / 0.067 |

[景深和消融 JSON](experiment_data/tables_1_to_3.json) · [纯运动 JSON](experiment_data/mbcam48_means.json) · [逐案例景深指标](experiment_data/dof16_case_metrics.csv)

## 4. Reference Rendering

参考由独立的 **gsplat classic 3DGS rasterizer** 从同一固定 PLY 完整渲染后做等权 accumulation。每个样本使用单独的相机外参/内参，重新投影 Gaussian 中心、协方差，计算深度及视角相关 SH 颜色，再光栅化和 alpha 合成整幅场景。小批量 GPU dispatch 之后在 CPU 的 RGB 累加缓冲累积，再除以样本总数并保存 float32 PFM 和 PNG。累积在 3DGS 原有 display RGB 域完成。配对参考共享场景、输出参数和效果协议；参考的 Sobol 样本为独立 seed 0 序列，SCPS 使用 17、29、43 中的对应种子及自己的采样器。[参考渲染入口](../Graphics/reference/render_reference.py) · [相机模型](../Graphics/reference/cameras.py) · [光栅化后端](../Graphics/reference/rasterize.py)

| 参考 | 实际采样和相机 | 已有收敛结果 |
|---|---|---|
| DoF16 | 二维 scrambled Sobol 经同心映射落在均匀镜头圆盘。按样本把相机中心沿自身 XY 平移 $(a_x,a_y)$，主点分别补偿 $f_xa_x/z_f$ 和 $f_ya_y/z_f$，使焦平面投影不动 | 357 个视角全部采用 256 镜头样本；前 128 与完整 256 的 PSNR 为 46.30–101.18 dB |
| Mbcam48 | 一维 scrambled Sobol 取快门时间，每个时间点插值位姿、完整渲染，等权平均 | 从 128 样本开始，前一半对全量至少 40 dB，失败可加倍至 1024。180 个视角实际全为 128；64 对 128 为 48.34–84.81 dB |
| S4 联合 | 独立三维 scrambled Sobol，前两维生成镜头偏移、第三维为快门时间。先插值相机位姿，再施加 thin-lens 主点偏移后完整投影并光栅化，逐配对累积 | 从 512 样本对开始，前一半对全量至少 40 dB。135 个视角实际全为 512；256 对 512 为 48.11–94.77 dB |

上述比较用同一序列的前半，衡量采样数增加带来的图像变化。新版延续旧版独立 3DGS/gsplat 多相机累积思路，样本数和批次检查以上述运行记录为准。Bonsai c183 的联合参考为 512 对样本，256 对 512 达 63.64 dB。其 Ours 为 2×2、R=2，64 帧，seed 17，1920 × 1280。联合参考逐样本执行完整相机投影，SCPS 使用其类内位移计算路径。[收敛明细](experiment_data/views_and_reference_checks.csv) · [历史 Joint 作业与结果](<D:/CG-Experiments/runs/08_sampling_joint_five_real_scenes_2026-12-10/bonsai>) · [静态图来源](../paper_materials_2026-12-10/02_part3/static_sources.md)

## 5. Evaluation Metrics

PSNR 为 NumPy 实现，使用全图 RGB 均方误差和 `data_range=1`。SSIM 用 scikit-image 0.24.0 的 `structural_similarity(channel_axis=-1,data_range=1)`。LPIPS 0.1.4 用 VGG，输入从 [0,1] 映射至 [-1,1]，PyTorch inference。FLIP 使用 NVIDIA `flip-evaluator==1.7` 的 LDR 模式，取误差图均值。输入来自 RGB PFM，评分前裁到 [0,1]，在 3DGS display RGB（按 sRGB/LDR 数据解释）域计算，全图包含背景，无 mask。Crop RMSE 用同一 view 的固定矩形，取区域内像素与 RGB 通道上的平方误差均值再开方。旧采样用手工前景矩形，新增使用对焦锚点周围归一化 ±0.19 后裁至边界。各方法共享该视角裁剪；S1–S3 共享 DoF 参考，S4 用相同 ROI 对联合参考评分。[指标实现](../Graphics/eval/metrics.py) · [原采样裁剪](../Graphics/results/dof16/sampling_ablation_s1_s4/foreground_crops.json) · [新增裁剪代码](../Graphics/results/dof16/extension_experiment/ablations.py)

**Equal weight per case** 先对同一视角的 seed 指标取均值，再对同一案例的视角取均值，最终对案例等权平均。例为 1 个真实场景的 3 视角合起来与 1 个物体的单视角权重相同。每个 seed 的图先累积帧，再评测。表 1 的随机真实场景方法及表 2 的真实场景使用三 seed，物体使用 seed 17；确定性方法每视角只评分一次。表中现存均值未附全队列标准差。初始 5 个采样场景已保存逐案例与五场景均值的跨种子 SD，初始 Bicycle、Truck、Train 的 Ours 原始 summary 也有跨 seed 均值 SD。[采样标准差原表](../Graphics/results/dof16/sampling_ablation_s1_s4/five_scene_means.json) · [逐例采样指标](experiment_data/sampling_case_metrics.json) · [Bicycle 标准差示例](<D:/CG-Experiments/runs/03_ours_bicycle_dof16_2026-12-10/summary.json>)

## 6. Sampling Ablation

| 设置 | 实际运行 |
|---|---|
| S1 | DoF16，R=1，`random`，整帧共享单个镜头样本 |
| S2 | DoF16，R=2，`random`，四类交错使用四个镜头样本 |
| S3 | DoF16，R=2，`ld_fixed_jitter` |
| S4 | S3 加沿相机 X 轴的线性平移，所有案例用 DoF16 + Mbcam32。32 指焦平面 $z_f$ 处的 32 个输出像素端到端位移 |

Random 每帧独立重抽 uniform Cranley–Patterson shift 和单元内 jitter，取样经同心圆盘映射。S1 的一格对应圆盘均匀样本。S3 使用以 plastic number 为基数的二维 additive R2 低差异序列作跨帧偏移，运行内 jitter 固定；有运动时采用黄金比相位加到快门分层，按类置换。S1–S3 的输入、光学参数、输出尺寸、2×2 SS、随机种子列表和点数生成规则一致。R 改变类和候选测试数，点数预算和 $K$ 不随 R 改变。R=1 无需启用 interleaved warp compaction。16 帧和 64 帧作业分开输出，校验 16 帧 seed 序列等于 64 帧序列前缀。全部四种设置共用同一批 65 个案例和相机。S4 对联合参考评分，S1–S3 对景深参考评分。[采样协议](<D:/CG-Experiments/runs/08_sampling_joint_five_real_scenes_2026-12-10/protocol/run_sampling.py>) · [采样评分脚本](<D:/CG-Experiments/runs/08_sampling_joint_five_real_scenes_2026-12-10/protocol/score_sampling.py>) · [采样器数学](../Graphics/docs/math.md#13-frame-indexed-camera-sampling-patch-0008)

论文精选的 [02_sampling_16frames.png](<../实验补充/消融实验/论文精选/02_sampling_16frames.png>) 与本地已发布采样 PNG 的 SHA-256 一致。单场景网格使用 seed 17，误差为逐像素 $\mathrm{mean}_{RGB}|I-I_{ref}|$，公共显示范围 0–0.10。附件所述 WebP 文件名未在本地归档中定位，以上核验针对 PNG 和评分脚本。[单场景采样图](../Graphics/results/dof16/sampling_ablation_s1_s4/figures) · [扩展逐视角图索引](experiment_data/image_index.csv)

## 7. GPU Ablation

G0 为完整实现。G1、G2、G3 各以 G0 为基线独立关闭一组优化。配置固定 DoF16、R=2、64 帧、seed 17、`ld_fixed_jitter`，与 G0 使用同一轨迹及模型。

| 版本 | 实际差异 | 寄存器 / 线程 | 局部内存 B / 线程 | 已存计时 ms / 帧 |
|---|---|---:|---:|---:|
| G0 | 编译期拆分、早期 class test、warp compaction | 52 | 64 | 47.09 |
| G1 | 统一 pinhole/interleaved 预处理分支，splat 的 DoF/非 DoF 走运行时分派，保留其他优化 | 61 | 240 | 86.15 |
| G2 | 把 class predicate 后移至 splat 计算后，保留相同 class-consistent filtering。候选可先进入 warp 队列 | 51 | 64 | 66.45 |
| G3 | 无跨 lane 压缩。每 lane 逐个候选测试，执行所有有效命中 | 46 | 64 | 55.70 |

资源是表 3 的 DoF、R=2 splat kernel，CUDA 运行时函数属性和 ptxas 交叉核查，同一 RTX 3060 编译版本。主要编译选项为 SM 86、`-O3`、`--use_fast_math`、`-lineinfo` 和 `-Xptxas=-v`。G1 的预处理局部内存另为 528 B / thread，其他为 64。表中计时由既有 CUDA event 日志重新聚合，先对每 view 取 64 帧渲染中位数，再平均视角和案例，覆盖各 variant 的 135 视角。CUDA event 包围渲染调用，帧累加和文件写出在计时区间之外。时间列为归档测量的复算，本次未重新跑计时。[资源 JSON](../Graphics/results/dof16/gpu_ablation_g0_g3/compiler_resources.json) · [消融补丁](../Graphics/results/dof16/gpu_ablation_g0_g3/gpu_ablation.patch) · [计时 CSV](experiment_data/gpu_timings.csv)

对每 view，逐像素任一 RGB 通道与 G0 的 float PFM 数值有差异即计 1；最大绝对差在所有像素和通道取最大；byte-identical 是两个完整 PFM 文件逐字节相等的布尔值。先平均同一案例下的 view，再等权平均案例。G1 为 1377.1897 像素、$1.044885\times10^{-5}$、93.33%；全局最大绝对差为 0.000735283。G2/G3 为 0、0、100%。G1 的早期两个有差视角复跑确认同一变体自身逐字节可复现。现有记录支持差异由执行路径改变触发，尚未定位到 G1 的特定运算或舍入点。历史 patch 0010 已定位的 FMA 问题对应旧 compaction 开/关测试，适用范围见 §10。[逐视角 PFM 对比](experiment_data/gpu_per_view.csv) · [可重复性记录](../Graphics/results/dof16/gpu_ablation_g0_g3/repeatability.json)

**表 2 与表 3 的五例差异。** 两表共享新增的 60 个案例。表 2 起始五例是 Stump、Counter、Bonsai、Treehill、Room。表 3 的聚合代码接入的是 Dr Johnson、Playroom、Auditorium、Courthouse、Lighthouse。因此两表均为 65 / 135，但真实场景名单有五例替换。以各表的 `old_cases` 和 `extension_cases` 为准。[实际表 2/3 JSON](experiment_data/tables_1_to_3.json) · [GPU 原始五例](../Graphics/results/dof16/gpu_ablation_g0_g3/summary.json)

## 8. Foreground Opacity Bias

[精选图 01](<../实验补充/消融实验/论文精选/01_foreground_opacity_bias.png>) 与脚本生成的 `fig_bias_1d.png` SHA-256 完全一致。生成函数为 `fig_bias_1d`。它使用 1D 共位层的数值模拟，四层具有相同 soft-box opacity profile，峰值参数 0.6，半宽 18 px，边缘尺度 3 px。曲线中四层使用相同的屏幕坐标和位移，可理解为零相对间距。示意图上的层间距仅用于绘图，脚本没有赋予 3D Gaussian 的尺度或世界空间间距。横轴 -60 至 60 px 共 1201 点，一维均匀光圈位移半径 14 px。

设 $a_s(x)$ 为单层在光圈样本 $s$ 下的平移 profile。黑线用 [-14,14] 等距 401 点估计 $\mathbb E_s[1-(1-a_s)^4]$。红线先对每层平均 profile，再计算 $1-(1-\mathbb E_s[a_s])^4$。蓝线用 NumPy `default_rng(3)` 的 256 个均匀位移，每次四层共享同一个样本，先合成再平均。蓝线来自该 1D 模拟，未调用完整 SCPS CUDA。函数含全部计算参数和出图数据的生成逻辑。[生成脚本](../Graphics/eval/tools/paper_diagrams.py:30)

## 9. 原图、原始数据和复现入口

- 论文精选图为本地现有 PNG，保留原分辨率。[真实场景对比](<../实验补充/景深运动模糊/论文精选/01_real_scene_depth_of_field.png>) · [独立物体对比](<../实验补充/景深运动模糊/论文精选/02_object_depth_of_field.png>) · [Truck 纯相机运动对比](<../实验补充/景深运动模糊/论文精选/03_truck_camera_motion_blur.png>) · [Bonsai 联合对比](<../实验补充/消融实验/论文精选/03_bonsai_joint_dof_motion.png>)
- 完整图组。[真实场景对比](../Graphics/results/dof16/real_scene_comparisons) · [物品对比](../Graphics/results/dof16/blender_qualitative/method_comparison) · [60 个纯运动场景](../Graphics/results/motion_blur/comparisons) · [早期单场景采样、联合网格和归档](../Graphics/results/dof16/sampling_ablation_s1_s4) · [447 份 PNG 路径与像素尺寸索引](experiment_data/image_index.csv)
- Bonsai c183 的 S4 和 512 样本参考均有 1920 × 1280 独立 PNG。归档另留原始 PFM、16/64 帧的对应结果、n=256 检查点和 jobs。[全分辨率 SCPS PNG](../paper_materials_2026-12-10/02_part3/01_joint_dof_motion_blur/bonsai_c183_dof16_mbcam32_ours_s4_64f_seed17.png) · [全分辨率参考 PNG](../paper_materials_2026-12-10/02_part3/01_joint_dof_motion_blur/bonsai_c183_dof16_mbcam32_joint_reference_512samples.png) · [原始 run](<D:/CG-Experiments/runs/08_sampling_joint_five_real_scenes_2026-12-10/bonsai>)
- 逐场景配置、结果与脚本。[DoF/采样/GPU 汇总](experiment_data/tables_1_to_3.json) · [运动汇总](experiment_data/mbcam48_means.json) · [逐例指标](experiment_data/dof16_case_metrics.csv) · [逐视角配置](experiment_data/view_configs.json) · [参考生成](../Graphics/reference/render_reference.py) · [指标代码](../Graphics/eval/metrics.py) · [景深与消融发布脚本](../Graphics/results/dof16/extension_experiment/aggregate.py) · [运动汇总脚本](../Graphics/results/motion_blur/publish_motion.py)
- 新增批次保留逐视角 JSON、评分和 PNG；部分大 PFM 被运行脚本压缩清理。可从 [扩展运行树](../Graphics/results/dof16/extension_experiment/run) 按 case id 查找报告和图片。[早期 20 场景参考目录](<D:/CG-Experiments/runs/04_thin_lens_references_20_scenes_2026-12-10>) 保存早期景深 PFM。

## 10. 新旧版本关系

新版沿用历史 A100 patch 0010 系列的核心估计器。包括 GPS 随机点生成、R² 类共享镜头/时间样本、class-consistent filtering、低差异跨帧采样、warp compaction 以及关闭 CoC/motion clamps。默认 R=2 和 `ld_fixed_jitter` 已存在于旧版核心路径。新版新增的是固定 PLY 上的官方 DoF baseline 适配、更广数据与相机协议、独立联合参考、G0–G3 GPU 开关和 RTX 3060 记录。具体历史表有各自的帧数、场景、设备和选项，应引用对应的原始 A100 作业。历史 compaction 开/关的 36/36 PFM 一致性与表 3 的多版本、多视角记录对应不同测试。已有的 98.1M 性能、72 组多层验证、64/256/1024 帧、R=4 及 time-to-quality 数据继续使用原 A100 记录。[实验总记录](../Graphics/docs/experiments_record.md) · [patch 0010](../Graphics/patches/0010-gps-dof-fma-determinism-and-unclamped-defaults.patch) · [历史 GPU 检查](../Graphics/results/perf0010/README.md) · [历史和本地计时来源](../paper_materials_2026-12-10/03_performance/README.md)


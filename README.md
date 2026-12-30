# FIVES 眼底视网膜血管分割：三专家解剖连通路由与零标注分歧预警

深圳大学《人工智能的临床应用实践》第 3 组课程项目代码仓库。  
**团队成员**：倪祺鱇（2024220076）、郑林樾（2024220011）、黄伟宸（2024220052）、李若曦（2024220057）  
**班级与专业**：2024 级生物医学工程（创新班）｜**指导教师**：童立

---

## 1. 项目简介与核心结果

面向高分辨率（`2048×2048`）眼底彩照中**末梢细血管漏检、暗区主干断裂、无真值重度失效难察觉**三类临床痛点，本仓库实现了同构 ResNet34 U-Net 的**三专家尺度分工＋8 邻域解剖连通门控路由**，并复用全眼与高清专家的固有预测分歧完成**零标注失效预警**。

| 评估任务与数据集 | 核心指标（3 种子 `42/43/44` 均值） | 相对同构高清单专家变化 |
| :--- | :--- | :--- |
| **FIVES 官方测试集**（200 眼，一次性终评） | Dice `0.8998`｜clDice `0.9025`｜最细 1/3 血管召回 `0.7889` | Dice `+0.21 pp`｜clDice `+0.51 pp`（178/200 眼胜出）｜细枝召回 `+2.74 pp`（197/200 眼胜出） |
| **低对比难图亚组**（FIVES 测试集 `LC=0`，n=16） | clDice 净增达清晰眼（`LC=1`）的 **3.6 倍** | 暗区与低对比度血管树连通恢复最显著 |
| **零标注失效预警**（FIVES 官方 200 眼，无标注输入） | 重度失效（Dice < 0.80）AUROC `0.933`；转交前 10% 后放行组 Dice `0.9205` | 无需额外训练，稳定拦截重雾废片 `122_G` |
| **下游形态量化误差**（FIVES 官方 200 眼 MAE） | 断裂碎片 MAE `-40.6%`｜面积密度 MAE `-10.6%`｜中位管径 MAE `-7.7%` | 显著缓解血管树断裂，分叉点残余相对误差 `10.7%` |
| **CHASE_DB1 跨中心零样本**（28 眼，2× 尺度对齐） | 对标 `1stHO`：Dice `0.806`｜clDice `0.837` | 高于双医生互评基线（Dice `0.777` / clDice `0.828`）；同时验证跨院固定阈值 `T=0.205` 触发 `0/28` 边界 |

### 关键架构与案例展示（含成功案例与失败案例）

| 系统架构与连通路由机制 | 官方测试集 4 类典型案例（成功 `34_A`＋失败 `57_D` / `122_G` / `23_A`） |
| :---: | :---: |
| ![三专家架构](figures/fig01_architecture.png) | ![成功与失败案例](figures/fig05_cases_success_and_failure_2x2.png) |

| 零标注分歧预警与选择性复核 | CHASE_DB1 跨中心零样本与尺度对齐 |
| :---: | :---: |
| ![零标注预警](figures/fig07_zero_gt_triage.png) | ![跨中心验证](figures/fig09_chasedb1_external.png) |

---

## 2. 目录结构

```text
第3组_FIVES视网膜血管分割_代码仓库/
├── README.md                       # 本说明文档（环境、数据集与权重获取、快速评估、图表复现与全量训练指引）
├── frozen_config.json              # 冻结超参、3 种子列表及 9 份权重相对路径
├── requirements.txt                # 经实测锁定的 Python 依赖清单
├── download_weights.py             # 一键从 GitHub Release 下载并 SHA256 校验 9 份冻结权重
├── reproduce_figures.py            # 无需原始数据集，直接基于 results/ 复现核心定量图表
├── paths.py                        # 便携数据集路径解析（优先读取环境变量 FIVES_DATA_DIR / CHASE_DATA_DIR）
├── prepare_cache.py                # FIVES 预处理与细血管（q33 / q33∪全树骨架）缓存生成脚本
├── train_expert.py                 # 单专家（global512 / full2048 / skel2048）训练脚本
├── routing.py                      # 白盒 8 邻域解剖连通门控路由核心实现
├── metrics.py                      # Dice / clDice / Sensitivity / Precision / IoU / q33_8n 评价实现
├── router_v2_dev.py                # 自适应路由对照实验与零标注风险分定义
├── eval_routing_suite.py           # FIVES 官方 200 眼一次性终评、亚组统计与形态量化脚本
├── eval_zero_gt_triage.py          # 零标注跨尺度分歧预警与选择性复核评估脚本
├── eval_chasedb1.py                # CHASE_DB1 28 眼跨中心零样本与 2× 尺度对齐评估脚本
├── splits/                         # 固定数据划分清单（仅文件名与元数据，不含原始图像）
│   ├── train_470_oof.csv           # 去重后 470 张唯一训练图（附五折编号）
│   ├── val_120.csv                 # 去重后 120 张独立消融/选参验证图（含 1 张空标注图 447_G）
│   └── test_200_meta.csv           # 官方 200 张测试集疾病与画质元数据
├── runs/                           # 9 份冻结权重配置（config.json 随仓保存，.pt 权重托管于 GitHub Release）
│   ├── final/                      # 种子 42、44 配置与权重目录（6 份）
│   └── ablation/                   # 种子 43 配置与权重目录（3 份）
├── results/                        # 关键原始评估结果表（CSV/JSON）与逐图案例可视化（不含原始数据集与大体积概率数组）
└── figures/                        # 期末报告与实验报告核心结果图（含成功与失败案例）
```

> **重要说明**：本仓库**不包含任何原始图像数据集**（遵守课程规范与开源协议）；全部 **9 份冻结模型权重**（每份 `93.38 MB`，共约 `840 MB`）托管在本仓库的 GitHub Release [`v1.0.0-weights`](https://github.com/nqklgzx/retinal-vessel-segmentation/releases/tag/v1.0.0-weights) 中，运行 `python download_weights.py` 即可自动下载、校验 SHA256 并解压到 `runs/` 对应路径。

---

## 3. 环境配置

已验证运行环境：**Windows 11（x64）｜Python 3.10.4｜PyTorch 2.12.1 + CUDA 13.0｜NVIDIA RTX 4070 Laptop GPU（8 GB 显存）**。

```bash
# 1. 创建并激活虚拟环境
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

# 2. 按本机 CUDA 版本安装 PyTorch（示例为 CUDA 13.0）
pip install torch==2.12.1 torchvision==0.27.1 --index-url https://download.pytorch.org/whl/cu130

# 3. 安装其余锁定依赖
pip install -r requirements.txt
```

---

## 4. 数据集下载与目录摆放（不含在仓库内）

### 4.1 FIVES 主数据集（800 张 `2048×2048` 眼底彩照）
* **官方来源**：Jin et al., *FIVES: A Fundus Image Dataset for Artificial Intelligence based Vessel Segmentation*, Scientific Data, 2022 (`DOI: 10.1038/s41597-022-01564-3`)
* **官方下载页**：<https://figshare.com/articles/figure/FIVES_A_Fundus_Image_Dataset_for_AI-based_Vessel_Segmentation/19688169>
* **目录结构要求**：下载解压后放置于 `./datasets/FIVES/`（或通过环境变量 `FIVES_DATA_DIR` 指定路径）：

```text
datasets/FIVES/
├── train/
│   ├── Original/          # 600 张训练池原图（*.png）
│   └── Ground truth/      # 600 张人工血管标注（*.png）
└── test/
    ├── Original/          # 200 张官方测试集原图（*.png）
    └── Ground truth/      # 200 张官方测试集标注（*.png）
```

### 4.2 CHASE_DB1 外部跨中心验证集（28 张儿童眼底彩照）
* **官方来源**：Fraz et al., *IEEE TBME* 2012｜Kingston University Retinal Image Analysis
* **官方下载页**：<https://blogs.kingston.ac.uk/retinal/chasedb1/>
* **目录结构要求**：下载解压后将 28 组 `Image_XX[LR].jpg`、`Image_XX[LR]_1stHO.png`、`Image_XX[LR]_2ndHO.png` 放置于 `./datasets/CHASEDB1/`（或通过环境变量 `CHASE_DATA_DIR` 指定路径）。

### 4.3 获取 9 份冻结模型权重（托管于 GitHub Release，约 840 MB）

为保持 Git 仓库轻量与克隆速度，9 份冻结 `.pt` 权重（每份 `93.38 MB`）独立托管于本仓库 Release [`v1.0.0-weights`](https://github.com/nqklgzx/retinal-vessel-segmentation/releases/tag/v1.0.0-weights)：

```bash
# 自动从 GitHub Release 逐个下载、校验 SHA-256 并放置到 runs/ 对应位置（支持断点跳过已完成文件）
python download_weights.py

# 仅检查本地 9 份权重是否存在且 SHA-256 一致
python download_weights.py --check-only
```

---

## 5. 快速复现图表与评估

### 5.0 一键复现核心定量图表（无需下载数据集，约 3 秒）

基于仓库内归档的 `results/` 原始评估表，直接重新绘制疾病/画质亚组对比、零标注选择性复核曲线、下游形态误差对比与 CHASE_DB1 外部验证 4 张核心定量图（输出至 `reproduce_out/figures/`）：

```bash
python reproduce_figures.py --out-dir reproduce_out/figures
```

### 5.1 复现 FIVES 官方 200 眼 3 种子终评、亚组分析与形态量化（需数据集与冻结权重，约 2–5 分钟）

```bash
python eval_routing_suite.py \
  --meta-csv splits/test_200_meta.csv \
  --orig-dir datasets/FIVES/test/Original \
  --gt-dir "datasets/FIVES/test/Ground truth" \
  --global-ckpts runs/final/s42_global512/last_model.pt runs/ablation/A3_global_raw_div255_20e1p_s43/last_model.pt runs/final/s44_global512/last_model.pt \
  --full-ckpts   runs/final/s42_full2048/last_model.pt  runs/ablation/A3_full_raw_div255_20e2p_s43/last_model.pt   runs/final/s44_full2048/last_model.pt \
  --expert3-ckpts runs/final/s42_skel2048/last_model.pt runs/ablation/A4_skel_raw_div255_20e2p_s43/last_model.pt   runs/final/s44_skel2048/last_model.pt \
  --seeds 42 43 44 --alpha 0.25 --tau 0.50 --r-conn 1 \
  --confirm-frozen \
  --out-dir reproduce_out/official_test200
```

### 5.2 复现零标注跨尺度分歧预警与选择性复核（FIVES 与 CHASE_DB1）

```bash
# 120 验证集阈值标定（95% 分位锁定 T = 0.205）
python eval_zero_gt_triage.py --dataset val120 --out-dir reproduce_out/triage_val120

# FIVES 官方 200 眼零标注预警终评
python eval_zero_gt_triage.py --dataset official_test200 --confirm-frozen --out-dir reproduce_out/triage_test200

# CHASE_DB1 跨中心零标注预警边界检验
python eval_zero_gt_triage.py --dataset chasedb1 --out-dir reproduce_out/triage_chasedb1
```

### 5.3 复现 CHASE_DB1 28 眼跨中心零样本与 2× 尺度对齐评估

```bash
python eval_chasedb1.py   --chase-dir datasets/CHASEDB1   --global-ckpts runs/final/s42_global512/last_model.pt runs/ablation/A3_global_raw_div255_20e1p_s43/last_model.pt runs/final/s44_global512/last_model.pt   --full-ckpts   runs/final/s42_full2048/last_model.pt  runs/ablation/A3_full_raw_div255_20e2p_s43/last_model.pt   runs/final/s44_full2048/last_model.pt   --expert3-ckpts runs/final/s42_skel2048/last_model.pt runs/ablation/A4_skel_raw_div255_20e2p_s43/last_model.pt   runs/final/s44_skel2048/last_model.pt   --seeds 42 43 44 --alpha 0.25 --tau 0.50 --r-conn 1   --out-dir reproduce_out/chasedb1_external
```

---

## 6. 从零复现训练与数据预处理（可选，约 3–4 小时 / 8 GB GPU）

若需从公开 FIVES 原始图像完全重训 9 份专家模型，按以下两步执行：

### 6.1 构建内存映射训练缓存与细枝骨架监督标签（`q33` / `q33_skel`）

```bash
# 生成原图（raw）、有效视野（fov）、血管真值（gt）及细枝∪全树骨架（q33_skel）缓存
python prepare_cache.py --variants raw
```

### 6.2 按冻结超参训练 3 位专家 × 3 随机种子

```bash
# 以种子 42 为例（重复运行 --seed 43、44 即可得到完整 9 份冻结权重）
python train_expert.py --expert global512 --clahe none --norm div255 --epochs 20 --patches-per-image 1 --seed 42 --out-dir runs/repro/s42_global512
python train_expert.py --expert full2048  --clahe none --norm div255 --epochs 20 --patches-per-image 2 --seed 42 --out-dir runs/repro/s42_full2048
python train_expert.py --expert skel2048  --clahe none --norm div255 --epochs 20 --patches-per-image 2 --seed 42 --out-dir runs/repro/s42_skel2048
```

---

## 7. 数据防泄漏说明与方法边界

1. **去重隔离**：FIVES 官方 600 张训练池经 MD5/像素级哈希审计检出 10 对完全重复图，去重后按 `470` 唯一训练图（`splits/train_470_oof.csv`）与 `120` 唯一验证图（`splits/val_120.csv`）分层划分；官方 `200` 测试集（`splits/test_200_meta.csv`）在全部开发、消融与调参阶段零接触，仅执行一次性冻结终评。
2. **已知局限**：FIVES 未提供患者 ID，去重仅保证图像级隔离而无法证实患者级完全独立；CHASE_DB1 跨中心验证表明视场像素尺度差异与域偏移会改变专家分歧分布，实际跨院部署前须按视盘直径归一尺度并重新标定预警阈值。

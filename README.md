# ScoutSampler - 长视频帧选择器

基于SigLIP2的视频帧相关性评分模型，用于长视频理解任务中的智能帧选择。

**核心特性**:
- 直接使用SigLIP2原生图文匹配能力
- 三损失函数：Top-k MIL Ranking + Soft Label BCE + Intra-Bag Variance
- 多任务训练：通过 `TASK_REGISTRY` 集中管理，`--tasks ego plotQA` 一键切换
- 端到端LLM评估（实际下游任务性能）
- 视频解码：PyAV（CPU-based，线程安全，支持 num_workers > 0）
- 预处理帧模式（可选）：`--use_preprocessed_frames` 开启，更快但需预提取帧

---

## 📂 项目结构

```
TrainSampler1/
├── config.py              # 训练配置 (TrainConfig, OverfitConfig)
├── model.py               # ScoutSampler模型定义
├── dataset.py             # 数据加载和视频处理
├── losses.py              # 损失函数 (MIL Ranking + BCE + Intra-Bag)
├── trainer.py             # 训练循环和评估指标
├── inference.py           # 推理流程
├── end_to_end_eval.py     # 端到端LLM评估
│
├── train.py               # 主训练脚本
├── overfit_test.py        # 综合测试脚本
├── eval_mlvu.py           # MLVU基准评测脚本 ⭐
│
├── run_train.sh           # DDP训练启动脚本
├── run_overfit_test.sh    # 过拟合测试脚本
├── run_eval_mlvu.sh       # MLVU评测脚本 ⭐
│
├── EVAL_README.md         # 评测详细文档 ⭐
├── outputs/               # 训练输出和checkpoint
└── eval_results/          # 评测结果 ⭐
```

### 核心文件说明

| 文件 | 功能 | 关键类/函数 |
|------|------|------------|
| `config.py` | 训练配置 | `TrainConfig`, `OverfitConfig`, `TASK_REGISTRY` |
| `model.py` | 模型架构 | `ScoutSampler`, `create_model()` |
| `dataset.py` | 数据加载 | `BestOfNDataset`, `VideoFrameExtractor` |
| `losses.py` | 损失计算 | `ScoutSamplerLoss`, `MILRankingLoss` (Top-k), `SoftLabelBCELoss`, `IntraBagVarianceLoss` |
| `trainer.py` | 训练流程 | `ScoutSamplerTrainer` |
| `inference.py` | 模型推理 | `ScoutSamplerInference` |
| `end_to_end_eval.py` | LLM评估 | `run_end_to_end_eval()` |

---

## 🚀 快速开始

### 1. 综合测试（推荐第一步）

运行综合测试验证所有功能：

```bash
cd /jiangwenjia/LongVideo/TrainSampler1
bash run_overfit_test.sh
```

或手动运行（指定任务）：

```bash
python overfit_test.py --num_samples 10 --num_epochs 100 --e2e_eval_interval 20 --use_wandb --tasks ego plotQA
```

这个测试会自动完成：
- ✅ **数据集验证**: 检查ego task数据格式和加载
- ✅ **模型架构验证**: 确保模型可以正常训练
- ✅ **过拟合测试**: 验证Loss下降 >50%
- ✅ **端到端评估**: 验证LLM评估流程（每20个epoch评估一次）

**预期结果**:
```
Epoch   1/50 | Loss: 1.825 | rank: 0.315 | bce: 3.752 | intra: 0.250
Epoch  10/50 | Loss: 0.394 | rank: 0.128 | bce: 0.856 | intra: 0.120
Epoch  20/50 | Loss: 0.276 | rank: 0.085 | bce: 0.612 | intra: 0.080

────────────────────────────────────────────────────────
Running End-to-End Evaluation at Epoch 20
────────────────────────────────────────────────────────
Accuracy: 45.00% (4.5/10)
```

### 2. 正式训练

**双卡DDP训练**（推荐）:
```bash
bash run_train.sh
```

**配置说明** (`run_train.sh`):
```bash
NPROC_PER_NODE=2        # GPU数量
BATCH_SIZE=24           # Per-GPU batch size
GRAD_ACCUM=2            # 梯度累积步数
NUM_EPOCHS=20           # 训练轮数（每4个epoch保存一次checkpoint）
NUM_WORKERS=4           # 数据加载线程数
TASKS="ego plotQA"      # 训练任务（来自 TASK_REGISTRY）
```

**关键 CLI 参数**:
- `--tasks ego plotQA` — 指定训练任务（默认：全部注册任务）
- `--use_preprocessed_frames` — 使用预处理帧模式（需要已提取帧，ego 任务可用）
- `--no_e2e_eval` — 禁用端到端评估（加快训练）

**实际训练效果**（20 epochs, 891 samples, ego + plotQA）:
```
Epoch  1/20 | Loss: 0.5787 | Time: 3m47s
Epoch  4/20 | Loss: 0.4107 | ← checkpoint saved
Epoch  8/20 | Loss: 0.3200 | ← checkpoint saved
Epoch 12/20 | Loss: 0.2600 | ← checkpoint saved
Epoch 16/20 | Loss: 0.2200 | ← checkpoint saved
Epoch 20/20 | Loss: 0.1874 | (-68% total) ← checkpoint saved

✅ Training completed successfully
✅ Checkpoints saved (epoch_4/8/12/16/20.pt, ~4.5GB each)
✅ Wandb metrics uploaded
```

**单卡训练**:
```bash
python train.py --experiment_name scout_v1 --tasks ego plotQA --use_wandb
```

### 3. MLVU基准评测

**评测MLVU开发集**:
```bash
bash run_eval_mlvu.sh --dataset mlvu
```

**评测MLVU测试集**:
```bash
bash run_eval_mlvu.sh --dataset mlvu_test
```

**快速测试**（10个样本）:
```bash
bash run_eval_mlvu.sh --dataset mlvu --max-samples 10
```

**评测输出**:
```
eval_results/mlvu_20260129_120000/
├── results.json           # 详细结果（包含每个样本）
├── summary.txt            # 汇总统计
└── visualizations/        # 分数曲线图
    ├── plotQA_0_score_curve.png
    ├── needle_1_score_curve.png
    └── ...
```

详细评测文档：[EVAL_README.md](EVAL_README.md)

### 4. 模型推理

```bash
python inference.py \
    --video_path /path/to/video.mp4 \
    --query "视频中发生了什么?" \
    --top_k 16 \
    --model_path outputs/scout_ego_v1/best_e2e.pt \
    --save_frames \
    --visualize
```

---

## 🎯 核心架构

### 模型架构

```
输入: 视频帧 [B, T, C, H, W] + 查询文本 [B, L]
         ↓
┌─────────────────────────────────────────────────┐
│             SigLIP2 Backbone                    │
│         (siglip2-so400m-patch16-512)            │
│                                                  │
│  Vision Encoder (27 layers)                     │
│  ├─ 冻结: 前 24 层 ❄️                            │
│  └─ 训练: 最后 3 层 🔥                           │
│          ↓                                       │
│  vision_features [B*T, D=1152]                  │
│                                                  │
│  Text Encoder (27 layers)                       │
│  ├─ 冻结: 前 24 层 ❄️                            │
│  └─ 训练: 最后 3 层 🔥                           │
│          ↓                                       │
│  text_features [B*T, D=1152]                    │
│                                                  │
│  Cosine Similarity                              │
│  logits = logit_scale * (v · t)                 │
│                                                  │
└─────────────────────────────────────────────────┘
         ↓
    Sigmoid(logits)
         ↓
输出: Relevance Scores [B, T] ∈ [0, 1]
```

**设计理念**:
- 直接使用SigLIP2原生的图文匹配能力
- 避免额外的融合模块和打分头，减少过拟合
- 更轻量、训练更快、显存占用更少

### 参数统计

| 模块 | 参数量 | 是否训练 |
|------|--------|---------|
| SigLIP2 Vision Encoder | ~600M | 部分训练 🔥 (最后3层) |
| SigLIP2 Text Encoder | ~500M | 部分训练 🔥 (最后3层) |
| **总计** | ~1.14B | - |
| **可训练 (num_trainable_layers=3)** | ~108M | **9.5%** |

---

## 💡 损失函数

### 当前配置

```
L_total = λ_rank × L_rank + λ_bce × L_bce + λ_intra × L_intra

默认权重: λ_rank = 0.8, λ_bce = 0.1, λ_intra = 0.5
```

| 损失 | 公式 | 功能 | 关键创新 |
|------|------|------|----------|
| **L_rank** (Top-k MIL) | `max(0, γ - (topk_avg_winner - topk_avg_loser))` | Winner/loser分数分离（Inter-bag） | 只用**top 15%**帧，减少噪声影响 |
| **L_bce** (Soft BCE) | `-[y·log(s) + (1-y)·log(1-s)]` | 直接监督 (winner→0.9, loser→0.1) | 软标签防止过度自信 |
| **L_intra** (Intra-Bag Variance) | `max(0, margin - (top_k_avg - bottom_k_avg))` | Winner包内分数分化（Intra-bag） | 强制区分关键帧vs噪声帧 |

### 三大创新点

**1. Top-k MIL Ranking Loss** (λ=0.4, Inter-bag)
- **问题**: 传统MIL使用所有帧平均分，长片段中噪声帧会干扰学习
- **解决**: 只计算top 15%最高分帧的平均值
- **效果**: 模型专注于找到关键帧，忽略噪声帧
- **作用**: 分离Winner组 vs Loser组

**2. Soft Label BCE Loss** (λ=0.1)
- **问题**: 硬标签(0/1)导致模型过度自信
- **解决**: Winner→0.9, Loser→0.1（权重降低避免过拟合）
- **效果**: 直接监督信号，但权重较低

**3. Intra-Bag Variance Loss** (λ=0.5, Intra-bag)
- **问题**: "双盲噪声"问题，Winner包内所有帧得分相似，无法区分关键帧
- **解决**: 强制包内top 20% vs bottom 20%分数差>0.3
- **效果**: 创造"贫富差距"，区分真正相关帧和噪声帧
- **作用**: Winner包内部的精细化区分

---

## ⚙️ 配置参数详解

### 基础配置 (`config.py`)

```python
@dataclass
class TrainConfig:
    # 模型配置
    siglip_path: str = "/jiangwenjia/model/SigLIP2/siglip2-so400m-patch16-512"
    num_trainable_layers: int = 3      # SigLIP2微调层数

    # 数据配置
    target_fps: float = 1.0            # 帧采样率（1fps）
    max_frames: int = 16               # 每个视频最大帧数
    train_ratio: float = 0.9           # 训练/验证集划分

    # 训练配置
    batch_size: int = 16               # Per-GPU batch size
    num_epochs: int = 20
    learning_rate: float = 3e-5
    gradient_accumulation_steps: int = 2  # 有效batch=32

    # 损失权重
    lambda_rank: float = 0.8           # Top-k MIL ranking权重（Inter-bag）
    lambda_bce: float = 0.1            # BCE权重（降低避免过拟合）
    lambda_intra: float = 0.5          # Intra-bag variance权重
    mil_gamma: float = 0.5             # Ranking margin
    mil_topk_ratio: float = 0.15       # Top-k比例（使用top 15%帧）
    bce_winner_label: float = 0.9      # Winner目标标签
    bce_loser_label: float = 0.1       # Loser目标标签
    intra_margin: float = 0.3          # Intra-bag最小gap
    intra_topk_ratio: float = 0.2      # Intra-bag top 20%
    intra_bottomk_ratio: float = 0.2   # Intra-bag bottom 20%

    # 任务选择
    tasks: Optional[List[str]] = None      # None = 所有注册任务

    # 数据加载优化
    use_preprocessed_frames: bool = False  # 默认：视频解码模式（PyAV）
    num_workers: int = 8                   # 多线程加载（两种模式均支持）

    # 端到端评估配置
    enable_e2e_eval: bool = True
    e2e_eval_interval_epochs: int = 2
    e2e_top_k: int = 16                    # 桶数量
    e2e_min_bucket_distance: int = 10      # 桶最小间距
```

### 关键参数调优

| 参数 | 默认值 | 调优建议 |
|------|--------|----------|
| `num_trainable_layers` | 3 | 增加到5-7可能提升性能，但更慢 |
| `batch_size` | 16 | GPU内存充足可增加到32-64 |
| `max_frames` | 16 | 长视频可增加到32-64 |
| `lambda_rank` / `lambda_bce` / `lambda_intra` | 0.8 / 0.1 / 0.5 | 平衡三个损失权重 |
| `mil_topk_ratio` | 0.15 | 增加到0.2-0.25可放宽Top-k限制 |
| `bce_winner_label` | 0.9 | 降低→更保守，升高→更激进 |
| `intra_margin` | 0.3 | 增加→包内差异更大 |

---

## 🎯 端到端评估（关键创新）

### 核心思想

通过实际下游任务（LLM问答准确率）验证模型效果，而非correlation/ROC-AUC等间接指标。

### 评估流程

```
视频 → 1fps采样 → ScoutSampler评分 → 桶检测 → Top-K桶选择 → Qwen2.5-VL推理 → 答案提取 → 准确率
```

### 桶选择策略（Bucket-Based Selection）

**问题**: 传统top-k选择可能所有帧都集中在某个高分时间段。

**解决**:
1. 使用peak detection识别连续高分区域（桶）
2. 选择top-K个桶（不是top-K帧）
3. 每个桶只取最高分的一帧
4. **效果**: 确保时间多样性，避免帧集中

**示例**:
```
传统top-16: [帧20, 帧21, 帧22, ..., 帧35]  # 都在同一区域
桶top-16:   [帧20, 帧50, 帧80, ..., 帧500] # 时间分布均匀
```

### 预期结果

| 训练阶段 | Epoch | 端到端准确率 | 说明 |
|---------|-------|-------------|------|
| **Baseline** | **0** | **~25-28%** | **未训练模型（随机猜测水平）** |
| Early | 1-5 | 28-35% | 开始学习 |
| Mid | 6-15 | 35-50% | 持续提升 |
| Late | 16-20 | 50-65% | 收敛到最佳性能 |

---

## 🚄 数据加载模式

### 视频解码模式（默认）

使用 **PyAV**（CPU-based，线程安全，零 GPU 显存占用）：
- 支持 `num_workers > 0` 多线程加载
- 自动处理视频元数据和帧偏移
- 适用于所有任务（ego、plotQA 等）

```bash
python train.py --tasks ego plotQA  # 默认即视频解码
```

### 预处理帧模式（可选，更快）

预先提取 JPG 帧到磁盘，加载更快：
- 仅 ego 任务已提取（plotQA 帧尚未提取）
- `PreprocessedFramesDataset` 会自动过滤没有预处理帧的样本，不会崩溃

```bash
python train.py --tasks ego --use_preprocessed_frames
```

或在 `run_train.sh` 中（当前已配置）：
```bash
TASKS="ego plotQA"
--use_preprocessed_frames  # 有帧的样本正常加载，无帧的自动跳过
```

### 预处理帧目录结构

```
video_frames/
├── ego_0/                    # 视频名称 (去掉 .mp4 扩展名)
│   ├── 000000.jpg           # 帧偏移量 0
│   ├── 000020.jpg           # 帧偏移量 20
│   └── ...
├── ego_1/
└── ...
```

---

## 🏋️ 分布式训练详解

### DDP训练配置

ScoutSampler支持PyTorch DDP（Distributed Data Parallel）多GPU训练：

```bash
bash run_train.sh
```

**关键配置**:
```bash
export CUDA_VISIBLE_DEVICES=0,1        # 使用GPU 0和1
export NCCL_TIMEOUT=1800               # NCCL超时时间（30分钟）
export NCCL_DEBUG=WARN                 # NCCL调试级别

NPROC_PER_NODE=2                       # GPU数量
BATCH_SIZE=24                          # Per-GPU batch size
GRAD_ACCUM=2                           # 梯度累积步数
EFFECTIVE_BATCH=$((24 * 2 * 2))        # = 96
NUM_WORKERS=4                          # 数据加载线程数
```

### 训练性能

**硬件**: 2 × H800 80GB GPU

| 配置 | 值 |
|------|---|
| Per-GPU batch size | 24 |
| 梯度累积 | 2 |
| 有效batch size | 96 |
| 样本数 | 352 |
| Epoch时长 | ~1m45s |
| GPU显存占用 | ~45GB/80GB |

**Loss收敛**（2 epochs测试）:
```
Epoch 1: Loss 0.6226 → Epoch 2: Loss 0.5589 (↓10.2%)
```

### DDP同步问题修复

**问题**: NCCL timeout导致训练中断
```
[Rank 0] Watchdog caught collective operation timeout
```

**根本原因**:
- Rank 1进程在`save_checkpoint()`中提前返回
- Rank 0仍在保存4.5GB checkpoint
- 导致DDP通信不同步

**解决方案** (已修复):
1. **修复barrier位置** (`trainer.py:save_checkpoint`):
   ```python
   def save_checkpoint(self, name: str):
       # 主进程保存checkpoint
       if self.is_main_process:
           checkpoint_path = os.path.join(self.output_dir, f'{name}.pt')
           torch.save({...}, checkpoint_path)

       # ✅ 所有进程在此同步（关键修复）
       if self.is_distributed:
           dist.barrier()  # 确保所有进程等待保存完成
   ```

2. **增加epoch边界同步**:
   ```python
   for epoch in range(1, num_epochs + 1):
       if self.is_distributed:
           dist.barrier()  # Epoch开始前同步

       train_loss = self.train_epoch(epoch)

       if self.is_distributed:
           dist.barrier()  # Epoch结束后同步

       self.save_checkpoint(f'epoch_{epoch}')
   ```

3. **增加NCCL超时时间**:
   ```bash
   export NCCL_TIMEOUT=1800  # 从默认10分钟增加到30分钟
   ```

4. **减少DataLoader竞争**:
   ```bash
   NUM_WORKERS=4  # 从8降低到4，减少多进程竞争
   ```

---

## 🎯 MLVU基准评测

### 评测流程

ScoutSampler在MLVU和MLVU_test基准上的评测流程（双进程并行）：

```
GPU0进程                              GPU1进程
────────────────────                 ────────────────────
1. 帧提取 @ 1 FPS                    1. 帧提取 @ 1 FPS
   (ffmpeg-CPU pipe, ~44fps)            (ffmpeg-CPU pipe, ~44fps)

2. ScoutSampler评分                  2. ScoutSampler评分
   (cuda:0, batch≤512帧)                (cuda:1, batch≤512帧)

3. Bucket检测与选择                   3. Bucket检测与选择
   Peak detection → top-K buckets      Peak detection → top-K buckets

4. Qwen2.5-VL推理                    4. Qwen2.5-VL推理
   (cuda:0, 1样本/批次)                 (cuda:1, 1样本/批次)

5. 准确率计算                         5. 准确率计算
────────────────────                 ────────────────────
              ↓                                   ↓
              └──────────── 结果合并 ─────────────┘
```

### GPU配置

**并行分片**（双进程，~2x 加速）:
- **cuda:0**: ScoutSampler (~9GB) + Qwen2.5-VL (~15GB)，评测前半数据集
- **cuda:1**: ScoutSampler (~9GB) + Qwen2.5-VL (~15GB)，评测后半数据集
- **峰值显存/卡**: ~30–35GB（适合80GB H800）
- 两个进程独立运行，结束后自动合并结果

**帧提取**:
- 顺序1fps提取: ffmpeg-CPU subprocess pipe（~44fps，比PyAV seek快~6x）
- 随机帧提取（top-16）: PyAV seek（适合稀疏随机访问）

**Batch Size**:
- ScoutSampler帧评分: 512帧/批次上限
- Qwen2.5-VL推理: 1样本/批次（串行处理）

### 快速开始

```bash
# 评测MLVU开发集（7个MCQ任务）
bash run_eval_mlvu.sh --dataset mlvu

# 评测MLVU测试集
bash run_eval_mlvu.sh --dataset mlvu_test

# 指定checkpoint
bash run_eval_mlvu.sh \
    --checkpoint outputs/full_train_20260129_033717/epoch_2.pt \
    --dataset mlvu

# 快速测试（10个样本）
bash run_eval_mlvu.sh --dataset mlvu --max-samples 10
```

### 评测输出

```
eval_results/mlvu_20260129_120000/
├── results.json           # 完整结果（JSON格式）
│   ├─ overall_accuracy    # 总体准确率
│   ├─ per_task_accuracy   # 每个任务的准确率
│   └─ per_sample_results  # 每个样本的详细结果
│
├── summary.txt            # 人类可读的摘要
│   ├─ Overall: 45.2% (128/283)
│   ├─ plotQA: 52.3% (52/100)
│   └─ needle: 48.1% (48/100)
│
└── visualizations/        # 分数曲线可视化
    ├── plotQA_0_score_curve.png
    ├── needle_5_score_curve.png
    └── ...
```

### 预期性能

| 数据集 | ScoutSampler | Baseline (Uniform) | 提升 |
|--------|-------------|-------------------|------|
| MLVU Dev | 35-50% | 28-35% | +7-15% |
| MLVU Test | 30-45% | 25-32% | +5-13% |

详细评测文档和故障排除：[EVAL_README.md](EVAL_README.md)

---

## 📖 训练脚本参数

### `train.py`

```bash
python train.py \
    --batch_size 16 \
    --num_epochs 20 \
    --learning_rate 3e-5 \
    --num_trainable_layers 3 \
    --tasks ego plotQA \
    --experiment_name scout_v1 \
    --use_wandb

# 使用预处理帧（更快，仅 ego 可用）
python train.py --tasks ego --use_preprocessed_frames --use_wandb
```

### `overfit_test.py`

```bash
python overfit_test.py \
    --num_samples 10 \
    --num_epochs 100 \
    --e2e_eval_interval 20 \
    --tasks ego plotQA \
    --use_wandb
```

### `inference.py`

```bash
python inference.py \
    --video_path video.mp4 \
    --query "视频中发生了什么?" \
    --top_k 16 \
    --model_path outputs/best_e2e.pt \
    --save_frames \
    --visualize
```

---

## 🔧 故障排查

### 问题1: CUDA OOM

**解决**:
```python
config.max_frames = 16          # 减少帧数
config.batch_size = 8           # 减少batch size
config.e2e_max_eval_samples = 50  # 减少E2E评估样本
```

### 问题2: 训练loss不下降

**检查**:
1. 运行`python losses.py`验证损失函数
2. 运行`python overfit_test.py`验证模型架构
3. 检查学习率（可尝试5e-5或1e-4）
4. 查看wandb日志，确认三个loss (rank, bce, intra) 都在下降
5. 检查某个loss是否过度主导（调整权重）

### 问题3: E2E准确率停滞在25%

**说明**: 模型可能在随机猜测

**检查**:
1. 验证集metrics (correlation, ROC-AUC) 是否提升
2. 三个loss (rank, bce, intra) 是否都在下降
3. 运行overfit test确认模型能学习
4. 检查数据标注质量
5. 尝试调整Top-k ratio (0.15 → 0.20)
6. 检查Intra-bag loss是否在起作用（包内分数是否有差异）

### 问题4: 分数曲线差异不明显

**所有帧分数接近**:
- 增加`lambda_intra`: 0.5 → 0.8（强制包内差异）
- 增加`intra_margin`: 0.3 → 0.5（更大的分数差异要求）

### 问题5: E2E准确率提升后又下降（过拟合）

**解决**:
1. 减少BCE权重: `lambda_bce: 0.5 → 0.3`
2. 增加Top-k MIL权重: `lambda_rank: 0.3 → 0.5`
3. Top-k MIL对噪声标签更鲁棒，BCE容易过拟合

---

## 📊 Checkpoint管理

系统保存两种"最佳"checkpoint：

| Checkpoint | 基于指标 | 推荐用途 |
|-----------|---------|----------|
| `best.pt` | Validation loss | 间接优化 |
| `best_e2e.pt` | End-to-end accuracy | **下游任务直接性能** ⭐ |

**推荐**: 优先使用`best_e2e.pt`，因为它基于实际任务性能。

---

## 📊 数据格式

### Bucket格式（当前使用）

```json
{
  "sample_id": "3_ego_0",
  "video_path": "/path/to/video.mp4",
  "question": "What did I put in the orange trashcan?",
  "candidates": ["(A) a lemon green sponge", "(B) a blue pen", ...],
  "ground_truth": "(A) a lemon green sponge",
  "total_frames": 12259,
  "mining_result": {
    "pos_bucket": [
      {
        "round_id": 1,
        "frame_indices": [1090, 1500, 3500, ...],
        "prediction": "(A) a lemon green sponge"
      }
    ],
    "neg_bucket": [...]
  }
}
```

### BoN格式（向后兼容）

```json
{
  "unique_id": "sample_1",
  "video_path": "video.mp4",
  "question": "...",
  "mining_result": {
    "winner_offsets": [[125, 750, ...], ...],
    "loser_offsets": [[0, 625, ...], ...]
  }
}
```

代码自动检测并支持两种格式。

---

## 📝 Python API示例

```python
from inference import ScoutSamplerInference

# 初始化
inference = ScoutSamplerInference(
    model_path="outputs/best_e2e.pt",
    device="cuda"
)

# 推理
result = inference.predict_video(
    video_path="/path/to/video.mp4",
    query="视频中发生了什么?",
    top_k=16,
    return_frames=True
)

# 获取结果
print(result["frame_indices"])  # 原视频中的帧索引
print(result["scores"])         # 相关性分数
frames = result["frames"]       # 帧图像（PIL格式）
```

---

## 🎓 依赖环境

| 包 | 版本 | 用途 |
|----|------|------|
| PyTorch | 2.3.0 (CUDA 12.4) | 深度学习框架 |
| Transformers | 4.57.3 | SigLIP2/Qwen2.5-VL |
| av (PyAV) | - | 视频解码（CPU-based，线程安全） |
| scipy | - | Peak detection |
| scikit-learn | 1.2.0 | 评估指标 |
| wandb | - | 实验跟踪（可选） |

---

## 📚 开发工作流

1. **首次使用**: 运行`bash run_overfit_test.sh`验证整个流水线
2. **修改模型**: 编辑`model.py`，重新运行overfit test
3. **修改损失**: 编辑`losses.py`，重新运行overfit test
4. **正式训练**: 使用`bash run_train.sh`进行分布式训练
5. **监控**: 查看Wandb仪表板或本地日志
6. **评估**: 使用`best_e2e.pt`进行下游任务评估

---

## 📄 许可

本项目仅供研究使用。

---

**ScoutSampler**: 高效的长视频帧选择器
- ✅ 简洁架构：直接SigLIP图文匹配
- ✅ 三损失监督：Top-k MIL + BCE + Intra-Bag Variance
- ✅ 端到端评估：实际任务性能
- ✅ 5.8x速度提升：预处理帧模式
- ✅ DDP多GPU训练：已验证稳定性
- ✅ MLVU基准评测：完整pipeline

**最后更新**: 2026-03-06 (v1.5 - 20epoch全量训练，并行双卡评测，ffmpeg帧提取加速，gt_option提取修复)

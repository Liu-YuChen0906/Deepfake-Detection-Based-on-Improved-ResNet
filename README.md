# Deepfake Detection Based on Improved ResNet

本项目基于 `ResNet60` 搭建深度伪造图像二分类系统，支持以下 4 种模型：

- `baseline`：原始 ResNet60
- `se`：在各 stage 后加入 SE 注意力
- `cbam`：在各 stage 后加入 CBAM 注意力
- `self_attention`：在各 stage 后加入 Self-Attention 改进模块

项目包含训练、测试、Grad-CAM 可视化，以及基于 Flask 的前端推理页面。

## 1. 项目结构

```text
Deepfake-Detection-Based-on-Improved-ResNet-main/
├─ checkpoints/                # 训练日志、测试结果、模型权重、Grad-CAM 输出
├─ datasets/
│  ├─ dataset.py               # 数据集读取、增强、划分
│  └─ __init__.py
├─ models/
│  ├─ resnet.py                # ResNet60 主干
│  ├─ se_block.py              # SE 模块
│  ├─ cbam.py                  # CBAM 模块
│  ├─ self_attention.py        # Self-Attention 模块
│  ├─ model_with_attention.py  # 注意力模型封装
│  └─ __init__.py
├─ web/
│  ├─ app.py                   # Flask 后端
│  └─ templates/
│     └─ index.html            # 前端页面
├─ train.py                    # 训练入口
├─ test.py                     # 测试与对比入口
├─ utils.py                    # 模型创建、评估、保存、Grad-CAM 等工具
├─ requirements.txt            # 依赖
└─ README.md
```

## 2. 环境安装

建议使用 Python 3.10 或 3.11。

```bash
pip install -r requirements.txt
```

如果当前环境没有安装 `torch`，训练、测试和前端推理都无法运行。可以先执行：

```bash
python -c "import torch; print(torch.__version__)"
```

如果报错，说明需要先安装 PyTorch。

## 3. 数据组织方式

### 方式一：按目录组织

推荐目录结构如下：

```text
your_dataset/
├─ train/
│  ├─ real/
│  └─ fake/
├─ val/
│  ├─ real/
│  └─ fake/
└─ test/
   ├─ real/
   └─ fake/
```

如果没有 `val/`，训练脚本会从 `train/` 中按 `--val_ratio` 自动划分验证集。

### 方式二：按标注 CSV 组织

CSV 每行格式：

```csv
relative/or/absolute/image_path,label
```

其中：

- `label=0` 或 `real` 表示真实图像
- `label=1` 或 `fake` 表示伪造图像

示例：

```csv
train/real/0001.jpg,0
train/fake/0002.jpg,1
```

## 4. 支持的模型

训练、测试和前端统一支持以下模型类型：

- `baseline`
- `se`
- `cbam`
- `self_attention`

其中 `self_attention` 使用了带下采样键值分支的 2D 自注意力实现，相比直接全局注意力更节省显存，更适合插入到 ResNet 的多层 stage 中。

## 5. 训练

### 5.1 训练 baseline

```bash
python train.py --data_dir your_dataset --model baseline
```

### 5.2 训练 SE

```bash
python train.py --data_dir your_dataset --model se
```

### 5.3 训练 CBAM

```bash
python train.py --data_dir your_dataset --model cbam
```

### 5.4 训练 Self-Attention

```bash
python train.py --data_dir your_dataset --model self_attention
```

### 5.5 常用训练参数

```bash
python train.py \
  --data_dir your_dataset \
  --model self_attention \
  --epochs 20 \
  --batch_size 16 \
  --lr 1e-4 \
  --image_size 224 \
  --num_workers 2 \
  --save_dir checkpoints \
  --experiment_name resnet60_self_attention
```

训练完成后会输出：

- `checkpoints/<experiment_name>_last.pth`
- `checkpoints/<experiment_name>_best.pth`
- `checkpoints/<experiment_name>_train_log.csv`

其中 `best.pth` 会保存验证集 `F1` 最优的模型。

## 6. 测试与结果表格输出

### 6.1 测试单个模型

```bash
python test.py \
  --data_dir your_dataset \
  --model self_attention \
  --checkpoint checkpoints/resnet60_self_attention_best.pth
```

### 6.2 同时对比多个模型

```bash
python test.py \
  --data_dir your_dataset \
  --experiment baseline:baseline:checkpoints/resnet60_baseline_best.pth \
  --experiment se:se:checkpoints/resnet60_se_best.pth \
  --experiment cbam:cbam:checkpoints/resnet60_cbam_best.pth \
  --experiment self_attention:self_attention:checkpoints/resnet60_self_attention_best.pth
```

测试完成后会输出：

- 控制台对比结果
- `checkpoints/test_results.csv`
- `checkpoints/test_results.txt`

表格字段包括：

- `model`
- `accuracy`
- `precision`
- `recall`
- `f1`

## 7. Grad-CAM 可视化

```bash
python test.py \
  --model se \
  --checkpoint checkpoints/resnet60_se_best.pth \
  --gradcam_image demo.jpg \
  --gradcam_output checkpoints/gradcam_result.jpg
```

可选参数：

- `--gradcam_target 0`：可视化真实类
- `--gradcam_target 1`：可视化伪造类

## 8. 前端调用

### 8.1 启动方式

```bash
python web/app.py
```

默认地址：

```text
http://127.0.0.1:5000
```

### 8.2 指定模型权重

前端通过环境变量加载模型：

```bash
set CHECKPOINT_PATH=checkpoints/resnet60_self_attention_best.pth
set MODEL_TYPE=self_attention
python web/app.py
```

如果 checkpoint 中已经保存了 `model_type`，后端会优先按 checkpoint 元数据自动识别模型结构，避免因为 `MODEL_TYPE` 填错而加载失败。

## 9. 关键实现说明

### 9.1 模型创建统一入口

`utils.py` 中的 `create_model()` 统一管理四种模型，保证训练、测试、前端调用使用同一套模型构建逻辑。

### 9.2 checkpoint 自动识别模型类型

训练脚本保存的 `pth` 中包含 `model_type` 字段。测试脚本和前端会先读取 checkpoint 元信息，再实例化正确模型，避免模型结构不匹配。

### 9.3 Self-Attention 的实现方式

`self_attention.py` 使用 `query/key/value` 的 `1x1` 卷积构造注意力，并对 `key/value` 分支使用阶段性下采样，降低高分辨率特征图上的显存和计算开销。

## 10. 已知问题与注意事项

- 当前前端页面依赖外部 CDN 加载 Vue，如果网络受限，页面可能无法正常渲染。
- 仓库中默认没有提供完整训练权重，需要先自行训练生成 `best.pth`。
- 如果数据集类别分布极不平衡，当前项目尚未加入类别重加权、Focal Loss 或采样平衡策略。
- 当前评估指标为固定阈值 `0.5` 下的二分类指标，没有额外实现 AUC、EER 等指标。
- 如果显存不足，可以尝试减小 `--batch_size`，优先从 `8` 或 `4` 开始。

## 11. 复现实验建议流程

1. 安装依赖并确认 `torch` 可用。
2. 按 `train/val/test + real/fake` 准备数据。
3. 分别训练 `baseline`、`se`、`cbam`、`self_attention`。
4. 使用 `test.py` 对四个模型统一输出对比表格。
5. 选择最优 `best.pth`，配置到 `web/app.py` 前端进行推理展示。

## 12. 快速命令汇总

### baseline

```bash
python train.py --data_dir your_dataset --model baseline
python test.py --data_dir your_dataset --model baseline --checkpoint checkpoints/resnet60_baseline_best.pth
```

### se

```bash
python train.py --data_dir your_dataset --model se
python test.py --data_dir your_dataset --model se --checkpoint checkpoints/resnet60_se_best.pth
```

### cbam

```bash
python train.py --data_dir your_dataset --model cbam
python test.py --data_dir your_dataset --model cbam --checkpoint checkpoints/resnet60_cbam_best.pth
```

### self_attention

```bash
python train.py --data_dir your_dataset --model self_attention
python test.py --data_dir your_dataset --model self_attention --checkpoint checkpoints/resnet60_self_attention_best.pth
```
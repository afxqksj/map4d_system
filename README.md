```markdown
# Map4D System

**城市道路动态场景4D高斯场建模与新视角合成原型系统**

<div align="center">

![Alt Text](assets/media/teaser.gif)

</div>

## 🚀 快速启动

```bash
# 安装额外依赖
pip install streamlit mediapy matplotlib opencv-python pyyaml

# 启动 Web 界面
streamlit run map4d_system/app.py
```

浏览器自动打开 `http://localhost:8501`，所有操作在页面上完成。

## 系统概述

Map4D System 是基于 [MAP4D](https://github.com/tobiasfshr/map4d) 的封装系统，提供以下核心功能模块：

| 模块 | 文件 | 功能 |
|------|------|------|
| **Web界面** | `app.py` | 🌟 Streamlit 统一界面（主入口），包含所有功能 |
| 训练 | `train.py` | 封装 nerfstudio 训练流程，实时指标追踪 |
| 评测 | `evaluate.py` | wandb 风格指标追踪，全量评测，HTML 报告 |
| 渲染 | `render.py` | 单帧/轨迹/三通道分离渲染 |
| 可视化 | `visualize.py` | 三画面同步查看器（静态/动态/总场景） |
| 编排 | `pipeline.py` | 一键全流程：训练→评测→渲染→可视化 |

## 环境要求

- Python >= 3.10
- CUDA 11.8
- PyTorch 2.0.1
- nerfstudio 1.0.3
- gsplat 0.1.11

请确保已完成 MAP4D 的基础安装（参见下方「基础环境安装」章节）。

额外依赖：
```bash
pip install streamlit mediapy matplotlib opencv-python pyyaml
```

## 基础环境安装

以下为 MAP4D 原始项目的安装步骤，Map4D System 需要在此基础上运行。

### 1. 克隆仓库

```bash
git clone https://github.com/tobiasfshr/map4d.git
```

### 2. 创建 conda 环境

```bash
conda create --name map4d -y python=3.10
conda activate map4d
pip install --upgrade pip
```

### 3. 安装 PyTorch、CUDA、Nerfstudio 等依赖

```bash
pip install torch==2.0.1+cu118 torchvision==0.15.2+cu118 --extra-index-url https://download.pytorch.org/whl/cu118

conda install -c "nvidia/label/cuda-11.8.0" cuda-toolkit
pip install ninja git+https://github.com/hturki/tiny-cuda-nn.git@ht/res-grid#subdirectory=bindings/torch
pip install nerfstudio==1.0.3
python setup.py develop
```

### 4. 数据集准备

使用预处理脚本准备数据集：

```bash
mp-process [av2|kitti|vkitti2|waymo]
```

详细说明参见原始项目文档：
- [Argoverse 2](docs/datasets/Argoverse2.md)
- [KITTI](docs/datasets/KITTI.md)
- [VKITTI2](docs/datasets/VKITTI2.md)
- [Waymo Open](docs/datasets/Waymo.md)

## 快速开始（Web 界面）

启动后左侧边栏有 6 个功能模块：

1. **📊 系统概览** - 仪表盘：已训练模型数、最佳PSNR/SSIM/LPIPS、模型列表
2. **🎯 训练管理** - 选择模型/数据集 → 配置参数 → 一键训练 → 实时日志
3. **📈 模型评测** - 选择模型 → 一键评测 → 指标卡片 + 详细报告
4. **🖼️ 渲染输出** - 单帧渲染 / 轨迹视频 / 三通道分离 / 三画面并排视频
5. **👁️ 三维可视化** - 时间轴滑块 + 三画面同步（静态|动态|总场景）+ 自动播放 + 视频导出
6. **⚙️ 配置管理** - 查看/编辑 YAML 配置文件

### 1. 配置

复制并编辑配置文件：

```bash
# 使用 4DGF 模型 + KITTI 数据集
cp map4d_system/configs/default_4dgf.yaml my_config.yaml
# 编辑 my_config.yaml，设置 data_path 等参数
```

或使用 Python API：

```python
from map4d_system import Map4DSystem

# 使用默认配置
sys = Map4DSystem.default("4dgf-kitti", data_path="path/to/metadata.pkl")

# 从 YAML 加载
sys = Map4DSystem.from_yaml("configs/default_4dgf.yaml")
```

### 2. 训练

```bash
# 命令行
python -m map4d_system.pipeline train --model 4dgf-kitti --data path/to/metadata.pkl

# Python API
from map4d_system import Map4DSystem
sys = Map4DSystem.default("4dgf-kitti", data_path="path/to/metadata.pkl")
sys.train()
```

使用原始 MAP4D 命令行训练：

```bash
ns-train <model_name> --data <filepath_to_metadata>
```

模型会在训练结束后自动评测。手动评测参见下方。

### 3. 评测

```bash
# 命令行
python -m map4d_system.pipeline eval --load-config path/to/config.yml --report

# Python API
sys.evaluate(load_config="path/to/config.yml")
```

使用原始 MAP4D 命令行评测：

```bash
ns-eval --load-config <trained_model_config>
```

评测结果包括：
- **PSNR / SSIM / LPIPS** 指标
- 逐帧渲染图像
- **HTML 评测报告**
- 指标 JSON 文件

### 4. 渲染

```bash
# 单帧渲染
python -m map4d_system.pipeline render --load-config path/to/config.yml --mode view

# 轨迹视频
python -m map4d_system.pipeline render --load-config path/to/config.yml --mode camera-path --smooth

# 三通道分离渲染
python -m map4d_system.pipeline render --load-config path/to/config.yml --mode separated

# 三画面并排视频（静态 | 动态 | 总场景）
python -m map4d_system.pipeline render --load-config path/to/config.yml --mode video
```

使用原始 MAP4D 命令行渲染：

```bash
# 单帧
mp-render view --image-idx <some_index> --load-config <path_to_trained_model>

# 轨迹
mp-render camera-path --load-config <path_to_trained_model>
```

可使用 `--smooth`、`--rotate`、`--mirror` 参数调整轨迹。

### 5. 可视化

```bash
# Streamlit 交互式查看器（推荐）
python -m map4d_system.pipeline visualize --load-config path/to/config.yml --mode streamlit

# nerfstudio 官方查看器
python -m map4d_system.pipeline visualize --load-config path/to/config.yml --mode ns-viewer

# 直接导出视频
python -m map4d_system.pipeline visualize --load-config path/to/config.yml --mode export
```

**Streamlit 查看器功能：**
- 🎛️ 时间轴滑块（控制场景时间步）
- 📷 相机选择（多相机切换）
- 🔀 三画面同步显示：静态场景 | 动态物体 | 总场景
- ▶️ 自动播放 / 逐帧控制
- 📹 视频导出（时间轴视频 + 轨迹视频）

使用原始 MAP4D 查看器：

```bash
ns-viewer --load-config <path_to_trained_model>
```

可通过 `--vis viewer` 在训练时直接可视化，查看器中包含时间和序列 ID 滑块。

### 6. 一键全流程

```bash
# 完整流程：训练 → 评测 → 渲染 → 可视化
python -m map4d_system.pipeline pipeline --model 4dgf-kitti --data path/to/metadata.pkl

# 跳过训练（使用已有模型）
python -m map4d_system.pipeline pipeline --model 4dgf-kitti --data path/to/metadata.pkl --skip-train
```

## 目录结构

```
map4d_system/
├── __init__.py          # 包入口
├── config.py            # 全局配置管理
├── train.py             # 训练模块
├── evaluate.py          # 评测模块（wandb 风格指标追踪）
├── render.py            # 渲染模块（三通道分离）
├── visualize.py         # 可视化模块（三画面同步查看器）
├── pipeline.py          # 统一编排流程
├── utils.py             # 工具函数
├── _viewer_app.py       # Streamlit 查看器（自动生成）
└── configs/
    ├── default_4dgf.yaml    # 4DGF 默认配置
    ├── default_mlnsg.yaml   # MLNSG 默认配置
    └── reduced_config.yaml  # 低资源配置（8GB 显存）
```

## 配置说明

### 训练配置

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `model_name` | `4dgf-kitti` | 模型名称 |
| `data_path` | - | metadata pkl 文件路径 |
| `train_split_fraction` | `0.75` | 训练集比例 |
| `max_num_iterations` | `30001` | 最大迭代次数 |
| `vis` | `tensorboard` | 可视化后端 |
| `num_gpus` | `1` | GPU 数量 |

### 可视化配置

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `mode` | `streamlit` | 可视化模式 |
| `port` | `8501` | Streamlit 端口 |
| `ns_viewer_port` | `7007` | nerfstudio viewer 端口 |
| `default_time` | `0.0` | 默认时间步 |
| `export_video_fps` | `10` | 导出视频帧率 |

## 支持的模型

| 模型名称 | 说明 |
|----------|------|
| `4dgf-kitti` | Dynamic 3D Gaussian Fields (KITTI) |
| `4dgf-av2` | Dynamic 3D Gaussian Fields (Argoverse 2) |
| `4dgf-waymo` | Dynamic 3D Gaussian Fields (Waymo) |
| `ml-nsg-kitti` | Multi-Level Neural Scene Graphs (KITTI) |
| `ml-nsg-av2` | Multi-Level Neural Scene Graphs (Argoverse 2) |

详细模型说明参见原始项目文档：
- [Multi-Level Neural Scene Graphs](docs/models/MLNSG.md)
- [Dynamic 3D Gaussian Fields](docs/models/4DGF.md)

## 低显存配置

对于 8GB 显存的 GPU，使用低资源配置：

```python
sys = Map4DSystem.from_yaml("map4d_system/configs/reduced_config.yaml")
```

主要调整：减少高斯数量、缩小 hash map、降低分辨率。

## 评测指标说明

| 指标 | 说明 | 方向 |
|------|------|------|
| PSNR | 峰值信噪比 | ↑ 越高越好 |
| SSIM | 结构相似性 | ↑ 越高越好 |
| LPIPS | 感知相似性 | ↓ 越低越好 |

## 工作空间

所有训练/评测/渲染结果保存在 `map4d_workspace/` 目录下：

```
map4d_workspace/
├── experiments/      # 训练实验
├── renders/          # 渲染输出
└── metrics/          # 评测指标
```

## 引用

如果使用了本项目，请引用原始 MAP4D 的工作：

```bibtex
@InProceedings{fischer2024dynamic,
    author    = {Tobias Fischer and Jonas Kulhanek and Samuel Rota Bul{\`o} and Lorenzo Porzi and Marc Pollefeys and Peter Kontschieder},
    title     = {Dynamic 3D Gaussian Fields for Urban Areas},
    booktitle = {The Thirty-eighth Annual Conference on Neural Information Processing Systems},
    year      = {2024}
}

@InProceedings{fischer2024multi,
    author    = {Fischer, Tobias and Porzi, Lorenzo and Rota Bul\`{o}, Samuel and Pollefeys, Marc and Kontschieder, Peter},
    title     = {Multi-Level Neural Scene Graphs for Dynamic Urban Environments},
    booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition},
    year      = {2024}
}
```

## 致谢

本项目基于 [MAP4D](https://github.com/tobiasfshr/map4d) 构建。MAP4D 构建于 [Nerfstudio](https://github.com/nerfstudio-project/nerfstudio)。部分数据处理代码和视频嵌入实现基于 [SUDS](https://github.com/hturki/suds)，Waymo 预处理代码基于 [EmerNeRF](https://github.com/NVlabs/EmerNeRF/)。
```

直接复制替换你仓库根目录的 `README.md`，然后：

```bash
git add README.md
git commit -m "update README: merge with original MAP4D docs"
git push
```

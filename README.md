```markdown
<div align="center">

# **Map4D System**

![Alt Text](assets/media/teaser.gif)

### Web-based management system for MAP4D: 4D Gaussian Fields for dynamic urban scenes

</div>

## Requirements

This project was tested with the following dependencies
- Python 3.10
- CUDA 11.8
- PyTorch 2.0.1
- nerfstudio 1.0.3
- gsplat 0.1.11

## Installation

1. Clone the repository
```
git clone https://github.com/tobiasfshr/map4d.git
```

2. Create a new conda environment
```
conda create --name map4d -y python=3.10
conda activate map4d
pip install --upgrade pip
```

3. Install PyTorch, CUDA, tinycudann (fork by [@hturki](https://github.com/hturki)), Nerfstudio and this project
```
pip install torch==2.0.1+cu118 torchvision==0.15.2+cu118 --extra-index-url https://download.pytorch.org/whl/cu118

conda install -c "nvidia/label/cuda-11.8.0" cuda-toolkit
pip install ninja git+https://github.com/hturki/tiny-cuda-nn.git@ht/res-grid#subdirectory=bindings/torch
pip install nerfstudio==1.0.3
python setup.py develop
```

4. Install Map4D System dependencies
```
pip install streamlit mediapy matplotlib opencv-python pyyaml
```

## Quick Start

Launch the web interface:
```
streamlit run map4d_system/app.py
```

Open `http://localhost:8501` in your browser. All operations are available through the sidebar.

## Modules

The system provides the following modules on top of MAP4D:

| Module | Description |
|--------|-------------|
| System Overview | Dashboard with model list, best PSNR/SSIM/LPIPS metrics |
| Training | Select model & dataset, configure parameters, one-click training with real-time logs |
| Evaluation | One-click evaluation with metric cards and HTML reports |
| Rendering | Single frame / trajectory video / separated channels / side-by-side video |
| Visualization | Timeline slider with synchronized tri-view (static / dynamic / combined), auto-play, video export |
| Config Management | View and edit YAML configuration files |

## Data

Use our preprocessing scripts to prepare the datasets:
```
mp-process [av2|kitti|vkitti2|waymo]
```

Detailed instructions for preparing the supported datasets:
- [Argoverse 2](docs/datasets/Argoverse2.md)
- [KITTI](docs/datasets/KITTI.md)
- [VKITTI2](docs/datasets/VKITTI2.md)
- [Waymo Open](docs/datasets/Waymo.md)

## Models

We provide detailed instructions for reproducing the experiments for the supported models:
- [Multi-Level Neural Scene Graphs](docs/models/MLNSG.md)
- [Dynamic 3D Gaussian Fields](docs/models/4DGF.md)

Supported model names:

| Model | Description |
|-------|-------------|
| `4dgf-kitti` | Dynamic 3D Gaussian Fields (KITTI) |
| `4dgf-av2` | Dynamic 3D Gaussian Fields (Argoverse 2) |
| `4dgf-waymo` | Dynamic 3D Gaussian Fields (Waymo) |
| `ml-nsg-kitti` | Multi-Level Neural Scene Graphs (KITTI) |
| `ml-nsg-av2` | Multi-Level Neural Scene Graphs (Argoverse 2) |

## Training and Evaluation

Use the generated metadata files to train the model on a specific dataset:
```
ns-train <model_name> --data <filepath_to_metadata>
```

Or use the web interface one-click training with real-time log output and metric tracking.

The models will be automatically evaluated when training finishes. To evaluate a trained model manually, execute:
```
ns-eval --load-config <trained_model_config>
```

Evaluation results include PSNR / SSIM / LPIPS metrics, per-frame rendered images, an HTML report, and a JSON metrics file.

## Rendering

Render a single evaluation view with:
```
mp-render view --image-idx <some_index> --load-config <path_to_trained_model>
```

To render the reference trajectory, run:
```
mp-render camera-path --load-config <path_to_trained_model>
```

You can also use arguments like `--smooth`, `--rotate` and `--mirror` to alter the reference trajectory.

The web interface additionally supports:
- **Separated channel rendering** (static / dynamic / combined)
- **Side-by-side tri-view video** export

## Viewer

You can visualize your training with the viewer directly via specifying `--vis viewer` or visualize finished trainings with:
```
ns-viewer --load-config <path_to_trained_model>
```

We add sliders for time and sequence ID to control which objects are rendered at which location in the viewer.

The web interface provides an enhanced Streamlit viewer with:
- Timeline slider for scene time steps
- Camera selection with multi-camera switching
- Synchronized tri-view display: static scene | dynamic objects | combined scene
- Auto-play / frame-by-frame control
- Video export (timeline video + trajectory video)

## One-Click Pipeline

Run the full pipeline (train → evaluate → render → visualize) in one command:
```
python -m map4d_system.pipeline pipeline --model 4dgf-kitti --data path/to/metadata.pkl
```

Skip training with an existing model:
```
python -m map4d_system.pipeline pipeline --model 4dgf-kitti --data path/to/metadata.pkl --skip-train
```

## Low VRAM Configuration

For GPUs with 8GB VRAM, use the reduced configuration:
```
python -m map4d_system.pipeline train --model 4dgf-kitti --data path/to/metadata.pkl --config map4d_system/configs/reduced_config.yaml
```

Main adjustments: reduced Gaussian count, smaller hash map, lower resolution.

## Directory Structure

```
map4d_system/
├── app.py               # Streamlit web interface (main entry)
├── config.py            # Global configuration management
├── train.py             # Training module
├── evaluate.py          # Evaluation module (wandb-style metric tracking)
├── render.py            # Rendering module (separated channels)
├── visualize.py         # Visualization module (tri-view synchronized viewer)
├── pipeline.py          # Unified pipeline orchestration
├── utils.py             # Utility functions
├── _viewer_app.py       # Streamlit viewer (auto-generated)
└── configs/
    ├── default_4dgf.yaml
    ├── default_mlnsg.yaml
    └── reduced_config.yaml
```

## Workspace

All training / evaluation / rendering outputs are saved under `map4d_workspace/`:
```
map4d_workspace/
├── experiments/      # Training experiments
├── renders/          # Render outputs
└── metrics/          # Evaluation metrics
```

## Documentation

For more detailed information on the codebase, please check out our [documentation](docs/DOCS.md).

## Citation

Please consider citing our work with the following references:
```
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

## Acknowledgements

This project builds on [Nerfstudio](https://github.com/nerfstudio-project/nerfstudio). Parts of the data processing code and the video embedding implementation are based on [SUDS](https://github.com/hturki/suds). The Waymo preprocessing code is based on [EmerNeRF](https://github.com/NVlabs/EmerNeRF/).
```

直接复制替换 `README.md`，然后 `git add . && git commit -m "update README" && git push` 即可。

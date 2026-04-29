"""
visualize.py
Map4D System 可视化模块
三画面同步查看器：静态场景 | 动态物体 | 总场景
支持时间轴控制、自动播放、视频导出
"""
import os
import subprocess
import sys
import time
import threading
from pathlib import Path
from typing import Optional, Dict, Any, List, Tuple

import torch
import numpy as np

from map4d_system.config import VisualizeConfig, SystemConfig
from map4d_system.utils import (
    get_project_root,
    setup_logger,
    timestamp_str,
    find_config_yml,
)


class TripleViewer:
    """
    三画面同步查看器核心引擎
    加载训练好的模型，提供静态/动态/总场景三画面同步渲染
    """

    def __init__(self, load_config: str, device: str = "cuda"):
        self.load_config = load_config
        self.device = device
        self.logger = setup_logger("Map4D.Visualize")
        self._pipeline = None
        self._model = None
        self._cameras = None
        self._pipeline_loaded = False

        # 时间范围
        self.time_min = -1.0
        self.time_max = 1.0
        self.num_cameras = 0

    def load_model(self):
        """加载训练好的模型"""
        if self._pipeline_loaded:
            return

        self.logger.info(f"加载模型: {self.load_config}")
        try:
            from nerfstudio.utils.eval_utils import eval_setup

            _, pipeline, _, _ = eval_setup(
                Path(self.load_config),
                test_mode="inference",
            )
            self._pipeline = pipeline
            self._model = pipeline.model
            pipeline.eval()

            # 获取相机信息
            self._cameras = pipeline.datamanager.eval_dataset.cameras
            self.num_cameras = len(self._cameras)

            # 获取时间范围
            train_times = pipeline.datamanager.train_dataset.cameras.times
            self.time_min = float(train_times.min())
            self.time_max = float(train_times.max())

            self._pipeline_loaded = True
            self.logger.info(f"模型加载完成, 相机数: {self.num_cameras}, "
                           f"时间范围: [{self.time_min:.2f}, {self.time_max:.2f}]")

        except Exception as e:
            self.logger.error(f"模型加载失败: {e}")
            raise

    def render_frame(self, camera_idx: int = 0, time_value: float = 0.0,
                    downscale: int = 1) -> Dict[str, np.ndarray]:
        """
        渲染单帧的三画面

        Args:
            camera_idx: 相机索引
            time_value: 时间步 (-1.0 到 1.0)
            downscale: 降采样因子

        Returns:
            {"static": HxWx3 uint8, "dynamic": HxWx3 uint8, "combined": HxWx3 uint8}
        """
        self.load_model()
        model = self._model
        pipeline = self._pipeline

        cameras = self._cameras
        if downscale > 1:
            cameras = cameras.clone()
            cameras.rescale_output_resolution(1.0 / downscale)

        cam = cameras[camera_idx:camera_idx + 1]
        cam = cam.to(pipeline.device)

        # 设置时间
        cam.times = torch.tensor([[time_value]], dtype=torch.float32, device=pipeline.device)

        # 设置元数据
        if cam.metadata is None:
            cam.metadata = {}
        cam.metadata["cam_idx"] = torch.tensor([camera_idx])
        cam.metadata["render_images"] = False
        cam.metadata["sequence_ids"] = torch.zeros(1, dtype=torch.long, device=pipeline.device)
        cam.metadata["camera_ids"] = torch.zeros(1, dtype=torch.long, device=pipeline.device)

        result = {}

        with torch.no_grad():
            has_separation = hasattr(model, 'scene_gaussians') and hasattr(model, 'object_gaussians')

            if has_separation:
                # 总场景
                outputs = model.get_outputs_for_camera(cam)
                result["combined"] = self._tensor_to_uint8(outputs["rgb"])

                # 静态场景（隐藏动态物体）
                orig_obj_op = model.object_gaussians._opacity.data.clone()
                model.object_gaussians._opacity.data[:] = -100
                outputs_s = model.get_outputs_for_camera(cam)
                result["static"] = self._tensor_to_uint8(outputs_s["rgb"])
                model.object_gaussians._opacity.data[:] = orig_obj_op

                # 动态物体（隐藏静态场景）
                orig_scene_op = model.scene_gaussians._opacity.data.clone()
                model.scene_gaussians._opacity.data[:] = -100
                outputs_d = model.get_outputs_for_camera(cam)
                result["dynamic"] = self._tensor_to_uint8(outputs_d["rgb"])
                model.scene_gaussians._opacity.data[:] = orig_scene_op
            else:
                outputs = model.get_outputs_for_camera(cam)
                img = self._tensor_to_uint8(outputs["rgb"])
                result["combined"] = img
                result["static"] = img.copy()
                result["dynamic"] = img.copy()

        return result

    def render_range(self, camera_idx: int = 0, time_start: float = -1.0,
                    time_end: float = 1.0, num_frames: int = 50,
                    downscale: int = 1) -> List[Dict[str, np.ndarray]]:
        """渲染一系列帧"""
        times = np.linspace(time_start, time_end, num_frames)
        frames = []
        for i, t in enumerate(times):
            frame = self.render_frame(camera_idx, float(t), downscale)
            frames.append(frame)
            if (i + 1) % 10 == 0:
                self.logger.info(f"已渲染 {i + 1}/{num_frames} 帧")
        return frames

    def compose_triple(self, frame: Dict[str, np.ndarray],
                      labels: bool = True, gap: int = 5) -> np.ndarray:
        """
        将三画面合成为一张并排图像

        Args:
            frame: render_frame 的返回结果
            labels: 是否添加标签
            gap: 画面间隙像素

        Returns:
            Hx(W*3+gap*2)x3 uint8
        """
        s = frame["static"]
        d = frame["dynamic"]
        c = frame["combined"]

        h, w = s.shape[:2]
        combined = np.zeros((h, w * 3 + gap * 2, 3), dtype=np.uint8)
        combined[:, :w] = s
        combined[:, w + gap:2 * w + gap] = d
        combined[:, 2 * (w + gap):] = c

        if labels:
            import cv2
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = max(0.5, w / 640)
            thickness = max(1, int(w / 320))
            labels_text = ["Static Scene", "Dynamic Objects", "Combined"]
            x_positions = [10, w + gap + 10, 2 * (w + gap) + 10]

            for label, x in zip(labels_text, x_positions):
                # 背景条
                (tw, th), _ = cv2.getTextSize(label, font, font_scale, thickness)
                cv2.rectangle(combined, (x - 2, 5), (x + tw + 4, th + 14), (0, 0, 0), -1)
                cv2.putText(combined, label, (x, th + 10), font, font_scale,
                           (255, 255, 255), thickness, cv2.LINE_AA)

        return combined

    def export_video(self, output_path: str, camera_idx: int = 0,
                    time_start: float = -1.0, time_end: float = 1.0,
                    num_frames: int = 100, fps: int = 10, downscale: int = 1,
                    smooth_camera: bool = False) -> str:
        """
        导出三画面并排视频

        Args:
            output_path: 输出视频路径
            camera_idx: 相机索引
            time_start/end: 时间范围
            num_frames: 帧数
            fps: 帧率
            downscale: 降采样

        Returns:
            输出视频路径
        """
        import mediapy as media

        self.logger.info(f"开始导出视频: {num_frames}帧, {fps}fps")
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)

        frames = self.render_range(camera_idx, time_start, time_end, num_frames, downscale)
        video_frames = [self.compose_triple(f) for f in frames]

        media.write_video(output_path, video_frames, fps=fps)
        self.logger.info(f"视频已导出: {output_path}")
        return output_path

    def export_trajectory_video(self, output_path: str, fps: int = 10,
                               smooth: bool = False, downscale: int = 1) -> str:
        """
        沿相机轨迹导出三画面视频（时间随帧推进）

        Returns:
            输出视频路径
        """
        import mediapy as media
        from map4d.scripts.render import generate_trajectory

        self.load_model()
        parser = self._pipeline.datamanager.dataparser
        dpo = parser.get_dataparser_outputs(split="train")
        test_dpo = parser.get_dataparser_outputs(split="test")

        camera_path = generate_trajectory(dpo, test_dpo, camera_id=0, smooth=smooth)
        camera_path.metadata["render_images"] = False

        self.logger.info(f"轨迹视频: {len(camera_path)}帧")
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)

        model = self._model
        pipeline = self._pipeline
        video_frames = []

        for i in range(len(camera_path)):
            cam = camera_path[i:i + 1].to(pipeline.device)

            with torch.no_grad():
                has_sep = hasattr(model, 'scene_gaussians') and hasattr(model, 'object_gaussians')
                if has_sep:
                    outputs = model.get_outputs_for_camera(cam)
                    combined = self._tensor_to_uint8(outputs["rgb"])

                    orig_obj_op = model.object_gaussians._opacity.data.clone()
                    model.object_gaussians._opacity.data[:] = -100
                    outputs_s = model.get_outputs_for_camera(cam)
                    static = self._tensor_to_uint8(outputs_s["rgb"])
                    model.object_gaussians._opacity.data[:] = orig_obj_op

                    orig_scene_op = model.scene_gaussians._opacity.data.clone()
                    model.scene_gaussians._opacity.data[:] = -100
                    outputs_d = model.get_outputs_for_camera(cam)
                    dynamic = self._tensor_to_uint8(outputs_d["rgb"])
                    model.scene_gaussians._opacity.data[:] = orig_scene_op

                    frame = {"static": static, "dynamic": dynamic, "combined": combined}
                else:
                    outputs = model.get_outputs_for_camera(cam)
                    img = self._tensor_to_uint8(outputs["rgb"])
                    frame = {"static": img, "dynamic": img, "combined": img}

                video_frames.append(self.compose_triple(frame))

            if (i + 1) % 10 == 0:
                self.logger.info(f"轨迹帧 {i + 1}/{len(camera_path)}")

        media.write_video(output_path, video_frames, fps=fps)
        self.logger.info(f"轨迹视频已导出: {output_path}")
        return output_path

    @staticmethod
    def _tensor_to_uint8(tensor: torch.Tensor) -> np.ndarray:
        """将 RGB tensor 转为 uint8 numpy"""
        img = tensor.detach().cpu().numpy()
        return np.clip(img * 255, 0, 255).astype(np.uint8)


def launch_streamlit_viewer(load_config: str, port: int = 8501):
    """
    启动 Streamlit 交互式查看器
    三画面同步 + 时间轴 + 播放控制
    """
    viewer_script = Path(__file__).parent / "_viewer_app.py"
    if not viewer_script.exists():
        _create_viewer_script(viewer_script)

    cmd = [
        sys.executable, "-m", "streamlit", "run",
        str(viewer_script),
        "--server.port", str(port),
        "--",
        "--load-config", load_config,
    ]

    logger = setup_logger("Map4D.Viewer")
    logger.info(f"启动 Streamlit 查看器: http://localhost:{port}")
    subprocess.Popen(cmd, cwd=str(get_project_root()))


def launch_ns_viewer(load_config: str, port: int = 7007):
    """启动 nerfstudio 官方查看器"""
    cmd = [
        sys.executable, "-m", "nerfstudio.scripts.viewer.run_viewer",
        "--load-config", load_config,
        "--viewer.websocket-port", str(port),
    ]
    logger = setup_logger("Map4D.Viewer")
    logger.info(f"启动 nerfstudio viewer: http://localhost:{port}")
    subprocess.Popen(cmd, cwd=str(get_project_root()))


def _create_viewer_script(path: Path):
    """生成 Streamlit 查看器脚本"""
    path.parent.mkdir(parents=True, exist_ok=True)

    content = '''"""
Map4D 三画面同步查看器 (Streamlit)
用法: streamlit run _viewer_app.py -- --load-config <config.yml>
"""
import sys
import argparse
import numpy as np
import streamlit as st
from pathlib import Path

# 解析 --load-config 参数
parser = argparse.ArgumentParser()
parser.add_argument("--load-config", type=str, default="")
# streamlit 会先处理自己的参数，然后再传给脚本
args, _ = parser.parse_known_args()

st.set_page_config(page_title="Map4D Viewer", page_icon="🗺️", layout="wide")
st.title("🗺️ Map4D 三画面同步查看器")
st.caption("静态场景 | 动态物体 | 总场景")

# 配置输入
load_config = st.sidebar.text_input("模型配置路径", value=args.load_config or "")

if not load_config:
    st.info("请在侧边栏输入模型配置路径 (config.yml)")
    st.stop()

if not Path(load_config).exists():
    st.error(f"配置文件不存在: {load_config}")
    st.stop()

# 缓存模型加载
@st.cache_resource
def get_viewer(config_path):
    from map4d_system.visualize import TripleViewer
    viewer = TripleViewer(config_path)
    viewer.load_model()
    return viewer

viewer = get_viewer(load_config)

# 侧边栏控制
st.sidebar.divider()
camera_idx = st.sidebar.slider("相机索引", 0, max(0, viewer.num_cameras - 1), 0)
time_value = st.sidebar.slider("时间步", viewer.time_min, viewer.time_max, 0.0, 0.01)
downscale = st.sidebar.selectbox("降采样", [1, 2, 4], index=0)

# 自动播放
st.sidebar.divider()
auto_play = st.sidebar.checkbox("自动播放", value=False)
play_speed = st.sidebar.slider("播放速度 (FPS)", 1, 30, 10)

# 渲染
if auto_play:
    # 使用 session state 追踪时间
    if "play_time" not in st.session_state:
        st.session_state.play_time = viewer.time_min
        st.session_state.play_direction = 1

    col_ctrl, col_info = st.columns([1, 3])
    with col_ctrl:
        if st.button("⏸ 暂停" if auto_play else "▶ 播放"):
            auto_play = not auto_play
    with col_info:
        st.write(f"当前时间: {st.session_state.play_time:.3f}")

    time_value = st.session_state.play_time

# 渲染当前帧
frame = viewer.render_frame(camera_idx, time_value, downscale)
triple_image = viewer.compose_triple(frame)

# 显示
st.image(triple_image, use_container_width=True, caption=f"Camera {camera_idx} | Time {time_value:.3f}")

# 分开显示
st.divider()
col1, col2, col3 = st.columns(3)
with col1:
    st.image(frame["static"], caption="静态场景", use_container_width=True)
with col2:
    st.image(frame["dynamic"], caption="动态物体", use_container_width=True)
with col3:
    st.image(frame["combined"], caption="总场景", use_container_width=True)

# 视频导出
st.divider()
st.subheader("📹 视频导出")
col_exp1, col_exp2, col_exp3 = st.columns(3)

with col_exp1:
    export_fps = st.number_input("帧率", value=10, min_value=1, max_value=60)
with col_exp2:
    export_frames = st.number_input("帧数", value=50, min_value=10, max_value=500)
with col_exp3:
    export_ds = st.selectbox("导出降采样", [1, 2, 4], index=1, key="exp_ds")

if st.button("导出时间轴视频", type="primary"):
    with st.spinner("渲染中..."):
        output_path = str(Path(load_config).parent / "renders" / "triple_view.mp4")
        result = viewer.export_video(
            output_path, camera_idx=camera_idx,
            time_start=viewer.time_min, time_end=viewer.time_max,
            num_frames=export_frames, fps=export_fps, downscale=export_ds,
        )
        st.success(f"视频已导出: {result}")

if st.button("导出轨迹视频"):
    with st.spinner("轨迹渲染中..."):
        output_path = str(Path(load_config).parent / "renders" / "trajectory_view.mp4")
        result = viewer.export_trajectory_video(output_path, fps=export_fps, downscale=export_ds)
        st.success(f"轨迹视频已导出: {result}")

# 自动播放刷新
if auto_play:
    import time as _time
    st.session_state.play_time += (viewer.time_max - viewer.time_min) / (play_speed * 2)
    if st.session_state.play_time > viewer.time_max:
        st.session_state.play_time = viewer.time_min
    _time.sleep(1.0 / play_speed)
    st.rerun()
'''

    with open(path, 'w', encoding='utf-8') as f:
        f.write(content)


def visualize_from_config(config: SystemConfig):
    """从 SystemConfig 启动可视化的便捷函数"""
    vis_config = config.visualize
    load_config = vis_config.load_config
    if not load_config:
        load_config = find_config_yml(config.workspace_dir) or ""
    if not load_config:
        raise ValueError("未指定可视化配置文件路径")

    if vis_config.mode == "ns-viewer":
        launch_ns_viewer(load_config, vis_config.ns_viewer_port)
    else:
        launch_streamlit_viewer(load_config, vis_config.port)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Map4D System 可视化模块")
    parser.add_argument("--load-config", type=str, required=True, help="nerfstudio config.yml")
    parser.add_argument("--mode", choices=["streamlit", "ns-viewer", "export"], default="streamlit")
    parser.add_argument("--port", type=int, default=8501, help="端口")
    parser.add_argument("--output", type=str, default="", help="导出视频路径")
    parser.add_argument("--camera-idx", type=int, default=0)
    parser.add_argument("--num-frames", type=int, default=100)
    parser.add_argument("--fps", type=int, default=10)
    parser.add_argument("--trajectory", action="store_true", help="导出轨迹视频")

    args = parser.parse_args()

    if args.mode == "streamlit":
        launch_streamlit_viewer(args.load_config, args.port)
    elif args.mode == "ns-viewer":
        launch_ns_viewer(args.load_config, args.port)
    elif args.mode == "export":
        viewer = TripleViewer(args.load_config)
        if args.trajectory:
            output = args.output or "trajectory_triple.mp4"
            viewer.export_trajectory_video(output, fps=args.fps)
        else:
            output = args.output or "triple_view.mp4"
            viewer.export_video(
                output, camera_idx=args.camera_idx,
                num_frames=args.num_frames, fps=args.fps,
            )
        print(f"视频已导出: {output}")
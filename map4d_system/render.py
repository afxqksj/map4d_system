"""
render.py
Map4D System 渲染模块
封装单帧渲染、轨迹渲染、批量渲染，支持三通道分离（静态/动态/总场景）
"""
import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Dict, Any, List, Tuple

import torch
import numpy as np
import mediapy as media

from map4d_system.config import RenderConfig, SystemConfig
from map4d_system.utils import (
    get_project_root,
    setup_logger,
    save_metrics,
    format_duration,
    timestamp_str,
    find_config_yml,
)


class Renderer:
    """
    Map4D System 渲染器
    支持：
    1. 单帧渲染（指定索引）
    2. 轨迹渲染（相机路径）
    3. 批量渲染（所有测试帧）
    4. 三通道分离渲染（静态场景 / 动态物体 / 总场景）
    """

    def __init__(self, config: RenderConfig, system_config: Optional[SystemConfig] = None):
        self.config = config
        self.system_config = system_config
        self.project_root = get_project_root()
        self.logger = setup_logger("Map4D.Render")

        if config.output_path:
            self.output_dir = Path(config.output_path)
        else:
            workspace = system_config.workspace_dir if system_config else str(self.project_root / "map4d_workspace")
            self.output_dir = Path(workspace) / "renders" / timestamp_str()

        self.output_dir.mkdir(parents=True, exist_ok=True)

    def render_view(self, load_config: str, image_idx: int = -1,
                    split: str = "test", output_path: Optional[str] = None) -> List[str]:
        """
        渲染单帧或多帧

        Args:
            load_config: nerfstudio config.yml 路径
            image_idx: 图像索引（-1表示全部）
            split: 数据集分割
            output_path: 输出路径

        Returns:
            渲染出的图像路径列表
        """
        out = Path(output_path) if output_path else self.output_dir / "view"
        out.mkdir(parents=True, exist_ok=True)

        cmd = [
            sys.executable, "-m", "map4d.scripts.render", "view",
            "--load-config", load_config,
            "--output-path", str(out),
            "--split", split,
        ]
        if image_idx >= 0:
            cmd.extend(["--image-idx", str(image_idx)])

        self.logger.info(f"渲染命令: {' '.join(cmd)}")

        try:
            result = subprocess.run(
                cmd,
                cwd=str(self.project_root),
                capture_output=True,
                text=True,
                timeout=600,
            )
            if result.returncode != 0:
                self.logger.error(f"渲染失败: {result.stderr}")
        except subprocess.TimeoutExpired:
            self.logger.error("渲染超时")

        # 收集输出文件
        images = sorted(out.glob("*.png")) + sorted(out.glob("*.jpg"))
        return [str(p) for p in images]

    def render_camera_path(self, load_config: str, smooth: bool = False,
                          rotate: bool = False, output_path: Optional[str] = None) -> Optional[str]:
        """
        渲染相机路径视频

        Returns:
            输出视频路径，失败返回None
        """
        out = Path(output_path) if output_path else self.output_dir / "camera_path"
        out.mkdir(parents=True, exist_ok=True)

        cmd = [
            sys.executable, "-m", "map4d.scripts.render", "camera-path",
            "--load-config", load_config,
            "--output-path", str(out),
            "--fps", str(self.config.fps),
        ]
        if smooth:
            cmd.append("--smooth")
        if rotate:
            cmd.append("--rotate")

        self.logger.info(f"路径渲染命令: {' '.join(cmd)}")

        try:
            result = subprocess.run(
                cmd,
                cwd=str(self.project_root),
                capture_output=True,
                text=True,
                timeout=1800,
            )
            if result.returncode != 0:
                self.logger.error(f"路径渲染失败: {result.stderr}")
        except subprocess.TimeoutExpired:
            self.logger.error("路径渲染超时")

        videos = list(out.glob("*.mp4"))
        return str(videos[0]) if videos else None

    def render_separated(self, load_config: str, image_idx: int = -1,
                        split: str = "test", output_path: Optional[str] = None) -> Dict[str, List[str]]:
        """
        三通道分离渲染：静态场景 / 动态物体 / 总场景
        通过Python API加载模型，分别设置不同的渲染模式

        Returns:
            {"static": [paths], "dynamic": [paths], "combined": [paths]}
        """
        self.logger.info("开始三通道分离渲染...")

        try:
            from nerfstudio.utils.eval_utils import eval_setup

            _, pipeline, _, _ = eval_setup(
                Path(load_config),
                test_mode="test",
            )

            model = pipeline.model
            pipeline.eval()

            if split == "train":
                cameras = pipeline.datamanager.train_dataset.cameras
            else:
                cameras = pipeline.datamanager.eval_dataset.cameras
            cameras.rescale_output_resolution(1.0 / self.config.downscale_factor)
            cameras = cameras.to(pipeline.device)

            out = Path(output_path) if output_path else self.output_dir / "separated"
            out.mkdir(parents=True, exist_ok=True)
            (out / "static").mkdir(exist_ok=True)
            (out / "dynamic").mkdir(exist_ok=True)
            (out / "combined").mkdir(exist_ok=True)

            if image_idx == -1:
                indices = list(range(len(cameras)))
            elif isinstance(image_idx, int):
                indices = [image_idx]
            else:
                indices = image_idx

            result_paths = {"static": [], "dynamic": [], "combined": []}

            min_d = model.config.min_depth * model.dataparser_scale
            max_d = model.config.max_depth * model.dataparser_scale

            for idx in indices:
                cam = cameras[idx:idx + 1]
                cam.metadata["cam_idx"] = torch.tensor([idx])
                cam.metadata["render_images"] = False

                with torch.no_grad():
                    # 保存原始opacity
                    if hasattr(model, 'scene_gaussians') and hasattr(model, 'object_gaussians'):
                        # 总场景渲染
                        outputs_combined = model.get_outputs_for_camera(cam)
                        rgb_combined = outputs_combined["rgb"]

                        # 静态场景渲染（临时隐藏动态物体）
                        orig_obj_opacities = model.object_gaussians.get_opacity().clone()
                        model.object_gaussians.features_rest.data[:] = -100  # 近似opacity=0
                        model.object_gaussians._opacity.data[:] = -100

                        outputs_static = model.get_outputs_for_camera(cam)
                        rgb_static = outputs_static["rgb"]

                        # 恢复动态，隐藏静态
                        model.object_gaussians.features_rest.data[:] = orig_obj_opacities.squeeze(-1)
                        model.object_gaussians._opacity.data[:] = orig_obj_opacities.squeeze(-1)

                        orig_scene_opacities = model.scene_gaussians.get_opacity().clone()
                        model.scene_gaussians.features_rest.data[:] = -100
                        model.scene_gaussians._opacity.data[:] = -100

                        outputs_dynamic = model.get_outputs_for_camera(cam)
                        rgb_dynamic = outputs_dynamic["rgb"]

                        # 恢复静态
                        model.scene_gaussians.features_rest.data[:] = orig_scene_opacities.squeeze(-1)
                        model.scene_gaussians._opacity.data[:] = orig_scene_opacities.squeeze(-1)

                        # 保存图像
                        for name, rgb, subdir in [
                            ("static", rgb_static, "static"),
                            ("dynamic", rgb_dynamic, "dynamic"),
                            ("combined", rgb_combined, "combined"),
                        ]:
                            img_np = rgb.cpu().numpy()
                            img_np = np.clip(img_np * 255, 0, 255).astype(np.uint8)
                            path = str(out / subdir / f"{idx:05d}.png")
                            media.write_image(path, img_np)
                            result_paths[name].append(path)
                    else:
                        # 模型不支持分离渲染，仅渲染总场景
                        outputs = model.get_outputs_for_camera(cam)
                        rgb = outputs["rgb"]
                        img_np = rgb.cpu().numpy()
                        img_np = np.clip(img_np * 255, 0, 255).astype(np.uint8)
                        for subdir in ["static", "dynamic", "combined"]:
                            path = str(out / subdir / f"{idx:05d}.png")
                            media.write_image(path, img_np)
                            result_paths[subdir].append(path)

                if (idx + 1) % 10 == 0:
                    self.logger.info(f"已渲染 {idx + 1}/{len(indices)} 帧")

            self.logger.info(f"三通道分离渲染完成: {len(indices)} 帧")
            return result_paths

        except Exception as e:
            self.logger.error(f"分离渲染出错: {e}")
            import traceback
            traceback.print_exc()
            return {"static": [], "dynamic": [], "combined": []}

    def render_separated_video(self, load_config: str, output_path: Optional[str] = None,
                              fps: int = 10, smooth: bool = False) -> Optional[str]:
        """
        渲染三画面并排的视频（静态 | 动态 | 总场景）

        Returns:
            输出视频路径
        """
        self.logger.info("开始渲染三画面并排视频...")

        try:
            from nerfstudio.utils.eval_utils import eval_setup

            _, pipeline, _, _ = eval_setup(
                Path(load_config),
                test_mode="test",
            )

            model = pipeline.model
            pipeline.eval()

            # 获取轨迹
            from map4d.scripts.render import generate_trajectory
            parser = pipeline.datamanager.dataparser
            dpo = parser.get_dataparser_outputs(split="train")
            test_dpo = parser.get_dataparser_outputs(split="test")

            camera_path = generate_trajectory(
                dpo, test_dpo, camera_id=0, smooth=smooth, rotate=False
            )
            camera_path.metadata["render_images"] = False

            out = Path(output_path) if output_path else self.output_dir / "separated_video"
            out.mkdir(parents=True, exist_ok=True)

            frames_combined = []
            frames_static = []
            frames_dynamic = []

            for i in range(len(camera_path)):
                cam = camera_path[i:i + 1]
                cam = cam.to(pipeline.device)

                with torch.no_grad():
                    if hasattr(model, 'scene_gaussians') and hasattr(model, 'object_gaussians'):
                        # 总场景
                        outputs = model.get_outputs_for_camera(cam)
                        rgb_combined = outputs["rgb"]

                        # 静态
                        orig_obj_op = model.object_gaussians._opacity.data.clone()
                        model.object_gaussians._opacity.data[:] = -100
                        outputs_s = model.get_outputs_for_camera(cam)
                        rgb_static = outputs_s["rgb"]
                        model.object_gaussians._opacity.data[:] = orig_obj_op

                        # 动态
                        orig_scene_op = model.scene_gaussians._opacity.data.clone()
                        model.scene_gaussians._opacity.data[:] = -100
                        outputs_d = model.get_outputs_for_camera(cam)
                        rgb_dynamic = outputs_d["rgb"]
                        model.scene_gaussians._opacity.data[:] = orig_scene_op

                        def to_np(t):
                            return np.clip(t.cpu().numpy() * 255, 0, 255).astype(np.uint8)

                        frames_static.append(to_np(rgb_static))
                        frames_dynamic.append(to_np(rgb_dynamic))
                        frames_combined.append(to_np(rgb_combined))
                    else:
                        outputs = model.get_outputs_for_camera(cam)
                        rgb = outputs["rgb"]
                        img = np.clip(rgb.cpu().numpy() * 255, 0, 255).astype(np.uint8)
                        frames_static.append(img)
                        frames_dynamic.append(img)
                        frames_combined.append(img)

                if (i + 1) % 10 == 0:
                    self.logger.info(f"视频帧 {i + 1}/{len(camera_path)}")

            # 合成三画面并排
            video_frames = []
            for s, d, c in zip(frames_static, frames_dynamic, frames_combined):
                h, w = s.shape[:2]
                gap = 5
                combined = np.zeros((h, w * 3 + gap * 2, 3), dtype=np.uint8)
                combined[:, :w] = s
                combined[:, w + gap:2 * w + gap] = d
                combined[:, 2 * (w + gap):] = c
                video_frames.append(combined)

            video_path = str(out / "triple_view.mp4")
            media.write_video(video_path, video_frames, fps=fps)

            self.logger.info(f"三画面视频已保存: {video_path}")
            return video_path

        except Exception as e:
            self.logger.error(f"视频渲染出错: {e}")
            import traceback
            traceback.print_exc()
            return None

    def batch_render(self, load_config: str, split: str = "test",
                    output_path: Optional[str] = None) -> List[str]:
        """批量渲染所有测试帧"""
        return self.render_view(load_config, image_idx=-1, split=split, output_path=output_path)


def render_from_config(config: SystemConfig) -> List[str]:
    """从 SystemConfig 启动渲染的便捷函数"""
    renderer = Renderer(config.render, config)
    load_config = config.render.load_config
    if not load_config:
        load_config = find_config_yml(config.workspace_dir) or ""
    if not load_config:
        raise ValueError("未指定渲染配置文件路径")

    if config.render.render_mode == "camera-path":
        video = renderer.render_camera_path(
            load_config,
            smooth=config.render.smooth,
            rotate=config.render.rotate,
        )
        return [video] if video else []
    else:
        return renderer.render_view(
            load_config,
            image_idx=config.render.image_idx,
            split=config.render.split,
        )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Map4D System 渲染模块")
    parser.add_argument("--load-config", type=str, required=True, help="nerfstudio config.yml")
    parser.add_argument("--mode", choices=["view", "path", "separated", "video"], default="view")
    parser.add_argument("--image-idx", type=int, default=-1, help="图像索引")
    parser.add_argument("--output-path", type=str, default="")
    parser.add_argument("--smooth", action="store_true")
    parser.add_argument("--rotate", action="store_true")
    parser.add_argument("--fps", type=int, default=10)

    args = parser.parse_args()

    render_cfg = RenderConfig(
        load_config=args.load_config,
        output_path=args.output_path,
        fps=args.fps,
        smooth=args.smooth,
        rotate=args.rotate,
    )
    renderer = Renderer(render_cfg)

    if args.mode == "view":
        images = renderer.render_view(args.load_config, image_idx=args.image_idx)
        print(f"渲染 {len(images)} 张图像")
    elif args.mode == "path":
        video = renderer.render_camera_path(args.load_config, smooth=args.smooth, rotate=args.rotate)
        print(f"视频: {video}")
    elif args.mode == "separated":
        result = renderer.render_separated(args.load_config, image_idx=args.image_idx)
        for k, v in result.items():
            print(f"{k}: {len(v)} 张")
    elif args.mode == "video":
        video = renderer.render_separated_video(args.load_config, fps=args.fps, smooth=args.smooth)
        print(f"视频: {video}")
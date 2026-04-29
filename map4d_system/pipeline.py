"""
pipeline.py
Map4D System 统一编排模块
提供一键式训练→评测→渲染→可视化流程
"""
import json
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Optional, Dict, Any, List

from map4d_system.config import SystemConfig
from map4d_system.utils import (
    get_project_root,
    setup_logger,
    save_metrics,
    find_config_yml,
    timestamp_str,
    format_duration,
)


class Map4DSystem:
    """
    Map4D System 统一入口
    提供训练、评测、渲染、可视化的统一接口

    使用示例:
        sys = Map4DSystem.from_yaml("configs/default_4dgf.yaml")
        sys.train()          # 训练
        sys.evaluate()       # 评测
        sys.render()         # 渲染
        sys.visualize()      # 可视化
        sys.full_pipeline()  # 一键全流程
    """

    def __init__(self, config: SystemConfig):
        self.config = config
        self.logger = setup_logger("Map4D.System")
        self._train_config_path: Optional[str] = None

    @classmethod
    def from_yaml(cls, yaml_path: str) -> "Map4DSystem":
        """从YAML配置文件创建系统实例"""
        config = SystemConfig.from_yaml(yaml_path)
        return cls(config)

    @classmethod
    def default(cls, model_name: str = "4dgf-kitti", data_path: str = "") -> "Map4DSystem":
        """使用默认配置创建系统实例"""
        config = SystemConfig()
        config.train.model_name = model_name
        config.train.data_path = data_path
        return cls(config)

    # =============================================
    #  训练
    # =============================================

    def train(self, blocking: bool = True) -> str:
        """
        启动训练

        Args:
            blocking: 是否阻塞等待

        Returns:
            输出目录路径
        """
        from map4d_system.train import Trainer

        if not self.config.train.data_path:
            self.logger.error("未指定数据路径，请设置 config.train.data_path")
            return ""

        self.logger.info("=" * 60)
        self.logger.info(f"开始训练: {self.config.train.model_name}")
        self.logger.info(f"数据路径: {self.config.train.data_path}")
        self.logger.info("=" * 60)

        trainer = Trainer(self.config.train, self.config)
        output_dir = trainer.train(blocking=blocking)

        self.logger.info(f"训练输出目录: {output_dir}")
        return output_dir

    # =============================================
    #  评测
    # =============================================

    def evaluate(self, load_config: str = "", mode: str = "api",
                 generate_report: bool = True):
        """
        执行评测

        Args:
            load_config: 模型配置文件路径（为空则自动查找）
            mode: 评测模式 'api' 或 'cli'
            generate_report: 是否生成HTML报告

        Returns:
            EvalResult
        """
        from map4d_system.evaluate import Evaluator

        if not load_config:
            load_config = self._find_model_config()
        if not load_config:
            self.logger.error("未找到模型配置文件")
            return None

        self.logger.info("=" * 60)
        self.logger.info(f"开始评测: {load_config}")
        self.logger.info("=" * 60)

        self.config.eval.load_config = load_config
        evaluator = Evaluator(self.config.eval, self.config)

        if mode == "api":
            result = evaluator.evaluate_api(load_config)
        else:
            result = evaluator.evaluate_cli(load_config)

        # 生成报告
        if generate_report and result.psnr > 0:
            report_path = evaluator.generate_report(result)
            self.logger.info(f"评测报告: {report_path}")

        return result

    # =============================================
    #  渲染
    # =============================================

    def render(self, load_config: str = "", mode: str = "view",
               image_idx: int = -1, smooth: bool = False):
        """
        执行渲染

        Args:
            load_config: 模型配置文件路径
            mode: 渲染模式 'view' / 'camera-path' / 'separated' / 'video'
            image_idx: 图像索引（-1为全部）
            smooth: 是否平滑轨迹

        Returns:
            渲染结果路径列表
        """
        from map4d_system.render import Renderer

        if not load_config:
            load_config = self._find_model_config()
        if not load_config:
            self.logger.error("未找到模型配置文件")
            return []

        self.logger.info("=" * 60)
        self.logger.info(f"开始渲染: {mode} 模式")
        self.logger.info("=" * 60)

        self.config.render.load_config = load_config
        renderer = Renderer(self.config.render, self.config)

        if mode == "camera-path":
            video = renderer.render_camera_path(load_config, smooth=smooth)
            return [video] if video else []
        elif mode == "separated":
            result = renderer.render_separated(load_config, image_idx=image_idx)
            paths = []
            for k, v in result.items():
                paths.extend(v)
            return paths
        elif mode == "video":
            video = renderer.render_separated_video(load_config, smooth=smooth)
            return [video] if video else []
        else:
            return renderer.render_view(load_config, image_idx=image_idx)

    # =============================================
    #  可视化
    # =============================================

    def visualize(self, load_config: str = "", mode: str = ""):
        """
        启动可视化查看器

        Args:
            load_config: 模型配置文件路径
            mode: 查看模式 'streamlit' / 'ns-viewer' / 'export'
        """
        from map4d_system.visualize import (
            launch_streamlit_viewer,
            launch_ns_viewer,
            TripleViewer,
        )

        if not load_config:
            load_config = self._find_model_config()
        if not load_config:
            self.logger.error("未找到模型配置文件")
            return

        vis_mode = mode or self.config.visualize.mode

        self.logger.info("=" * 60)
        self.logger.info(f"启动可视化: {vis_mode}")
        self.logger.info(f"模型: {load_config}")
        self.logger.info("=" * 60)

        if vis_mode == "ns-viewer":
            launch_ns_viewer(load_config, self.config.visualize.ns_viewer_port)
        elif vis_mode == "export":
            viewer = TripleViewer(load_config)
            output_dir = Path(self.config.get_renders_dir())
            video_path = str(output_dir / f"triple_view_{timestamp_str()}.mp4")
            viewer.export_video(
                video_path,
                num_frames=100,
                fps=self.config.visualize.export_video_fps,
            )
            self.logger.info(f"视频已导出: {video_path}")
        else:
            launch_streamlit_viewer(load_config, self.config.visualize.port)

    # =============================================
    #  全流程
    # =============================================

    def full_pipeline(self, skip_train: bool = False, skip_eval: bool = False,
                     skip_render: bool = False, skip_visualize: bool = False):
        """
        一键全流程: 训练 → 评测 → 渲染 → 可视化

        Args:
            skip_train: 跳过训练
            skip_eval: 跳过评测
            skip_render: 跳过渲染
            skip_visualize: 跳过可视化
        """
        start_time = time.time()
        results = {}

        self.logger.info("🚀 Map4D System 全流程启动")
        self.logger.info(f"模型: {self.config.train.model_name}")
        self.logger.info(f"数据: {self.config.train.data_path}")

        # 1. 训练
        if not skip_train:
            self.logger.info("\n" + "=" * 60)
            self.logger.info("📊 阶段 1/4: 训练")
            self.logger.info("=" * 60)
            output_dir = self.train(blocking=True)
            results["train"] = {"output_dir": output_dir}

            # 查找生成的config.yml
            config_yml = find_config_yml(output_dir)
            if config_yml:
                self._train_config_path = config_yml
        else:
            self.logger.info("⏭️ 跳过训练阶段")

        # 2. 评测
        if not skip_eval:
            self.logger.info("\n" + "=" * 60)
            self.logger.info("📈 阶段 2/4: 评测")
            self.logger.info("=" * 60)
            eval_result = self.evaluate(
                load_config=self._train_config_path or "",
                generate_report=True,
            )
            if eval_result:
                results["eval"] = eval_result.to_dict()
        else:
            self.logger.info("⏭️ 跳过评测阶段")

        # 3. 渲染
        if not skip_render:
            self.logger.info("\n" + "=" * 60)
            self.logger.info("🖼️ 阶段 3/4: 渲染")
            self.logger.info("=" * 60)

            # 单帧渲染
            view_images = self.render(
                load_config=self._train_config_path or "",
                mode="view",
            )
            results["render_view"] = len(view_images)

            # 三通道分离视频
            video_paths = self.render(
                load_config=self._train_config_path or "",
                mode="video",
            )
            results["render_video"] = video_paths
        else:
            self.logger.info("⏭️ 跳过渲染阶段")

        # 4. 可视化
        if not skip_visualize:
            self.logger.info("\n" + "=" * 60)
            self.logger.info("👁️ 阶段 4/4: 可视化")
            self.logger.info("=" * 60)
            self.visualize(load_config=self._train_config_path or "")
        else:
            self.logger.info("⏭️ 跳过可视化阶段")

        # 汇总
        total_time = time.time() - start_time
        results["total_time_seconds"] = total_time
        results["total_time_formatted"] = format_duration(total_time)

        # 保存流程结果
        save_metrics(
            results,
            str(Path(self.config.workspace_dir) / f"pipeline_results_{timestamp_str()}.json"),
        )

        self.logger.info("\n" + "=" * 60)
        self.logger.info(f"✅ 全流程完成! 总耗时: {format_duration(total_time)}")
        self.logger.info("=" * 60)

        return results

    # =============================================
    #  内部方法
    # =============================================

    def _find_model_config(self) -> str:
        """自动查找训练好的模型配置文件"""
        # 优先使用上次训练的配置
        if self._train_config_path and Path(self._train_config_path).exists():
            return self._train_config_path

        # 在workspace中查找
        config = find_config_yml(self.config.workspace_dir)
        if config:
            return config

        # 在outputs目录中查找
        root = get_project_root()
        output_root = root / "outputs"
        if output_root.exists():
            for cfg in output_root.rglob("config.yml"):
                return str(cfg)

        return ""

    def get_status(self) -> Dict[str, Any]:
        """获取系统状态"""
        from map4d_system.utils import list_experiments

        experiments = list_experiments(self.config.workspace_dir)
        return {
            "workspace": self.config.workspace_dir,
            "model": self.config.train.model_name,
            "num_experiments": len(experiments),
            "experiments": experiments,
        }


# =============================================
#  命令行入口
# =============================================

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Map4D System 统一入口")
    subparsers = parser.add_subparsers(dest="command", help="子命令")

    # train
    train_parser = subparsers.add_parser("train", help="训练")
    train_parser.add_argument("--config", type=str, default="", help="配置文件路径")
    train_parser.add_argument("--model", type=str, default="4dgf-kitti")
    train_parser.add_argument("--data", type=str, required=True, help="数据路径")
    train_parser.add_argument("--max-iterations", type=int, default=30001)

    # eval
    eval_parser = subparsers.add_parser("eval", help="评测")
    eval_parser.add_argument("--config", type=str, default="", help="配置文件路径")
    eval_parser.add_argument("--load-config", type=str, default="", help="模型config.yml")
    eval_parser.add_argument("--report", action="store_true", help="生成报告")

    # render
    render_parser = subparsers.add_parser("render", help="渲染")
    render_parser.add_argument("--config", type=str, default="", help="配置文件路径")
    render_parser.add_argument("--load-config", type=str, default="", help="模型config.yml")
    render_parser.add_argument("--mode", choices=["view", "camera-path", "separated", "video"],
                              default="view")
    render_parser.add_argument("--smooth", action="store_true")

    # visualize
    vis_parser = subparsers.add_parser("visualize", help="可视化")
    vis_parser.add_argument("--config", type=str, default="", help="配置文件路径")
    vis_parser.add_argument("--load-config", type=str, default="", help="模型config.yml")
    vis_parser.add_argument("--mode", choices=["streamlit", "ns-viewer", "export"],
                           default="streamlit")
    vis_parser.add_argument("--port", type=int, default=8501)

    # pipeline
    pipeline_parser = subparsers.add_parser("pipeline", help="一键全流程")
    pipeline_parser.add_argument("--config", type=str, default="", help="配置文件路径")
    pipeline_parser.add_argument("--model", type=str, default="4dgf-kitti")
    pipeline_parser.add_argument("--data", type=str, required=True, help="数据路径")
    pipeline_parser.add_argument("--skip-train", action="store_true")
    pipeline_parser.add_argument("--skip-eval", action="store_true")
    pipeline_parser.add_argument("--skip-render", action="store_true")
    pipeline_parser.add_argument("--skip-visualize", action="store_true")

    args = parser.parse_args()

    if not args.command:
        parser.print_help()
        exit(1)

    # 加载配置
    if args.config:
        system = Map4DSystem.from_yaml(args.config)
    else:
        system = Map4DSystem.default()

    if args.command == "train":
        system.config.train.model_name = args.model
        system.config.train.data_path = args.data
        system.config.train.max_num_iterations = args.max_iterations
        system.train()

    elif args.command == "eval":
        system.evaluate(load_config=args.load_config, generate_report=args.report)

    elif args.command == "render":
        system.render(load_config=args.load_config, mode=args.mode, smooth=args.smooth)

    elif args.command == "visualize":
        system.config.visualize.mode = args.mode
        system.config.visualize.port = args.port
        system.visualize(load_config=args.load_config, mode=args.mode)

    elif args.command == "pipeline":
        system.config.train.model_name = args.model
        system.config.train.data_path = args.data
        system.full_pipeline(
            skip_train=args.skip_train,
            skip_eval=args.skip_eval,
            skip_render=args.skip_render,
            skip_visualize=args.skip_visualize,
        )
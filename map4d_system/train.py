"""
train.py
Map4D System 训练模块
封装 nerfstudio 的训练流程，支持实时指标追踪
"""
import json
import os
import re
import subprocess
import sys
import time
import threading
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Optional, Dict, Any, List, Callable

import torch

from map4d_system.config import TrainConfig, SystemConfig
from map4d_system.utils import (
    get_project_root,
    setup_logger,
    save_metrics,
    format_duration,
    timestamp_str,
)


@dataclass
class TrainMetrics:
    """训练过程中的指标记录（wandb风格）"""
    step: int = 0
    loss: float = 0.0
    psnr: float = 0.0
    lr: float = 0.0
    num_gaussians: int = 0
    time_elapsed: float = 0.0
    extra: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        d = {
            "step": self.step,
            "loss": self.loss,
            "psnr": self.psnr,
            "lr": self.lr,
            "num_gaussians": self.num_gaussians,
            "time_elapsed": self.time_elapsed,
        }
        d.update(self.extra)
        return d


class TrainLogger:
    """
    Wandb风格的训练指标追踪器
    记录每步的 loss/PSNR/lr 等指标，生成训练曲线
    """

    def __init__(self, output_dir: str, experiment_name: str = ""):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.experiment_name = experiment_name

        self.history: List[Dict[str, Any]] = []
        self._callbacks: List[Callable] = []
        self._start_time = time.time()

        # 配置记录
        self.config: Dict[str, Any] = {}

    def log_config(self, config: Dict[str, Any]):
        """记录训练配置"""
        self.config.update(config)
        config_path = self.output_dir / "train_config.json"
        with open(config_path, 'w', encoding='utf-8') as f:
            json.dump(self.config, f, indent=2, default=str)

    def log(self, metrics: Dict[str, Any], step: int):
        """记录指标（类似 wandb.log）"""
        record = {
            "step": step,
            "timestamp": time.time(),
            "wall_time": time.time() - self._start_time,
        }
        record.update(metrics)
        self.history.append(record)

        # 调用回调
        for cb in self._callbacks:
            try:
                cb(record)
            except Exception:
                pass

    def on_log(self, callback: Callable):
        """注册指标回调"""
        self._callbacks.append(callback)

    def save(self):
        """保存指标历史到文件"""
        metrics_path = self.output_dir / "metrics_history.json"
        with open(metrics_path, 'w', encoding='utf-8') as f:
            json.dump(self.history, f, indent=2, default=str)

    def plot_training_curves(self):
        """生成训练曲线图"""
        try:
            import matplotlib
            matplotlib.use('Agg')
            import matplotlib.pyplot as plt
        except ImportError:
            return

        if not self.history:
            return

        steps = [r["step"] for r in self.history if "loss" in r]
        losses = [r["loss"] for r in self.history if "loss" in r]

        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        # Loss曲线
        if losses:
            axes[0].plot(steps, losses, label="Loss", color="#2196F3", linewidth=1.5)
            axes[0].set_xlabel("Step")
            axes[0].set_ylabel("Loss")
            axes[0].set_title("Training Loss")
            axes[0].legend()
            axes[0].grid(True, alpha=0.3)

        # PSNR曲线
        psnr_steps = [r["step"] for r in self.history if "psnr" in r and r["psnr"] > 0]
        psnrs = [r["psnr"] for r in self.history if "psnr" in r and r["psnr"] > 0]
        if psnrs:
            axes[1].plot(psnr_steps, psnrs, label="PSNR", color="#4CAF50", linewidth=1.5)
            axes[1].set_xlabel("Step")
            axes[1].set_ylabel("PSNR (dB)")
            axes[1].set_title("PSNR")
            axes[1].legend()
            axes[1].grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(str(self.output_dir / "training_curves.png"), dpi=150, bbox_inches='tight')
        plt.close()

    def get_summary(self) -> Dict[str, Any]:
        """获取训练摘要"""
        if not self.history:
            return {}
        last = self.history[-1]
        best_psnr = max((r.get("psnr", 0) for r in self.history), default=0)
        best_loss = min((r.get("loss", float('inf')) for r in self.history), default=float('inf'))
        return {
            "total_steps": last["step"],
            "best_psnr": best_psnr,
            "best_loss": best_loss,
            "total_time": last.get("wall_time", 0),
            "num_records": len(self.history),
        }


class Trainer:
    """
    Map4D System 训练器
    通过 nerfstudio CLI 进行训练，实时解析日志并记录指标
    """

    def __init__(self, config: TrainConfig, system_config: Optional[SystemConfig] = None):
        self.config = config
        self.system_config = system_config
        self.project_root = get_project_root()
        self.logger = setup_logger("Map4D.Train")

        # 确定输出目录
        if config.output_dir:
            self.output_dir = Path(config.output_dir)
        else:
            ts = timestamp_str()
            model_tag = config.model_name.replace("/", "_")
            workspace = system_config.workspace_dir if system_config else str(self.project_root / "map4d_workspace")
            self.output_dir = Path(workspace) / "experiments" / f"{model_tag}_{ts}"

        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.train_logger = TrainLogger(str(self.output_dir / "logs"), config.model_name)

        self._process: Optional[subprocess.Popen] = None
        self._running = False
        self._thread: Optional[threading.Thread] = None

    def build_command(self) -> str:
        """构建 nerfstudio 训练命令"""
        config = self.config

        # 基础命令
        parts = [
            sys.executable, "-m", "nerfstudio.scripts.train",
            config.model_name,
        ]

        # 可视化模式
        if config.model_name.startswith("ml-nsg"):
            parts.extend(["--vis", config.vis])

        # 数据解析器
        parts.append("street")

        # 数据路径
        if config.data_path:
            parts.extend(["--data", config.data_path])

        # 训练集比例
        parts.extend(["--train-split-fraction", str(config.train_split_fraction)])

        # 输出目录
        parts.extend(["--output-dir", str(self.output_dir)])

        # 最大迭代数
        parts.extend(["--max-num-iterations", str(config.max_num_iterations)])

        # 混合精度
        if config.mixed_precision:
            parts.append("--mixed-precision")

        # 加载checkpoint
        if config.load_config:
            parts.extend(["--load-config", config.load_config])
        elif config.load_checkpoint:
            parts.extend(["--load-checkpoint", config.load_checkpoint])

        # 额外参数
        for key, value in config.extra_args.items():
            parts.extend([f"--{key}", str(value)])

        # 多GPU
        if config.num_gpus > 1:
            parts.extend(["--machine.num-devices", str(config.num_gpus)])

        return " ".join(parts)

    def train(self, blocking: bool = True) -> str:
        """
        启动训练

        Args:
            blocking: 是否阻塞等待训练完成

        Returns:
            输出目录路径
        """
        cmd = self.build_command()
        self.logger.info(f"训练命令: {cmd}")
        self.logger.info(f"输出目录: {self.output_dir}")

        # 保存训练配置
        config_info = asdict(self.config)
        config_info["_command"] = cmd
        config_info["_start_time"] = time.strftime("%Y-%m-%d %H:%M:%S")
        save_metrics(config_info, str(self.output_dir / "train_config.json"))

        self.train_logger.log_config(config_info)

        if blocking:
            self._run_training(cmd)
            return str(self.output_dir)
        else:
            self._thread = threading.Thread(target=self._run_training, args=(cmd,), daemon=True)
            self._thread.start()
            return str(self.output_dir)

    def _run_training(self, cmd: str):
        """执行训练（内部方法）"""
        log_path = self.output_dir / "train_log.txt"
        start_time = time.time()
        self._running = True

        try:
            self._process = subprocess.Popen(
                cmd,
                shell=True,
                cwd=str(self.project_root),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                env={**os.environ, "PYTHONUNBUFFERED": "1"},
            )

            assert self._process.stdout is not None
            with open(log_path, 'w', encoding='utf-8') as log_file:
                log_file.write(f"[命令] {cmd}\n")
                log_file.write(f"[开始] {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
                log_file.flush()

                for line in iter(self._process.stdout.readline, ""):
                    line = line.rstrip()
                    log_file.write(line + "\n")
                    log_file.flush()

                    # 解析指标
                    metrics = self._parse_line(line)
                    if metrics:
                        self.train_logger.log(metrics, metrics.get("step", 0))

                    # 检查checkpoint保存
                    if "Saving checkpoint" in line:
                        self.logger.info("Checkpoint已保存")

            self._process.wait()
            duration = time.time() - start_time

            with open(log_path, 'a', encoding='utf-8') as f:
                f.write(f"\n[结束] {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
                f.write(f"[耗时] {format_duration(duration)}\n")
                f.write(f"[退出码] {self._process.returncode}\n")

            # 保存最终指标
            self.train_logger.save()
            self.train_logger.plot_training_curves()

            # 保存训练摘要
            summary = self.train_logger.get_summary()
            summary["duration_seconds"] = duration
            summary["duration_formatted"] = format_duration(duration)
            summary["exit_code"] = self._process.returncode
            save_metrics(summary, str(self.output_dir / "train_summary.json"))

            self.logger.info(f"训练完成，耗时 {format_duration(duration)}")

        except Exception as e:
            self.logger.error(f"训练出错: {e}")
            with open(log_path, 'a', encoding='utf-8') as f:
                f.write(f"\n[ERROR] {str(e)}\n")

        finally:
            self._running = False
            self._process = None

    def stop(self):
        """停止训练"""
        if self._process:
            self._process.terminate()
            self._running = False
            self.logger.info("训练已停止")

    @property
    def is_running(self) -> bool:
        return self._running

    def _parse_line(self, line: str) -> Optional[Dict[str, Any]]:
        """
        解析 nerfstudio 日志行，提取指标
        匹配格式如: "Step (% / 30001): loss=0.0123, psnr=25.678, ..."
        """
        metrics: Dict[str, Any] = {}

        # 匹配迭代步数
        step_match = re.search(r'Step\s+(\d+)', line)
        if step_match:
            metrics["step"] = int(step_match.group(1))

        # 匹配 loss
        loss_match = re.search(r'loss[=:]?\s*([\d.]+)', line, re.IGNORECASE)
        if loss_match:
            metrics["loss"] = float(loss_match.group(1))

        # 匹配 PSNR
        psnr_match = re.search(r'psnr[=:]?\s*([\d.]+)', line, re.IGNORECASE)
        if psnr_match:
            metrics["psnr"] = float(psnr_match.group(1))

        # 匹配学习率
        lr_match = re.search(r'lr[=:]?\s*([\d.e+-]+)', line, re.IGNORECASE)
        if lr_match:
            try:
                metrics["lr"] = float(lr_match.group(1))
            except ValueError:
                pass

        # 匹配高斯数量
        gauss_match = re.search(r'(\d+)\s*gaussians', line, re.IGNORECASE)
        if gauss_match:
            metrics["num_gaussians"] = int(gauss_match.group(1))

        # 匹配 eval metrics
        eval_match = re.search(r'\{.*\}', line)
        if eval_match:
            try:
                eval_dict = json.loads(eval_match.group())
                if "psnr" in eval_dict:
                    metrics["eval_psnr"] = eval_dict["psnr"]
                if "ssim" in eval_dict:
                    metrics["eval_ssim"] = eval_dict["ssim"]
                if "lpips" in eval_dict:
                    metrics["eval_lpips"] = eval_dict["lpips"]
            except json.JSONDecodeError:
                pass

        return metrics if metrics else None


def train_from_config(config: SystemConfig, blocking: bool = True) -> str:
    """
    从 SystemConfig 启动训练的便捷函数

    Returns:
        输出目录路径
    """
    trainer = Trainer(config.train, config)
    return trainer.train(blocking=blocking)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Map4D System 训练模块")
    parser.add_argument("--config", type=str, help="配置文件路径 (YAML)")
    parser.add_argument("--model", type=str, default="4dgf-kitti", help="模型名称")
    parser.add_argument("--data", type=str, required=True, help="数据路径")
    parser.add_argument("--output-dir", type=str, default="", help="输出目录")
    parser.add_argument("--max-iterations", type=int, default=30001, help="最大迭代次数")
    parser.add_argument("--vis", type=str, default="tensorboard", help="可视化后端")
    parser.add_argument("--num-gpus", type=int, default=1, help="GPU数量")

    args = parser.parse_args()

    if args.config:
        sys_config = SystemConfig.from_yaml(args.config)
    else:
        sys_config = SystemConfig()
        sys_config.train.model_name = args.model
        sys_config.train.data_path = args.data
        sys_config.train.output_dir = args.output_dir
        sys_config.train.max_num_iterations = args.max_iterations
        sys_config.train.vis = args.vis
        sys_config.train.num_gpus = args.num_gpus

    trainer = Trainer(sys_config.train, sys_config)
    output_dir = trainer.train(blocking=True)
    print(f"训练完成，输出目录: {output_dir}")
"""
evaluate.py
Map4D System 评测模块
参考 wandb 风格的指标追踪，支持全量评测、指标可视化、实验对比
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

from map4d_system.config import EvalConfig, SystemConfig
from map4d_system.utils import (
    get_project_root,
    setup_logger,
    save_metrics,
    load_metrics,
    format_duration,
    timestamp_str,
    find_config_yml,
)


@dataclass
class EvalResult:
    """评测结果"""
    psnr: float = 0.0
    ssim: float = 0.0
    lpips: float = 0.0
    num_images: int = 0
    eval_time: float = 0.0
    metrics_per_image: List[Dict[str, float]] = field(default_factory=list)
    summary: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "psnr": self.psnr,
            "ssim": self.ssim,
            "lpips": self.lpips,
            "num_images": self.num_images,
            "eval_time": self.eval_time,
            "summary": self.summary,
        }


class MetricTracker:
    """
    Wandb风格的指标追踪器
    追踪训练和评测指标，支持历史对比、曲线生成
    """

    def __init__(self, project_name: str = "map4d", output_dir: str = ""):
        self.project_name = project_name
        self.output_dir = Path(output_dir) if output_dir else Path("map4d_workspace/metrics")
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.runs: Dict[str, Dict[str, Any]] = {}
        self._current_run: Optional[str] = None

    def start_run(self, run_name: str, config: Optional[Dict[str, Any]] = None) -> str:
        """开始一个新实验run（类似 wandb.init）"""
        run_id = f"{run_name}_{timestamp_str()}"
        self.runs[run_id] = {
            "id": run_id,
            "name": run_name,
            "config": config or {},
            "metrics": [],
            "start_time": time.time(),
            "status": "running",
        }
        self._current_run = run_id

        # 保存run信息
        run_dir = self.output_dir / run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        save_metrics(self.runs[run_id], str(run_dir / "run_info.json"))

        return run_id

    def log(self, metrics: Dict[str, Any], step: Optional[int] = None):
        """记录指标（类似 wandb.log）"""
        if self._current_run is None:
            return

        record = {
            "timestamp": time.time(),
            "step": step,
        }
        record.update(metrics)
        self.runs[self._current_run]["metrics"].append(record)

    def finish_run(self, summary: Optional[Dict[str, Any]] = None):
        """结束当前run"""
        if self._current_run is None:
            return

        run = self.runs[self._current_run]
        run["status"] = "finished"
        run["end_time"] = time.time()
        run["duration"] = run["end_time"] - run["start_time"]

        if summary:
            run["summary"] = summary

        # 保存
        run_dir = self.output_dir / self._current_run
        save_metrics(run, str(run_dir / "run_info.json"))

        self._current_run = None

    def compare_runs(self, run_ids: List[str]) -> Dict[str, Any]:
        """对比多个run的最终指标"""
        comparison = {}
        for rid in run_ids:
            if rid in self.runs:
                run = self.runs[rid]
                metrics = run.get("metrics", [])
                if metrics:
                    last = metrics[-1]
                    comparison[rid] = {
                        "name": run["name"],
                        "config": run.get("config", {}),
                        "final_metrics": {k: v for k, v in last.items() if k not in ("timestamp", "step")},
                    }
        return comparison

    def plot_comparison(self, run_ids: List[str], metric_name: str = "psnr"):
        """生成多个run的对比曲线图"""
        try:
            import matplotlib
            matplotlib.use('Agg')
            import matplotlib.pyplot as plt
        except ImportError:
            return

        fig, ax = plt.subplots(figsize=(10, 6))
        colors = ['#2196F3', '#4CAF50', '#FF9800', '#E91E63', '#9C27B0']

        for i, rid in enumerate(run_ids):
            if rid not in self.runs:
                continue
            run = self.runs[rid]
            metrics = run.get("metrics", [])
            steps = [m["step"] for m in metrics if metric_name in m and m.get("step") is not None]
            values = [m[metric_name] for m in metrics if metric_name in m and m.get("step") is not None]
            if steps and values:
                ax.plot(steps, values, label=run["name"],
                       color=colors[i % len(colors)], linewidth=1.5)

        ax.set_xlabel("Step")
        ax.set_ylabel(metric_name.upper())
        ax.set_title(f"{metric_name.upper()} Comparison")
        ax.legend()
        ax.grid(True, alpha=0.3)

        plt.tight_layout()
        output_path = self.output_dir / f"comparison_{metric_name}.png"
        plt.savefig(str(output_path), dpi=150, bbox_inches='tight')
        plt.close()
        return str(output_path)


class Evaluator:
    """
    Map4D System 评测器
    支持两种模式：
    1. 通过 nerfstudio CLI 进行全量评测
    2. 通过 Python API 直接加载模型进行评测
    """

    def __init__(self, config: EvalConfig, system_config: Optional[SystemConfig] = None):
        self.config = config
        self.system_config = system_config
        self.project_root = get_project_root()
        self.logger = setup_logger("Map4D.Eval")

        # 输出目录
        if config.output_dir:
            self.output_dir = Path(config.output_dir)
        else:
            workspace = system_config.workspace_dir if system_config else str(self.project_root / "map4d_workspace")
            self.output_dir = Path(workspace) / "metrics" / f"eval_{timestamp_str()}"

        self.output_dir.mkdir(parents=True, exist_ok=True)

        self._metric_tracker = MetricTracker(
            project_name="map4d_eval",
            output_dir=str(self.output_dir),
        )

    def evaluate_cli(self, load_config: str) -> EvalResult:
        """通过 nerfstudio CLI 进行全量评测"""
        self.logger.info(f"开始评测: {load_config}")
        start_time = time.time()

        cmd = [
            sys.executable, "-m", "nerfstudio.scripts.eval",
            "--load-config", load_config,
        ]

        self._metric_tracker.start_run("cli_eval", {"load_config": load_config})

        try:
            result = subprocess.run(
                cmd,
                cwd=str(self.project_root),
                capture_output=True,
                text=True,
                timeout=3600,
            )

            output = result.stdout + result.stderr

            # 保存原始输出
            with open(self.output_dir / "eval_output.txt", 'w', encoding='utf-8') as f:
                f.write(output)

            # 解析指标
            eval_result = self._parse_eval_output(output)
            eval_result.eval_time = time.time() - start_time

            # 保存指标
            save_metrics(eval_result.to_dict(), str(self.output_dir / "eval_metrics.json"))

            self._metric_tracker.log(eval_result.to_dict())
            self._metric_tracker.finish_run(eval_result.to_dict())

            self.logger.info(f"评测完成: PSNR={eval_result.psnr:.2f}, "
                           f"SSIM={eval_result.ssim:.4f}, LPIPS={eval_result.lpips:.4f}")

            return eval_result

        except subprocess.TimeoutExpired:
            self.logger.error("评测超时")
            return EvalResult()
        except Exception as e:
            self.logger.error(f"评测出错: {e}")
            return EvalResult()

    def evaluate_api(self, load_config: str) -> EvalResult:
        """
        通过 Python API 直接加载模型进行评测
        提供更详细的逐帧指标
        """
        self.logger.info(f"开始API评测: {load_config}")
        start_time = time.time()

        try:
            from nerfstudio.utils.eval_utils import eval_setup

            _, pipeline, _, _ = eval_setup(
                Path(load_config),
                test_mode="test",
            )

            self._metric_tracker.start_run("api_eval", {"load_config": load_config})

            # 全量评测
            pipeline.eval()
            metrics_dict = pipeline.get_average_eval_image_metrics(
                step=0,
                output_path=self.output_dir / "images" if self.config.save_images else None,
                get_std=True,
            )

            # 转换为标准格式
            psnr_val = float(metrics_dict.get("psnr", 0))
            ssim_val = float(metrics_dict.get("ssim", 0))
            lpips_val = float(metrics_dict.get("lpips", 0))

            eval_result = EvalResult(
                psnr=psnr_val,
                ssim=ssim_val,
                lpips=lpips_val,
                eval_time=time.time() - start_time,
                summary={k: float(v) if isinstance(v, (int, float, torch.Tensor)) else str(v)
                        for k, v in metrics_dict.items()},
            )

            # 记录指标
            self._metric_tracker.log({
                "psnr": psnr_val,
                "ssim": ssim_val,
                "lpips": lpips_val,
            })
            self._metric_tracker.finish_run(eval_result.to_dict())

            # 保存
            save_metrics(eval_result.to_dict(), str(self.output_dir / "eval_metrics.json"))

            self.logger.info(f"API评测完成: PSNR={psnr_val:.2f}, "
                           f"SSIM={ssim_val:.4f}, LPIPS={lpips_val:.4f}")

            return eval_result

        except Exception as e:
            self.logger.error(f"API评测出错: {e}")
            import traceback
            traceback.print_exc()
            return EvalResult(eval_time=time.time() - start_time)

    def generate_report(self, result: EvalResult) -> str:
        """生成评测报告（HTML格式）"""
        report_html = f"""
<!DOCTYPE html>
<html>
<head>
    <meta charset="UTF-8">
    <title>Map4D 评测报告</title>
    <style>
        body {{ font-family: 'Segoe UI', Arial, sans-serif; margin: 40px; background: #f5f5f5; }}
        .container {{ max-width: 900px; margin: 0 auto; background: white; padding: 30px; border-radius: 8px; box-shadow: 0 2px 8px rgba(0,0,0,0.1); }}
        h1 {{ color: #1a73e8; border-bottom: 2px solid #1a73e8; padding-bottom: 10px; }}
        .metrics {{ display: flex; gap: 20px; margin: 20px 0; }}
        .metric-card {{ flex: 1; background: #f8f9fa; padding: 20px; border-radius: 8px; text-align: center; }}
        .metric-value {{ font-size: 2em; font-weight: bold; color: #1a73e8; }}
        .metric-label {{ color: #666; margin-top: 5px; }}
        table {{ width: 100%; border-collapse: collapse; margin: 20px 0; }}
        th, td {{ padding: 10px; text-align: left; border-bottom: 1px solid #eee; }}
        th {{ background: #f8f9fa; }}
        .timestamp {{ color: #999; font-size: 0.9em; }}
    </style>
</head>
<body>
    <div class="container">
        <h1>🗺️ Map4D 评测报告</h1>
        <p class="timestamp">生成时间: {time.strftime('%Y-%m-%d %H:%M:%S')}</p>

        <div class="metrics">
            <div class="metric-card">
                <div class="metric-value">{result.psnr:.2f}</div>
                <div class="metric-label">PSNR (dB)</div>
            </div>
            <div class="metric-card">
                <div class="metric-value">{result.ssim:.4f}</div>
                <div class="metric-label">SSIM</div>
            </div>
            <div class="metric-card">
                <div class="metric-value">{result.lpips:.4f}</div>
                <div class="metric-label">LPIPS ↓</div>
            </div>
        </div>

        <table>
            <tr><th>指标</th><th>值</th></tr>
            <tr><td>评测图片数</td><td>{result.num_images}</td></tr>
            <tr><td>评测耗时</td><td>{format_duration(result.eval_time)}</td></tr>
        </table>

        <h2>详细指标</h2>
        <table>
            <tr><th>指标</th><th>值</th></tr>
        """

        for key, value in result.summary.items():
            if isinstance(value, float):
                report_html += f"<tr><td>{key}</td><td>{value:.6f}</td></tr>\n"
            else:
                report_html += f"<tr><td>{key}</td><td>{value}</td></tr>\n"

        report_html += """
        </table>
    </div>
</body>
</html>
        """

        report_path = self.output_dir / "eval_report.html"
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write(report_html)

        self.logger.info(f"评测报告已生成: {report_path}")
        return str(report_path)

    def _parse_eval_output(self, output: str) -> EvalResult:
        """解析 nerfstudio eval 的输出"""
        result = EvalResult()

        # 尝试解析JSON
        try:
            start = output.find("{")
            end = output.rfind("}") + 1
            if start >= 0 and end > start:
                metrics = json.loads(output[start:end])
                result.psnr = float(metrics.get("psnr", 0))
                result.ssim = float(metrics.get("ssim", 0))
                result.lpips = float(metrics.get("lpips", 0))
                result.summary = metrics
                return result
        except json.JSONDecodeError:
            pass

        # 逐行解析
        for line in output.split("\n"):
            line_lower = line.lower().strip()
            for key in ["psnr", "ssim", "lpips"]:
                if key in line_lower:
                    parts = line.split()
                    for j, p in enumerate(parts):
                        if p.lower().startswith(key) and j + 1 < len(parts):
                            try:
                                val = float(parts[j + 1].rstrip(","))
                                setattr(result, key, val)
                            except ValueError:
                                pass

        return result

    @property
    def metric_tracker(self) -> MetricTracker:
        return self._metric_tracker


def evaluate_from_config(config: SystemConfig) -> EvalResult:
    """从 SystemConfig 启动评测的便捷函数"""
    evaluator = Evaluator(config.eval, config)
    config_path = config.eval.load_config
    if not config_path:
        # 尝试自动查找
        config_path = find_config_yml(config.workspace_dir)
    if not config_path:
        raise ValueError("未指定评测配置文件路径")
    return evaluator.evaluate_api(config_path)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Map4D System 评测模块")
    parser.add_argument("--config", type=str, help="SystemConfig YAML路径")
    parser.add_argument("--load-config", type=str, required=True, help="nerfstudio config.yml路径")
    parser.add_argument("--output-dir", type=str, default="", help="输出目录")
    parser.add_argument("--mode", choices=["cli", "api"], default="api", help="评测模式")
    parser.add_argument("--report", action="store_true", help="生成HTML报告")

    args = parser.parse_args()

    eval_cfg = EvalConfig(
        load_config=args.load_config,
        output_dir=args.output_dir,
    )

    evaluator = Evaluator(eval_cfg)

    if args.mode == "cli":
        result = evaluator.evaluate_cli(args.load_config)
    else:
        result = evaluator.evaluate_api(args.load_config)

    if args.report:
        report_path = evaluator.generate_report(result)
        print(f"报告: {report_path}")

    print(f"PSNR: {result.psnr:.2f}, SSIM: {result.ssim:.4f}, LPIPS: {result.lpips:.4f}")
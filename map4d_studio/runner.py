"""
runner.py
Map4D 系统后端核心
"""
import subprocess
import threading
import json
import os
import sys
import time
import signal
from pathlib import Path
from dataclasses import dataclass, asdict
from typing import Optional, Callable

import numpy as np


@dataclass
class TrainingConfig:
    model_name: str = "4dgf-kitti"
    metadata_path: str = ""
    train_split_fraction: float = 0.75
    vis: str = "tensorboard"
    timestamp: str = ""

    def __post_init__(self):
        if not self.timestamp:
            self.timestamp = time.strftime("%Y%m%d_%H%M%S")


@dataclass
class ExperimentInfo:
    name: str
    model: str
    sequence: str
    status: str
    config_path: str = ""
    log_path: str = ""
    output_dir: str = ""
    psnr: Optional[float] = None
    ssim: Optional[float] = None
    lpips: Optional[float] = None
    iterations: Optional[int] = None
    duration_min: Optional[float] = None


class Map4DRunner:

    def __init__(self, workspace_dir: str = "./map4d_workspace", project_root: Optional[str] = None):
        if project_root is None:
            project_root = Path(__file__).resolve().parent.parent
        self.project_root = Path(project_root)

        self.workspace = Path(workspace_dir)
        if not self.workspace.is_absolute():
            self.workspace = self.project_root / self.workspace
        self.workspace.mkdir(parents=True, exist_ok=True)
        self.experiments_dir = self.workspace / "experiments"
        self.experiments_dir.mkdir(exist_ok=True)

        self._train_proc = None
        self._train_thread = None
        self._is_training = False
        self._current_exp_dir = None

        self._log_callbacks = []
        self._metrics_callbacks = []
        self._finish_callbacks = []

    def _get_python_executable(self):
        candidates = [
            self.project_root / ".venv",
            self.project_root / "map4d_studio" / ".venv",
        ]
        for venv_dir in candidates:
            if venv_dir.exists():
                if os.name == "nt":
                    candidate = venv_dir / "Scripts" / "python.exe"
                else:
                    candidate = venv_dir / "bin" / "python"
                if candidate.exists():
                    return str(candidate)
        return sys.executable

    # =============================================
    #  数据校验
    # =============================================

    def validate_kitti_tracking(self, data_dir, sequence="0001"):
        data_path = Path(data_dir)
        report = {}

        # image_02
        d = data_path / "image_02" / sequence
        if d.exists():
            files = list(d.glob("*.png")) + list(d.glob("*.jpg"))
            report["image_02"] = {
                "exists": True,
                "count": len(files),
                "path": str(d),
            }
        else:
            report["image_02"] = {"exists": False, "path": str(d)}

        # image_03
        d = data_path / "image_03" / sequence
        if d.exists():
            files = list(d.glob("*.png")) + list(d.glob("*.jpg"))
            report["image_03"] = {
                "exists": True,
                "count": len(files),
                "path": str(d),
            }
        else:
            report["image_03"] = {"exists": False, "path": str(d)}

        # velodyne
        d = data_path / "velodyne" / sequence
        if d.exists():
            files = list(d.glob("*.bin"))
            report["velodyne"] = {
                "exists": True,
                "count": len(files),
                "path": str(d),
            }
        else:
            report["velodyne"] = {"exists": False, "path": str(d)}

        # calib
        f = data_path / "calib" / (sequence + ".txt")
        report["calib"] = {
            "exists": f.exists(),
            "path": str(f),
        }

        # oxts
        f = data_path / "oxts" / (sequence + ".txt")
        report["oxts"] = {
            "exists": f.exists(),
            "path": str(f),
        }

        # label_02 (可选)
        d = data_path / "label_02" / sequence
        if d.exists():
            files = list(d.glob("*.txt"))
            report["label_02"] = {
                "exists": True,
                "count": len(files),
                "path": str(d),
            }
        else:
            report["label_02"] = {
                "exists": False,
                "optional": True,
                "path": str(d),
            }

        # depth_02 (可选)
        d = data_path / "depth_02" / sequence
        if d.exists():
            files = list(d.glob("*.parquet"))
            report["depth_02"] = {
                "exists": True,
                "count": len(files),
                "format": "parquet",
                "path": str(d),
            }
        else:
            report["depth_02"] = {
                "exists": False,
                "optional": True,
                "path": str(d),
            }

        # metadata pkl
        pkl = data_path / ("metadata_" + sequence + ".pkl")
        report["metadata_pkl"] = {
            "exists": pkl.exists(),
            "path": str(pkl),
        }

        # 综合判断
        required = ["image_02", "velodyne", "calib", "oxts"]
        all_valid = True
        for k in required:
            if not report.get(k, {}).get("exists", False):
                all_valid = False
                break
        report["_valid"] = all_valid
        report["_sequence"] = sequence
        report["_base_dir"] = str(data_path)

        return report

    def list_available_sequences(self, data_dir):
        data_path = Path(data_dir)
        image_02 = data_path / "image_02"
        if not image_02.exists():
            return []
        seqs = []
        for d in image_02.iterdir():
            if d.is_dir() and d.name.isdigit():
                seqs.append(d.name)
        seqs.sort()
        return seqs

    def list_available_metadata(self, data_dir):
        data_path = Path(data_dir)
        pkls = sorted(data_path.glob("metadata_*.pkl"))
        return [str(p) for p in pkls]

    # =============================================
    #  数据预处理
    # =============================================

    def process_sequence(self, sequence, callback=None):
        cmd = (
            f'"{self._get_python_executable()}" -m map4d.scripts.process_data kitti '
            f'--sequence "{sequence}"'
        )
        proc = subprocess.Popen(
            cmd,
            shell=True,
            cwd=self.project_root,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        for line in iter(proc.stdout.readline, ""):
            if callback:
                callback(line)
            yield line.strip()
        proc.wait()
        yield "\n[序列 " + sequence + " 完成] 退出码: " + str(proc.returncode)

    def process_multiple_sequences(self, sequences, callback=None):
        for seq in sequences:
            yield "\n" + "=" * 50
            yield "开始处理序列: " + seq
            yield "=" * 50 + "\n"
            for line in self.process_sequence(seq, callback=callback):
                yield line
        yield "\n所有序列处理完成!"

    # =============================================
    #  训练
    # =============================================

    def start_training(self, config):
        meta_path = Path(config.metadata_path)
        seq_name = meta_path.stem

        exp_name = config.model_name + "_" + seq_name + "_" + config.timestamp
        exp_dir = self.experiments_dir / exp_name
        exp_dir.mkdir(parents=True, exist_ok=True)
        self._current_exp_dir = exp_dir

        config_path = exp_dir / "config.json"
        with open(config_path, "w") as f:
            json.dump(asdict(config), f, indent=2)

        python_exec = self._get_python_executable()
        if config.model_name == "4dgf-kitti":
            cmd = (
                f'"{python_exec}" -m nerfstudio.scripts.train 4dgf-kitti street '
                f'--data "{config.metadata_path}" '
                f'--train-split-fraction {config.train_split_fraction}'
            )
        elif config.model_name == "ml-nsg-kitti":
            cmd = (
                f'"{python_exec}" -m nerfstudio.scripts.train ml-nsg-kitti --vis {config.vis} street '
                f'--data "{config.metadata_path}" '
                f'--train-split-fraction {config.train_split_fraction}'
            )
        else:
            cmd = (
                f'"{python_exec}" -m nerfstudio.scripts.train {config.model_name} street '
                f'--data "{config.metadata_path}" '
                f'--train-split-fraction {config.train_split_fraction}'
            )

        with open(exp_dir / "command.txt", "w") as f:
            f.write(cmd)

        self._is_training = True
        self._train_thread = threading.Thread(
            target=self._run_training,
            args=(cmd, exp_dir),
            daemon=True,
        )
        self._train_thread.start()

        return str(exp_dir)

    def _run_training(self, cmd, exp_dir):
        log_path = exp_dir / "log.txt"
        start_time = time.time()

        try:
            self._train_proc = subprocess.Popen(
                cmd,
                shell=True,
                cwd=self.project_root,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )

            with open(log_path, "a") as log_file:
                log_file.write("[命令] " + cmd + "\n")
                log_file.write("[开始] " + time.strftime("%Y-%m-%d %H:%M:%S") + "\n")
                log_file.flush()

                for line in iter(self._train_proc.stdout.readline, ""):
                    log_file.write(line)
                    log_file.flush()

                    for cb in self._log_callbacks:
                        try:
                            cb(line)
                        except Exception:
                            pass

                    metrics = self._parse_metrics(line)
                    if metrics:
                        metrics["_timestamp"] = time.time()
                        for cb in self._metrics_callbacks:
                            try:
                                cb(metrics)
                            except Exception:
                                pass

            self._train_proc.wait()
            duration = (time.time() - start_time) / 60

            with open(log_path, "a") as f:
                f.write("\n[结束] " + time.strftime("%Y-%m-%d %H:%M:%S") + "\n")
                f.write("[耗时] " + str(round(duration, 1)) + " 分钟\n")
                f.write("[退出码] " + str(self._train_proc.returncode) + "\n")

            self._save_final_metrics(exp_dir, duration)

        except Exception as e:
            with open(log_path, "a") as f:
                f.write("\n[ERROR] " + str(e) + "\n")

        finally:
            self._is_training = False
            self._train_proc = None
            for cb in self._finish_callbacks:
                try:
                    cb(True)
                except Exception:
                    pass

    def stop_training(self):
        if self._train_proc:
            self._train_proc.send_signal(signal.SIGTERM)
            self._is_training = False

    @property
    def is_training(self):
        return self._is_training

    # =============================================
    #  评估
    # =============================================

    def evaluate(self, config_path, callback=None):
        python_exec = self._get_python_executable()
        cmd = (
            f'"{python_exec}" -m nerfstudio.scripts.eval '
            f'--load-config "{config_path}"'
        )
        proc = subprocess.Popen(
            cmd,
            shell=True,
            cwd=self.project_root,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        output_lines = []
        for line in iter(proc.stdout.readline, ""):
            output_lines.append(line)
            if callback:
                callback(line)
        proc.wait()
        full_output = "".join(output_lines)
        metrics = self._parse_eval_output(full_output)

        config_dir = Path(config_path).parent
        metrics_path = config_dir / "metrics_eval.json"
        with open(metrics_path, "w") as f:
            json.dump(metrics, f, indent=2)

        return metrics

    # =============================================
    #  渲染
    # =============================================

    def render_view(self, config_path, image_idx, output_dir, callback=None):
        os.makedirs(output_dir, exist_ok=True)
        python_exec = self._get_python_executable()
        cmd = (
            f'"{python_exec}" -m map4d.scripts.render view '
            f'--image-idx {image_idx} '
            f'--load-config "{config_path}" '
            f'--output-path "{output_dir}"'
        )
        proc = subprocess.Popen(
            cmd,
            shell=True,
            cwd=self.project_root,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        for line in iter(proc.stdout.readline, ""):
            if callback:
                callback(line)
        proc.wait()

        output_path = Path(output_dir)
        images = sorted(output_path.glob("*.png")) + sorted(output_path.glob("*.jpg"))
        if images:
            return str(images[0])
        return None

    def render_camera_path(self, config_path, output_dir, smooth=False, rotate=False, callback=None):
        os.makedirs(output_dir, exist_ok=True)
        cmd_parts = [
            "camera-path",
            "--load-config " + config_path,
            "--output-path " + output_dir,
        ]
        if smooth:
            cmd_parts.append("--smooth")
        if rotate:
            cmd_parts.append("--rotate")

        python_exec = self._get_python_executable()
        cmd = (
            f'"{python_exec}" -m map4d.scripts.render '
            + " ".join(cmd_parts)
        )
        proc = subprocess.Popen(
            cmd,
            shell=True,
            cwd=self.project_root,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        for line in iter(proc.stdout.readline, ""):
            if callback:
                callback(line)
        proc.wait()

        output_path = Path(output_dir)
        frames = sorted(output_path.glob("*.png")) + sorted(output_path.glob("*.jpg"))
        return [str(f) for f in frames]

    # =============================================
    #  实验管理
    # =============================================

    def list_experiments(self):
        experiments = []
        for exp_dir in sorted(self.experiments_dir.iterdir(), reverse=True):
            if not exp_dir.is_dir():
                continue
            config_path = exp_dir / "config.json"
            if not config_path.exists():
                continue
            with open(config_path) as f:
                config = json.load(f)

            meta_path = config.get("metadata_path", "")
            seq = Path(meta_path).stem if meta_path else "unknown"

            info = ExperimentInfo(
                name=exp_dir.name,
                model=config.get("model_name", "unknown"),
                sequence=seq,
                status=self._detect_status(exp_dir),
                config_path=str(config_path),
                log_path=str(exp_dir / "log.txt"),
                output_dir=str(exp_dir),
            )

            for mf_name in ["metrics_eval.json", "metrics_final.json"]:
                mp = exp_dir / mf_name
                if mp.exists():
                    with open(mp) as f:
                        m = json.load(f)
                    info.psnr = m.get("psnr") or m.get("psnr_avg")
                    info.ssim = m.get("ssim") or m.get("ssim_avg")
                    info.lpips = m.get("lpips") or m.get("lpips_avg")
                    info.duration_min = m.get("duration_minutes")
                    break

            log_path = exp_dir / "log.txt"
            if log_path.exists():
                info.iterations = self._count_iterations(log_path)

            experiments.append(info)

        return experiments

    def get_config_yml(self, exp_dir):
        exp_path = Path(exp_dir)
        configs = list(exp_path.rglob("config.yml"))
        if configs:
            return str(configs[0])

        # Fallback to actual model outputs under outputs/unnamed
        config = self._find_config_in_outputs(exp_path)
        if config:
            return str(config)
        return None

    def _find_config_in_outputs(self, exp_path: Path):
        config_json = exp_path / "config.json"
        if not config_json.exists():
            return None

        try:
            config_data = json.loads(config_json.read_text())
        except Exception:
            return None

        model_name = config_data.get("model_name")
        metadata_path = config_data.get("metadata_path")
        train_split = config_data.get("train_split_fraction")
        if not model_name or not metadata_path:
            return None

        output_root = self.project_root / "outputs" / "unnamed" / model_name
        if not output_root.exists():
            return None

        seq = Path(metadata_path).stem
        if seq.startswith("metadata_"):
            seq = seq.replace("metadata_", "", 1)
        candidates = []
        for entry in output_root.iterdir():
            if not entry.is_dir():
                continue
            name = entry.name
            if seq in name:
                if train_split is not None and str(train_split) in name:
                    candidates.insert(0, entry)
                else:
                    candidates.append(entry)

        for entry in candidates:
            cfg = entry / "config.yml"
            if cfg.exists():
                return cfg

        # fallback: any config.yml under the model outputs
        for cfg in output_root.rglob("config.yml"):
            return cfg

        return None

    def get_command(self, exp_dir):
        cmd_path = Path(exp_dir) / "command.txt"
        if cmd_path.exists():
            return cmd_path.read_text().strip()
        return None

    # =============================================
    #  回调 open(config_path) as f:config = json.load

    # =============================================

    def on_log(self, cb):
        self._log_callbacks.append(cb)

    def on_metrics(self, cb):
        self._metrics_callbacks.append(cb)

    def on_finish(self, cb):
        self._finish_callbacks.append(cb)

    # =============================================
    #  内部工具
    # =============================================

    def _parse_metrics(self, line):
        metrics = {}
        try:
            pairs = line.replace(",", " ").split()
            for i, token in enumerate(pairs):
                if token in ["Step:", "step:", "Iter:", "iter:"]:
                    if i + 1 < len(pairs):
                        val = pairs[i + 1].rstrip(":,")
                        if val.isdigit():
                            metrics["iteration"] = int(val)
                elif token in ["Loss:", "loss:", "total_loss:"]:
                    if i + 1 < len(pairs):
                        try:
                            metrics["loss"] = float(pairs[i + 1].rstrip(":,"))
                        except ValueError:
                            pass
                elif token in ["PSNR:", "psnr:"]:
                    if i + 1 < len(pairs):
                        try:
                            metrics["psnr"] = float(pairs[i + 1].rstrip(":,"))
                        except ValueError:
                            pass
        except Exception:
            pass
        if metrics:
            return metrics
        return None

    def _parse_eval_output(self, output):
        metrics = {}
        try:
            start = output.find("{")
            end = output.rfind("}") + 1
            if start >= 0 and end > start:
                metrics = json.loads(output[start:end])
        except json.JSONDecodeError:
            for line in output.split("\n"):
                for key in ["psnr", "ssim", "lpips"]:
                    if key in line.lower():
                        parts = line.split()
                        for j, p in enumerate(parts):
                            if p.lower().startswith(key):
                                if j + 1 < len(parts):
                                    try:
                                        metrics[key] = float(parts[j + 1].rstrip(","))
                                    except ValueError:
                                        pass
        return metrics

    def _save_final_metrics(self, exp_dir, duration_min):
        log_path = exp_dir / "log.txt"
        if not log_path.exists():
            return
        last_metrics = {}
        with open(log_path) as f:
            for line in f:
                m = self._parse_metrics(line)
                if m:
                    last_metrics.update(m)
        last_metrics["duration_minutes"] = round(duration_min, 1)
        with open(exp_dir / "metrics_final.json", "w") as f:
            json.dump(last_metrics, f, indent=2)

    def _detect_status(self, exp_dir):
        if (exp_dir / "metrics_eval.json").exists():
            return "completed"
        if (exp_dir / "metrics_final.json").exists():
            return "completed"
        if (exp_dir / "log.txt").exists():
            if self._is_training and self._current_exp_dir == exp_dir:
                return "running"
            return "interrupted"
        return "pending"

    def _count_iterations(self, log_path):
        max_iter = 0
        try:
            with open(log_path) as f:
                for line in f:
                    m = self._parse_metrics(line)
                    if m and "iteration" in m:
                        if m["iteration"] > max_iter:
                            max_iter = m["iteration"]
        except Exception:
            pass
        if max_iter > 0:
            return max_iter
        return None

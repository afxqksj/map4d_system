"""
Map4D System - 极简启动器
直接在浏览器中展示终端命令执行结果
"""
import json
import os
import queue
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUTS_DIR = PROJECT_ROOT / "outputs"

import streamlit as st

st.set_page_config(page_title="Map4D System", page_icon="🗺️", layout="wide")

# session 初始化
if "bg_running" not in st.session_state: st.session_state.bg_running = False
if "bg_logs" not in st.session_state: st.session_state.bg_logs = []
if "bg_proc" not in st.session_state: st.session_state.bg_proc = None
if "bg_pid" not in st.session_state: st.session_state.bg_pid = 0
if "bg_metrics" not in st.session_state: st.session_state.bg_metrics = []
if "log_queue" not in st.session_state: st.session_state.log_queue = queue.Queue()
if "log_idx" not in st.session_state: st.session_state.log_idx = 0
if "log_text" not in st.session_state: st.session_state.log_text = ""


# ====== 工具函数 ======

def scan_kitti_configs():
    """扫描所有 KITTI 模型 config.yml 路径"""
    results = []
    if not OUTPUTS_DIR.exists():
        return results
    for cfg in sorted(OUTPUTS_DIR.rglob("config.yml"), reverse=True):
        parts = cfg.relative_to(OUTPUTS_DIR).parts
        if len(parts) < 2: continue
        model_name = parts[1]
        exp_name = parts[2] if len(parts) > 2 else "unknown"
        if "kitti" not in model_name.lower() and "kitti" not in exp_name.lower(): continue
        has_ckpt = False
        ckpt_dir = cfg.parent / "nerfstudio_models"
        if ckpt_dir.exists():
            ckpts = list(ckpt_dir.glob("step-*.ckpt"))
            if ckpts: has_ckpt = True
        results.append({"path": str(cfg), "model": model_name, "exp": exp_name, "has_ckpt": has_ckpt})
    return results


def run_cmd_realtime(cmd: str, cmd_display: str = "", key_prefix: str = "default"):
    """运行命令并在页面上实时显示终端输出"""
    st.session_state.bg_running = True
    st.session_state.bg_logs = []
    st.session_state.bg_metrics = []
    st.session_state.log_queue = queue.Queue()
    st.session_state.log_idx = 0
    st.session_state.log_text = ""

    st.code(cmd_display or cmd, language="bash")

    progress_bar = st.progress(0, text="启动中...")
    metrics_row = st.columns(3)
    m_step = metrics_row[0].empty()
    m_loss = metrics_row[1].empty()
    m_psnr = metrics_row[2].empty()

    q = st.session_state.log_queue

    def _run():
        """后台线程：只往 queue 里放数据，不碰 session_state"""
        proc = subprocess.Popen(
            cmd, shell=True, cwd=str(PROJECT_ROOT),
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, bufsize=1,
            env={**os.environ, "PYTHONUNBUFFERED": "1"},
        )
        q.put(("__PROC__", proc))
        assert proc.stdout is not None
        for line in iter(proc.stdout.readline, ""):
            line = line.rstrip()
            q.put(("log", line))
        proc.wait()
        q.put(("done", proc.returncode))

    threading.Thread(target=_run, daemon=True).start()

    # 主线程从 queue 读取，写入 session_state
    placeholder = st.empty()
    with placeholder.container():
        finished = False
        while not finished:
            q = st.session_state.log_queue
            while not q.empty():
                try:
                    msg_type, msg_data = q.get_nowait()
                except queue.Empty:
                    break
                if msg_type == "__PROC__":
                    st.session_state.bg_proc = msg_data
                    st.session_state.bg_pid = msg_data.pid
                elif msg_type == "log":
                    st.session_state.bg_logs.append(msg_data)
                    if len(st.session_state.bg_logs) > 3000:
                        st.session_state.bg_logs = st.session_state.bg_logs[-3000:]
                    # 解析指标
                    sm = re.search(r'Step\s*\(?(\d+)\s*/\s*(\d+)', msg_data)
                    lm = re.search(r'(?:total_)?loss[=:]\s*([\d.]+)', msg_data, re.I)
                    pm = re.search(r'psnr[=:]\s*([\d.]+)', msg_data, re.I)
                    if sm:
                        st.session_state.bg_metrics.append({
                            "step": int(sm.group(1)), "total": int(sm.group(2)),
                            "loss": float(lm.group(1)) if lm else 0,
                            "psnr": float(pm.group(1)) if pm else 0,
                        })
                elif msg_type == "done":
                    st.session_state.bg_running = False
                    finished = True

            logs = st.session_state.bg_logs
            # 只显示新增的日志行（避免重复）
            shown_idx = st.session_state.log_idx
            new_lines = logs[shown_idx:]
            if new_lines:
                st.session_state.log_text += "\n".join(new_lines) + "\n"
                st.session_state.log_idx = len(logs)
            st.text_area("终端输出", value=st.session_state.log_text, height=400, disabled=True, key=f"{key_prefix}_log_display")

            metrics = st.session_state.bg_metrics
            if metrics:
                last = metrics[-1]
                step = last.get("step", 0)
                total = last.get("total", 30001)
                pct = step / total if total > 0 else 0
                progress_bar.progress(min(pct, 1.0), text=f"Step {step}/{total} ({pct*100:.1f}%)")
                m_step.metric("Step", step)
                m_loss.metric("Loss", f'{last.get("loss", 0):.4f}')
                m_psnr.metric("PSNR", f'{last.get("psnr", 0):.2f}')

            if not finished:
                time.sleep(3)

        # 最终显示所有日志
        logs = st.session_state.bg_logs
        st.session_state.log_text = "\n".join(logs[-500:]) if logs else ""
        st.text_area("终端输出", value=st.session_state.log_text, height=400, disabled=True, key=f"{key_prefix}_log_final")
        st.success("任务完成!")


def scan_metadata():
    """扫描 data/KITTI/tracking/training 下的 metadata"""
    d = PROJECT_ROOT / "data" / "KITTI" / "tracking" / "training"
    if not d.exists(): return []
    return sorted(str(p) for p in d.glob("metadata_*.pkl"))


# ====== 页面 ======

st.title("🗺️ Map4D System")

tab_train, tab_eval, tab_render, tab_viewer, tab_overview = st.tabs([
    "🎯 训练", "📈 评测", "🖼️ 渲染", "👁️ 可视化", "📊 模型列表"
])

configs = scan_kitti_configs()
ckpt_configs = [c for c in configs if c["has_ckpt"]]
meta_pkls = scan_metadata()


# ========== 🎯 训练 ==========
with tab_train:
    st.subheader("训练模型")

    if st.session_state.bg_running:
        st.warning("🟢 有任务在运行中，请等待完成...")
        st.text_area("终端输出", value=st.session_state.log_text, height=400, disabled=True, key="train_log")
        if st.button("⏹ 停止"):
            if st.session_state.bg_proc and st.session_state.bg_proc.poll() is None:
                os.system(f"taskkill /F /T /PID {st.session_state.bg_pid}")
            st.session_state.bg_running = False
            st.rerun()
    else:
        model_name = st.selectbox("模型", ["4dgf-kitti", "ml-nsg-kitti"])

        if not meta_pkls:
            st.error("未找到 metadata pkl 文件")
            st.code("请确认 D:\\work\\map4D\\map4d\\data\\KITTI\\tracking\\training\\ 下有 metadata_*.pkl")
        else:
            data_path = st.selectbox("数据集", meta_pkls,
                                      format_func=lambda x: Path(x).stem)

            col1, col2, col3 = st.columns(3)
            with col1: train_split = st.slider("训练集比例", 0.25, 0.9, 0.75, 0.05)
            with col2: max_iter = st.number_input("最大迭代数", value=30001, step=1000)
            with col3: vis_mode = st.selectbox("可视化", ["tensorboard", "wandb"])

            # 构造命令
            cmd_parts = [f"ns-train {model_name}"]
            if model_name.startswith("ml-nsg"):
                cmd_parts.append(f"--vis {vis_mode}")
            cmd_parts.append(f"street --data {data_path}")
            cmd_parts.append(f"--train-split-fraction {train_split}")
            cmd = " ".join(cmd_parts)

            full_cmd = f'conda activate map4d && cd /d D:\\work\\map4D\\map4d && {cmd}'

            st.markdown("将要执行的命令：")
            st.code(full_cmd, language="bash")

            if vis_mode == "wandb":
                st.info("训练时终端会输出 wandb 链接，在浏览器打开即可查看实时曲线。")

            if st.button("🚀 开始训练", type="primary", use_container_width=True):
                run_cmd_realtime(full_cmd, cmd_display=full_cmd, key_prefix="train")


# ========== 📈 评测 ==========
with tab_eval:
    st.subheader("评测模型")

    if st.session_state.bg_running:
        st.warning("🟢 有任务在运行中...")
        st.text_area("终端输出", value=st.session_state.log_text, height=400, disabled=True, key="eval_log")
    else:
        if not ckpt_configs:
            st.warning("没有带 checkpoint 的模型")
        else:
            opts = {c["path"]: f'{c["model"]} - {c["exp"]}' for c in ckpt_configs}
            sel = st.selectbox("选择模型", list(opts.keys()), format_func=lambda x: opts.get(x, x))

            cmd = f'ns-eval --load-config "{sel}"'
            full_cmd = f'conda activate map4d && cd /d D:\\work\\map4D\\map4d && {cmd}'
            st.code(full_cmd, language="bash")

            # 显示已有 output.json
            oj = Path(sel).parent / "output.json"
            if oj.exists():
                try:
                    data = json.loads(oj.read_text(encoding="utf-8"))
                    r = data.get("results", {})
                    c1, c2, c3 = st.columns(3)
                    with c1: st.metric("PSNR", f'{r.get("psnr",0):.2f} ± {r.get("psnr_std",0):.2f}')
                    with c2: st.metric("SSIM", f'{r.get("ssim",0):.4f} ± {r.get("ssim_std",0):.4f}')
                    with c3: st.metric("LPIPS", f'{r.get("lpips",0):.4f} ± {r.get("lpips_std",0):.4f}')
                except: pass

            if st.button("▶️ 执行 ns-eval", type="primary"):
                run_cmd_realtime(full_cmd, key_prefix="eval")


# ========== 🖼️ 渲染 ==========
with tab_render:
    st.subheader("渲染")

    if st.session_state.bg_running:
        st.warning("🟢 有任务在运行中...")
        st.text_area("终端输出", value=st.session_state.log_text, height=400, disabled=True, key="rend_log")
    else:
        if not ckpt_configs:
            st.warning("没有带 checkpoint 的模型")
        else:
            opts = {c["path"]: f'{c["model"]} - {c["exp"]}' for c in ckpt_configs}
            sel = st.selectbox("选择模型", list(opts.keys()), format_func=lambda x: opts.get(x, x), key="rend")

            mode = st.radio("渲染模式", ["单帧 (view)", "轨迹 (camera-path)"], horizontal=True)

            if mode == "单帧 (view)":
                idx = st.number_input("image-idx", value=0, min_value=0)
                cmd = f'mp-render view --image-idx {idx} --load-config "{sel}"'
            else:
                smooth = st.checkbox("smooth", value=True)
                rotate = st.checkbox("rotate", value=False)
                cmd = f'mp-render camera-path --load-config "{sel}"'
                if smooth: cmd += " --smooth"
                if rotate: cmd += " --rotate"

            full_cmd = f'conda activate map4d && cd /d D:\\work\\map4D\\map4d && {cmd}'
            st.code(full_cmd, language="bash")

            if st.button("🖼️ 执行渲染", type="primary"):
                run_cmd_realtime(full_cmd, key_prefix="render")


# ========== 👁️ 可视化 ==========
with tab_viewer:
    st.subheader("3D 可视化")

    if st.session_state.bg_running:
        st.warning("🟢 有任务在运行中...")
        st.text_area("终端输出", value=st.session_state.log_text, height=400, disabled=True, key="vis_log")
    else:
        if not ckpt_configs:
            st.warning("没有带 checkpoint 的模型")
        else:
            opts = {c["path"]: f'{c["model"]} - {c["exp"]}' for c in ckpt_configs}
            sel = st.selectbox("选择模型", list(opts.keys()), format_func=lambda x: opts.get(x, x), key="vis")
            port = st.number_input("端口", value=7007)

            cmd = f'ns-viewer --load-config "{sel}"'
            full_cmd = f'conda activate map4d && cd /d D:\\work\\map4D\\map4d && {cmd}'

            st.code(full_cmd, language="bash")
            st.markdown(f"**启动后浏览器访问：http://localhost:{port}**")

            if st.button("👁️ 启动 ns-viewer", type="primary", use_container_width=True):
                run_cmd_realtime(full_cmd, key_prefix="viewer")
                st.info(f"如果看到上面的终端输出正常，请在浏览器打开 http://localhost:{port}")


# ========== 📊 模型列表 ==========
with tab_overview:
    st.subheader("所有 KITTI 模型")

    if not configs:
        st.info("未找到模型")
    else:
        for c in configs:
            ckpt_icon = "✅" if c["has_ckpt"] else "❌"
            st.markdown(f"**{c['model']}** - {c['exp']} {ckpt_icon}  ")
            st.caption(f"`{c['path']}`")

            # 显示 output.json 指标
            oj = Path(c["path"]).parent / "output.json"
            if oj.exists():
                try:
                    data = json.loads(oj.read_text(encoding="utf-8"))
                    r = data.get("results", {})
                    psnr = r.get("psnr")
                    ssim = r.get("ssim")
                    lpips = r.get("lpips")
                    parts = []
                    if psnr is not None: parts.append(f"PSNR={psnr:.2f}")
                    if ssim is not None: parts.append(f"SSIM={ssim:.4f}")
                    if lpips is not None: parts.append(f"LPIPS={lpips:.4f}")
                    if parts: st.caption(" | ".join(parts))
                except: pass

            st.divider()
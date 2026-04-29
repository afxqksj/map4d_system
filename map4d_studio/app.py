"""
app.py
Map4D Studio - 动态场景建模可视化系统
和 runner.py 放在同一目录
"""
import streamlit as st
import pandas as pd
import time
import json
from pathlib import Path

from runner import Map4DRunner, TrainingConfig

# =============================================
#  页面配置
# =============================================

st.set_page_config(
    page_title="Map4D Studio",
    page_icon="🗺️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# =============================================
#  全局状态
# =============================================

@st.cache_resource
def get_runner():
    root = Path(__file__).resolve().parent.parent
    return Map4DRunner(workspace_dir=root / "map4d_workspace", project_root=root)

runner = get_runner()

if "log_lines" not in st.session_state:
    st.session_state.log_lines = []
if "metrics_history" not in st.session_state:
    st.session_state.metrics_history = []

# =============================================
#  侧边栏
# =============================================

st.sidebar.title("Map4D Studio")
st.sidebar.caption("Dynamic 3D Gaussian Fields")

tab = st.sidebar.radio("功能模块", [
    "数据准备",
    "训练管理",
    "渲染展示",
    "实验对比",
    "评估报告",
])

st.sidebar.divider()

if runner.is_training:
    st.sidebar.error("训练进行中...")
    if st.sidebar.button("停止训练"):
        runner.stop_training()
        st.rerun()
else:
    st.sidebar.success("系统就绪")


# =============================================
#  Tab 1: 数据准备
# =============================================

if tab == "数据准备":
    st.header("数据准备")

    st.markdown("""
    KITTI Tracking 数据校验与预处理。
    预处理命令: `python -m map4d.scripts.process_data kitti --sequence XXXX`
    """)

    data_dir = st.text_input(
        "数据目录路径",
        value=r"D:\work\map4D\map4d\data\KITTI\tracking\training",
    )

    # 扫描可用序列
    st.divider()
    st.subheader("可用序列")

    available_seqs = runner.list_available_sequences(data_dir)
    if available_seqs:
        st.success(f"找到 {len(available_seqs)} 个序列: {', '.join(available_seqs)}")
    else:
        st.error("未找到任何序列，请检查路径")

    # 已有 metadata
    st.subheader("已有 metadata")
    available_meta = runner.list_available_metadata(data_dir)
    if available_meta:
        for m in available_meta:
            st.code(m)
    else:
        st.info("尚未生成 metadata，请先执行预处理")

    # 数据校验
    st.divider()
    st.subheader("数据完整性校验")

    if available_seqs:
        selected_seq = st.selectbox("选择序列", available_seqs)

        if st.button("扫描校验"):
            report = runner.validate_kitti_tracking(data_dir, selected_seq)

            st.markdown(f"**序列 {selected_seq} 校验结果**")

            # 必需组件
            for name in ["image_02", "image_03", "velodyne"]:
                info = report.get(name, {})
                if info.get("exists"):
                    st.success(f"✅ **{name}**: {info['count']} 个文件")
                else:
                    st.error(f"❌ **{name}**: 未找到")

            for name in ["calib", "oxts"]:
                info = report.get(name, {})
                if info.get("exists"):
                    st.success(f"✅ **{name}**: 存在")
                else:
                    st.error(f"❌ **{name}**: 未找到")

            # 可选组件
            for name in ["label_02", "depth_02"]:
                info = report.get(name, {})
                if info.get("exists"):
                    extra = ""
                    if info.get("format"):
                        extra = f" ({info['format']})"
                    st.success(f"✅ **{name}**: {info['count']} 个文件{extra}")
                else:
                    st.info(f"ℹ️ **{name}**: 未找到 (可选)")

            # metadata
            meta_info = report.get("metadata_pkl", {})
            if meta_info.get("exists"):
                st.success(f"✅ **metadata pkl**: 已生成")
            else:
                st.info("ℹ️ metadata pkl: 未生成 (需要预处理)")

            # 综合
            st.divider()
            if report["_valid"]:
                st.success("数据完整，可以进行预处理")
            else:
                st.error("数据不完整")

    # 预处理
    st.divider()
    st.subheader("执行预处理")

    if available_seqs:
        process_seqs = st.multiselect(
            "选择要预处理的序列",
            available_seqs,
            default=available_seqs[:3] if len(available_seqs) >= 3 else available_seqs,
        )

        if st.button("执行预处理", type="primary", disabled=len(process_seqs) == 0):
            log_container = st.empty()
            log_text = []

            for line in runner.process_multiple_sequences(process_seqs):
                log_text.append(line)
                log_container.code("\n".join(log_text[-50:]), language="bash")

            st.success("预处理完成!")
            st.rerun()


# =============================================
#  Tab 2: 训练管理
# =============================================

elif tab == "训练管理":
    st.header("训练管理")

    st.markdown("""
    训练命令格式:
    - 4DGF: `python -m nerfstudio.scripts.train 4dgf-kitti street --data <pkl> --train-split-fraction <f> --output-dir <dir>`
    - MLNSG: `python -m nerfstudio.scripts.train ml-nsg-kitti --vis wandb street --data <pkl> --train-split-fraction <f> --output-dir <dir>`
    """)

    # 新建训练
    with st.expander("新建训练", expanded=not runner.is_training):
        data_dir = st.text_input(
            "数据目录",
            value=r"D:\work\map4D\map4d\data\KITTI\tracking\training",
            key="train_data_dir",
        )

        available_meta = runner.list_available_metadata(data_dir)

        if not available_meta:
            st.warning("没有找到 metadata pkl 文件，请先在数据准备中执行预处理")
        else:
            col_a, col_b = st.columns(2)

            with col_a:
                model = st.selectbox("模型", ["4dgf-kitti", "ml-nsg-kitti"])

                metadata = st.selectbox(
                    "选择 metadata",
                    available_meta,
                    format_func=lambda x: Path(x).stem,
                )

            with col_b:
                split_fraction = st.selectbox(
                    "训练集比例",
                    [0.75, 0.5, 0.25],
                    format_func=lambda x: f"{int(x*100)}% train / {int((1-x)*100)}% eval",
                )

                if model == "ml-nsg-kitti":
                    vis_mode = st.selectbox("可视化", ["wandb", "tensorboard", "viewer"])
                else:
                    vis_mode = "tensorboard"

            # 显示实际命令
            st.code(
                f"python -m nerfstudio.scripts.train {model} {'--vis ' + vis_mode + ' ' if model == 'ml-nsg-kitti' else ''}"
                f"street --data {metadata} --train-split-fraction {split_fraction}",
                language="bash",
            )

            if st.button("开始训练", type="primary", disabled=runner.is_training):
                config = TrainingConfig(
                    model_name=model,
                    metadata_path=metadata,
                    train_split_fraction=split_fraction,
                    vis=vis_mode,
                )

                st.session_state.log_lines = []
                st.session_state.metrics_history = []

                def on_log(line):
                    st.session_state.log_lines.append(line)
                    if len(st.session_state.log_lines) > 1000:
                        st.session_state.log_lines = st.session_state.log_lines[-1000:]

                def on_metrics(m):
                    st.session_state.metrics_history.append(m)

                runner._log_callbacks = [on_log]
                runner._metrics_callbacks = [on_metrics]

                exp_dir = runner.start_training(config)
                st.success(f"训练已启动!")
                st.code(f"实验目录: {exp_dir}")
                st.info("训练可能需要 10+ 小时，可以关闭页面，系统会在后台继续运行")
                st.rerun()

    # 实时监控
    if runner.is_training:
        st.divider()
        st.subheader("实时监控")

        col_loss, col_log = st.columns([1, 1.5])

        with col_loss:
            st.markdown("#### Loss 曲线")
            loss_chart = st.empty()

            st.markdown("#### PSNR 曲线")
            psnr_chart = st.empty()

            st.markdown("#### 当前指标")
            metrics_placeholder = st.empty()

            if st.session_state.metrics_history:
                df = pd.DataFrame(st.session_state.metrics_history)
                if "loss" in df.columns and "iteration" in df.columns:
                    loss_chart.line_chart(
                        df.dropna(subset=["loss"]).set_index("iteration")["loss"]
                    )
                if "psnr" in df.columns and "iteration" in df.columns:
                    psnr_chart.line_chart(
                        df.dropna(subset=["psnr"]).set_index("iteration")["psnr"]
                    )

                latest = st.session_state.metrics_history[-1]
                metrics_placeholder.json({
                    k: v for k, v in latest.items() if not k.startswith("_")
                })

        with col_log:
            st.markdown("#### 终端日志")
            log_display = st.empty()
            log_display.code(
                "\n".join(st.session_state.log_lines[-60:]),
                language="bash",
            )

        time.sleep(3)
        st.rerun()

    # 历史日志
    elif st.session_state.log_lines:
        st.divider()
        st.subheader("上次训练日志")
        st.code("\n".join(st.session_state.log_lines[-100:]), language="bash")


# =============================================
#  Tab 3: 渲染展示
# =============================================

elif tab == "渲染展示":
    st.header("渲染展示")

    experiments = runner.list_experiments()
    completed = [e for e in experiments if e.status == "completed"]

    if not completed:
        st.warning("没有已完成的实验")
    else:
        selected_name = st.selectbox("选择实验", [e.name for e in completed])
        exp = next(e for e in completed if e.name == selected_name)

        # 显示训练命令
        cmd = runner.get_command(exp.output_dir)
        if cmd:
            st.code(cmd, language="bash")

        config_yml = runner.get_config_yml(exp.output_dir)
        if not config_yml:
            st.error("找不到 config.yml，渲染需要训练输出目录中的模型配置文件")
        else:
            st.markdown("#### 可视化命令")
            st.code(f"ns-viewer --load-config {config_yml}", language="bash")
            tab_view, tab_path = st.tabs(["单帧渲染 (python -m map4d.scripts.render view)", "路径渲染 (python -m map4d.scripts.render camera-path)"])

            with tab_view:
                col_idx, col_btn = st.columns([2, 1])
                with col_idx:
                    image_idx = st.slider("帧索引", 0, 500, 0)
                with col_btn:
                    render_btn = st.button("渲染", type="primary")

                if render_btn:
                    with st.spinner("渲染中..."):
                        output_dir = str(runner.workspace / "renders" / selected_name / "view")
                        result = runner.render_view(config_yml, image_idx, output_dir)
                        if result:
                            st.image(result, use_container_width=True)
                        else:
                            st.error("渲染失败")

                # 已有渲染
                render_dir = runner.workspace / "renders" / selected_name / "view"
                if render_dir.exists():
                    existing = sorted(render_dir.glob("*.png"))
                    if existing:
                        st.markdown("#### 已有渲染")
                        cols = st.columns(min(len(existing), 4))
                        for i, img_path in enumerate(existing[:4]):
                            with cols[i % 4]:
                                st.image(str(img_path), use_container_width=True)

            with tab_path:
                col_opt, col_gen = st.columns([2, 1])
                with col_opt:
                    smooth = st.checkbox("平滑轨迹", value=True)
                    rotate = st.checkbox("旋转视角", value=False)
                with col_gen:
                    gen_btn = st.button("生成", type="primary")

                if gen_btn:
                    with st.spinner("路径渲染中..."):
                        output_dir = str(runner.workspace / "renders" / selected_name / "path")
                        frames = runner.render_camera_path(
                            config_yml, output_dir, smooth=smooth, rotate=rotate
                        )
                        if frames:
                            st.success(f"生成了 {len(frames)} 帧")
                            key = [0, len(frames)//4, len(frames)//2, 3*len(frames)//4, -1]
                            cols = st.columns(5)
                            for col, idx in zip(cols, key):
                                with col:
                                    st.image(frames[idx], use_container_width=True)
                        else:
                            st.error("路径渲染失败")


# =============================================
#  Tab 4: 实验对比
# =============================================

elif tab == "实验对比":
    st.header("实验对比")

    experiments = runner.list_experiments()

    if not experiments:
        st.info("还没有实验记录")
    else:
        df_data = []
        for exp in experiments:
            df_data.append({
                "实验": exp.name,
                "模型": exp.model,
                "序列": exp.sequence,
                "状态": {
                    "completed": "完成",
                    "running": "运行中",
                    "interrupted": "中断",
                    "pending": "等待",
                }.get(exp.status, exp.status),
                "PSNR": f"{exp.psnr:.2f}" if exp.psnr else "-",
                "SSIM": f"{exp.ssim:.4f}" if exp.ssim else "-",
                "迭代数": exp.iterations or "-",
                "耗时(min)": f"{exp.duration_min:.0f}" if exp.duration_min else "-",
            })

        df = pd.DataFrame(df_data)
        st.dataframe(df, use_container_width=True, hide_index=True)

        # 配置对比
        st.divider()
        st.subheader("配置详情对比")

        completed = [e for e in experiments if e.status == "completed"]
        if len(completed) >= 2:
            col_sel1, col_sel2 = st.columns(2)
            with col_sel1:
                exp1 = st.selectbox("实验 A", [e.name for e in completed], key="cmp_a")
            with col_sel2:
                exp2 = st.selectbox(
                    "实验 B", [e.name for e in completed],
                    index=min(1, len(completed)-1), key="cmp_b"
                )

            e1 = next(e for e in completed if e.name == exp1)
            e2 = next(e for e in completed if e.name == exp2)

            col_c1, col_c2 = st.columns(2)
            with col_c1:
                st.markdown(f"**{exp1}**")
                with open(e1.config_path) as f:
                    st.json(json.load(f))
            with col_c2:
                st.markdown(f"**{exp2}**")
                with open(e2.config_path) as f:
                    st.json(json.load(f))
        else:
            st.info("需要至少 2 个已完成的实验")


# =============================================
#  Tab 5: 评估报告
# =============================================

elif tab == "评估报告":
    st.header("评估报告")

    experiments = runner.list_experiments()
    evaluable = [e for e in experiments if e.status in ["completed", "interrupted"]]

    if not evaluable:
        st.info("没有可评估的实验")
    else:
        selected_name = st.selectbox("选择实验", [e.name for e in evaluable])
        exp = next(e for e in evaluable if e.name == selected_name)

        config_yml = runner.get_config_yml(exp.output_dir)

        col_eval, col_metrics = st.columns([1, 2])

        with col_eval:
            if st.button("重新评估 (ns-eval)", type="primary"):
                if config_yml:
                    with st.spinner("评估中..."):
                        log_box = st.empty()
                        eval_logs = []

                        def eval_cb(line):
                            eval_logs.append(line)
                            log_box.code("\n".join(eval_logs[-20:]))

                        metrics = runner.evaluate(config_yml, callback=eval_cb)
                        if metrics:
                            st.success("评估完成")
                            st.json(metrics)
                else:
                    st.error("找不到 config.yml")

        with col_metrics:
            st.markdown("#### 当前指标")
            for mf_name in ["metrics_eval.json", "metrics_final.json"]:
                mf = Path(exp.output_dir) / mf_name
                if mf.exists():
                    with open(mf) as f:
                        metrics = json.load(f)

                    mcol1, mcol2, mcol3 = st.columns(3)
                    with mcol1:
                        psnr = metrics.get("psnr") or metrics.get("psnr_avg", "-")
                        st.metric("PSNR", f"{psnr:.2f}" if isinstance(psnr, float) else psnr)
                    with mcol2:
                        ssim = metrics.get("ssim") or metrics.get("ssim_avg", "-")
                        st.metric("SSIM", f"{ssim:.4f}" if isinstance(ssim, float) else ssim)
                    with mcol3:
                        lpips = metrics.get("lpips") or metrics.get("lpips_avg", "-")
                        st.metric("LPIPS", f"{lpips:.4f}" if isinstance(lpips, float) else lpips)
                    break
            else:
                st.info("尚未评估")

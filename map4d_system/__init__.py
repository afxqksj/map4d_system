"""
Map4D System
城市道路动态场景4D高斯场建模与新视角合成原型系统

启动Web界面:
    streamlit run map4d_system/app.py

模块:
    - app: Streamlit Web 统一界面（主入口）
    - config: 全局配置管理
    - train: 训练模块
    - evaluate: 评测模块（wandb风格指标追踪）
    - render: 渲染模块
    - visualize: 可视化模块（三画面同步查看器）
    - pipeline: 统一编排流程
    - utils: 工具函数
"""

__version__ = "1.0.0"

from map4d_system.config import SystemConfig
from map4d_system.pipeline import Map4DSystem

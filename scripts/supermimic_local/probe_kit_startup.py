"""本机预览版最小启动验证，不创建训练环境或更新网络。"""
import argparse
import sys

# 在 Kit 启动工作线程前完成数值库导入，避免启动后导入引发环境变量变化。
import numpy as np
import torch
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
sys.argv = [sys.argv[0]]
if 'pxr' in sys.modules:
    raise RuntimeError('最小启动前已经加载 pxr，请检查 Python 启动环境')
print('[启动验证] 数值库已加载，pxr 尚未加载', flush=True)
launcher = AppLauncher(args)
try:
    for _ in range(10):
        launcher.app.update()
    print('[启动验证] Kit 已完成 10 次更新', flush=True)
finally:
    launcher.app.close()
print('[启动验证] 正常退出', flush=True)

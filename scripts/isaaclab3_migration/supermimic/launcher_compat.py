"""选择本机预览版或远程正式版的启动接口，不创建仿真。"""
import importlib
from types import SimpleNamespace


def launcher_api():
    app=importlib.import_module('isaaclab.app')
    if callable(getattr(app,'add_launcher_args',None)) and callable(getattr(app,'launch_simulation',None)):
        return SimpleNamespace(add_launcher_args=app.add_launcher_args,
                               launch_simulation=app.launch_simulation,
                               parse_args=lambda parser:parser.parse_args(),
                               name='isaaclab.app')
    utilities=importlib.import_module('isaaclab_tasks.utils')
    def parse_args(parser):
        args,unknown=utilities.setup_preset_cli(parser)
        if unknown:parser.error(f'未知参数：{unknown}')
        return args
    return SimpleNamespace(add_launcher_args=utilities.add_launcher_args,
                           launch_simulation=utilities.launch_simulation,
                           parse_args=parse_args,name='isaaclab_tasks.utils')

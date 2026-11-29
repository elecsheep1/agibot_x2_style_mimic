"""开源配置对齐入口的纯配置解析与真实环境步预算。"""
from dataclasses import dataclass,fields
from pathlib import Path
import copy
import math
import tomllib


@dataclass
class EnvironmentSettings:
    episode_length_s: float = 10.
    sampling_mode: str = 'return'
    bin_frames: int = 50
    uniform_ratio: float = .5
    hard_ratio: float = .4
    memory_ratio: float = .1
    softmax_temp: float = 25.
    ema_alpha: float = .05
    memory_alpha: float = .01
    min_remaining_steps: int = 100

    def validate(self):
        if not math.isfinite(self.episode_length_s) or self.episode_length_s<=0:
            raise ValueError('回合秒数必须为正有限数')
        if self.sampling_mode not in ('return','uniform','start'):
            raise ValueError('参考采样模式无效')
        ratios=(self.uniform_ratio,self.hard_ratio,self.memory_ratio)
        if any(not math.isfinite(x) or x<0 for x in ratios) or not math.isclose(sum(ratios),1.,abs_tol=1e-6):
            raise ValueError('采样混合比例必须非负且总和为 1')
        if self.bin_frames<1 or self.min_remaining_steps<0:
            raise ValueError('参考分段长度或回报统计尾段设置无效')
        if not math.isfinite(self.softmax_temp) or self.softmax_temp<=0:
            raise ValueError('困难采样温度必须为正有限数')
        if not 0<self.ema_alpha<=1 or not 0<self.memory_alpha<=1:
            raise ValueError('采样器平滑系数必须位于 (0,1]')


@dataclass
class ExecutionSettings:
    # 调度仍按 320000 环境步定义；首阶段在 20000 步停止，不提前加速余弦衰减。
    stop_after_iterations: int = 20000
    profile_kind: str = 'reproduced_e8_per_gpu_single_device'

    def validate(self,total_iterations):
        if not isinstance(self.stop_after_iterations,int) or not 0<self.stop_after_iterations<=total_iterations:
            raise ValueError('阶段停止步数必须为正整数且不超过完整调度长度')
        if self.profile_kind not in ('reproduced_e8_per_gpu_single_device','resource_smoke'):
            raise ValueError('未知运行配置类型')


def merge_tables(base,override):
    result=copy.deepcopy(base)
    for key,value in override.items():
        if isinstance(value,dict) and isinstance(result.get(key),dict):
            result[key]=merge_tables(result[key],value)
        else:result[key]=copy.deepcopy(value)
    return result


def read_profile(path,ancestors=()):
    path=Path(path).resolve()
    if path in ancestors:raise ValueError('配置继承出现循环')
    values=tomllib.loads(path.read_text())
    parent=values.pop('extends',None)
    if parent is not None:
        if not isinstance(parent,str):raise ValueError('extends 必须为配置文件路径字符串')
        values=merge_tables(read_profile(path.parent/parent,(*ancestors,path)),values)
    return values


def strict_options(cls,values):
    unknown=set(values)-{field.name for field in fields(cls)}
    if unknown:raise ValueError(f'未知 {cls.__name__} 配置：{sorted(unknown)}')
    return cls(**values)


class StageBudgetReached(Exception):
    """正常到达阶段预算；与仿真／训练异常分开处理。"""


class BudgetEnvironment:
    """代理环境，阶段结束后在下一次物理 step 前停止，不改变正式训练循环。"""
    def __init__(self,env,stop):
        self._env=env;self.stop=stop;self.completed=0

    def __getattr__(self,name):return getattr(self._env,name)

    def step(self,action):
        if self.completed>=self.stop:raise StageBudgetReached()
        result=self._env.step(action)
        self.completed+=1
        return result

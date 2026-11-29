"""配置继承、阶段截断与完整调度隔离检查；不启动仿真。"""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from importlib import import_module
import sys
from aligned_settings import (BudgetEnvironment,StageBudgetReached,read_profile,strict_options,
                              EnvironmentSettings,ExecutionSettings)


class AlignedSettingsTests(unittest.TestCase):
    def test_profiles_parse_against_actual_training_dataclasses_without_simulator(self):
        from test_failure_supervision import wm
        cfg_module=import_module(wm.__package__+'.config')
        from train_aligned import parse_settings
        root=Path(__file__).resolve().parent/'configs'
        with patch.dict(sys.modules,{'x2_style_mimic.algorithms.supermimic_tracking.config':cfg_module}):
            full,environment,budget=parse_settings(root/'reproduced_aligned.toml')
            smoke,_,smoke_budget=parse_settings(root/'reproduced_resource_smoke.toml')
        self.assertEqual(full.world_model.state_spec.dt,.02)
        self.assertEqual(full.world_model.hidden,smoke.world_model.hidden)
        self.assertEqual(full.policy_trainer.horizon,32)
        self.assertEqual(environment.sampling_mode,'return')
        self.assertEqual(budget.stop_after_iterations,20000)
        self.assertEqual(smoke.wm_trainer.compile,None)
        self.assertEqual(smoke_budget.stop_after_iterations,43)

    def test_budget_stops_before_an_extra_physics_step(self):
        calls=[]
        proxy=BudgetEnvironment(SimpleNamespace(step=lambda a:calls.append(a)),3)
        proxy.step(1);proxy.step(2);proxy.step(3)
        with self.assertRaises(StageBudgetReached):proxy.step(4)
        self.assertEqual(calls,[1,2,3])

    def test_resumed_budget_uses_absolute_iteration(self):
        calls=[];proxy=BudgetEnvironment(SimpleNamespace(step=lambda a:calls.append(a)),5)
        proxy.completed=4;proxy.step(1)
        with self.assertRaises(StageBudgetReached):proxy.step(2)
        self.assertEqual(calls,[1])

    def test_smoke_retains_schedule_and_architecture_but_is_explicitly_smaller(self):
        root=Path(__file__).resolve().parent/'configs'
        full=read_profile(root/'reproduced_aligned.toml');smoke=read_profile(root/'reproduced_resource_smoke.toml')
        for key in ('iterations','lr_decay_fraction','policy','world_model','critic','environment'):
            self.assertEqual(full[key],smoke[key])
        self.assertEqual(smoke['execution']['profile_kind'],'resource_smoke')
        self.assertLess(smoke['policy_trainer']['batch_size'],full['policy_trainer']['batch_size'])

    def test_cycle_and_unknown_environment_options_are_rejected(self):
        with TemporaryDirectory() as directory:
            path=Path(directory)/'cycle.toml';path.write_text('extends="cycle.toml"')
            with self.assertRaises(ValueError):read_profile(path)
        with self.assertRaises(ValueError):strict_options(EnvironmentSettings,{'wrong':1})
        with self.assertRaises(ValueError):EnvironmentSettings(uniform_ratio=.8).validate()
        with self.assertRaises(ValueError):ExecutionSettings(stop_after_iterations=20).validate(10)


if __name__=='__main__':unittest.main()

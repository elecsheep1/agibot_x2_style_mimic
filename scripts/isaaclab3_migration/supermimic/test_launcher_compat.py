"""两套启动接口选择与未知参数检查，不启动仿真。"""
import argparse
from types import SimpleNamespace
from unittest.mock import patch
import unittest
from launcher_compat import launcher_api


class LauncherCompatTests(unittest.TestCase):
    def test_official_interface_is_preferred(self):
        app=SimpleNamespace(add_launcher_args=lambda p:None,launch_simulation=lambda *a:None)
        with patch('launcher_compat.importlib.import_module',return_value=app) as importer:
            api=launcher_api()
            self.assertEqual(api.name,'isaaclab.app')
            self.assertEqual(importer.call_count,1)

    def test_local_interface_uses_preset_parser(self):
        expected=argparse.Namespace(device='cuda:0')
        utilities=SimpleNamespace(add_launcher_args=lambda p:None,launch_simulation=lambda *a:None,
                                  setup_preset_cli=lambda p:(expected,[]))
        with patch('launcher_compat.importlib.import_module',side_effect=[SimpleNamespace(),utilities]):
            api=launcher_api()
            self.assertEqual(api.name,'isaaclab_tasks.utils')
            self.assertIs(api.parse_args(argparse.ArgumentParser()),expected)


if __name__=='__main__':unittest.main()

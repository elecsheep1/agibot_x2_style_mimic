# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import gymnasium as gym

from . import agents

##
# Register Gym environments.
##

gym.register(
    id="X2-V140-Prone-MultiMotion-v0",
    entry_point=f"{__name__}.x2_v140_getup_env:X2V140MultiMotionGetUpEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.x2_v140_getup_env_cfg:X2V140MultiMotionGetUpEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.x2_v140_amp_cfg:X2V140MultiMotionAMPRunnerCfg",
        "amp_cfg_entry_point": f"{agents.__name__}.x2_v140_amp_cfg:X2V140MultiMotionAMPRunnerCfg",
    },
)

"""Versioned environment with a migration readiness check before training."""
import json
from pathlib import Path
from .x2_getup_env import X2MultiMotionGetUpEnv


class X2V140MultiMotionGetUpEnv(X2MultiMotionGetUpEnv):
    def __init__(self, cfg, **kwargs):
        if not cfg.migration_validation_mode:
            path = Path(cfg.migration_report_file)
            if not path.is_file() or json.loads(path.read_text()).get('training_ready') is not True:
                raise RuntimeError(
                    'X2 v1.4 migration is not yet training-ready. Finish reference geometry, '
                    'bank replay and simulation checks; use migration_validation_mode only for validation.'
                )
        super().__init__(cfg, **kwargs)

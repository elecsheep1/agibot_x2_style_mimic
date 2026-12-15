"""MuJoCo-only per-physics-step virtual PD target cap for model_4100."""
import sys
import numpy as np
from sim2sim_native_pd_candidate import NativePdRobot, load_candidate_model, app

class CappedPD(NativePdRobot):
    def __init__(self, model, meta):
        super().__init__(model, meta)
        ids = self.actuators
        assert model.actuator_forcelimited[ids].all()
        np.testing.assert_allclose(model.actuator_forcerange[ids], np.c_[-self.effort,self.effort])
        self.limit = self.effort * fraction
        model.actuator_forcerange[ids] = np.c_[-self.limit,self.limit]
        self.deployment_overrides.update(cap_fraction=fraction)
        assert (self.kp > 0).all()

    def apply_pd(self, data):
        q = data.qpos[self.qids]
        damping = self.kd * data.qvel[self.vids]
        raw = self.kp * (self.target - q) - damping
        residual = np.clip(raw, -self.limit, self.limit) - raw
        # Local virtual setpoint only. Leave policy feedback and target history intact.
        virtual = self.target + residual / self.kp
        data.ctrl[self.actuators] = virtual
        req = self.kp * (virtual - q) - damping
        if np.any(abs(req) > self.limit + 1e-8):
            raise RuntimeError('Request outside cap')
        return req, np.clip(req,-self.limit,self.limit)

if __name__ == '__main__':
    percent, motion = map(int,sys.argv[1:])
    assert 0 < percent <= 100
    fraction = percent/100
    app.RobotInterface = CappedPD
    app.load_simulation_model = load_candidate_model
    sys.argv = [sys.argv[0],'--bundle','policies/oldpd4100','--interface-report','reports/interface4100.json',
                '--motion-id',str(motion),'--headless','--duration','12','--report',f'reports/cap4100/p{percent}_m{motion}.json']
    app.main()

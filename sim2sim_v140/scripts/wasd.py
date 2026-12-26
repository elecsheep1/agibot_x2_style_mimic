"""X2 V140 closed-loop MuJoCo keyboard viewer. No hardware interface."""
import argparse
import json
import time
from collections import deque
from pathlib import Path

import glfw
import mujoco as mj
import numpy as np
import torch

from moe_intent import Policy
from torque_viewer import Panel, NativePdRobot, load_candidate_model, app

ROOT = Path(__file__).resolve().parents[2]
SESSIONS = 'aspr0vkt r8yqbhvs 0hywytrd q0xy23a0 avz_ihvw dw0wojlw cuvf7hi8 dhuuuz0d'.split()


class Drive:
    """Body frame forward speed and yaw rate. Turn while walking, never strafe."""
    def __init__(self):
        self.speed = .8
        self.clear()

    def clear(self):
        self.cmd = np.zeros(3)
        self.start = self.cmd.copy()
        self.goal = self.cmd.copy()
        self.elapsed = 0.
        self.upright = 0
        self.ready = False

    def step(self, height, up, keys):
        if height < .50 or up < .74:
            self.clear()
        self.upright = self.upright + 1 if height >= .58 and up >= .906 else 0
        self.ready |= self.upright >= 25
        turn = int('A' in keys) - int('D' in keys)
        moving = self.ready and 'S' not in keys and ('W' in keys or turn != 0)
        target = np.array([self.speed, 0., .2 * turn]) if moving else np.zeros(3)
        if not np.array_equal(target, self.goal):
            self.start = self.cmd.copy()
            self.goal = target
            self.elapsed = 0.
        self.elapsed += .02
        t = min(1., self.elapsed / (.5 if moving else .6))
        self.cmd = self.start + t*t*(3-2*t)*(self.goal-self.start)
        return self.cmd


class Simulation:
    def __init__(self, bundle):
        torch.set_num_threads(1)
        self.actor = torch.jit.load(str(bundle/'5200.pt'), map_location='cpu').eval()
        meta = json.loads((app.ROOT/'policies/oldpd7000/deployment.json').read_text())
        cfg = json.loads((bundle/'deployment.json').read_text())
        for k in ('joint_names','policy_joint_names','policy_default_pos','policy_position_limits','effort_limits'):
            if meta[k] != cfg[k]:
                raise ValueError(f'Incompatible {k}')
        meta.update({k:cfg[k] for k in ('kp','kd','policy_velocity_limits')})
        meta.update(checkpoint='model_5200.pt',target_velocity_fraction=1.5)
        self.m = load_candidate_model(app.DEFAULT_MODEL)
        self.m.opt.timestep = .002
        self.d = mj.MjData(self.m)
        self.robot = NativePdRobot(self.m, meta)
        if not np.array_equal(self.robot.policy_ids, cfg['policy_indices']):
            raise ValueError('Joint index mismatch')
        self.policy = Policy(lambda x:self.actor(torch.from_numpy(x)).numpy(),cfg)
        self.drive = Drive()
        with np.load(ROOT/'data/fallen_states/x2_v140_proxy/real_rsi.npz') as bank:
            order = [bank['joint_names'].tolist().index(n) for n in meta['joint_names']]
            rows = [np.flatnonzero(bank['base'].astype(bool)&(bank['session']=='prep_'+s))[0] for s in SESSIONS]
            self.pose = bank['root_pose'][rows]
            self.q = bank['joint_pos'][rows][:,order]
        self.reset(0)

    def reset(self, index):
        self.index = index % len(SESSIONS)
        self.robot.reset_state(self.d,self.pose[self.index],self.q[self.index])
        self.policy.reset()
        self.drive.clear()
        mj.mj_forward(self.m,self.d)

    @torch.inference_mode()
    def tick(self, keys, panel=None):
        r,d = self.robot,self.d
        rot,omega,*_ = r.root_motion(d)
        cmd = self.drive.step(d.qpos[2],rot[2,2],keys)
        ids = r.policy_ids
        _,r.target[ids] = self.policy.step(rot.T@omega,-rot[2],d.qpos[r.qids][ids],d.qvel[r.vids][ids],cmd)
        for _ in range(10):
            q,dq = d.qpos[r.qids],d.qvel[r.vids]
            req,_ = r.apply_pd(d)
            mj.mj_step(self.m,d)
            if panel is not None:
                panel.record(req,d.actuator_force[r.actuators],q,dq)
        mj.mj_forward(self.m,d)
        if not np.isfinite(d.qpos).all():
            raise RuntimeError('Nonfinite state')


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--bundle',type=Path,default=ROOT/'logs/analysis/wasd5200')
    sim = Simulation(cli.parse_args().bundle)
    m,d,drive = sim.m,sim.d,sim.drive
    events = deque()
    panel = Panel(sim.robot,events.append)
    panel.help_text = 'Focus 3D: WASD drive   N/P pose   R reset   Space pause   Click row for chart'
    panel.root.update()
    if not glfw.init():
        raise RuntimeError('GLFW initialization failed')
    win = glfw.create_window(1060,760,'X2 model_5200 | WASD',None,None)
    if not win:
        glfw.terminate()
        raise RuntimeError('Cannot open GLFW window')
    glfw.make_context_current(win)
    glfw.swap_interval(0)
    glfw.set_key_callback(win,lambda w,k,sc,a,mods: events.append(k) if a==glfw.PRESS else None)
    scene = mj.MjvScene(m,maxgeom=4000)
    ctx = mj.MjrContext(m,mj.mjtFontScale.mjFONTSCALE_150)
    opt,cam = mj.MjvOption(),mj.MjvCamera()
    cam.distance,cam.elevation,cam.azimuth = 3.1,-18,135
    def zoom(w,x,y):
        cam.distance = np.clip(cam.distance*np.exp(-.1*y),.6,12.)
    glfw.set_scroll_callback(win,zoom)
    cursor = np.array(glfw.get_cursor_pos(win))
    paused = False
    last = None
    try:
        while not glfw.window_should_close(win):
            start = time.monotonic()
            glfw.poll_events()
            panel.root.update()
            while events:
                k = events.popleft()
                if k in (27,glfw.KEY_ESCAPE):
                    return
                if k == glfw.KEY_SPACE:
                    paused = not paused
                if k in (glfw.KEY_N,glfw.KEY_P,glfw.KEY_R):
                    sim.reset(sim.index+{glfw.KEY_N:1,glfw.KEY_P:-1,glfw.KEY_R:0}[k])
                    panel.reset()
                if k in (glfw.KEY_UP,glfw.KEY_DOWN):
                    drive.speed = np.clip(drive.speed+(.1 if k==glfw.KEY_UP else -.1),.6,1.2)
            pos = np.array(glfw.get_cursor_pos(win))
            if glfw.get_mouse_button(win,glfw.MOUSE_BUTTON_LEFT):
                dx,dy = pos-cursor
                cam.azimuth -= dx*.3
                cam.elevation = np.clip(cam.elevation-dy*.3,-88,0)
            cursor = pos
            keys = {k for k in 'WASD' if glfw.get_key(win,ord(k))==glfw.PRESS} if glfw.get_window_attrib(win,glfw.FOCUSED) else set()
            if not paused:
                sim.tick(keys,panel)
            cam.lookat[:] = [*d.qpos[:2],.52]
            status = 'PAUSED' if paused else 'READY' if drive.ready else 'GET UP'
            title = f'5200  #{sim.index+1}  {status}   {d.time:.1f}s   vx {drive.cmd[0]:.2f}   yaw {drive.cmd[2]:+.2f}   set {drive.speed:.1f}'
            state = (sim.index,status,sorted(keys),drive.speed)
            if state != last:
                print(title,keys,flush=True)
                last = state
            rect = mj.MjrRect(0,0,*glfw.get_framebuffer_size(win))
            mj.mjv_updateScene(m,d,opt,None,cam,mj.mjtCatBit.mjCAT_ALL,scene)
            mj.mjr_render(rect,scene,ctx)
            mj.mjr_overlay(mj.mjtFont.mjFONT_NORMAL,mj.mjtGridPos.mjGRID_TOPLEFT,rect,
                           title+'\nW forward   A/D steer   S brake   Up/Down speed\nR reset   N/P pose   Space pause   Esc exit','',ctx)
            glfw.swap_buffers(win)
            panel.draw(title)
            time.sleep(max(0,.02-(time.monotonic()-start)))
    finally:
        ctx.free()
        glfw.destroy_window(win)
        glfw.terminate()
        panel.root.destroy()


if __name__=='__main__':
    main()

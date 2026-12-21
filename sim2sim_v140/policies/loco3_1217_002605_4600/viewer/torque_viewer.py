"""Live X2 MuJoCo replay and joint telemetry. No robot connection."""
import argparse
from collections import deque
import json
from pathlib import Path
import time
from types import SimpleNamespace
import tkinter as tk

import mujoco as mj
import mujoco.viewer
import numpy as np

from sim2sim_native_pd_candidate import NativePdRobot, load_candidate_model, app

BG, TEXT, BLUE, GOLD, RED = '#101923', '#dae7ef', '#55d7cf', '#ffcb72', '#ff7979'


class Panel:
    def __init__(self, robot, key):
        self.root = tk.Tk()
        self.root.title("X2   /   Joint telemetry")
        self.root.protocol('WM_DELETE_WINDOW', lambda: key(27))
        self.root.bind('<Key>', lambda event: key(27 if event.keysym == 'Escape'
                       else ord(event.char.upper()) if len(event.char) == 1 and event.char.isascii() else 0))
        self.robot = robot
        self.names = [n.removesuffix('_joint').replace('left_', 'L.').replace('right_', 'R.')
                      for n in robot.meta['joint_names']]
        self.selected = self.names.index('R.wrist_pitch')
        self.dy = max(14, min(21, (self.root.winfo_screenheight()-300)//len(self.names)))
        self.bottom = 65 + self.dy*len(self.names)
        self.canvas = tk.Canvas(self.root, width=780, height=self.bottom+157, bg=BG, highlightthickness=0)
        self.canvas.pack()
        self.canvas.bind('<Button-1>', self.select)
        self.reset()

    def select(self, event):
        i = (event.y-63)//self.dy
        if 0 <= i < len(self.names):
            self.selected = i

    def reset(self):
        self.history = deque(maxlen=1000)
        self.peak = np.zeros(len(self.names))
        self.sat = self.peak.copy()

    def record(self, request, output, q, dq):
        ratio = np.abs(request)/self.robot.effort
        np.maximum(self.peak, ratio, out=self.peak)
        self.sat += (ratio > 1)*2
        self.history.append((request, output))
        self.q, self.dq = q, dq

    def draw(self, title):
        c = self.canvas
        c.delete('all')

        def label(x, y, msg, color=TEXT, size=10):
            c.create_text(x, y, anchor='w', text=msg, fill=color, font=('DejaVu Sans Mono', size))

        label(12, 15, title, BLUE, 11)
        label(12, 36, 'N/P motion   R reset   Space pause   S slow   A auto   Click row for chart', '#95aabc')
        label(12, 54, 'Joint                 Req    Out    Max     Now   Peak    Sat ms      q    Ref     dq', GOLD)
        if not self.history:
            return
        req, out = self.history[-1]
        r = self.robot
        for i, name in enumerate(self.names):
            y = 63 + i*self.dy
            pct = abs(req[i])/r.effort[i]
            color = RED if pct > 1 else GOLD if pct >= .9 else TEXT
            c.create_rectangle(6, y, 772, y+self.dy, fill='#284357' if i == self.selected
                               else '#162432' if i%2 else BG, outline='')
            c.create_rectangle(8, y+1, 8+min(1,pct)*149, y+self.dy-1,
                               fill='#723642' if pct>1 else '#65512b' if pct>=.9 else '#145052', outline='')
            label(12, y+self.dy//2, f'{name:<19}{req[i]:7.2f}{out[i]:7.2f}{r.effort[i]:7.1f}'
                  f'{pct:7.0%}{self.peak[i]:7.0%}{self.sat[i]:9.0f}{self.q[i]:7.2f}'
                  f'{r.target[i]:7.2f}{self.dq[i]:7.2f}', color)
        j = self.selected
        y = self.bottom
        label(12,y+13,f'{self.names[j]}   Kp {r.kp[j]:g}   Kd {r.kd[j]:g}   |   last 2 s   |   rad, rad/s')
        label(12,y+32,'Requested Nm', GOLD)
        label(150,y+32,'Actuator Nm', BLUE)
        label(292,y+32,'± model limit', RED)
        values = np.array([(a[j],b[j]) for a,b in self.history])
        bound = max(r.effort[j]*1.15, abs(values).max()*1.05)
        label(590,y+32,f'range ±{bound:.1f} Nm')
        for sign in (-1,0,1):
            line = y+96-sign*r.effort[j]*52/bound
            c.create_line(12,line,764,line,fill=RED if sign else '#4c6174',dash=(4,4))
        if len(values)>1:
            x = np.linspace(12,764,1000)[-len(values):]
            for col, color in enumerate((GOLD,BLUE)):
                c.create_line(*np.column_stack((x,y+96-values[:,col]*52/bound)).ravel(),fill=color,width=2-col)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--interface-report', type=Path, default=app.ROOT/'reports/loco3_1217_002605_4600.json')
    parser.add_argument('--motion-id', type=int, default=0)
    args = parser.parse_args()
    meta = app.load_bundle(args.bundle)
    check = json.loads(args.interface_report.read_text())
    if not check['passed'] or check['checkpoint_sha256'] != meta['checkpoint_sha256'] or check['model_sha256'] != app.sha256(app.DEFAULT_MODEL):
        parser.error('Interface check missing or mismatched')
    m = load_candidate_model(app.DEFAULT_MODEL)
    m.opt.timestep = .002
    d = mj.MjData(m)
    robot = NativePdRobot(m, meta)
    if not np.isclose(meta['control_dt'],.02):
        parser.error('Expected a 50 Hz policy')
    session = app.ort.InferenceSession(str(args.bundle/'policy.onnx'),providers=['CPUExecutionProvider'])
    input_name = session.get_inputs()[0].name
    motions = json.loads(Path(meta['manifest_file']).read_text())['motions']
    idx = args.motion_id
    if not 0 <= idx < len(motions):
        parser.error('Invalid motion ID')
    keys = deque()
    panel = Panel(robot, keys.append)
    paused = slow = False
    auto = reset = True
    with mj.viewer.launch_passive(m,d,key_callback=keys.append) as viewer:
        viewer.cam.distance = 2.85
        viewer.cam.elevation = -20
        while viewer.is_running():
            start = time.monotonic()
            panel.root.update()
            while keys:
                key = keys.popleft()
                if key == 27:
                    return
                if key == 32:
                    paused = not paused
                if key == 83:
                    slow = not slow
                if key == 65:
                    auto = not auto
                if key in (78,80,82):
                    idx = (idx+{78:1,80:-1,82:0}[key])%len(motions)
                    reset = True
            if reset:
                robot.reset_state(d,*app.initial_state(SimpleNamespace(init='motion',motion_id=idx,frame=0),meta))
                print('Motion', idx, flush=True)
                panel.reset()
                viewer.cam.lookat[:] = [0,0,.5]
                reset = False
            if not paused:
                robot.set_action(session.run(None,{input_name:robot.observation(d)})[0][0])
                for _ in range(10):
                    q, dq = d.qpos[robot.qids], d.qvel[robot.vids]
                    req,_ = robot.apply_pd(d)
                    mj.mj_step(m,d)
                    panel.record(req,d.actuator_force[robot.actuators],q,dq)
                if not np.isfinite(d.qpos).all():
                    raise RuntimeError('Nonfinite state')
                mj.mj_forward(m,d)
            title = (f"{Path(meta['checkpoint']).stem}  Dec17  v=0  Motion {idx}   {d.time:5.2f}s   z {d.qpos[2]:.2f}m   "
                     f"{'PAUSED' if paused else '0.25x' if slow else '1x'}   auto {auto}")
            viewer.set_texts([(mj.mjtFontScale.mjFONTSCALE_100,mj.mjtGridPos.mjGRID_TOPLEFT,title,'')])
            viewer.sync()
            panel.draw(title)
            if auto and d.time >= 24 and not paused:
                keys.append(78)
            time.sleep(max(0,(.08 if slow else .02) - (time.monotonic()-start)))


if __name__ == '__main__':
    main()

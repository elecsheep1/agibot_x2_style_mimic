"""按 root 速度/角速度给 AMASS BMLmovi 序列分类。

输出 CSV：file, frames, fps, duration_s, mean_speed, max_speed,
frac_slow, mean_abs_yaw_rate, max_abs_yaw_rate, category
"""

import argparse
import csv
import glob
import os

import numpy as np


def yaw_from_rotvec(rv):
    """axis-angle [T,3] -> world yaw [T] (without scipy)."""
    theta = np.linalg.norm(rv, axis=-1)
    axis = rv / np.maximum(theta[..., None], 1e-8)
    x, y, z = axis[..., 0], axis[..., 1], axis[..., 2]
    c, s = np.cos(theta), np.sin(theta)
    t = 1.0 - c
    r10 = t * x * y + s * z
    r00 = c + t * x * x
    return np.arctan2(r10, r00)


def classify(mean_speed, max_speed, frac_slow, mean_yaw, duration):
    if duration < 2.0:
        return "short"
    if mean_speed < 0.10 and frac_slow > 0.80:
        return "standing"
    if mean_speed < 0.50 and mean_yaw > 0.30:
        return "turn_in_place"
    if mean_speed >= 1.50:
        return "run"
    if mean_speed >= 0.40 and frac_slow < 0.30:
        return "walk"
    if mean_speed < 0.40:
        return "slow"
    return "other"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    files = sorted(glob.glob(os.path.join(args.root, "*", "*_stageii.npz")))
    rows = []
    for i, p in enumerate(files):
        try:
            d = np.load(p)
            fps = float(np.asarray(d["mocap_frame_rate"]).reshape(-1)[0])
            tr = np.asarray(d["trans"], dtype=np.float64)
            ro = np.asarray(d["root_orient"], dtype=np.float64)
            if len(tr) < 2:
                continue
            v = np.diff(tr, axis=0) * fps
            sp = np.linalg.norm(v[:, :2], axis=1)
            yaw = yaw_from_rotvec(ro)
            dyaw = np.diff(np.unwrap(yaw)) * fps
            duration = len(tr) / fps
            mean_speed = float(sp.mean())
            max_speed = float(sp.max())
            frac_slow = float((sp < 0.15).mean())
            mean_yaw = float(np.abs(dyaw).mean())
            max_yaw = float(np.abs(dyaw).max())
            cat = classify(mean_speed, max_speed, frac_slow, mean_yaw, duration)
            rows.append(
                dict(
                    file=os.path.relpath(p, args.root),
                    frames=len(tr),
                    fps=fps,
                    duration_s=round(duration, 3),
                    mean_speed=round(mean_speed, 4),
                    max_speed=round(max_speed, 4),
                    frac_slow=round(frac_slow, 4),
                    mean_abs_yaw_rate=round(mean_yaw, 4),
                    max_abs_yaw_rate=round(max_yaw, 4),
                    category=cat,
                )
            )
        except Exception as e:
            print(f"skip {p}: {e}")
        if (i + 1) % 100 == 0:
            print(f"{i + 1}/{len(files)}")

    with open(args.out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    from collections import Counter

    counts = Counter(r["category"] for r in rows)
    print("total", len(rows), dict(counts))
    for cat in ("standing", "walk", "run", "turn_in_place"):
        best = sorted(
            [r for r in rows if r["category"] == cat],
            key=lambda r: r["duration_s"],
            reverse=True,
        )[:5]
        print(f"--- {cat} top by duration ---")
        for r in best:
            print(
                f"{r['file']} dur={r['duration_s']:.1f}s "
                f"speed={r['mean_speed']:.2f} yaw={r['mean_abs_yaw_rate']:.2f}"
            )


if __name__ == "__main__":
    main()

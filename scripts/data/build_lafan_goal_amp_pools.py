"""Build reviewed LAFAN additions and a 75/25 within-mode AMP manifest.

Does not change reset/RSI sampling. Inputs are preserved. Existing outputs are
never overwritten; use another --output-dir to build a different selection.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / 'data/motions/lafan_standingandrecovery'
# Trim calm lead-in only; retain the protective response and full get-up.
RECOVERY_START_SECONDS = {8: 0.60, 11: 0.60, 12: 0.54}
FRAME_KEYS = {
    'time_s', 'root_pos_w', 'root_quat_xyzw', 'root_lin_vel_w',
    'root_ang_vel_w', 'root_lin_vel_b', 'root_ang_vel_b',
    'projected_gravity_b', 'joint_pos', 'joint_vel', 'policy_joint_pos',
    'policy_joint_vel', 'body_pos_w', 'body_quat_xyzw', 'body_lin_vel_w',
    'body_ang_vel_w',
}


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build(output):
    if output.exists():
        raise FileExistsError(f'Output already exists: {output}')
    reviewed = json.loads((BASE / 'support_plant_v5/motions.json').read_text())['motions']
    assert {e['review_id'] for e in reviewed} == {1, 2, 8, 11, 12, 27, 33, 34, 35, 36}
    previous_manifest = ROOT / 'data/motions/prone_getup2/motions.json'
    previous = json.loads(previous_manifest.read_text())['motions']
    assert len([e for e in previous if e['mode'] == 'recovery']) == 16
    assert len([e for e in previous if e['mode'] == 'standing']) == 1
    output.mkdir(parents=True)
    shutil.copy2(previous_manifest, output / 'manifest_before.json')
    entries, provenance = [], []
    # Preserve the old relative probabilities within each mode.
    for mode in ('recovery', 'standing'):
        old = [e for e in previous if e['mode'] == mode]
        total = sum(float(e['weight']) for e in old)
        for entry in old:
            path = (previous_manifest.parent / entry['file']).resolve()
            entries.append(dict(file=os.path.relpath(path, output), mode=mode,
                                weight=.75 * float(entry['weight']) / total,
                                reference_group='original'))
    for entry in reviewed:
        rid = entry['review_id']
        directory = BASE / ('support_plant_v6' if rid == 8 else 'support_plant_v5')
        source = directory / Path(entry['file']).name
        destination = output / source.name
        start = RECOVERY_START_SECONDS.get(rid, 0.)
        with np.load(source, allow_pickle=False) as z:
            payload = {k: z[k].copy() for k in z.files}
        time = payload['time_s']
        first = int(round(start / float(np.diff(time).mean())))
        if first:
            for key in FRAME_KEYS:
                if key in payload:
                    assert len(payload[key]) == len(time), key
                    payload[key] = payload[key][first:].copy()
            payload['time_s'] -= payload['time_s'][0]
            metadata = json.loads(payload['metadata_json'].item())
            metadata['amp_pool_selection'] = dict(
                source=str(source.relative_to(ROOT)), source_sha256=sha256(source),
                start_frame=first, original_start_s=float(time[first]),
                reason='Remove calm standing lead-in; retain protective response and get-up',
                stored_velocity_boundary='Retain source physical velocities at crop boundary',
            )
            metadata['num_frames'] = len(payload['time_s'])
            metadata['duration_s'] = float(payload['time_s'][-1])
            payload['metadata_json'] = np.array(json.dumps(metadata, ensure_ascii=False))
            np.savez_compressed(destination, **payload)
        else:
            shutil.copy2(source, destination)
        mode = entry['mode']
        count = sum(e['mode'] == mode for e in reviewed)
        entries.append(dict(file=destination.name, mode=mode, weight=.25 / count,
                            review_id=rid, reference_group='new_lafan'))
        provenance.append(dict(review_id=rid, mode=mode,
            source=str(source.relative_to(ROOT)), source_sha256=sha256(source),
            output=destination.name, output_sha256=sha256(destination),
            start_s=float(time[first]), end_s=float(time[-1]),
            frames=len(payload['time_s']), windows=len(payload['time_s'])-4))
    manifest = dict(description='Strict goal AMP pools: original 75%, reviewed LAFAN 25% within each mode',
                    sampling='Choose file by weight within mode, then uniformly sample a full window',
                    motions=entries)
    (output / 'motions.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2)+'\n')
    (output / 'selection.json').write_text(json.dumps(provenance, ensure_ascii=False, indent=2)+'\n')
    for mode in ('recovery', 'standing'):
        selected = [e for e in entries if e['mode'] == mode]
        assert abs(sum(e['weight'] for e in selected)-1.) < 1e-12
        print(mode, len(selected), {g:sum(e['weight'] for e in selected if e['reference_group']==g)
                                  for g in ('original', 'new_lafan')})
    print(output / 'motions.json')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=BASE / 'amp_pools_v1')
    build(parser.parse_args().output_dir.resolve())

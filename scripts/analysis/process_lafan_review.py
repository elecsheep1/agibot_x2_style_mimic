"""Create a non-destructive reviewed playlist from the numbered LAFAN clips."""
import json
from pathlib import Path
import shutil
import numpy as np


ROOT = Path(__file__).resolve().parents[2] / "data/motions/lafan_push_segments_v1"
SRC_PLAYLIST = ROOT / "playlist.json"
OUT = ROOT / "reviewed_v2"
OUT_PLAYLIST = OUT / "playlist.json"

REMOVE = {4, 5, 6, 9, 14, 15, 16, 17, 18, 19, 20}
TRIM_END = {8: 12, 10: 12, 11: 12, 12: 12, 13: 12}


def main():
    items = json.loads(SRC_PLAYLIST.read_text())
    OUT.mkdir(parents=True, exist_ok=True)
    result = []
    for item in items:
        rid = item["review_id"]
        if rid in REMOVE:
            continue
        src = Path(item["file"])
        with np.load(src) as z:
            arrays = {k: z[k] for k in z.files}
        trim = TRIM_END.get(rid, 0)
        if trim:
            n = len(arrays["positions"]) - trim
            for key, value in list(arrays.items()):
                if getattr(value, "ndim", 0) and len(value) == len(arrays["positions"]):
                    arrays[key] = value[:n]
        dst = OUT / src.name
        np.savez_compressed(dst, **arrays)
        updated = dict(item)
        updated["file"] = str(dst)
        updated["frames"] = len(arrays["positions"])
        updated["end_frame_exclusive"] = updated["start_frame"] + len(arrays["positions"])
        updated["end_seconds"] = updated["start_seconds"] + len(arrays["positions"]) / updated["fps"]
        updated["duration"] = len(arrays["positions"]) / updated["fps"]
        updated["review_processing"] = (f"trimmed_last_{trim}_frames" if trim else "kept")
        result.append(updated)
    OUT_PLAYLIST.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(f"wrote {OUT_PLAYLIST}")
    print("kept review ids:", [x["review_id"] for x in result])


if __name__ == "__main__":
    main()

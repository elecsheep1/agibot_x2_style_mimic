"""Create the next non-destructive reviewed LAFAN playlist."""
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2] / "data/motions/lafan_push_segments_v1"
SRC = ROOT / "reviewed_v2/playlist.json"
ORIGINAL = ROOT / "segments.json"
OUT = ROOT / "reviewed_v3"

REMOVE = {7, 13}
TRIM = {11: 12}
ADD_STANDING = "pushAndStumble1_subject2_standing_03"


def load_item(item, trim=0):
    src = Path(item["file"])
    with np.load(src) as z:
        arrays = {k: z[k] for k in z.files}
    old_n = len(arrays["positions"])
    new_n = old_n - trim
    for key, value in list(arrays.items()):
        if getattr(value, "ndim", 0) and len(value) == old_n:
            arrays[key] = value[:new_n]
    return arrays


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    source_items = json.loads(SRC.read_text())
    original_items = json.loads(ORIGINAL.read_text())
    by_name = {x["name"]: x for x in original_items}
    result = []
    seen = set()
    for item in source_items:
        if item["review_id"] in REMOVE:
            continue
        trim = TRIM.get(item["review_id"], 0)
        arrays = load_item(item, trim)
        dst = OUT / Path(item["file"]).name
        np.savez_compressed(dst, **arrays)
        updated = dict(item)
        updated["file"] = str(dst)
        updated["frames"] = len(arrays["positions"])
        updated["end_frame_exclusive"] = updated["start_frame"] + updated["frames"]
        updated["end_seconds"] = updated["start_seconds"] + updated["frames"] / updated["fps"]
        updated["duration"] = updated["frames"] / updated["fps"]
        updated["review_processing"] = f"trimmed_last_{trim}_additional_frames" if trim else item.get("review_processing", "kept")
        result.append(updated)
        seen.add(updated["name"])

    standing = by_name[ADD_STANDING]
    arrays = load_item(standing)
    dst = OUT / Path(standing["file"]).name
    np.savez_compressed(dst, **arrays)
    added = dict(standing)
    added["file"] = str(dst)
    added["review_id"] = 21
    added["review_processing"] = "added_standing_reference"
    result.append(added)
    (OUT / "playlist.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print("kept:", [x["name"] for x in result])


if __name__ == "__main__":
    main()

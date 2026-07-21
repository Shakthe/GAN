"""
Task 3 — DAiSEE frame extraction + binary mapping.

DAiSEE ships as 10-second webcam clips with per-clip labels (Engagement, Boredom,
Confusion, Frustration on 0-3). We extract ONE middle frame per clip (this mirrors
the paper's sparse-sampling: 1 frame / 10 s) and map to our binary label:

    Engagement in {0,1} -> distracted
    Engagement in {2,3} -> focused          (APPROVED mapping)

Output: daisee_frames/<split>/{focused,distracted}/<clipstem>.jpg
Ready to run the moment DAiSEE is on disk. Expected layout (default DAiSEE release):

    <DAISEE_ROOT>/
        DataSet/{Train,Validation,Test}/<user>/<clip>/<clip>.avi
        Labels/{TrainLabels.csv,ValidationLabels.csv,TestLabels.csv}

Usage:
    python extract_daisee_frames.py --root <DAISEE_ROOT> --split Test
    (splits: Test [default, for zero-shot], Train, Validation)
"""
import os
import csv
import argparse
import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
VIDEO_EXT = (".avi", ".mp4", ".mov", ".mkv")
LABEL_CSV = {"Train": "TrainLabels.csv",
             "Validation": "ValidationLabels.csv",
             "Test": "TestLabels.csv"}


def find_col(header, name):
    """Index of the column whose stripped/lowercased name matches (DAiSEE headers have stray spaces)."""
    for i, h in enumerate(header):
        if h.strip().lower() == name:
            return i
    for i, h in enumerate(header):
        if name in h.strip().lower():
            return i
    raise ValueError(f"column '{name}' not found in header {header}")


def build_video_index(split_dir):
    """stem -> full path, searching recursively (robust to user/clip subfolders + ext mismatch)."""
    idx = {}
    for root, _, files in os.walk(split_dir):
        for f in files:
            stem, ext = os.path.splitext(f)
            if ext.lower() in VIDEO_EXT:
                idx[stem] = os.path.join(root, f)
    return idx


def middle_frame(path):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        return None
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if n > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, n // 2)
    ok, frame = cap.read()
    if not ok:                       # fall back to first readable frame
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        ok, frame = cap.read()
    cap.release()
    return frame if ok else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="DAiSEE root (contains DataSet/ and Labels/)")
    ap.add_argument("--split", default="Test", choices=list(LABEL_CSV))
    ap.add_argument("--out", default=os.path.join(HERE, "daisee_frames"))
    args = ap.parse_args()

    label_path = os.path.join(args.root, "Labels", LABEL_CSV[args.split])
    split_dir = os.path.join(args.root, "DataSet", args.split)
    for p in (label_path, split_dir):
        if not os.path.exists(p):
            raise FileNotFoundError(f"expected path not found: {p}\n"
                                    "Check --root points at the DAiSEE release root.")

    print(f"Indexing videos under {split_dir} ...")
    vindex = build_video_index(split_dir)
    print(f"  found {len(vindex)} video files")

    with open(label_path) as fh:
        reader = csv.reader(fh)
        header = next(reader)
        ci_clip = find_col(header, "clipid")
        ci_eng = find_col(header, "engagement")
        rows = list(reader)

    out_f = os.path.join(args.out, args.split, "focused")
    out_d = os.path.join(args.out, args.split, "distracted")
    os.makedirs(out_f, exist_ok=True)
    os.makedirs(out_d, exist_ok=True)

    n_focused = n_distracted = n_missing = n_badframe = 0
    for r in rows:
        if len(r) <= max(ci_clip, ci_eng):
            continue
        clip = r[ci_clip].strip()
        stem = os.path.splitext(clip)[0]
        try:
            eng = int(float(r[ci_eng]))
        except ValueError:
            continue
        label = "focused" if eng >= 2 else "distracted"   # {2,3}->focused, {0,1}->distracted

        vpath = vindex.get(stem)
        if vpath is None:
            n_missing += 1
            continue
        frame = middle_frame(vpath)
        if frame is None:
            n_badframe += 1
            continue
        dst = os.path.join(out_f if label == "focused" else out_d, f"{stem}.jpg")
        cv2.imwrite(dst, frame)
        if label == "focused":
            n_focused += 1
        else:
            n_distracted += 1

    total = n_focused + n_distracted
    print("\n================ DAiSEE EXTRACTION SUMMARY ================")
    print(f"split                : {args.split}")
    print(f"label rows           : {len(rows)}")
    print(f"frames written       : {total}")
    print(f"  focused  (eng 2-3) : {n_focused}")
    print(f"  distracted(eng 0-1): {n_distracted}")
    print(f"clips w/o video file : {n_missing}")
    print(f"unreadable videos    : {n_badframe}")
    print(f"output               : {os.path.join(args.out, args.split)}")
    print("==========================================================")
    if total == 0:
        print("WARNING: 0 frames written — check the DAiSEE layout / paths.")


if __name__ == "__main__":
    main()

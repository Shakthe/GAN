"""
Task 3, step 3 (OPTIONAL — run only after zero-shot numbers are reviewed/approved).

Light fine-tune of the final Task 2 model on DAiSEE's TRAIN portion, then evaluate
on DAiSEE's TEST portion. Reported clearly SEPARATELY from the zero-shot number.

Prereq: extract all three splits first:
    python extract_daisee_frames.py --root <ROOT> --split Train
    python extract_daisee_frames.py --root <ROOT> --split Validation
    python extract_daisee_frames.py --root <ROOT> --split Test

Builds daisee_yolo/{train->Train, val->Validation} via symlinks, fine-tunes,
then evaluates on Test. Saves to student_attention/daisee_finetune_run (no overwrite).
"""
import os
import sys
import argparse

HERE = os.path.dirname(os.path.abspath(__file__))
YOLO_WS = os.path.join(HERE, "..", "yolo_workspace")
sys.path.insert(0, YOLO_WS)
from eval_metrics import evaluate  # noqa: E402

MODEL = os.path.join(HERE, "..", "runs", "classify", "student_attention",
                     "hho_occlusion_run", "weights", "best.pt")
FRAMES = os.path.join(HERE, "daisee_frames")
YOLO_DIR = os.path.join(HERE, "daisee_yolo")
SEED = 42


def link(src, dst):
    src = os.path.abspath(src)
    if os.path.islink(dst) or os.path.exists(dst):
        os.remove(dst) if os.path.islink(dst) else None
    if not os.path.exists(dst):
        os.symlink(src, dst)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--lr0", type=float, default=0.001)  # low LR: light fine-tune
    args = ap.parse_args()

    from ultralytics import YOLO
    for s in ("Train", "Validation", "Test"):
        if not os.path.isdir(os.path.join(FRAMES, s)):
            raise FileNotFoundError(f"missing {os.path.join(FRAMES, s)} — extract split '{s}' first.")

    os.makedirs(YOLO_DIR, exist_ok=True)
    link(os.path.join(FRAMES, "Train"), os.path.join(YOLO_DIR, "train"))
    link(os.path.join(FRAMES, "Validation"), os.path.join(YOLO_DIR, "val"))

    # Use an ABSOLUTE project path — a relative one caused Ultralytics to save to
    # runs/runs/... (doubled) and the eval step then failed to find best.pt.
    project_dir = os.path.abspath(os.path.join(HERE, "..", "runs", "classify", "student_attention"))
    print(f"Fine-tuning {MODEL} on DAiSEE Train ({args.epochs} epochs, lr0={args.lr0}) ...")
    model = YOLO(MODEL)
    model.train(
        data=os.path.abspath(YOLO_DIR), epochs=args.epochs, imgsz=128, batch=64,
        device="mps", workers=0, optimizer="AdamW", lr0=args.lr0, momentum=0.9,
        project=project_dir, name="daisee_finetune_run", seed=SEED,
    )
    best = os.path.join(project_dir, "daisee_finetune_run", "weights", "best.pt")
    print("\nEvaluating fine-tuned model on DAiSEE TEST ...")
    evaluate(best, os.path.join(FRAMES, "Test"), "daisee_finetuned", device="cpu",
             results_dir=os.path.join(HERE, "daisee_results"))
    print("\nReport this SEPARATELY from the zero-shot number (it is a fine-tuned result).")


if __name__ == "__main__":
    main()

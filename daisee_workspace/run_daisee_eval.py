"""
Task 3, step 2 — Zero-shot cross-dataset evaluation on DAiSEE.

Runs the FINAL Task 2 model (the occlusion model; temperature scaling does not
change argmax, so Acc/P/R/F1 are identical calibrated or not) directly on the
extracted DAiSEE frames — NO fine-tuning. Reuses eval_metrics.py so the metrics
are computed identically to our own-dataset numbers.

Usage:
    python run_daisee_eval.py                 # evaluates daisee_frames/Test
    python run_daisee_eval.py --split Test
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="Test")
    ap.add_argument("--frames", default=os.path.join(HERE, "daisee_frames"))
    ap.add_argument("--out", default="daisee_zeroshot")
    args = ap.parse_args()

    val_dir = os.path.join(args.frames, args.split)
    if not os.path.isdir(val_dir):
        raise FileNotFoundError(f"{val_dir} not found — run extract_daisee_frames.py first.")
    if not os.path.exists(MODEL):
        raise FileNotFoundError(f"model not found: {MODEL}")

    print(f"Zero-shot DAiSEE eval  |  model={MODEL}  |  frames={val_dir}")
    evaluate(MODEL, val_dir, args.out, device="cpu",
             results_dir=os.path.join(HERE, "daisee_results"))
    print("\nNOTE: zero-shot cross-dataset accuracy is EXPECTED to be well below our "
          "own-dataset numbers (different distribution + different label semantics). "
          "Report as-is.")


if __name__ == "__main__":
    main()

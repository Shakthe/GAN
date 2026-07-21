# Task 3 — DAiSEE public-benchmark comparison (drop-in)

Zero-shot cross-dataset test of our final model on DAiSEE. Scripts are ready;
they just need the DAiSEE data on disk.

## Mapping (approved)
DAiSEE Engagement level -> our binary label:
- Engagement **{0,1} -> distracted**
- Engagement **{2,3} -> focused**

## 1. Get the data (you, once)
DAiSEE is access-gated (agreement + Google-Drive download). Grab it from the
official DAiSEE project page and unzip so the layout is:

    <SOMEWHERE>/DAiSEE/
        DataSet/{Train,Validation,Test}/<user>/<clip>/<clip>.avi
        Labels/{TrainLabels.csv,ValidationLabels.csv,TestLabels.csv}

You can drop it anywhere and pass the path with `--root`. Tip: run a shell
command in this session with the `!` prefix if you want me to see the output.

## 2. Extract frames (1 middle frame per 10-s clip = the paper's sparse sampling)
    cd daisee_workspace
    ../venv/bin/python extract_daisee_frames.py --root <SOMEWHERE>/DAiSEE --split Test
Writes daisee_frames/Test/{focused,distracted}/*.jpg and prints class balance.

## 3. Zero-shot evaluation (the core Task-3 deliverable)
    ../venv/bin/python run_daisee_eval.py --split Test
Uses the final occlusion model directly (no fine-tuning). Writes
daisee_results/metrics_daisee_zeroshot.json (Acc/Prec/Recall/F1 + confusion).
Expect numbers WELL BELOW our own-dataset results — that is the honest,
expected cross-dataset finding and will be reported as-is.

## 4. (Optional) Light fine-tune — only after zero-shot is reviewed
    ../venv/bin/python extract_daisee_frames.py --root <ROOT> --split Train
    ../venv/bin/python extract_daisee_frames.py --root <ROOT> --split Validation
    ../venv/bin/python train_daisee_finetune.py
Fine-tunes on DAiSEE Train, evaluates on DAiSEE Test -> metrics_daisee_finetuned.json.
Reported SEPARATELY from the zero-shot number.

## Notes / caveats for the paper
- Label semantics differ (engagement level vs focused/distracted) — the binary
  mapping is a defensible approximation, state it explicitly.
- DAiSEE frames are single middle frames; DAiSEE is "in the wild" webcam video,
  a real distribution shift from our data.
- DAiSEE is research-use with citation required — cite it; do not redistribute.

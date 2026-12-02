# HHMV
We propose HHMV, a hierarchical hyperbolic enhanced multi-view learning framework. Built upon a frozen vision-language pre-trained model, HHMV enhances image-text matching from global--local and Euclidean--hyperbolic perspectives with only a few additional parameters.

<img width="837" height="322" alt="image" src="https://github.com/user-attachments/assets/02bdbecb-f15f-4301-a790-0b8ef3a4b1a5" />


This package contains the inference code and model state required to reproduce the reported HHMV result on the VOC-LT test split.
Package contents
```text
HHMV_Submission/
  README.md
  environment.yml
  requirements.txt
  eval_voc.py
  model.py
  checkpoints/
    voc_model.pt
```
Environment
```bash
pip install -r requirements.txt
pip install git+https://github.com/openai/CLIP.git
```
Expected data files
```text
<data-dir>/voc/voc_labels.txt
<data-dir>/voc/voc_lt_test.txt
<data-dir>/voc/class_freq.pkl
```
Image paths in `voc_lt_test.txt` are resolved relative to `<data-dir>/voc/`.
Evaluation
```bash
cd /root/autodl-tmp/HHMV_Submission
python eval_voc.py \
  --data-dir /root/autodl-tmp/data \
  --pretrained /root/autodl-tmp/pretrained/ViT-B-16.pt \
  --checkpoint checkpoints/voc_model.pt \
  --batch-size 64 \
  --workers 4
```
The evaluator prints and saves only the following metrics:
```json
{"total_mAP": 0.0, "head": 0.0, "medium": 0.0, "tail": 0.0}
```
Results are written to `outputs/voc_metrics.json` by default.

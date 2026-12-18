# AirDraw AI — Hand Gesture Detection

**CSCI1409 Deep Learning | KBTU — Final Project, Option B**

AirDraw AI uses YOLOv8n to recognize three hand gestures and control a virtual drawing application. The experiment investigates whether increasing the training input size from 640 to 800 improves detection on custom phone photos.

## 1. Dataset

Training and validation data were obtained from [Hand Gesture Detection Base](https://universe.roboflow.com/akerke-zhumabekova/hand-gesture-detection-base-hehmh), version 1.

Images containing the fourth class, thumbs-up, were excluded.

| Split | Images |
|---|---:|
| Training | 834 |
| Validation | 245 |
| Custom test | 80 |

The custom test dataset was collected and manually annotated separately in Roboflow using YOLO bounding boxes.

| Class | ID | Test bounding boxes |
|---|---:|---:|
| fist | 0 | 23 |
| open-palm | 1 | 23 |
| point | 2 | 24 |
| Total | | 70 |

The test set also contains 10 negative images without target gestures.

All 80 custom images are used only for testing. Roboflow exported them into three folders containing 1, 1 and 78 images. These folders are combined during evaluation; none of the custom images is used for training or validation.

### Labeling convention

- fist: closed hand.
- open-palm: open hand with extended fingers.
- point: extended index finger.
- A bounding box covers the visible hand and fingers.
- Images without a target gesture have empty labels.
- Ambiguous gestures should be reviewed before labeling.

## 2. Training

The model is initialized using pretrained YOLOv8n weights.

| Setting | Value |
|---|---|
| Framework | Ultralytics 8.4.215 |
| Epochs | 20 |
| Batch size | 16 |
| Optimizer | Auto |
| Seeds | 0, 1, 2 |
| GPU | NVIDIA Tesla T4 |
| Classes | 3 |

Baseline: 640 x 640 input size.

Experiment: 800 x 800 input size.

Both configurations use the same fixed training budget. Only input size is intentionally changed between corresponding runs.

## 3. Test results

Confidence thresholds were selected on validation using the mean class F1 curve.

| Input size | Seed | Precision | Recall | mAP@50 |
|---|---:|---:|---:|---:|
| 640 | 0 | 73.42% | 82.86% | 85.17% |
| 640 | 1 | 70.37% | 81.43% | 86.45% |
| 640 | 2 | 77.22% | 87.14% | 87.89% |
| 800 | 0 | 61.05% | 82.86% | 83.86% |
| 800 | 1 | 83.78% | 88.57% | 88.96% |
| 800 | 2 | 73.56% | 91.43% | 91.36% |

### Main comparison

| Input size | Mean mAP@50 | Standard deviation |
|---|---:|---:|
| 640 | 86.51% | 1.36% |
| 800 | 88.06% | 3.83% |

Increasing the resolution improved mean test mAP@50 by 1.55 percentage points but produced greater variation across seeds.

### Selected model

The deployment model is size640_seed2, selected using validation mAP@50 rather than test performance.

- Validation mAP@50: 85.28%
- Test mAP@50: 87.89%
- Confidence threshold: 0.273273
- NMS IoU: 0.7
- Evaluation IoU: 0.5

[Download selected model weights](models/best.pt).

## 4. Loss curves

![Training and validation loss](results/loss_curves.png)

Individual training logs, configurations, plots and checkpoints are available in the experiments directory.

## 5. Failure analysis

The selected model produced 18 false positives and 9 false negatives on the custom test set.

| Error category | Count |
|---|---:|
| Wrong class | 15 |
| False box | 3 |
| Missed object | 9 |

There are 27 error events across 21 images. A wrong-class prediction can also result in a missed ground-truth object.

Potential causes include gesture similarity, cluttered backgrounds, shadows and overlapping predictions.

![Failure examples 1](results/failure_examples_1.png)

![Failure examples 2](results/failure_examples_2.png)

![Failure examples 3](results/failure_examples_3.png)

Green boxes show ground truth. Red boxes show model predictions.

## 6. Negative result

The 800-pixel configuration reduced validation mAP@50 for all three seeds compared with 640 pixels. It also reduced test performance for seed 0.

Higher resolution does not guarantee better generalization.

## 7. Reproduce experiments

[Open Google Colab notebook](https://colab.research.google.com/github/unnamedwho/AirDrawAI/blob/main/AirDraw_colab.ipynb)

The notebook contains dataset preparation, training, validation, confidence selection, test evaluation and failure analysis.

Use a fresh GPU runtime and configure ROBOFLOW_API_KEY in Colab Secrets. Reproducing dataset preparation requires access to the Roboflow projects.

Training environment:
- Python 3.13.18
- PyTorch 2.14.1+cu130
- CUDA 13.0
- NVIDIA Tesla T4

Pinned dependencies are recorded in requirements.txt.

The exact configurations are saved in the experiments directory.

### Recompute test metrics without model inference

```bash
python results/evaluate.py
```

The evaluation reads saved ground-truth boxes and predicted boxes with confidence scores.

mAP@50 is calculated using 101-point interpolated average precision. Precision and recall are micro-averaged at the validation-selected thresholds.

[Experiment log](results/experiment_log.csv)

[Test results](results/test_results.csv)

## 8. Local application

```bash
git clone https://github.com/unnamedwho/AirDrawAI.git
cd AirDrawAI
conda create -n airdraw-app python=3.11 -y
conda activate airdraw-app
python -m pip install -r requirements-app.txt
python airdraw.py
```

| Gesture or key | Action |
|---|---|
| Point | Draw |
| Fist | Pause drawing |
| Open palm | Clear canvas |
| S | Save drawing |
| Q | Quit |

YOLO recognizes the gesture, MediaPipe tracks the fingertip, and OpenCV displays the camera and drawing canvas. Webcam access is required.

## 9. One-cell inference demo

The following cell can be executed in a fresh Google Colab notebook without retraining:

```python
!pip install -q ultralytics==8.4.215
!git clone https://github.com/unnamedwho/AirDrawAI.git /content/airdraw-demo

from ultralytics import YOLO
from google.colab import files

model = YOLO("/content/airdraw-demo/models/best.pt")

for filename in files.upload():
    result = model.predict(
        filename,
        imgsz=640,
        conf=0.2732732732732733,
        iou=0.7
    )[0]
    result.show()
```

Upload a new image outside the training, validation and test datasets.

## 10. Limitations

- The custom test dataset contains only 80 images.
- Similar hand gestures can be confused.
- Background objects can cause false detections.
- Webcam performance depends on lighting, camera quality and hand-tracking stability.

## 11. Tools and AI assistance

Ultralytics, Roboflow, Google Colab, MediaPipe and OpenCV were used.

ChatGPT was used for explanations, code suggestions, debugging, documentation review and organizational cleanup of the notebook.


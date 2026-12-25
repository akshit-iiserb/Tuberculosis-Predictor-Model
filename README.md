# Tuberculosis detection with YOLO

<p align="center">
  <img src="labelled_images/img5_tuberculosis.png" alt="Chest X-ray showing tuberculosis in both lungs" width="420">
</p>
<p align="center"><em>Chest X-ray showing tubercular lesions in both lungs. Image: Wikimedia Commons, <a href="https://commons.wikimedia.org/wiki/File:PulmonaryTBCXR.png">PulmonaryTBCXR.png</a>, CC BY-SA 4.0, James Heilman, MD.</em></p>

## 1. What this project is

I am a learner, and this is a small learning project where I fine-tuned a
YOLO model to look at a chest X-ray image and classify it.

My first idea was bigger: classify an X-ray as **pneumonia, tuberculosis
(TB), or normal**. When I trained that first model, the TB results looked
really good, so I took it one step further and fine-tuned the model again
only for TB: **tuberculosis or normal**. That second, TB-focused model is
`models/tb_classifier.pt` in this repo.

This is **image classification, not object detection**. The model gives one
label for the whole X-ray (for example `Tuberculosis (94.36%)`). It does
not draw a bounding box around where TB is in the image.

I made this folder mainly to test the trained models locally. The actual
training happened in Google Colab — the notebook is in
[`notebooks/tuberculosis-yolo-training.ipynb`](notebooks/tuberculosis-yolo-training.ipynb)

### The two models in `models/`

| File | Classes | What it is |
| --- | --- | --- |
| `x_ray_classifier.pt` | `normal`, `pneumonia`, `tuberculosis` | My first model, fine-tuned on the 3-class dataset |
| `tb_classifier.pt` | `Normal`, `Tuberculosis` | My second model, fine-tuned from the first one only for TB |

> This is a learning project, not a medical tool. The numbers below are
> validation results on these datasets only — they are not proof the model
> would work correctly on real hospital X-rays.

## 2. How I made it

I did the training in two stages, both in Colab (T4 GPU), starting from
Ultralytics' pre-trained classification model `yolo26m-cls.pt` — the `-cls`
part means it is the classification version of YOLO.

### Stage 1: three classes — pneumonia, TB, normal

- Dataset: [`muhammadrehan00/chest-xray-dataset`](https://www.kaggle.com/datasets/muhammadrehan00/chest-xray-dataset)
  on Kaggle, downloaded in the notebook with `kagglehub`.
- This dataset already came in YOLO-compatible shape: separate
  `train` / `val` / `test` folders — 25,553 images in total: 20,450 train
  (**80.0%**), 2,534 val (**9.9%**), 2,569 test (**10.1%**) — and a
  `data.yaml` file. I did not have to change its structure.
- I fine-tuned `yolo26m-cls.pt` on it. That model became my first model
  (saved on Drive as `classifier_fine_tuned`, kept here as
  `models/x_ray_classifier.pt`).
- On the validation set it got **77.8% top-1 accuracy** overall
  (1,971 of 2,534 images correct), 100% top-5 accuracy, and Ultralytics
  fitness 0.889. Validation speed was 0.6 ms preprocessing + 13.5 ms
  inference per image on the Colab T4 GPU (about 74 images/sec).

#### The confusion matrix — and why I fine-tuned TB further next

The overall 77.8% hides that the classes behaved very differently. The raw
3×3 confusion matrix from validation was:

```
[[531, 138,   55],
 [ 13, 432,    1],
 [356,   0, 1008]]
```

In Ultralytics' classification matrix the **rows are the predicted class**
and the **columns are the true class** (order: normal, pneumonia,
tuberculosis), so reading each column gives the true class:

| True class | Images | Correctly found | Recall | Precision* | F1 | Missed as |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| normal | 900 | 531 | 59.0% | 73.3% | 65.4% | 356× tuberculosis, 13× pneumonia |
| pneumonia | 570 | 432 | 75.8% | 96.9% | 85.0% | 138× normal, 0× tuberculosis |
| **tuberculosis** | **1064** | **1008** | **94.7%** | **73.9%** | **83.0%** | 55× normal, 1× pneumonia |

\*Precision = of all images *predicted* as that class, how many really were
that class (e.g. predicted-tuberculosis row total 1,364; 1,008/1,364 =
73.9%).

**Tuberculosis stood out: the model found 1,008 of 1,064 true TB images
(94.7%) and missed only 56.** That is why I decided to continue from this
model instead of starting over, and fine-tune it further on a TB-only
dataset (Stage 2 below) — TB looked like the class it had already learned
best. I also noted the weak side honestly: its TB precision was only
73.9%, because 356 normal X-rays were falsely predicted as TB, and normal
was its weakest class overall (59.0%).

![Stage 1 confusion matrix chart](assets/confusion_matrix_stage1.png)

![Stage 1 per-class precision, recall and F1 chart](assets/stage1_per_class_metrics.png)

> These two charts were recreated from the numbers printed in the notebook
> and the confusion matrix above. Ultralytics also saved its own plot
> files in the Colab `runs/` folder during training, but those files live
> in the Colab session/Drive and are not part of this repo, so I am not
> presenting recreated charts as the originals.

### Stage 2: TB only — tuberculosis vs normal

- Dataset: [`tawsifurrahman/tuberculosis-tb-chest-xray-dataset`](https://www.kaggle.com/datasets/tawsifurrahman/tuberculosis-tb-chest-xray-dataset)
  on Kaggle, again downloaded with `kagglehub`.
- This dataset did **not** come in YOLO format. It just had two folders,
  `Normal/` and `Tuberculosis/`. I converted it into the folder shape YOLO
  classification expects:

  ```
  tb_yolo_dataset/
  ├── train/
  │   ├── Normal/        (2,800 images)
  │   └── Tuberculosis/  (560 images)
  └── val/
      ├── Normal/        (700 images)
      └── Tuberculosis/  (140 images)
  ```

  The conversion shuffled the images with seed `42`, split them 80% train /
  20% val (3,360 train / 840 val of 4,200 images), and copied each image
  into its class folder. Within each split, Normal was 83.3% and
  Tuberculosis only 16.7% of the images. (How the AI helped with this code
  is in the last section.)
- Then I fine-tuned **my first model** (not a fresh pre-trained one) on
  this dataset for 3 epochs at image size 640, batch size 16. Training took
  0.130 hours (about **7.8 minutes**) on the Colab T4. That gave
  `tb_classifier`.
- Validation top-1 accuracy per epoch was **99.6% → 99.9% → 99.9%**, and a
  separate final validation also gave **99.9% top-1 accuracy** (100% top-5)
  on 840 images, at 0.8 ms preprocessing + 13.8 ms inference per image
  (about 72 images/sec).

![Stage 2 validation accuracy per epoch](assets/stage2_training_accuracy.png)

*Chart recreated from the per-epoch accuracies printed in the notebook.*

I am treating this number carefully: the validation set is small and
uneven (**83.3%** Normal — 700 images — vs only **16.7%** Tuberculosis —
140 images), so it mostly shows the model learned this dataset well —
not that it is 99.9% accurate in the real world.

### Why there is no `.yaml` file for classification

For YOLO **detection**, a `data.yaml` is needed: it tells YOLO where the
images are, what `nc` (number of classes) and class `names` are, because
every image also has a separate `.txt` label file with bounding-box
coordinates, and YOLO needs that map in the yaml.

For **classification** there are no bounding boxes and no label files.
The label of an image is simply the name of the folder it sits in
(`train/Tuberculosis/...`). Ultralytics reads the subfolder names under
`train` / `val` and works out the class names and their indexes by itself.
So passing the dataset *folder* is enough:

```python
model.train(data="/content/tb_yolo_dataset", epochs=3, imgsz=640)
```

No `data.yaml` needed — that is why my second training worked without one.
(The first Kaggle dataset happened to ship with a `data.yaml`, but I did
not need to write one myself for classification.)

## 3. How it works

Once trained, using a model is simple:

1. Load a `.pt` model file with Ultralytics' `YOLO` class.
2. Run `model.predict(image_path)` on a chest X-ray.
3. Read the top prediction from `result.probs.top1` (the winning class
   index), translate it with `result.names[...]`, and show its confidence
   with `result.probs.top1conf`.

`src/tuberculosis_model_yolo/inference.py` does exactly this with
`models/tb_classifier.pt`. To try it yourself, run from the project root:

```bash
uv sync   # install ultralytics (see pyproject.toml)
uv run python src/tuberculosis_model_yolo/inference.py
```

I also tested both models on the sample images in `input_images/`:

```python
from ultralytics import YOLO

model = YOLO("models/tb_classifier.pt")   # or models/x_ray_classifier.pt
result = model.predict("input_images/img2.png")[0]
print(result.names[result.probs.top1], f"{result.probs.top1conf.item():.2%}")
# Tuberculosis 100.00%   (with tb_classifier.pt)
```

My local test of `tb_classifier.pt` on all 9 sample images (actual labels
are in [`labelled_images/`](labelled_images/README.md)):

| Image | Actually is | Model said | Confidence | Correct? |
| --- | --- | --- | ---: | --- |
| `img1.jpeg` | Tuberculosis | Tuberculosis | 94.4% | ✅ |
| `img2.png` | Tuberculosis | Tuberculosis | 100.0% | ✅ |
| `img3.jpeg` | Normal | Normal | 96.0% | ✅ |
| `img4.jpg` | Tuberculosis | Normal | 98.1% | ❌ |
| `img5.png` | Tuberculosis | Normal | 98.2% | ❌ |
| `img6.jpg` | Tuberculosis | Normal | 100.0% | ❌ |
| `img7.jpg` | Normal | Normal | 100.0% | ✅ |
| `img8.jpg` | Normal | Normal | 98.0% | ✅ |
| `img9.jpg` | Normal | Normal | 100.0% | ✅ |

That is **6/9 correct (66.7%)** on this mixed set: 3/3 on my original
dataset-style images, 3/3 on web normals, but 0/3 on the web TB images —
the model is confident and wrong there, which is exactly the kind of
failure a validation score from the training dataset does not show.

### Project structure

```
Tuberculosis-Model-YOLO/
├── notebooks/
│   └── tuberculosis-yolo-training.ipynb   # Colab training notebook
├── models/
│   ├── x_ray_classifier.pt   # stage 1: normal / pneumonia / tuberculosis
│   └── tb_classifier.pt      # stage 2: Normal / Tuberculosis
├── input_images/             # img1–img9 sample X-rays I tested with
├── labelled_images/          # copies named by actual class, e.g. img1_tuberculosis
├── assets/                   # result charts recreated from notebook numbers
├── src/tuberculosis_model_yolo/
│   └── inference.py          # loads tb_classifier.pt and prints a prediction
└── pyproject.toml            # ultralytics dependency (uv)
```

## 4. Where I used AI

Parts of this project I did **with the help of AI**, and I want to be
honest about both of them:

1. **Converting the second (TB) dataset into YOLO-compatible format.**
   That dataset only had `Normal/` and `Tuberculosis/` folders, and I did
   not know how to turn it into the `train` / `val` folder structure YOLO
   classification expects. AI helped me write that conversion code (in the
   notebook): downloading the dataset with `kagglehub`, finding the class
   folders, shuffling with seed 42, doing an 80/20 train/val split, and
   copying images into `tb_yolo_dataset/train/<class>/` and
   `tb_yolo_dataset/val/<class>/`.
2. **This README, and the titles/statements in the notebook.** The README
   wording and the markdown titles and statements I added to the training
   notebook were created using AI, at my request. I checked the numbers
   and steps described there against my notebook outputs.

Apart from that help with code-writing and documentation wording, the work
was mine: the first dataset already came YOLO-compatible, so no conversion
was needed there; the class labels (`Normal` / `Tuberculosis`) came from
the datasets' own folders — AI did not label any images or train the
models. Choosing the datasets, deciding to fine-tune a second TB-only
model from the first one, running the training, and checking the results
were my own steps.

One thing this taught me: it is fine to use AI as a learning help, but I
should be able to explain what the code does — here, "make folders named
after the split and class, shuffle, then copy each image into its class
folder" — instead of just running it blindly.

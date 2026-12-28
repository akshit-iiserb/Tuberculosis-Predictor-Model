# Tuberculosis detection with YOLO

<p align="center">
  <img src="labelled_images/img5_tuberculosis.png" alt="Chest X-ray showing tuberculosis in both lungs" width="420">
</p>
<p align="center"><em>Chest X-ray showing tuberculosis in both lungs (file <code>img5_tuberculosis.png</code>, from the Stage 2 Kaggle TB dataset).</em></p>

## What this project is

I'm learning ML stuff on my own and this was one of my learning projects.
I fine-tuned a YOLO model to look at a chest X-ray and say what it thinks
the X-ray is. That's it basically — classification, one label for the whole
image. It doesn't draw any box around the TB, I tried to keep that clear
because I kept confusing detection and classification myself at first.

My first idea was bigger: classify an X-ray as pneumonia, TB, or normal.
I did actually train that 3-class model once, but I didn't pursue it
further mainly because of limited compute — I was only on free Colab
(T4), so training a bigger/longer 3-class run wasn't really practical
for me. TB was also the class that first model already did best on, so I
narrowed it down and fine-tuned that model again only for TB:
tuberculosis or normal. That second model is `models/tb_classifier.pt`,
and it's the one I mostly test in this repo now.

Two models ended up in `models/`:

- `x_ray_classifier.pt` — first one. Normal / pneumonia / tuberculosis
- `tb_classifier.pt` — second one, TB-focused. Normal / tuberculosis

The training is in Colab, notebook is at
[`notebooks/tuberculosis-yolo-training.ipynb`](notebooks/tuberculosis-yolo-training.ipynb).
This repo is mostly just so I can test the models locally.

Not a medical thing obviously. Just a learning project, results below are
only on these datasets.

## How I trained it

Both stages started from Ultralytics' pretrained `yolo26m-cls.pt`
(the `-cls` one). I ran everything on a Colab T4 — which is also why
stage 2 was only 3 epochs, that was about all I could reasonably do.

Stage 1 was the 3-class dataset from Kaggle
([muhammadrehan00/chest-xray-dataset](https://www.kaggle.com/datasets/muhammadrehan00/chest-xray-dataset)).
That one was already in YOLO format, train/val/test folders and all, so I
didn't have to do much there. About 25.5k images. Overall validation
accuracy came to 77.8%, which sounded meh, but when I looked closer TB was
actually the class it did best on — it found 1008 of the 1064 TB images
(94.7%). Normal was the weak one, it kept calling a lot of normal X-rays
TB. That's what made me try stage 2.

![Stage 1 confusion matrix](assets/confusion_matrix_stage1.png)

![Stage 1 per-class metrics](assets/stage1_per_class_metrics.png)

(these charts I made again from the numbers printed in the notebook, the
original Ultralytics ones are still in my Colab/Drive)

For stage 2 I took that first model (not a fresh one) and fine-tuned it
only on TB vs normal, using
[tawsifurrahman/tuberculosis-tb-chest-xray-dataset](https://www.kaggle.com/datasets/tawsifurrahman/tuberculosis-tb-chest-xray-dataset).
This dataset was NOT in YOLO format, just `Normal/` and `Tuberculosis/`
folders, so I had to shuffle it and split it 80/20 into train/val folders
first. 4200 images total, honestly quite uneven — 3500 normal vs only 700
TB. Training was only 3 epochs at 640px, took about 8 minutes.

Validation accuracy went 99.6 → 99.9 → 99.9. I don't fully trust that
number though, the val set is small and mostly normal images, so it mostly
just means it learned this particular dataset well.

![Stage 2 accuracy per epoch](assets/stage2_training_accuracy.png)

One thing I got stuck on for a bit: there's no `data.yaml` for stage 2 and
it still worked. Turns out for classification YOLO just takes the class
name from the folder name (`train/Tuberculosis/...`), no label files
needed. The `.yaml` stuff is for detection with bounding boxes.

## Testing it locally

`src/tuberculosis_model_yolo/inference.py` loads `tb_classifier.pt` and
runs it over everything in `input_images/`:

```bash
uv sync
uv run python src/tuberculosis_model_yolo/inference.py
```

Basically:

```python
from ultralytics import YOLO

model = YOLO("models/tb_classifier.pt")
result = model.predict("input_images/img2.png")[0]
print(result.names[result.probs.top1], f"{result.probs.top1conf.item():.2%}")
# Tuberculosis 100.00%
```

I tested it on 9 images I had locally (labels are in
[`labelled_images/`](labelled_images/README.md)):

| Image | Actually is | Model said | Confidence | Correct? |
| --- | --- | --- | ---: | --- |
| `img1.jpeg` | Tuberculosis | Tuberculosis | 94.4% | ✅ |
| `img2.png` | Tuberculosis | Tuberculosis | 100.0% | ✅ |
| `img3.jpeg` | Normal | Normal | 96.0% | ✅ |
| `img4.png` | Tuberculosis | Tuberculosis | 100.0% | ✅ |
| `img5.png` | Tuberculosis | Tuberculosis | 100.0% | ✅ |
| `img6.png` | Tuberculosis | Normal | 80.6% | ❌ |
| `img7.jpg` | Normal | Normal | 100.0% | ✅ |
| `img8.jpg` | Normal | Normal | 98.0% | ✅ |
| `img9.jpg` | Normal | Normal | 100.0% | ✅ |

8/9 on these. But I should be honest — `img4` to `img6` are from the same
Kaggle dataset I trained on, same 512x512 style, so that's kind of cheating.
Earlier I tried 3 TB images from Wikimedia that look different (different
cropping, annotations, exposure) and it got all 3 wrong, calling them Normal
with 98-100% confidence. That was a bit of a reality check. I replaced those
in `input_images/` but kept the originals in
[`predictions/wrongly_detected/`](predictions/wrongly_detected) so the
failures don't just disappear. Prediction pics for all the test images are
in [`predictions/`](predictions/README.md) — green banner is correct, red is wrong.

So mainly: it works on images that look like its training data, and falls
apart pretty fast outside that. The confidence % means almost nothing on
images it hasn't seen the style of.

```
Tuberculosis-Model-YOLO/
├── notebooks/      # Colab training notebook
├── models/         # x_ray_classifier.pt (stage 1), tb_classifier.pt (stage 2)
├── input_images/   # img1-img9, the test images
├── labelled_images/ # same images named by their real label
├── predictions/    # prediction pictures, incl. the wrongly detected ones
├── assets/         # charts
└── src/tuberculosis_model_yolo/inference.py
```

## What I'd do different next time

- More TB images, from more than one dataset. 700 TB vs 3500 normal is
  badly balanced and probably why it's biased towards saying "Normal".
  I'd also keep a proper external test set that never touches training.
- Train longer than 3 epochs and actually tune stuff (lr, batch size).
  I kind of rushed stage 2 because the number already looked good, and
  compute was limited anyway.
- One consistent preprocessing pipeline for train and test. I tried a few
  quick fixes (padding, CLAHE) on the web images and they didn't rescue
  them, so preprocessing alone won't fix it, but still.
- Maybe a bigger base model, and revisit the 3-class problem with better
  data if I can get more compute.
- A tiny Streamlit page to upload an X-ray would be nice for testing.
  Haven't done it yet.

## About the AI thing

Since the README/notebook wording probably looks AI-written — it kind of
is. I used AI for two things: (1) writing the code that converted the
stage 2 dataset into train/val folders, because I didn't know how to do
that split/copy thing, and (2) helping write this README and the headings
in the notebook. I checked the numbers against my notebook outputs.

Everything else was me — picking the datasets, deciding to fine-tune a
TB-only model after stage 1, running the training, testing it and finding
the failures above. The labels also just came from the dataset folder
names, nobody labelled anything by hand here.

Still, writing this made me realise I should actually be able to explain
the conversion code ("shuffle, split 80/20, copy into train/<class>/")
instead of just running it. Which I can now, mostly.

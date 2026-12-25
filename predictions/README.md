# Prediction pictures

These pictures were generated locally by running `models/tb_classifier.pt`
on the test images, in the same spirit as the labelled prediction images
Ultralytics saved in the Colab `runs/` folder (`val_batch*_pred.jpg`)
during training. The original Colab `runs/` files themselves live in the
ephemeral Colab session/Drive and are not in this repo.

Each picture has a banner added on top:

- **Green banner** — model prediction matches the actual label.
- **Red banner** — model prediction is wrong.

## Files for the current test set (`../input_images/img1`–`img9`)

`img1_predicted.png` … `img9_predicted.png` — 8 correct, 1 wrong
(`img6`: actual Tuberculosis, predicted Normal 80.6%).

## Wrongly detected pictures (`wrongly_detected/`)

These three different-style web TB pictures were in the test set earlier,
were replaced by same-style dataset TB images, and are restored here
because the model detected all three wrongly. Each has its original file
(`*_original`) and its prediction picture (`*_predicted`):

| File | Actually is | Model said | Source |
| --- | --- | --- | --- |
| `web_tb1_original.jpg` | Tuberculosis (advanced bilateral, arrow annotations) | Normal 98.1% ❌ | Wikimedia Commons, [Tuberculosis-x-ray-1.jpg](https://commons.wikimedia.org/wiki/File:Tuberculosis-x-ray-1.jpg), public domain |
| `web_tb2_original.png` | Tuberculosis (tubercular lesions in both lungs) | Normal 98.2% ❌ | Wikimedia Commons, [PulmonaryTBCXR.png](https://commons.wikimedia.org/wiki/File:PulmonaryTBCXR.png), CC BY-SA 4.0, James Heilman, MD |
| `web_tb3_original.jpg` | Tuberculosis (severe, overexposed film) | Normal 100.0% ❌ | Wikimedia Commons, [Wellcome M0009367](https://commons.wikimedia.org/wiki/File:X-ray_of_chest_showing_tuberculosis_Wellcome_M0009367.jpg), CC BY 4.0, Wellcome |

See the **Limitations** subsection in the main README for what these
failures mean.

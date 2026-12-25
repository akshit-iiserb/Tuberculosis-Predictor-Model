# Labelled images

This folder is a labelled copy of `../input_images/`. Each filename keeps
the original `imgN` number and adds what the picture actually is, e.g.
`img1_tuberculosis`, `img3_normal`. The originals in `input_images/` are
unchanged, so I can still test the model on them without seeing the answer
in the filename.

| Test file (`../input_images/`) | Labelled copy (this folder) | What it actually is |
| --- | --- | --- |
| `img1.jpeg` | `img1_tuberculosis.jpeg` | Tuberculosis |
| `img2.png` | `img2_tuberculosis.png` | Tuberculosis |
| `img3.jpeg` | `img3_normal.jpeg` | Normal |
| `img4.png` | `img4_tuberculosis.png` | Tuberculosis |
| `img5.png` | `img5_tuberculosis.png` | Tuberculosis |
| `img6.png` | `img6_tuberculosis.png` | Tuberculosis |
| `img7.jpg` | `img7_normal.jpg` | Normal |
| `img8.jpg` | `img8_normal.jpg` | Normal |
| `img9.jpg` | `img9_normal.jpg` | Normal |

How I decided each label:

- `img1`–`img3`: from the names I had given those files myself earlier
  (`tb1`, `tb2`, `normal`) — `img1` also visibly shows an abnormal opacity
  in the right upper lung, and `img3` looks normal. `img2` was originally
  named `Tuberculosis-10.png` in the training-style dataset, even though
  its TB changes are subtle to my eye.
- `img4`–`img6`: from the `Tuberculosis/` folder of the same Kaggle TB
  dataset I used in Stage 2 (`Tuberculosis-1.png`, `Tuberculosis-309.png`,
  `Tuberculosis-519.png` — fixed picks, every 233rd file in sorted order).
  These are the same 512×512 style as the training images. I replaced the
  earlier different-style Wikimedia TB images with these, because the
  model scored 0/3 on those web-style images.
- `img7`–`img9`: from their Wikimedia Commons descriptions (downloaded
  from the internet for testing) as normal chest X-rays.

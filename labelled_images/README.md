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
| `img4.jpg` | `img4_tuberculosis.jpg` | Tuberculosis |
| `img5.png` | `img5_tuberculosis.png` | Tuberculosis |
| `img6.jpg` | `img6_tuberculosis.jpg` | Tuberculosis |
| `img7.jpg` | `img7_normal.jpg` | Normal |
| `img8.jpg` | `img8_normal.jpg` | Normal |
| `img9.jpg` | `img9_normal.jpg` | Normal |

How I decided each label:

- `img1`–`img3`: from the names I had given those files myself earlier
  (`tb1`, `tb2`, `normal`) — `img1` also visibly shows an abnormal opacity
  in the right upper lung, and `img3` looks normal. `img2` was originally
  named `Tuberculosis-10.png` in the training-style dataset, even though
  its TB changes are subtle to my eye.
- `img4`–`img9`: from their Wikimedia Commons descriptions (downloaded
  from the internet for testing): `img4`, `img5`, `img6` are described as
  tuberculosis chest X-rays, and `img7`, `img8`, `img9` as normal chest
  X-rays.

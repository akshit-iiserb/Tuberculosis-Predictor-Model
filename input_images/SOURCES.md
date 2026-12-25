# Test image sources

These extra images were downloaded from Wikimedia Commons for testing the
models. The "expected" label is what the Commons file description says —
it is **not** a prediction. Copies here are resized to about 1280px wide.

| File | Expected (per source description) | Source page | License / author |
| --- | --- | --- | --- |
| `expected_tuberculosis_wikimedia_1.jpg` | Tuberculosis (advanced bilateral, with annotation arrows) | [Tuberculosis-x-ray-1.jpg](https://commons.wikimedia.org/wiki/File:Tuberculosis-x-ray-1.jpg) | Public domain / unknown author |
| `expected_tuberculosis_wikimedia_2.png` | Tuberculosis (tubercular lesions) | [PulmonaryTBCXR.png](https://commons.wikimedia.org/wiki/File:PulmonaryTBCXR.png) | CC BY-SA 4.0 / James Heilman, MD |
| `expected_tuberculosis_wellcome.jpg` | Tuberculosis | [X-ray of chest showing tuberculosis Wellcome M0009367.jpg](https://commons.wikimedia.org/wiki/File:X-ray_of_chest_showing_tuberculosis_Wellcome_M0009367.jpg) | CC BY 4.0 / Wellcome |
| `expected_normal_wikimedia_1.jpg` | Normal (PA chest radiograph, 21-year-old) | [Normal posteroanterior (PA) chest radiograph (X-ray).jpg](https://commons.wikimedia.org/wiki/File:Normal_posteroanterior_(PA)_chest_radiograph_(X-ray).jpg) | CC0 / Mikael Häggström |
| `expected_normal_wikimedia_2.jpg` | Normal (healthy 30-year-old man) | [Chest X-ray 2346.jpg](https://commons.wikimedia.org/wiki/File:Chest_X-ray_2346.jpg) | CC0 / Doctoroftcm |
| `expected_normal_wikimedia_3.jpg` | Normal (plain film chest X-ray) | [Chest x-ray plain film normal.jpg](https://commons.wikimedia.org/wiki/File:Chest_x-ray_plain_film_normal.jpg) | CC BY-SA 4.0 / Ptrump16 |

## What my model predicted on these (when I added them)

Tested with `models/tb_classifier.pt`:

- All 3 expected-normal images → **Normal** (98–100%) ✅
- All 3 expected-tuberculosis images → **Normal** (98–100%) ❌

This is an honest, useful result for me as a learner: the 99.9% validation
accuracy in the notebook was on the *same dataset style* it trained on.
These web images look different (photos/scans of films, annotations,
different exposure and cropping), and the model fails on them. It does
**not** mean these files are mislabeled — the TB findings are visible and
described by the sources above. Fixing this would need training data that
looks more like real-world X-rays, which is beyond this learning project.

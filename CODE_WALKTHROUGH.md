# Code walkthrough

For the discussion. Read it with the code open.

## What happens when you press "Check this leaf"

1. Gradio passes the photo to `diagnose()` in `app.py` as an RGB array.
2. `Predictor.__call__` in `plantpr/model.py` resizes it to 224 x 224 and normalises it (`to_tensor`).
3. The network runs on the photo and on its mirror image.
4. Each score vector is divided by the temperature and passed through softmax. The two results are averaged.
5. If the top probability is below the threshold, the app says "Not sure".
6. `grad_cam` colours the areas that raised the score of the predicted class.

## The files, in the order to read them

**`plantpr/labels.py`**: the 15 class names. `PLANTDOC` maps PlantDoc's folder names to our class numbers.

**`scripts/prepare_data.py`**: builds the split.
- `leaf-map.json` says which photos show the same leaf. All photos of one leaf go to one split.
- `dhash` makes a 256-bit fingerprint of each photo. A field training photo within 20 bits of a test photo is removed.
- An `assert` stops the script if a leaf ends up in two splits.

**`plantpr/data.py`**: `augment` changes training photos at random. `balanced_sampler` draws classes evenly and controls the share of field photos.

**`plantpr/model.py`**:
- `build` loads MobileNetV3 with ImageNet weights and swaps the last layer for one with 15 outputs.
- `fit` is the training loop. It keeps the weights from the epoch with the best validation score.
- `fit_temperature` finds one number that rescales the confidence.

**`plantpr/classical.py`**: the course techniques. No training.

## Likely questions

**Why transfer learning?** We have about 11,000 training photos. A network that already knows edges, textures and shapes from ImageNet needs far less data. The small CNN trained from scratch shows the difference in the results table.

**Why MobileNetV3?** It runs on a laptop without a GPU, which a live demo needs. A larger network may score higher but would be slower.

**Why split by leaf?** PlantVillage has several photos of the same leaf. With a random split, the test set would contain leaves the model has already seen.

**Why is field accuracy lower?** Field photos have other leaves, hands, soil and strong light. We have only 840 for training, and some PlantDoc photos are slides or stock images with several pictures in one.

**What is macro-F1?** F1 combines precision (how many of the predicted cases are right) and recall (how many of the real cases are found). Macro means every class counts the same, however many photos it has.

**What is temperature scaling?** Dividing the scores by one number before softmax. It changes how confident the model sounds. It does not change which class wins. In our case it helped only a little on field photos: the calibration error went from 0.160 to 0.155.

**How was the 50% threshold chosen?** We looked for a threshold where the answers would be 70% correct on field validation photos. None reached that, so we kept 50%. On the field test set, 46 of the 65 answered photos were right (71%).

**What does Grad-CAM show?** The areas that raised the score of the predicted class. It does not prove that the model reasoned correctly.

**What is the time series here?** Greenness read point by point around a ring inside the leaf: 512 values in order. The template is a dip: fall, low section, recovery. We slide it along the series and compute normalised cross-correlation. The series runs over position, not clock time, but the matching method is the same.

**Why greenness and not brightness?** Veins are dark in brightness, so the first version marked veins on healthy leaves. In the a* channel, veins stay green and lesions do not.

**How does SIFT matching decide?** It finds keypoints in both images, keeps matches that pass Lowe's ratio test, then uses RANSAC to find one rotation, scale and shift that explains them. With 12 or more agreeing points we call it the same photo.

**Can SIFT recognise the same leaf in a new photo?** No. We tested 60 real pairs and it accepted only 2. A new angle, new light and a bent leaf change the fine detail that SIFT compares.

**What if someone uploads a leaf from another crop?** The model has no "other" class. On 21 apple and grape photos it said "not sure" for only 10. This is a known weakness.

**What did the LLM do?** It wrote most of the code. We chose the problem and set the requirements. See `AI_USAGE_LOG.md`.

## Try these changes before the discussion

Changing something small is the quickest way to understand it. Add what you try to the AI usage log.

- In `app.py`, change `k=5` in `bars_html` to show three classes.
- In `find_spots`, lower `threshold` to 0.5 and see what gets circled on a healthy leaf.
- Pass `heatmap=False` to `Predictor` and time the difference.

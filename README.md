[README.md](https://github.com/user-attachments/files/37055473/README.md)
# Leaf Check: plant disease detector

Upload a photo of a tomato, potato or bell pepper leaf and get the most likely disease, a confidence score and a heatmap of where the model looked. Pattern Recognition final project, Princess Sumaya University for Technology.

| Model | Lab accuracy | Lab macro-F1 | Field accuracy | Field macro-F1 |
|---|---|---|---|---|
| Hand-made features + SVM | 93.8% | 0.936 | 17.6% | 0.148 |
| Small CNN from scratch, lab only | 85.2% | 0.811 | 19.6% | 0.168 |
| MobileNetV3, lab only | 98.4% | 0.984 | 29.4% | 0.220 |
| MobileNetV3, lab + field (final) | 97.3% | 0.975 | 52.9% | 0.523 |

*Lab* = 3,389 PlantVillage test photos, from leaves never seen in training. *Field* = 102 PlantDoc photos, mostly outdoors.

The app also averages each photo with its mirror image. That gives 56 of 102 field photos right, and the true answer is in its top three for 89 of 102 (`results/app_metrics.json`).

## Run the app

Python 3.10 or newer. The trained model is included, so no dataset or GPU is needed.

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
source .venv/bin/activate       # macOS or Linux
pip install -r requirements.txt
python app.py
```

Open http://127.0.0.1:7860. `python app.py --share` creates a temporary public link, so you can demo from a phone.

`examples/` holds test photos the model has never seen. `examples/README.md` gives the correct answer for each.

## Files

| Path | What it is |
|---|---|
| `app.py` | Web interface (Gradio) |
| `notebooks/plant_disease_training.ipynb` | Training and evaluation, with all outputs |
| `models/plant_model.pt` | Trained weights, temperature and threshold |
| `models/imagenet_large.pt` | ImageNet starting weights, needed only for retraining |
| `plantpr/model.py` | Networks, training loop, Grad-CAM, `Predictor` |
| `plantpr/data.py` | Dataset, augmentation, balanced sampling |
| `plantpr/classical.py` | Edges, template matching, SIFT, 1-D series matching |
| `scripts/prepare_data.py` | Builds the leaf-grouped split |
| `results/` | Metrics, per-photo predictions, figures, app screenshots |
| `scripts/evaluate_app.py` | Extra checks on the finished app |
| `tests/` | Automated checks: `python -m pytest tests` (needs `pip install pytest`) |
| `docs/AI_USAGE_LOG.md` | Prompts, bugs and fixes |
| `docs/CODE_WALKTHROUGH.md` | How the code works, with likely discussion questions |

## Retrain from scratch

```bash
git clone --depth 1 https://github.com/spMohanty/PlantVillage-Dataset
git clone --depth 1 https://github.com/pratikkayal/PlantDoc-Dataset
python scripts/prepare_data.py --plantvillage PlantVillage-Dataset --plantdoc PlantDoc-Dataset
jupyter notebook notebooks/plant_disease_training.ipynb
```

The PlantVillage download is large. Preparation needs about 4 GB of free memory and writes a 2.7 GB cache. Training took 71 minutes on two CPU cores.

## Limits

This is a course project, not a diagnostic tool. Accuracy on outdoor photos is much lower than on lab photos, and the model knows only three crops.

## Sources and licences

- PlantVillage: Hughes and Salathe (2015); Mohanty, Hughes and Salathe (2016).
- PlantDoc: Singh et al. (2020), CC BY 4.0. Some photos in `examples/` and `results/` come from this set.
- MobileNetV3 code and ImageNet weights: [d-li14/mobilenetv3.pytorch](https://github.com/d-li14/mobilenetv3.pytorch), MIT licence.

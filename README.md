# Demo photos

All ten are test photos. The model never saw them in training. Photos 08 to 10 are here on purpose, to show how it fails.

| File | Source | True label | App's answer | Confidence | Result |
|---|---|---|---|---|---|
| photo_01.jpg | lab | Tomato: Late blight | Tomato: Late blight | 91% | Correct |
| photo_02.jpg | lab | Potato: Early blight | Potato: Early blight | 82% | Correct |
| photo_03.jpg | field | Tomato: Late blight | Tomato: Late blight | 97% | Correct |
| photo_04.jpg | field | Tomato: Septoria leaf spot | Tomato: Septoria leaf spot | 86% | Correct |
| photo_05.jpg | field | Tomato: Yellow leaf curl virus | Tomato: Yellow leaf curl virus | 93% | Correct |
| photo_06.jpg | field | Bell pepper: Healthy | Bell pepper: Healthy | 73% | Correct |
| photo_07.jpg | field | Tomato: Mosaic virus | Tomato: Mosaic virus | 78% | Correct |
| photo_08.jpg | field | Tomato: Bacterial spot | Tomato: Septoria leaf spot | 87% | Wrong |
| photo_09.jpg | field | Potato: Late blight | Tomato: Late blight | 78% | Wrong |
| photo_10.jpg | field | Tomato: Mosaic virus | Not sure (best guess Tomato: Late blight) | 35% | Held back |

Field photos: PlantDoc (Singh et al., 2020), CC BY 4.0, resized. Lab photos: PlantVillage.

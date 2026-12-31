# AI usage log

**Tool:** Claude Opus 5.6 (Anthropic), used as a coding agent with a shell and a browser.
**Dates:** 24 and 30 December 2026.
**Scope:** web interface, training code, classical modules, tests, report and slides. AI use for the whole project was allowed by the instructor.

## 1. Prompts we gave

These are our prompts, with the long pasted brief shortened. Spelling is unchanged.

| # | Prompt | Result |
|---|---|---|
| 1 | *(full project brief, syllabus rubric and weekly topic list pasted)* "...with that said give me the top 5, ideas for now that fit the project, then ill tell you which one and then you build it for me with giving me all the deliveriables ready to downlad, this was our course content this semester btw if its at all relevent" | Five ideas ranked by fit with the brief, course topics and data access |
| 2 | "we want the number 5 idea , do it for me" | This repository |

## 2. Interface requirements the agent worked from

Drawn from the brief and the rubric before any interface code was written:

- Gradio app that takes an upload, webcam shot or pasted image.
- Shows the prediction, a confidence score and the runner-up classes.
- Says "not sure" below a threshold chosen on validation data.
- Shows where the network looked (Grad-CAM).
- Separate tabs for the course techniques: edges, 2-D template matching, 1-D series matching, SIFT.
- A results tab that states the field accuracy next to the lab accuracy.

## 3. Bugs and how they were resolved

| # | Stage | Symptom | Cause | Fix |
|---|---|---|---|---|
| 1 | Data | `prepare_data.py` ended with `Killed` | 17,000 images were held in memory twice | Free the list and write to a memory-mapped `.npy` image by image |
| 2 | Model | `UnpicklingError: Cannot use weights_only=True with a checkpoint that is not in the zipfile format` | The ImageNet weights use a pre-2020 file format | Listed the types inside the file (tensors only), then re-saved it in the current format |
| 3 | Classical | 13 "spots" and 36 series matches on a healthy leaf | Matching on brightness picked up veins, and shadows leaked into the mask | Match on greenness (255 - a*), segment on b*, require a minimum depth |
| 4 | Interface | "Not sure" with a large disease name directly below | `gr.Label` always prints the top class as a headline | Own HTML bars without a headline |
| 5 | Interface | Captions such as "2-D template matching (..." cut off | `gr.Gallery` shortens captions | Four labelled `gr.Image` components and one summary sentence |
| 6 | Interface | "Ring scan" label covered the chart title | `gr.Plot` draws its label over the figure | `show_label=False` |
| 7 | Interface | `AttributeError: 'str' object has no attribute 'name'` at launch | Gradio 6 compares theme fonts as objects, but plain strings were passed | Wrap each name in `gr.themes.Font(...)` |
| 8 | Classical | A "Same leaf?" tab scored 60 of 60, but only on copies edited in software | On real pairs (two photos of one leaf) SIFT accepted 2 of 60. New settings tuned on training pairs did not fix it | Renamed the tab "Same photo?", limited its claim to copies of one photo, and reported the result |

Screenshots from before fixes 4 to 6 are in `docs/ui_iterations/`.

Bugs 3 and 8 raised no error. Bug 3 was found by looking at the output on a leaf that should have had no matches. Bug 8 was found by testing on harder, real data.

## 4. Input checks in the browser

Sideways phone photo (EXIF rotation), transparent PNG, greyscale image, 40 x 30 pixel image: all returned an answer. Pressing the button with no photo shows "Add a leaf photo first."

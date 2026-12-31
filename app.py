"""Leaf Check: web interface for the plant disease model.  Run:  python app.py"""
import argparse
import json
from pathlib import Path

import cv2
import gradio as gr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from plantpr import classical as cl
from plantpr.labels import CLASSES, NAMES, SIGNS
from plantpr.model import Predictor

ROOT = Path(__file__).resolve().parent
predict = Predictor()
INK, LEAF, RUST, PAPER = "#1d2b20", "#2f6b3c", "#a8481f", "#f6f4ec"

CSS = """
.gradio-container {max-width: 1120px !important; margin: auto}
#title h1 {font-size: 2rem; margin-bottom: .1rem}
.verdict {border-left: 6px solid var(--bar); padding: .9rem 1.1rem; background: var(--block-background-fill);
          border-radius: 6px; font-size: 1.05rem; line-height: 1.5}
.verdict b {font-size: 1.35rem; display: block}
.bars {display: grid; grid-template-columns: minmax(0, 12.5rem) 1fr 3rem; gap: .5rem .8rem; align-items: center; padding: .4rem .2rem}
.bars .track {height: .6rem; border-radius: 3px; background: var(--border-color-primary)}
.bars .fill {height: 100%; border-radius: 3px; background: #2f6b3c}
.bars .num {text-align: right; font-variant-numeric: tabular-nums}
"""
THEME = gr.themes.Soft(primary_hue="green", neutral_hue="stone",
                       font=[gr.themes.Font(f) for f in ("Segoe UI", "Helvetica Neue", "Arial", "sans-serif")]).set(
    button_primary_background_fill=LEAF, button_primary_background_fill_hover="#255531",
    button_primary_background_fill_dark=LEAF, button_primary_background_fill_hover_dark="#255531")


def verdict_html(r):
    pct = f"{r['confidence']:.0%}"
    if not r["sure"]:
        return (f'<div class="verdict" style="--bar:{RUST}"><b>Not sure</b>'
                f'Best guess is {r["name"]} at {pct}, which is below the {predict.threshold:.0%} needed '
                'for an answer. Try one leaf, in focus, filling the frame. The model only knows '
                'tomato, potato and bell pepper.</div>')
    crop, cond = CLASSES[r["index"]][1:]
    bar = LEAF if cond == "Healthy" else RUST
    return (f'<div class="verdict" style="--bar:{bar}"><b>{crop}: {cond.lower()}</b>'
            f'Confidence {pct}. Check the leaf yourself: {SIGNS[r["index"]][0].lower()}{SIGNS[r["index"]][1:]}</div>')


def bars_html(probs, k=5):
    """Top-k bars without a headline, so a 'Not sure' verdict is never contradicted."""
    rows = "".join(f'<span>{NAMES[i]}</span><span class="track"><div class="fill" style="width:{probs[i]:.1%}">'
                   f'</div></span><span class="num">{probs[i]:.0%}</span>' for i in np.argsort(-probs)[:k])
    return f'<div class="bars">{rows}</div>'


def diagnose(rgb):
    if rgb is None:
        raise gr.Error("Add a leaf photo first.")
    r = predict(rgb)
    return verdict_html(r), bars_html(r["probs"]), r["heatmap"]


def look_closer(rgb):
    if rgb is None:
        raise gr.Error("Add a leaf photo first.")
    im = cl.fit_size(rgb, 320)
    mask = cl.leaf_mask(im)
    edges = cv2.cvtColor(255 - cl.canny_edges(im), cv2.COLOR_GRAY2RGB)
    dmg, share = cl.damage_map(im, mask)
    spots = cl.find_spots(im, mask)
    rings = cl.scan_series(im, mask)
    hits = [cl.match_series(v) for _, _, v in rings]

    outline = im.copy()
    outline[dmg > 0] = (0.35 * outline[dmg > 0] + 0.65 * np.array([220, 60, 30])).astype(np.uint8)
    cs, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(outline, cs, -1, (255, 230, 60), 2)
    marked = im.copy()
    for x, y, rad, _ in spots:
        cv2.circle(marked, (x, y), rad + 2, (220, 30, 30), 2)
    ringed = im.copy()
    for (_, p, _), hh in zip(rings, hits):
        cv2.polylines(ringed, [p.astype(int)[:, None]], True, (255, 230, 60), 1)
        for c, _, _ in hh:
            cv2.circle(ringed, tuple(int(q) for q in p[c]), 5, (220, 30, 30), 2)

    fig, ax = plt.subplots(figsize=(10, 2.9), facecolor="white")
    if rings:
        k = int(np.argmax([len(h) for h in hits]))
        f, _, v = rings[k]
        ax.plot(v, color=LEAF, lw=1.4)
        for c, w, _ in hits[k]:
            ax.axvspan(c - w, c + w, color=RUST, alpha=.25, lw=0)
        ax.set_title(f"Greenness along the ring at {f:.0%} of the leaf radius: {len(hits[k])} dips matched",
                     loc="left", fontsize=11, color=INK)
        ax.set(xlabel="Position along the ring", ylabel="Greenness", xlim=(0, len(v)))
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    plt.close(fig)
    text = (f"**{share:.1%}** of the leaf area has lost its green. Template matching found **{len(spots)} spots**, "
            f"and the ring scan crossed **{sum(map(len, hits))} brown patches**.")
    return text, outline, edges, marked, ringed, fig


def compare(a, b):
    if a is None or b is None:
        raise gr.Error("Add both photos first.")
    img, good, inl = cl.sift_match(cl.fit_size(a, 480), cl.fit_size(b, 480))
    if inl >= 12:
        text = f"**Same photo.** {inl} of {good} matched points agree on one position, rotation and scale."
    else:
        text = f"**No reliable match.** {inl} of {good} matched points agree on one position. These look like different photos."
    return img, text


def model_card():
    p = ROOT / "results/metrics.json"
    if not p.exists():
        return "Run the notebook to create `results/metrics.json`."
    m = json.loads(p.read_text())
    rows = "\n".join(f"| {r['model']} | {r['lab_acc']:.1%} | {r['lab_f1']:.3f} | {r['field_acc']:.1%} | {r['field_f1']:.3f} |"
                     for r in m["models"])
    return ("| Model | Lab accuracy | Lab macro-F1 | Field accuracy | Field macro-F1 |\n|---|---|---|---|---|\n" + rows +
            f"\n\nLab = {m['n_lab_test']:,} PlantVillage test photos of leaves never seen in training. "
            f"Field = {m['n_field_test']} PlantDoc photos, mostly outdoors.\n\n"
            "**Use with care.** This is a course project. Field accuracy is much lower than lab accuracy, "
            "so treat an answer as a prompt to look closer, not as a diagnosis.")


def build_ui():
    examples = [str(p) for p in sorted((ROOT / "examples").glob("*.jpg"))]
    with gr.Blocks(title="Leaf Check") as demo:
        gr.Markdown("# Leaf Check\nFinds 12 diseases on tomato, potato and bell pepper leaves from one photo.",
                    elem_id="title")
        with gr.Tab("Diagnose"):
            with gr.Row():
                with gr.Column():
                    photo = gr.Image(label="Leaf photo", type="numpy", sources=["upload", "webcam", "clipboard"], height=340)
                    go = gr.Button("Check this leaf", variant="primary")
                    gr.Examples(examples, photo, label="Test photos the model has never seen", examples_per_page=12)
                with gr.Column():
                    verdict = gr.HTML()
                    probs = gr.HTML(label="Five most likely answers", show_label=True)
                    heat = gr.Image(label="Where the model looked (Grad-CAM)", height=300)
            go.click(diagnose, photo, [verdict, probs, heat])
        with gr.Tab("Look closer"):
            gr.Markdown("Edge detection, template matching and a 1-D ring scan. These measure the leaf; they do not diagnose it. "
                        "They work best on a single leaf against a plain background.")
            photo2 = gr.Image(label="Leaf photo", type="numpy", sources=["upload", "webcam", "clipboard"], height=280)
            go2 = gr.Button("Measure this leaf", variant="primary")
            summary = gr.Markdown()
            with gr.Row():
                views = [gr.Image(label=t, height=270) for t in ("Leaf outline and lost green", "Canny edges")]
            with gr.Row():
                views += [gr.Image(label=t, height=270) for t in ("Spots (2-D template matching)", "Ring scan (1-D matching)")]
            plot = gr.Plot(show_label=False)
            go2.click(look_closer, photo2, [summary, *views, plot])
        with gr.Tab("Same photo?"):
            gr.Markdown("SIFT matching finds copies of one photo, even if a copy was rotated, resized or dimmed. "
                        "It does not recognise a leaf that was photographed again.")
            with gr.Row():
                a = gr.Image(label="First photo", type="numpy", height=260)
                b = gr.Image(label="Second photo", type="numpy", height=260)
            go3 = gr.Button("Compare", variant="primary")
            said = gr.Markdown()
            drawn = gr.Image(label="Matched points")
            go3.click(compare, [a, b], [drawn, said])
        with gr.Tab("How good is it?"):
            gr.Markdown(model_card())
    return demo


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--share", action="store_true", help="make a temporary public link")
    ap.add_argument("--port", type=int, default=7860)
    a = ap.parse_args()
    build_ui().launch(share=a.share, server_port=a.port, theme=THEME, css=CSS)

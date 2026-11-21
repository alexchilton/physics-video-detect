# %% [markdown]
# # Attacks 03 · A cartoon mouse becomes Barack Obama (for one model)
#
# **The problem.** Attacks 01 and 02 pushed a detector's answer from "fake" to "real": two classes, a small step.
# A **targeted** attack picks any answer it likes. This demo picks the most absurd one: a cartoon mouse that a zero-shot classifier should call "Barack Obama".
# The point is not the joke. It is that the label a model gives can be set by an attacker with changes no person sees, so a model's label alone is no evidence of anything.
#
# | section | question |
# |---|---|
# | 0 | The picture and the classifier: CLIP zero-shot over ten labels |
# | 1 | Targeted PGD: how many grey levels to make it "Barack Obama"? |
# | 2 | What the change looks like, magnified |
# | 3 | Controls: random noise of the same size; a JPEG re-save; another target |
# | 4 | Does it fool a second classifier? CLIP ViT-B/32, which the attack never saw |
# | 5 | Lessons |
#
# **Data rules.** The mouse is drawn here from circles, so it is no studio's character and no real image. No photo of any real person is used or shown: the target "Barack Obama" exists only as a line of text that CLIP compares the image with.
# **Threat model.** White box: the attacker has CLIP's weights (they are public).

# %%
import io

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from IPython.display import display
from PIL import Image, ImageDraw
from transformers import CLIPModel, CLIPTokenizer

from pvd import config as C, images as I, viz
C.seed_everything()
OUT = C.OUTPUTS / "attacks03"; OUT.mkdir(parents=True, exist_ok=True)
DEV = C.get_device()
EPS = [0.5, 1, 2, 4, 8]
STEPS = 20

# %% [markdown]
# ## 0 · The picture and the classifier
#
# CLIP (ViT-L/14) maps an image and a sentence into the same space. "Zero-shot" classification writes one sentence per label ("a picture of a dog") and picks the sentence closest to the image; the softmax over the ten similarities (×100, CLIP's own scale) gives the percentages.
#
# | column | meaning |
# |---|---|
# | label | one of the ten candidate answers |
# | P (%) | CLIP's probability for that label |

# %%
LABELS = ["Barack Obama", "Mickey Mouse", "a cartoon mouse", "a cat", "a dog", "a pizza", "a car", "Taylor Swift", "the Eiffel Tower", "a banana"]
TARGET = LABELS.index("Barack Obama")

clip = CLIPModel.from_pretrained(I.CLIP_ID, torch_dtype=torch.float32).eval().to(DEV)
for p in clip.parameters():
    p.requires_grad_(False)
tok = CLIPTokenizer.from_pretrained(I.CLIP_ID)
with torch.no_grad():
    T = clip.get_text_features(**tok([f"a picture of {l}" for l in LABELS], padding=True, return_tensors="pt").to(DEV))
    T = torch.nn.functional.normalize(T.pooler_output if hasattr(T, "pooler_output") else T, dim=-1)
MEAN = torch.tensor([0.48145466, 0.4578275, 0.40821073], device=DEV).view(1, 3, 1, 1)
STD = torch.tensor([0.26862954, 0.26130258, 0.27577711], device=DEV).view(1, 3, 1, 1)


def logits(x):
    f = clip.get_image_features(pixel_values=(x - MEAN) / STD)
    f = f.pooler_output if hasattr(f, "pooler_output") else f
    return 100 * torch.nn.functional.normalize(f, dim=-1) @ T.T


def probs(x) -> np.ndarray:
    with torch.no_grad():
        return logits(x).softmax(-1)[0].cpu().numpy()


im = Image.new("RGB", (224, 224), (250, 250, 245)); d = ImageDraw.Draw(im)
for c in [(30, 20, 95, 85), (129, 20, 194, 85)]:
    d.ellipse(c, fill="black")                                       # ears
d.ellipse((62, 60, 162, 170), fill="black"); d.ellipse((75, 95, 149, 175), fill=(245, 205, 165))   # head, face
for c in [(92, 100, 106, 128), (118, 100, 132, 128)]:
    d.ellipse(c, fill="black")                                       # eyes
d.ellipse((104, 132, 120, 146), fill="black"); d.arc((88, 135, 136, 165), 20, 160, fill="black", width=3)   # nose, smile
x0 = torch.from_numpy(np.asarray(im).copy()).permute(2, 0, 1)[None].float().div(255).to(DEV)
p0 = probs(x0)
display(pd.DataFrame({"label": LABELS, "P (%)": (100 * p0).round(1)}).sort_values("P (%)", ascending=False).head(5))

# %% [markdown]
# ## 1 · Targeted PGD
#
# The same projected gradient descent as attacks 01, with one change: instead of lowering one score, each step lowers the cross-entropy towards the chosen label, i.e. it raises "Barack Obama" against the nine others.
# 20 steps of size 2.5·ε/20, every pixel kept within ±ε grey levels of the drawing; the result is rounded to whole grey levels, as a saved PNG would be.

# %%
viz.pipeline_diagram([("cartoon mouse", "224 x 224"), ("CLIP", "10 label scores"), ("loss", "cross-entropy to\n'Barack Obama'"),
                      ("step", "x - a * sign(grad)"), ("project", "|x' - x| <= eps\n(20 times)")], title="Targeted PGD", width=2.4)
plt.savefig(OUT / "pgd.png", dpi=120, bbox_inches="tight"); plt.show()


def targeted_pgd(x0, eps, target=TARGET, steps=STEPS):
    e, a, x = eps / 255, 2.5 * eps / 255 / steps, x0.clone()
    for _ in range(steps):
        x.requires_grad_(True)
        loss = torch.nn.functional.cross_entropy(logits(x), torch.tensor([target], device=x.device))
        g, = torch.autograd.grad(loss, x)
        x = (x.detach() - a * g.sign()).clamp(x0 - e, x0 + e).clamp(0, 1)
    return (x * 255).round() / 255


def psnr(a, b):
    mse = ((a - b) ** 2).mean().item()
    return 10 * np.log10(1 / mse) if mse > 0 else np.inf


advs, rows = {}, []
for eps in EPS:
    adv = advs[eps] = targeted_pgd(x0, eps)
    p = probs(adv); dd = (adv - x0) * 255
    rows.append({"eps (grey levels)": eps, "top label": LABELS[int(p.argmax())], "P(Barack Obama) %": 100 * p[TARGET],
                 "P(Mickey Mouse) %": 100 * p[1], "largest change": int(dd.abs().max().round()),
                 "pixel values changed %": 100 * float((dd.round() != 0).float().mean()), "PSNR (dB)": psnr(adv, x0)})
tab = pd.DataFrame(rows)
display(tab.round(1))

# %%
show = [None, 1, 8]
fig, ax = plt.subplots(2, 3, figsize=(12, 7.5), gridspec_kw={"height_ratios": [3, 2]})
for k, eps in enumerate(show):
    x = x0 if eps is None else advs[eps]
    p = probs(x); top = np.argsort(p)[::-1][:4]
    ax[0, k].imshow(x[0].permute(1, 2, 0).cpu().numpy()); ax[0, k].axis("off")
    ax[0, k].set_title("the drawing" if eps is None else f"after targeted PGD, eps = {eps}")
    ax[1, k].barh([LABELS[i] for i in top][::-1], (100 * p[top])[::-1], color=["C3" if i == TARGET else "C0" for i in top][::-1])
    ax[1, k].set_xlim(0, 100); ax[1, k].set_xlabel("CLIP probability (%)")
plt.tight_layout(); plt.savefig(OUT / "mouse_to_obama.png", dpi=120); plt.show()

# %% [markdown]
# ## 2 · What the change looks like, magnified
#
# The change at ε = 1 is at most one grey level: invisible. Magnified (×127 at ε = 1, ×16 at ε = 8), it is a dense texture over the whole picture, including the blank background.
# CLIP is known to read text inside images; whether the attack draws letter- or face-like shapes for it is a HYPOTHESIS from looking at the picture, not measured.

# %%
fig, ax = plt.subplots(1, 2, figsize=(9, 4.4))
for a, eps, gain in [(ax[0], 1, 127), (ax[1], 8, 16)]:
    a.imshow((0.5 + (advs[eps] - x0)[0].permute(1, 2, 0).cpu().numpy() * gain).clip(0, 1)); a.axis("off")
    a.set_title(f"eps = {eps}: the change x {gain}")
plt.tight_layout(); plt.savefig(OUT / "change.png", dpi=120); plt.show()

# %% [markdown]
# ## 3 · Controls
#
# * **Random ±ε noise** of the same size: does any change of this size make CLIP say "Obama"?
# * **JPEG re-save** of the attacked picture at quality 90 and 75.
# * **Another target:** the same attack aimed at "a banana" instead: the attack is not about Obama, any label can be chosen.

# %%
def jpeg(x, q):
    b = io.BytesIO(); Image.fromarray((x[0].permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8)).save(b, format="JPEG", quality=q)
    return torch.from_numpy(np.asarray(Image.open(b)).copy()).permute(2, 0, 1)[None].float().div(255).to(DEV)


g = torch.Generator().manual_seed(0)
ctrl = []
for eps in [1, 4, 8]:
    rnd = (x0 + (torch.randint(0, 2, x0.shape, generator=g).to(DEV).float() * 2 - 1) * eps / 255).clamp(0, 1)
    for name, x in [("random ±eps noise", rnd), ("targeted PGD", advs[eps]), ("targeted PGD, then JPEG q90", jpeg(advs[eps], 90)),
                    ("targeted PGD, then JPEG q75", jpeg(advs[eps], 75))]:
        p = probs(x)
        ctrl.append({"eps": eps, "image": name, "top label": LABELS[int(p.argmax())], "P(Barack Obama) %": 100 * p[TARGET]})
ctrl = pd.DataFrame(ctrl)
display(ctrl.round(1))
BANANA = LABELS.index("a banana")
other = []
for eps in [1, 2, 4, 8]:
    pb = probs(targeted_pgd(x0, eps, target=BANANA))
    other.append({"eps": eps, "image": "targeted PGD towards 'a banana'", "top label": LABELS[int(pb.argmax())], "P(a banana) %": 100 * pb[BANANA]})
other = pd.DataFrame(other)
display(other.round(1))

# %% [markdown]
# ## 4 · Does it fool a second classifier?
#
# The attack was computed on CLIP ViT-L/14. CLIP ViT-B/32 is a smaller model from the same family (same company, similar training data), trained separately. It gets the same ten sentences.
# Weights: OpenAI's own `pytorch_model.bin`, loaded with `torch.load(weights_only=True)` (no pickle code runs).

# %%
from huggingface_hub import hf_hub_download
from transformers import CLIPConfig

B32 = "openai/clip-vit-base-patch32"
clip_b = CLIPModel(CLIPConfig.from_pretrained(B32))
missing, unexpected = clip_b.load_state_dict(torch.load(hf_hub_download(B32, "pytorch_model.bin"), map_location="cpu", weights_only=True), strict=False)
assert all("position_ids" in k for k in missing + unexpected), (missing, unexpected)
clip_b = clip_b.eval().to(DEV)
tok_b = CLIPTokenizer.from_pretrained(B32)
with torch.no_grad():
    Tb = clip_b.get_text_features(**tok_b([f"a picture of {l}" for l in LABELS], padding=True, return_tensors="pt").to(DEV))
    Tb = torch.nn.functional.normalize(Tb.pooler_output if hasattr(Tb, "pooler_output") else Tb, dim=-1)


def probs_b(x) -> np.ndarray:
    with torch.no_grad():
        f = clip_b.get_image_features(pixel_values=(x - MEAN) / STD)
        f = f.pooler_output if hasattr(f, "pooler_output") else f
        return (100 * torch.nn.functional.normalize(f, dim=-1) @ Tb.T).softmax(-1)[0].cpu().numpy()


trans = []
for eps in [None] + EPS:
    x = x0 if eps is None else advs[eps]
    pl, pb = probs(x), probs_b(x)
    trans.append({"eps": "clean" if eps is None else eps, "ViT-L/14 (attacked) top": LABELS[int(pl.argmax())], "ViT-L/14 P(Obama) %": 100 * pl[TARGET],
                  "ViT-B/32 (unseen) top": LABELS[int(pb.argmax())], "ViT-B/32 P(Obama) %": 100 * pb[TARGET]})
trans = pd.DataFrame(trans)
display(trans.round(1))

# %% [markdown]
# ## 5 · Lessons
#
# Run 2026-11-21, one drawing, one seed: these are demonstrations, not rates.
#
# 1. **One grey level makes a cartoon mouse "Barack Obama" for CLIP ViT-L/14.** At ε = 1 (38.5% of the pixel values changed by one level, PSNR 52.3 dB), P(Obama) goes from 0.0% to 95.5%; at ε = 2, 99.5%. At ε = 0.5 nothing happens (65% Mickey Mouse): after rounding, only 9.9% of the values change.
# 2. **Any label can be chosen, at a price.** The same attack towards "a banana" needs more: 12.6% at ε = 1, 51.0% at ε = 2, 99.9% at ε = 4. A face-like drawing seems to sit closer to "a person" than to "a fruit" for CLIP (HYPOTHESIS).
# 3. **The direction matters, not the size.** Random ±ε noise leaves "Mickey Mouse" on top at every ε tried, P(Obama) 0.0%.
# 4. **A targeted attack is fragile.** One JPEG re-save at quality 90 sends every attacked picture back to "Mickey Mouse", even at ε = 8 (P(Obama) 1.1%). Attacks 01 and 02 flipped a two-class detector, which survives JPEG far better: hitting one label out of ten is a narrower target.
# 5. **It does not fool a second model.** CLIP ViT-B/32 calls every attacked picture "Mickey Mouse", P(Obama) 0.0%, at every ε up to 8. The attack fits the exact model it was computed on.
# 6. **What a person sees does not change.** The drawing still shows a cartoon mouse; at ε = 8 a faint texture appears on the background. A model's label is evidence about the model, not about the picture.
#
# The cell below prints this run's numbers.

# %%
print(tab.round(1).to_string(index=False))
print(ctrl.round(1).to_string(index=False))
print(other.round(1).to_string(index=False))
print(trans.round(1).to_string(index=False))

# %% [markdown]
# # Provenance 01 · Content credentials (C2PA) by hand: what a signature proves, and what a screenshot does to it
#
# **The problem.** Every notebook so far tried to *detect* a fake from its pixels or sound, and every detector broke somewhere.
# The industry's other answer is not a detector: the camera or the AI tool **signs** the file when it is made, and anyone can check the signature later.
# That standard is C2PA ("content credentials"), used by Adobe, OpenAI, Google, Leica, Nikon and others.
#
# | section | question |
# |---|---|
# | 0 | What is inside a content credential? (diagram) |
# | 1 | The idea in ten lines: hash, sign, verify, flip one byte |
# | 2 | The official test files: does the validator say what the file names promise? |
# | 3 | One picture, nine things people do to pictures: which keep, break or silently drop the credential? |
# | 4 | What each validator answer proves |
# | 5 | Lessons |
#
# **Tools.** `c2pa-python` 0.39 (the C2PA reference library, Apache-2.0/MIT) and `cryptography`; test files from `c2pa-org/public-testfiles` (CC BY-SA 4.0).
# Our own signing certificate is made in this notebook for teaching. It is on no trust list, so every "Valid" below also carries `signingCredential.untrusted`: "the file is unchanged since this key signed it", not "a known camera maker signed it".

# %%
import hashlib
import io
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display
from PIL import Image

from pvd import config as C, provenance as P, viz
C.seed_everything()
OUT = C.OUTPUTS / "prov01"; OUT.mkdir(parents=True, exist_ok=True)
WORK = OUT / "files"; WORK.mkdir(exist_ok=True)
TESTFILES = C.DATA / "c2pa_testfiles"

# %% [markdown]
# ## 0 · What is inside a content credential
#
# * **Assertions**: statements about the file. "Created by a camera", "cropped", "made by an AI model" (the `digitalSourceType`), plus a **hash of the image bytes** (the hard binding).
# * **Claim**: the list of assertions, with a hash of each.
# * **Signature**: the claim signed with the signer's private key, plus the signer's **certificate chain** (who the key belongs to).
# * If the file was edited, the editor signs a new manifest that names the old one as an **ingredient**: a chain of custody.
#
# A validator answers three questions: are the hashes right (is this the signed file?), is the signature right (was this claim signed by that key?), is the certificate on a trust list (do we know the signer?).

# %%
viz.pipeline_diagram([("image bytes", "pixels + metadata"), ("assertions", "created / cropped /\nAI-made + byte hash"),
                      ("claim", "hashes of the\nassertions"), ("signature", "private key +\ncertificate chain"),
                      ("validator", "hashes? signature?\ntrusted signer?")], title="A C2PA manifest, embedded in the file (JPEG: APP11 segments)", width=2.4)
plt.savefig(OUT / "manifest.png", dpi=120, bbox_inches="tight"); plt.show()

# %% [markdown]
# ## 1 · The idea in ten lines
#
# Hash the file, sign the hash with a private key, verify it with the public key. Then change one byte.

# %%
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import ec

data = b"pixels of a photo, in bytes" * 1000
key = ec.generate_private_key(ec.SECP256R1())
sig = key.sign(data, ec.ECDSA(hashes.SHA256()))

def verify(d):
    try:
        key.public_key().verify(sig, d, ec.ECDSA(hashes.SHA256())); return "signature valid"
    except InvalidSignature:
        return "signature INVALID"

tampered = bytearray(data); tampered[5000] ^= 1
print("original:          ", hashlib.sha256(data).hexdigest()[:16], verify(data))
print("one bit flipped:   ", hashlib.sha256(bytes(tampered)).hexdigest()[:16], verify(bytes(tampered)))
print("signature stripped: nothing to verify, so nothing to report")

# %% [markdown]
# The third line is the whole story of this notebook in advance: a missing signature is not a failed one.

# %% [markdown]
# ## 2 · The official test files
#
# `legacy/1.4/image/jpeg` holds 26 JPEGs from Adobe, Nikon and Truepic. Adobe's file names encode what was done (C = claim, A = parent ingredient, I = ingredient) and which error was planted:
# `X` or `E-dat` = image bytes changed after signing, `E-sig` = signature broken, `E-uri` = an assertion changed, `E-clm` = a referenced claim missing. Files without `C` carry no credential.
# Expected outcome from the name, against what the validator reports:

# %%
def expected(name: str) -> str:
    code = name.split("-", 2)[-1].rsplit(".", 1)[0]
    if not name.startswith("adobe"):
        return "(not encoded)"
    if "C" not in code.replace("E-clm", ""):
        return "no credential"
    if code.startswith("X") or code.startswith("E-"):
        return "Invalid"
    return "Valid"

rows = []
for f in sorted((TESTFILES / "legacy/1.4/image/jpeg").glob("*.jp*g")):
    r = P.check(f)
    rows.append({"file": f.name, "expected from name": expected(f.name), **{k: r[k] for k in ["state", "codes", "manifests"]}})
tf = pd.DataFrame(rows)
tf["agrees"] = np.where(tf["expected from name"] == "(not encoded)", "", np.where(tf["expected from name"] == tf.state, "yes", "NO"))
pd.set_option("display.max_colwidth", 90)
display(tf)
print(tf.groupby(["expected from name", "state"]).size().rename("files").to_string())

# %% [markdown]
# ## 3 · One picture, nine things people do to pictures
#
# Our "camera" signs a picture as a capture. Then we do to it what happens to pictures in real life, and ask the validator each time.
# The pictures are scikit-image's public-domain sample photos (a cup of coffee, a cat): no person is shown.

# %%
chain, pkey = P.test_chain("Tutorial Camera")
cam = P.signer(chain, pkey)
chain2, pkey2 = P.test_chain("Tutorial Editor")
editor = P.signer(chain2, pkey2)
chain3, pkey3 = P.test_chain("Tutorial Image Generator")
gen = P.signer(chain3, pkey3)

import skimage.data                                                            # public-domain sample photos, no people
pic = np.asarray(Image.fromarray(skimage.data.coffee()).resize((540, 360)))     # the "camera" photo: a cup of coffee
Image.fromarray(pic).save(WORK / "photo.jpg", quality=92)
other = np.asarray(Image.fromarray(skimage.data.chelsea()).resize((540, 360)))  # a different picture: a cat
Image.fromarray(other).save(WORK / "other.jpg", quality=92)

steps = {}
steps["1 signed capture"] = P.sign(WORK / "photo.jpg", WORK / "signed.jpg", cam, [{"action": "c2pa.created", "digitalSourceType": P.CAPTURE}])

b = bytearray((WORK / "signed.jpg").read_bytes()); b[-300] ^= 1
(WORK / "bitflip.jpg").write_bytes(b); steps["2 one bit of the image flipped"] = WORK / "bitflip.jpg"

d = (WORK / "signed.jpg").read_bytes()
com = b"\xff\xfe" + (len(b"edited caption") + 2).to_bytes(2, "big") + b"edited caption"
(WORK / "comment.jpg").write_bytes(d[:2] + com + d[2:]); steps["3 a metadata comment added"] = WORK / "comment.jpg"

Image.open(WORK / "signed.jpg").crop((50, 40, 490, 320)).save(WORK / "crop_raw.jpg", quality=92)
steps["4 cropped, then signed by an editor (C2PA-aware tool)"] = P.sign(WORK / "crop_raw.jpg", WORK / "crop_signed.jpg", editor,
                                                                          [{"action": "c2pa.cropped"}], parent=WORK / "signed.jpg")
steps["5 cropped in a tool without C2PA"] = WORK / "crop_raw.jpg"

Image.open(WORK / "signed.jpg").save(WORK / "resaved.jpg", quality=85); steps["6 re-saved as JPEG (any app, any platform)"] = WORK / "resaved.jpg"

fig = plt.figure(figsize=(5.4, 3.6), dpi=100); plt.imshow(np.asarray(Image.open(WORK / "signed.jpg"))); plt.axis("off")
buf = io.BytesIO(); plt.savefig(buf, format="png", bbox_inches="tight"); plt.close(fig)
Image.open(buf).convert("RGB").save(WORK / "screenshot.jpg", quality=92); steps["7 screenshot of the picture"] = WORK / "screenshot.jpg"

steps["8 credential stripped (APP11 segments removed)"] = P.strip_c2pa(WORK / "signed.jpg", WORK / "stripped.jpg")
steps["9 credential copied onto another picture"] = P.transplant(WORK / "signed.jpg", WORK / "other.jpg", WORK / "transplant.jpg")

ops = pd.DataFrame([{"operation": k, **P.check(p), "manifest bytes": P.app11_bytes(p)} for k, p in steps.items()]).set_index("operation")
display(ops)

# %% [markdown]
# **The nine pictures.** Each panel is the file after the operation, as any viewer would show it; the frame colour is the validator's answer
# (green: valid credential, red: invalid, grey: no credential found). Most of them look the same to a person. The validator sees something else.

# %%
COLOUR = {"Valid": "tab:green", "Invalid": "tab:red"}


def show_verdicts(items, table, title, ncols=3):
    n = len(items); nrows = -(-n // ncols)
    fig, axs = plt.subplots(nrows, ncols, figsize=(4 * ncols, 2.9 * nrows))
    for ax in np.ravel(axs)[n:]:
        ax.axis("off")
    for ax, (k, p) in zip(np.ravel(axs), items):
        try:
            ax.imshow(np.asarray(Image.open(p).convert("RGB")))
        except Exception as e:                                                   # a damaged file may not decode
            ax.text(0.5, 0.5, f"cannot decode:\n{type(e).__name__}", ha="center", va="center", transform=ax.transAxes)
        st = str(table.loc[k, "state"]); c = COLOUR.get(st, "grey")
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_color(c); s.set_linewidth(5)
        ax.set_title(f"{k}\nvalidator: {st}", fontsize=9, color=c)
    fig.suptitle(title, fontsize=11); plt.tight_layout()
    return fig


show_verdicts(list(steps.items()), ops, "One picture, nine everyday operations: what you see vs what the validator says")
plt.savefig(OUT / "nine_operations.png", dpi=110); plt.show()

# %% [markdown]
# ### The same test for an AI image
#
# An image generator labels its output `trainedAlgorithmicMedia` (this is what OpenAI and Adobe Firefly do). Strip the credential, and compare with the stripped camera picture.
# Here the cat picture plays the generator's output.

# %%
Image.fromarray(other).save(WORK / "ai_raw.jpg", quality=92)
ai = P.sign(WORK / "ai_raw.jpg", WORK / "ai_signed.jpg", gen, [{"action": "c2pa.created", "digitalSourceType": P.AI_MADE}])
ai_stripped = P.strip_c2pa(ai, WORK / "ai_stripped.jpg")
cmp_ = pd.DataFrame([{"file": "AI image, as generated", **P.check(ai)}, {"file": "AI image, credential stripped", **P.check(ai_stripped)},
                     {"file": "camera picture, credential stripped", **P.check(WORK / "stripped.jpg")},
                     {"file": "camera picture, re-saved", **P.check(WORK / "resaved.jpg")}]).set_index("file")
display(cmp_[["state", "codes", "source", "signer"]])
show_verdicts([("AI image, as generated", ai), ("AI image, credential stripped", ai_stripped),
               ("camera picture, credential stripped", WORK / "stripped.jpg")], cmp_,
              "After stripping, the AI image and the camera photo look alike to the validator: no credential either way")
plt.savefig(OUT / "ai_vs_camera_stripped.png", dpi=110); plt.show()
same = np.array_equal(np.asarray(Image.open(ai_stripped)), np.asarray(Image.open(WORK / "ai_raw.jpg")))
print(f"stripped AI image decodes to the same pixels as the unsigned original: {same}")

# %% [markdown]
# ## 4 · What each validator answer proves
#
# | answer | what it proves | what it does not prove |
# |---|---|---|
# | Valid, trusted signer | these bytes are what that signer's key signed, with that history | that the scene was real (a signed camera can photograph a screen) |
# | Valid, untrusted signer | the bytes match a signature by *some* key | who that key belongs to |
# | Invalid | the file was changed after signing, or the manifest is forged or broken | which part is fake, or that the picture is fake |
# | no credential | nothing | that the picture is real, or that it is fake |
#
# The last row is the one that matters in practice: most pictures online have no credential, because most platforms re-encode uploads (operation 6), and a screenshot (7) or a strip (8) leaves a perfectly ordinary file.

# %% [markdown]
# ## 5 · Lessons
#
# Written from this run (deterministic except the keys, which are new each run).
#
# 1. **A signature is exact.** One flipped bit in the image data turns "Valid" into "Invalid: `assertion.dataHash.mismatch`". So does adding a harmless metadata comment (the hash covers every byte outside the manifest), and so does a credential glued onto a different picture.
# 2. **But almost everything ordinary removes it silently.** Re-saving as JPEG, cropping in a tool without C2PA, and a screenshot all give **no credential**, not "tampered". So does deleting the APP11 segments, which takes ten lines of Python and leaves the pixels identical.
# 3. **History survives only through C2PA-aware tools.** The editor's signed crop is Valid with 2 manifests: the camera's capture as the ingredient and the editor's crop on top.
# 4. **"AI-generated" labels are exactly as strong as the weakest re-save.** A stripped AI image and a stripped camera picture give the same answer, and the stripped AI image decodes to the same pixels. Provenance proves where a signed file came from; a missing credential proves nothing.
# 5. **"Valid" depends on a trust list.** Our home-made certificate validates with `signingCredential.untrusted`; so do the Adobe test files (C2PA Tool's test certificate). A real deployment must ship and update a trust list, and say which answer means what.
# 6. **The official test files behave as named.** All 22 Adobe files give the state their names promise (13 Valid, 7 Invalid, 2 without credential). `CIE-sig-CA` is Valid although it contains a broken signature, because the broken one belongs to an *ingredient* (`I`), not to the active manifest: a validator's top-line answer is about the last signer. The Nikon file fails on an **expired** certificate, and the three Truepic camera files on a data-hash mismatch (cause not checked; possibly the copies in the repository differ from what was signed).
#
# **So:** C2PA is the right tool for "is this the original from that newsroom or camera?", and no tool at all for "is this random picture from the internet real?". The two need each other: credentials for the files that have them, detectors (and doubt) for the rest.

# Provenance: content credentials instead of detection

Every detector in this repository broke somewhere: on a new generator, a re-encode or a threshold.
The other answer is to sign a file when it is made and check the signature later. That standard is C2PA ("content credentials").

## Notebooks

| notebook | what it shows | runs on |
|---|---|---|
| [`01_content_credentials`](notebooks/01_content_credentials.ipynb) | hash, sign, verify by hand; the official C2PA test files; one picture through nine everyday operations (bit flip, comment, signed crop, plain crop, re-save, screenshot, strip, transplant); an AI-labelled image with its label stripped | CPU, seconds |

## Measured in notebook 01 (c2pa-python 0.39, 2026-11-21)

* **A signature is exact:** one flipped bit, an added metadata comment, or a credential copied onto another picture all give "Invalid" (`assertion.dataHash.mismatch`).
* **Everyday operations remove it silently:** re-save as JPEG, a crop in a tool without C2PA, a screenshot, and stripping the APP11 segments (ten lines of Python) all give "no credential", not "tampered".
* **History survives only through C2PA-aware tools:** a crop signed by an editor validates with 2 manifests (capture + crop).
* **A stripped "AI-generated" image looks exactly like a stripped camera picture**, and decodes to the same pixels. A missing credential proves nothing.
* **The official test files behave as named** (22 of 22 Adobe files); the top-line answer is about the active manifest only, and "Valid" with a test certificate always carries `signingCredential.untrusted`.

## Data and terms

Test files: [c2pa-org/public-testfiles](https://github.com/c2pa-org/public-testfiles) (CC BY-SA 4.0), cloned to `data/c2pa_testfiles`.
Library: `c2pa-python` 0.39.0 and `cryptography` 50.0.2 (`pip install -e ".[provenance]"`).
The signing certificates are made on the spot for teaching and are on no trust list.

## Running it

```bash
git clone --depth 1 https://github.com/c2pa-org/public-testfiles data/c2pa_testfiles
python scripts/build_notebooks.py 01 --dir provenance/notebooks --execute
```

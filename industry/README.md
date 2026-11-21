# The deepfake industry: detectors as decisions

AUC does not tell a bank, an insurer or a newsroom what a detector is worth. These notebooks turn detector scores into decisions, false alarms and costs.

## Notebooks

| notebook | what it teaches | runs |
|---|---|---|
| [`01_detector_at_the_bank`](notebooks/01_detector_at_the_bank.ipynb) | the base-rate problem, our own detectors read at 1% / 0.1% / 0.01% false-alarm rates with exact intervals, how many real examples a low false-alarm claim needs, a cost model against the call-back control, and the presentation vs injection threat model | CPU, under a minute (needs the cached features of voice 01 and images 01) |

Diagram: [where a deepfake enters a remote identity check](docs/diagrams/remote_id_attacks.png).

## Results (notebook 01, run 2026-11-21)

* **A "99% / 1%" detector at 1 fake in 10,000 calls is wrong in 99.0% of its alarms.** Precision falls with the base rate, which nobody publishes.
* **Good AUCs, weak operating points.**

  | detector (AUC) | caught at 1% false alarms | at 0.1% | at 0.01% |
  |---|---|---|---|
  | voice: LFCC on ASVspoof LA eval (0.911), 7,355 real | 48.8% | 35.5% | 29.1% (1 false alarm; FPR CI up to 0.076%) |
  | images: CLIP probe on GenImage (0.926), 3,500 real | 41.3% | 17.1% | 11.1% (1 false alarm; FPR CI up to 0.16%) |

* **Claiming a low false-alarm rate needs many real examples.** 0.01% at 95% confidence needs 29,956 real examples with no false alarm. Our largest real test set has 7,355; the main video project has 433 (lowest claimable rate 0.69%).
* **Cost the alternative.** Under illustrative assumptions (100,000 large-transfer calls a year, 1 fraud in 10,000, loss 50,000 per fraud, false alarm 50, call-back 5, call-back catches 95%): do nothing 500,000 a year; detector alone 302,000; call back on every transfer 525,000; **call back only when the detector alarms 188,000** (threshold flags 13% of real calls, catches 80% of fakes). The assumptions are in one cell; change them and the ranking can change.

Caveats: costs and base rates are assumptions, not industry data; the fraud figures quoted in section 0 come from press and agency reports and were not re-checked here.

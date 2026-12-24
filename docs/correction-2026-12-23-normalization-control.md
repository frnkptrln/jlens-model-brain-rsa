# Correction: the no-final-norm control and the rank statement

Date: 23 December 2026. Differs from the submitted state (`e9ae3e8`) by adding
this reading of released data. No released result, frozen document or
preregistered test changes.

It concerns two sentences in section 4.3 of the paper submitted to the sprint,
"Dense Jacobian Transport Changes Model-Brain RSA in a Prompt- and
Depth-Dependent Manner"
([project page](https://apartresearch.com/sprints/projects/dense-jacobian-transport-changes-modelbrain-rsa-in-a-prompt-and-depthdependent-manner-c5fk)).
The paper is not in this repository.

## 1. The no-final-norm contrasts are misreported

The paper says that without the final normalization the layer-18 contrasts
"remained negative" in all three regions (-.01557 lateral, -.00695 parietal,
-.01858 ventral) and that all three layer-27 contrasts "were positive"
(+.00845, +.00201, +.00910).

Those numbers are not the contrasts without the norm. They are the column
`mean_delta` of `results/extension/normalization_control_group.csv`, which
holds the *change* in the J-lens-minus-raw contrast when the norm is removed.
The contrast itself is the column `delta_no_final_norm` of
`normalization_control_participants.csv`, which no released group table
summarises:

| Layer | ROI | With norm | Without norm | Change (printed in the paper) | Negative without norm | Exact p, without norm |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 18 | ventral | -0.02652 | -0.04510 | -0.01858 | 8/8 | 0.0078 |
| 18 | lateral | -0.01773 | -0.03330 | -0.01557 | 8/8 | 0.0078 |
| 18 | parietal | -0.01976 | -0.02671 | -0.00695 | 8/8 | 0.0078 |
| 27 | ventral | -0.00584 | +0.00326 | +0.00910 | 1/8 | 0.0312 |
| 27 | lateral | +0.00302 | +0.01146 | +0.00845 | 0/8 | 0.0078 |
| 27 | parietal | -0.00662 | -0.00461 | +0.00201 | 8/8 | 0.0078 |

Read as changes, all six are correct: removing the norm lowered the three-ROI
mean at layer 18 by 0.01370 and raised it at layer 27 by 0.00652, in all eight
participants each.

P-values are two-sided participant sign-flip tests, exploratory and
uncorrected.

What this changes:

- **Not all layer-27 contrasts were positive.** Parietal stayed negative in all
  eight participants. Lateral was already positive with the norm. Only ventral
  changed sign.
- At layer 18 the reduction did not merely remain. It grew in every ROI.
- Averaged over both layers and all three ROIs, as in the primary test, the
  contrast without the norm is -0.01583, negative in 8/8 participants. The
  learned final norm therefore does not produce the primary result.

Normalization still interacts with depth, so the paper's general conclusion,
and the README's, stands.

Suggested replacement for the paper: "Without the final normalization, the
layer-18 reduction was larger in all three regions (-.03330 lateral, -.02671
parietal, -.04510 ventral), whereas at layer 27 the lateral and ventral
contrasts were positive (+.01146, +.00326) and the parietal contrast remained
negative (-.00461)."

## 2. "Numerically full rank" is not supported at layers 9 and 18

The paper calls all four Jacobians numerically full rank, in the abstract simply
"full-rank", and gives effective ranks of 590, 1,157, 2,226 and 2,483 and
condition numbers of about 1.80e6, 2.43e6, 6.25e3 and 2.32e3. From the released
singular values (2,560 per layer):

| Layer | Rank at 1e-2 | 1e-3 | 1e-4 | 1e-6 | Stable rank | Effective rank | Energy in first direction |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 9 | 389 | 1523 | 2417 | 2559 | 2.0 | 590 | 49% |
| 18 | 870 | 2149 | 2509 | 2559 | 2.1 | 1157 | 48% |
| 27 | 2522 | 2555 | 2560 | 2560 | 12.3 | 2226 | 8% |
| 34 | 2555 | 2559 | 2560 | 2560 | 19.1 | 2483 | 5% |

Rank thresholds are relative to the largest singular value. "Effective rank" is
the exponential of the entropy of the normalised singular values; the paper
does not say so.

No singular value is zero: the smallest is 5.6e-7 of the largest at layer 9 and
4.1e-7 at layer 18, the inverse of the condition numbers the paper prints.
Nothing is lost exactly, so what the paper infers, that there is no hard rank
collapse, stands. Whether these two maps count as numerically full rank depends
on the tolerance. At every threshold fixed in
[`dense-transport-diagnostics.md`](dense-transport-diagnostics.md) they fall
short of 2,560.

- Their squared spectrum is dominated by one direction: stable rank 2.0 and
  2.1. The paper's 590 and 1,157 are the entropy-based effective rank named in
  the diagnostic plan and are computed correctly; that measure weights the
  singular values, not their squares.
- The rise with depth, which is what the paper uses, holds on every measure in
  the table.
- Conditioning does not order the effect: layer 34 has the flattest spectrum
  and a larger raw-caption reduction (-0.02510) than layer 27 (-0.00315).

## Reproduce

From the repository root, after `pip install -e .`:

```python
import numpy as np
import pandas as pd
from jspace_fmri.rsa import exact_sign_flip_test

norm = pd.read_csv("results/extension/normalization_control_participants.csv")
effects = ["delta_final_norm", "delta_no_final_norm"]
by_layer = norm.groupby(["subject", "location"], as_index=False)[effects].mean()
primary = norm.groupby("subject", as_index=False)[effects].mean().assign(location="both")
for table, keys in ((norm, ["location", "roi"]), (by_layer, ["location"]), (primary, ["location"])):
    for key, cell in table.groupby(keys):
        values = cell["delta_no_final_norm"]
        print(*key, f"with={cell['delta_final_norm'].mean():+.5f}", f"without={values.mean():+.5f}",
              f"negative={(values < 0).sum()}/8", f"p={exact_sign_flip_test(values):.4f}")

spectra = np.load("results/diagnostics/qwen3_4b_jacobian_spectra.npz")
for layer in ("09", "18", "27", "34"):
    s = spectra[f"layer_{layer}"].astype(float)
    ranks = [int((s > t * s[0]).sum()) for t in (1e-2, 1e-3, 1e-4, 1e-6)]
    p, first = s / s.sum(), s[0] ** 2 / (s**2).sum()
    print(layer, ranks, f"stable={1 / first:.1f}", f"first={first:.0%}",
          f"effective={np.exp(-(p * np.log(p)).sum()):.0f}", f"smallest={s.min() / s[0]:.1e}")
```

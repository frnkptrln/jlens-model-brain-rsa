# J-Lens × NSD RSA Experiment

Reproducibility repository for a targeted-region experiment conducted during
the Digital Minds Research Sprint (August 2026).

**Submitted state.** The repository as it stood at the sprint submission is
commit [`e9ae3e8`](https://github.com/frnkptrln/jlens-model-brain-rsa/commit/e9ae3e83658edafb3b44030a205e86c574f17e3c) (16 August 2026), tagged `submitted`. Everything
after it is dated and says what it changes relative to that state; the released
summaries and the frozen analysis documents do not change.

## Research question

Does dense Jacobian transport change the representational similarity between
language-model caption representations and fMRI response geometry from the
Natural Scenes Dataset (NSD)?

The experiment compares matched representations from `Qwen/Qwen3-4B`:

```text
raw:       norm(h_l)
transport: norm(J_l h_l)
```

The confirmatory analysis used 515 NSD images shared by all eight participants,
2,578 COCO captions, layers 18 and 27, and bilateral ventral, lateral, and
parietal higher-visual ROIs. The inferential unit was the participant.

## Main result

The preregistered aggregate RSA was lower after dense Jacobian transport:

- raw mean RSA: `0.09782`
- transported mean RSA: `0.08558`
- mean difference: `-0.01224`
- exact two-sided sign-flip p: `0.0078125`
- participant direction: `8/8` negative

The preregistration predicted the opposite direction, that Jacobian transport
"increases alignment in high-level visual cortex at workspace-candidate middle
layers" ([hypothesis and test](docs/preregistration.md#confirmatory-hypothesis-and-test)).

The frozen extension found that the sign and magnitude of the contrast varied
with layer, prompt, and final normalization. The supported conclusion is
therefore specific: dense Jacobian transport changes model-brain geometry under
this operationalization, but not in a measurement-invariant direction.

A dated note corrects the no-final-norm control in section 4.3 of the submitted
paper, "Dense Jacobian Transport Changes Model-Brain RSA in a Prompt- and
Depth-Dependent Manner" ([project page](https://apartresearch.com/sprints/projects/dense-jacobian-transport-changes-modelbrain-rsa-in-a-prompt-and-depthdependent-manner-c5fk)),
and qualifies its statement on the rank of the Jacobians:
[`docs/correction-2026-12-23-normalization-control.md`](docs/correction-2026-12-23-normalization-control.md).
The primary result is unaffected.

This does **not** show that the brain implements J-space. It also does not test
Anthropic's formal sparse non-negative J-space projection; the tested quantity
is the dense linear transport `J_l h_l`.

## Repository map

| Path | Contents |
| --- | --- |
| `src/jspace_fmri/` | Data preparation, extraction, RSA, statistics, and diagnostics |
| `configs/` | Frozen confirmatory and smoke-test configurations |
| `tests/` | Unit and regression tests |
| `results/confirmatory/` | Preregistered participant- and group-level results |
| `results/extension/` | Exploratory layer, prompt, and normalization summaries |
| `results/diagnostics/` | Compact Jacobian-spectrum diagnostic |
| `docs/` | Preregistration, deviations, diagnostics, and extension notes |
| `provenance/` | Validation manifest with hashes and pinned revisions |

## Installation and checks

Python 3.10 or later is required.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest
ruff check .
```

Model extraction additionally requires the pinned model extras:

```bash
pip install -e ".[model]"
```

The principal command-line stages expose their arguments through `--help`:

```bash
jspace-prepare-nsd --help
jspace-raw-nsd --help
jspace-extract --help
jspace-rsa --help
jspace-extension --help
```

Regenerate the experiment-specific figures outside `results/`, whose files are
frozen (with Matplotlib 3.11 the pixels match the released figures; other
versions can shift the layout by a few pixels):

```bash
python scripts/make_primary_figure.py \
  --analysis-dir results/confirmatory \
  --output /tmp/primary_delta.png

python scripts/make_extension_figure.py \
  --table results/extension/layer_trajectory_group.csv \
  --output /tmp/layer_trajectory.png
```

## Audit the published primary result without model extraction

```bash
python scripts/audit_confirmatory.py
```

This read-only command checks the 96 released RSA scores against the 48 paired
ROI × layer cells, reconstructs the eight participant means, and enumerates all
256 sign assignments. It compares the aggregate means, SEM, paired effect size,
t statistic, t-test p-value and exact sign-flip p-value with both published JSON
summaries. Missing or duplicate cells, nonfinite values and mismatched summaries
cause a nonzero exit. The JSON report includes hashes of all five input files.
SciPy is required; no model weights or NSD data are loaded.

This verifies the consistency of the released confirmatory summaries. It does not
repeat model extraction, brain preprocessing, RDM construction or the extension,
and does not independently validate the original observations. No frozen result
file is overwritten. CI runs this audit alongside the unit suite.

## Data availability

No NSD images, raw fMRI files, response arrays, captions, credentials, or large
intermediate model RDMs are redistributed. Obtain NSD data under the dataset's
access terms from [naturalscenesdataset.org](https://naturalscenesdataset.org/).
The expected local schemas and conversion routes are documented in
[`data/README.md`](data/README.md).

The committed files are compact derived summaries sufficient to inspect the
reported statistics and regenerate the experiment figures. Full recomputation
requires authorized NSD access and the pinned model/lens artifacts recorded in
[`docs/preregistration.md`](docs/preregistration.md) and
[`provenance/validation-manifest.json`](provenance/validation-manifest.json).

## Reproducibility status

- The unit suite passes; at the submitted state it had 16 tests.
- Model, lens, and implementation revisions are pinned.
- The confirmatory plan and dated deviations log are preserved.
- Unfinished coordinate-control jobs are not included or presented as evidence.

## License and citation

Code is released under the MIT License. See [`CITATION.cff`](CITATION.cff) for
software citation metadata. Dataset and model artifacts remain subject to their
own licenses and access conditions.

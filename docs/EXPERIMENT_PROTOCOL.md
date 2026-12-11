# CHB-MIT Seizure Prediction Protocol

## Material Passport

- Dataset: CHB-MIT 1.0.0
- Primary modes: 24-case target-adaptive and 24-fold case-ID LOSO
- Primary protocol: 30-minute SOP, 5-minute SPH, 2-hour guards/cluster gap
- Robustness protocol: separately named 4-hour guards/cluster gap
- Release contents: protocol and implementation
- Clinical use: no, research prototype only

## Prediction Target and Windowing

The binary target is `preictal` versus `interictal`. For seizure onset `t`, the
preictal interval is `[t - 35 minutes, t - 5 minutes)`: a 30-minute seizure
occurrence period (SOP) followed by a 5-minute seizure prediction horizon
(SPH). Windows are 30 seconds long with a 30-second stride, so they do not
overlap.

The primary protocol uses:

- 2-hour interictal exclusion before a seizure;
- 2-hour postictal exclusion after a seizure;
- 2-hour seizure-cluster gap.

When the next seizure begins no more than two hours after the preceding seizure
ends, both belong to one cluster and only the leading seizure contributes a
prediction interval. Guard filtering excludes candidate modeling windows only.
Raw EDF files, annotations, records, and seizure events remain in the source
dataset and manifest.

No workflow may preserve a patient by randomly splitting windows, moving
windows across events/clusters, or using held-out labels for training or
checkpoint selection.

## Legacy Patient-Specific Chronological Evaluation

Eligible seizure events/clusters are ordered in time. Earlier clusters form
training, the penultimate cluster forms validation, and the final cluster forms
test. A cluster never crosses a split. Normalization is fitted on that
patient's training split, validation selects the checkpoint, and test is
evaluated once afterward.

Only patients with a complete chronological train/validation/test assignment
and both interictal and preictal windows in every split enter the reported
patient-specific aggregate. All excluded patients remain in the eligibility
report with their exclusion reason. No random-window fallback is permitted.

Run the commands from the repository root with `CHBMIT_ROOT` pointing to your local CHB-MIT dataset.
Build the patient-specific manifest and windows, then train an eligible case.

```bash
python scripts/build_chbmit_manifest.py --dataset-root "$CHBMIT_ROOT" \
  --output artifacts/chbmit_case_manifest.json \
  --windows-output artifacts/chbmit_case_windows.json

python train.py --config configs/epilepsy_config.json \
  --dataset-root "$CHBMIT_ROOT" --patient ELIGIBLE_CASE_ID
```

This legacy mode is retained for historical comparison. It is not the new
primary personalized experiment.

## Twenty-Four-Case Target-Adaptive Evaluation

Generate the split-neutral corpus and manifest using the LOSO preparation command below before building target-adaptive folds. Every case is an outer target once. The other 23 cases provide source data.
Five experts are pretrained separately on source cases, adapted when an early
target event is available, checkpointed independently, and evaluated
independently. Their uniform probability average is reported before a router
is trained over frozen selected experts.

Target cases are stratified without random window splitting:

- Tier A (14 cases, at least three eligible clusters): early target clusters
  train, a later target cluster validates, and the final target cluster tests;
- Tier B (8 cases, two clusters): the first target cluster adapts and the
  second tests; source-development cases select epochs and threshold;
- Tier C (`chb23`, `chb24`, one eligible cluster): source-only training and
  zero-shot testing on the sole target cluster.

Tier B and C selection is followed by fixed-epoch refitting on all 23 allowed
source cases (plus target-train for Tier B). Target test data never enter
normalization, training, epoch selection, checkpoint selection, or threshold
selection. Tier A, Tier B, Tier C, and the clearly labelled 24-case macro
summary are reported separately.

```bash
python scripts/build_chbmit_target_adaptive.py \
  --config configs/epilepsy_target_adaptive_config.json \
  --manifest artifacts/chbmit_manifest.json

python train.py --config configs/epilepsy_target_adaptive_config.json \
  --dataset-root "$CHBMIT_ROOT" --patient chb01 --fold-index 0

python train.py --config configs/epilepsy_target_adaptive_config.json \
  --dataset-root "$CHBMIT_ROOT" --all-folds
```

## Twenty-Four-Fold Case-ID LOSO Evaluation

The configured analysis treats all 24 CHB-MIT case directories as distinct
case-level IDs, including separate `chb01` and `chb21` folds. CHB-MIT documents
these two directories as repeat admissions of one biological subject, so this
24-fold variant must be reported as case-ID LOSO rather than independent-person
LOSO; it carries an explicit same-person cross-fold leakage limitation. The
window corpus is split-neutral. In outer fold `i`, sorted case ID `i` is the complete test set,
the next two case IDs in cyclic order are validation, and the remaining 21 are
training. A case ID never crosses splits within a fold.

The configured analysis attempts to retain all 24 case IDs. Sparse held-out
cases are not removed merely because they have few test events. Their result
is retained and marked `sparse_test_events` when fewer than three unique test
events are available. A held-out subject with legal windows from only one
class is also retained and marked in `case_label_coverage`; its AUROC/AUPRC
are reported as undefined rather than fabricated. Training and validation
aggregates still require both classes. A subject with zero legal windows fails
explicitly. The pipeline never silently drops or randomly repartitions a
case.

Normalization and balanced sampling use fold-training cases only. Early
stopping and checkpoint selection use validation cases only. The test case is
evaluated once. Each expert has its own optimizer, early stopping, checkpoint,
threshold, and metrics. The five selected experts are then frozen; a uniform
ensemble baseline is reported and only the MoE router is trained.

Build and train LOSO with:

```bash
python scripts/build_chbmit_loso.py \
  --config configs/epilepsy_loso_config.json --dataset-root "$CHBMIT_ROOT"

python train.py --config configs/epilepsy_loso_config.json \
  --dataset-root "$CHBMIT_ROOT" --patient chb01 --fold-index 0

python train.py --config configs/epilepsy_loso_config.json \
  --dataset-root "$CHBMIT_ROOT" --all-folds
```

## Four-Hour Robustness Analysis

The 4-hour variant changes interictal guard, postictal guard, and cluster gap
to 14,400 seconds while keeping SOP, SPH, windows, channels, model, folds, and
metrics unchanged. It is a robustness analysis, not the primary result. Its
configuration and generated paths contain `robustness_4h`, preventing it from
overwriting or being confused with primary artifacts.

```bash
python scripts/build_chbmit_loso.py \
  --config configs/epilepsy_robustness_4h_config.json --dataset-root "$CHBMIT_ROOT" \
  --windows-output artifacts/chbmit_loso_robustness_4h_windows.json \
  --folds-output artifacts/chbmit_case_loso_robustness_4h_folds_v2.json
```

## Required Reporting

For every target case, report:

- annotated seizure count;
- seizure-cluster count;
- eligible prediction-event count;
- preictal and interictal window counts;
- split-specific counts where applicable;
- held-out test-event count and sparse-event uncertainty flag.

Primary event metrics are event sensitivity, false alarms per hour, time in
warning, and warning latency. Window AUROC, AUPRC, sensitivity, specificity,
F1, and accuracy are supporting metrics. Report patient rows before macro
aggregation. AUROC and AUPRC are undefined when either binary class is absent
and must never be treated as perfect or used for checkpoint selection.

## Channels and Model

Both modes use the same 18 common bipolar channels. Dummy, ECG, VNS, and extra
reference channels are excluded. `chb12_27.edf`, `chb12_28.edf`, and
`chb12_29.edf` remain visible manifest exclusions because they do not provide
the required montage.

Both modes use the same five-expert soft MoE:

- SlimSeiz-inspired convolutional selective state-space expert;
- TA-STS-inspired temporal-spectral-spatial triple-attention expert;
- parallel multi-scale raw-waveform CNN;
- channel-preserving STFT prediction CNN;
- broadband and band-coherence functional-connectivity expert.

Each expert produces a binary prediction and fixed-width embedding. Experts
are trained and selected independently; no averaged expert score selects an
individual checkpoint. The router returns one normalized weight per frozen
selected expert and mixes their probabilities. Model provenance is documented
separately.

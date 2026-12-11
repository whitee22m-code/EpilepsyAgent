# Model Architecture and Code Provenance

## Material Passport

- Audit date: 2026-09-19
- Scope: `epilepsy/models/`, `epilepsy/features/stft.py`, and MoE fusion
- Finding: the repository contains compact project-local PyTorch
  implementations. No upstream model repository is vendored, included as a
  submodule, or imported as a model dependency.
- Important distinction: the implementations are architecture-inspired, not
  claimed reproductions of the reference repositories below.

## Default seizure-prediction experts

The five default experts below are fresh, project-local PyTorch adaptations.
No upstream source file, checkpoint, preprocessing pipeline, or patient split
is copied into this repository.

### SlimSeiz/Mamba-inspired temporal expert

`epilepsy/models/slimseiz.py` combines a compact strided convolutional front
end with a pure-PyTorch selective diagonal state-space block. It does not use
the upstream channel-selection procedure or the compiled `mamba-ssm` package;
all 18 common channels remain available so held-out LOSO subjects cannot affect
feature selection.

- Paper: https://arxiv.org/abs/2410.09998
- Reference repository: https://github.com/guoruilu/SlimSeiz
- Reference repository license: no license detected on the 2026-09-19 audit
- Code relationship: architecture inspiration only

### TA-STS-inspired temporal-spectral-spatial expert

`epilepsy/models/ta_sts.py` implements a compact temporal pyramid, fixed EEG
frequency-band envelopes, feature/channel/time attention, and a dynamic
within-window channel graph. It does not reuse the reference repository's
patient-specific directory layout, labels, preprocessing, or model code.

- Paper/repository: https://github.com/LianghuiGuo/TA-STS-ConvNet
- Reference repository license: no license detected on the 2026-09-19 audit
- Code relationship: architecture inspiration only

### Parallel multi-scale CNN expert

`epilepsy/models/parallel_cnn.py` is a project-designed raw-waveform branch
with a wide strided stem and depthwise-separable temporal kernels at multiple
scales. It has no direct upstream implementation.

### STFT seizure-prediction CNN expert

`epilepsy/models/stft_prediction_cnn.py` computes differentiable log-power
STFT features, keeps EEG channels separate in its early grouped convolutions,
then performs channel/time-frequency fusion. The reference implementation is
Keras/AGPL-3.0; this repository neither imports nor ports that code.

- Paper DOI: https://doi.org/10.1016/j.neunet.2018.04.018
- Reference repository: https://github.com/NeuroSyd/seizure-prediction-CNN
- Reference repository license: AGPL-3.0
- Code relationship: prediction/input-representation inspiration only

### Functional-connectivity expert

`epilepsy/models/connectivity.py` extracts unique upper-triangle broadband
Pearson and frequency-band coherence edges, applies channel masking, and maps
them through a compact MLP. The reference work uses an R statistical pipeline;
this differentiable PyTorch expert is a new implementation.

- Paper: https://pmc.ncbi.nlm.nih.gov/articles/PMC9754847/
- Reference repository: https://github.com/HaoChen-Biostat/Seizure-Prediction
- Reference repository license: no license detected on the 2026-09-19 audit
- Code relationship: functional-network feature inspiration only

## Mixture of Experts

`epilepsy/models/moe.py` stacks the configured expert embeddings, passes their
concatenation through an MLP router, normalizes one weight per expert with
softmax, and forms a weighted mixture of expert probabilities by default. Expert
pretraining and router training are separated. Load-balance and entropy
diagnostics are implemented locally.

No external MoE GitHub implementation is copied or imported. If code is later
ported from another repository, its exact commit, license, modified files, and
differences must be recorded here before merging.

Only checkpoints whose roster contains the five current project experts (or a
configured subset of them) are supported. Checkpoints naming the removed
InceptionTime, TCN, GAT, or original STFT-CNN branches are intentionally
unsupported.

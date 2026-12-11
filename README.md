# EpilepsyAgent

EpilepsyAgent is a research toolkit for offline EEG replay and seizure-prediction experiments. It compares preictal and interictal windows using five PyTorch experts and a learned soft mixture-of-experts router. A command-line agent registers one EDF recording per session, dispatches tools, and records the evidence behind its responses.

The prediction tool requires a compatible checkpoint. Epileptogenic-zone localization, seizure-type classification, and severity estimation are interface placeholders. This release contains the research code and protocol definitions. It ships without model weights, EEG recordings, or benchmark results. It is intended for research use.

![EpilepsyAgent research workflow and architecture](docs/figures/project_architecture.png)

[Editable architecture diagram](docs/figures/project_architecture.svg) · [Model provenance](docs/MODEL_PROVENANCE.md) · [Experiment protocol](docs/EXPERIMENT_PROTOCOL.md)

## Install and test

Run the commands from the repository root. Python 3.10 is the CI target.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python -m unittest discover -s tests -v
```

The standard tests use synthetic fixtures. Set `CHBMIT_ROOT` to run the additional tests that read CHB-MIT recordings. For CPU-only Linux environments, the workflow in `.github/workflows/tests.yml` shows how to install PyTorch from its CPU wheel index before installing the project.

## Run the agent on an EDF recording

```bash
python infer.py --edf /path/to/record.edf --no-llm --print-json
```

This deterministic mode runs locally and requires no API key. With the empty default checkpoint setting, the prediction tool reports that prediction is unavailable. After training, pass a trusted local checkpoint created by this repository.

```bash
python infer.py --edf /path/to/record.edf \
  --checkpoint /path/to/moe/best.pt --device cpu --no-llm --print-json
```

Use `--interactive` for multiple queries. Set `--output-dir` to choose where session JSON is written. Keep `--no-llm` enabled for local-only processing. If you configure the optional LLM backend, record metadata, user queries, and tool results can be sent to that endpoint.

## Prepare CHB-MIT and train

Obtain the recording directories and annotations from the dataset provider. Use your local dataset root in the commands below. [CHB-MIT Scalp EEG Database](https://physionet.org/content/chbmit/1.0.0/)

```bash
export CHBMIT_ROOT=/path/to/chbmit/1.0.0

python scripts/build_chbmit_loso.py --dataset-root "$CHBMIT_ROOT"
python scripts/build_chbmit_target_adaptive.py \
  --manifest artifacts/chbmit_manifest.json

python train.py --config configs/epilepsy_target_adaptive_config.json \
  --dataset-root "$CHBMIT_ROOT" --patient chb01 --fold-index 0 --device cuda \
  --output-dir artifacts/checkpoints/target_adaptive_chb01
```

Training writes a summary containing the exact MoE checkpoint path. For case-ID LOSO, use `configs/epilepsy_loso_config.json` in the training command with a separate output directory. The 24-fold LOSO protocol groups recordings by case ID. Since `chb01` and `chb21` are two admissions from the same person, this protocol can place recordings from that person in both development and test sets. [CHB-MIT dataset methods](https://physionet.org/content/chbmit/1.0.0/#methods)

## Repository layout

| Path | Contents |
| --- | --- |
| `infer.py`, `agent/`, `tools/` | EDF replay, agent routing, tool adapters, and session evidence |
| `train.py`, `epilepsy/` | Preprocessing, windowing, models, checkpointing, and training |
| `configs/`, `scripts/` | Example protocol configurations and data preparation |
| `tests/`, `docs/` | CPU tests, protocol notes, and architecture diagrams |

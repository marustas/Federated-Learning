# multimodal-fl

Simulation of multimodal federated learning case studies (numpy + matplotlib).

```bash
uv sync
uv run pytest -q
```

## Usage

Run the three case studies (missing modalities, non-IID labels, noisy modality) with FedAvg and a
modality-aware strategy, and write the report:

```bash
uv run mmfl run-all --seed 42 --out results/demo
```

`--seed` defaults to 42 and must be >= 0; `--out` is required and is created if missing.
The folder then holds `report.md`, and per case study a CSV with the per-round metrics and a PNG plot
(`missing_modalities`, `non_iid_labels`, `noisy_modality`). The same seed on the same machine and
`uv.lock` environment gives byte-identical CSV and report files. A run takes a few seconds on a laptop CPU
and needs only numpy and matplotlib. Invalid arguments exit with code 2, an unwritable `--out` with code 1.

# Round-3 upstream attribution and adaptation notice

All three upstream repositories are MIT licensed.  Only mechanisms and small
formulas are adapted; no upstream script was executed, no pretrained weights
are used, and no upstream repository is vendored as a runtime dependency.

| Model | Upstream repository / commit | Upstream file(s) consulted | Local adaptation |
|---|---|---|---|
| GINO | neuraloperator/neuraloperator `a6648eeeb60fe0837f2d7d021517a945a159a0c8` | `neuralop/models/gino.py`, `LICENSE` | `src/r2_round3/gino_model.py`, `geometry.py`: pure-PyTorch local GNO integral, rFFT 3D spectral conv, T3 entity tokenizer/decoders |
| Transolver | thuml/Transolver `75e0f67643806a81cd1d3f6adc88dd8c02416fe7` | `PDE-Solving-StandardBenchmark/model/Transolver_Irregular_Mesh.py`, `Physics_Attention.py`, `LICENSE` | `src/r2_round3/transolver_models.py`: original irregular-mesh two-projection attention with per-head learnable temperature, no Gumbel |
| Transolver++ | thuml/Transolver_plus `d5a23bc734a0ebac56384cf72049a26af9673452` | `models/Transolver_plus.py`, `LICENSE` (existing local copy `docs/strong_baseline_preparation_20261126/official_core/`) | `src/r2_round3/transolver_models.py`: Eidetic single projection, Ada-Temp floor 0.01, train-only Gumbel, mass denominator, single-card no cross-GPU reduction |

Upstream raw-file SHA256s are recorded in
`../docs/research_reset_20261209/round3_references_20261215/upstream.json`.
License files in `licenses/` contain the complete MIT terms; file names match
the upstream LICENSE files.  Local modifications include T3 entity tokenization,
readout heads with LayerNorm, per-graph batching, real-only geometry neighbor
caching, deterministic evaluation path, and a train-only Gumbel policy for
Transolver++ (official eval also samples).

# Unified all-process trainer

This trainer jointly learns:

- an FFNN encoder/decoder and coalescence operator in FFNN latent space;
- a number-aware NNWI encoder/decoder;
- analytic condensation projected through NNWI space; and
- a learned sedimentation operator in NNWI space.

The default configuration uses `all_processes_split_v2.nc`, applies its boolean
`filter`, and preserves its supplied train/validation/test labels. The source
field `dgdt_coal_mass` is mapped to the model's `dgdt_coal` name. Condensation
uses the theoretical target because this source does not contain `dgdt_cond`.

Run the default staged configuration from the repository root:

```bash
python training_scripts/all_processes/train_unified.py \
  --config training_scripts/all_processes/default.yaml
```

Process-specific configurations use only the representation and operators needed
for their active losses:

```bash
# FFNN reconstruction and learned coalescence
python training_scripts/all_processes/train_unified.py \
  --config training_scripts/all_processes/coalescence_only.yaml

# NNWI reconstruction and analytic condensation consistency
python training_scripts/all_processes/train_unified.py \
  --config training_scripts/all_processes/condensation_only.yaml

# NNWI reconstruction and learned sedimentation
python training_scripts/all_processes/train_unified.py \
  --config training_scripts/all_processes/sedimentation_only.yaml

# Shared NNWI representation for condensation and sedimentation
python training_scripts/all_processes/train_unified.py \
  --config training_scripts/all_processes/condensation_sedimentation.yaml
```

Condensation does not have a separately learned dynamics network: its analytic
NNWI-space tendency is projected through the decoder and supervised by
`cond_bin`. Sedimentation uses the learned `sed_latent` and decoder-JVP
`sed_bin` losses.

`model.nnwi.encoder_init: diverse` initializes NNWI logits with deterministic
small-radius, large-radius, and center-weighted profiles. The default remains
`random` for compatibility with older configurations and checkpoints.

Stage-level `weight_decay` is applied to all trainable components except the
NNWI encoder. Its weight-function residual networks always use zero weight
decay, allowing them to adapt without being pulled back toward their initial
profiles.

Condensation supports `loss.condensation_loss: mse` (the default) or `huber`.
For Huber, `loss.condensation_huber_delta` sets the transition in normalized
bin-tendency units. The condensation-only configuration uses `1.0e-3` to cap
the influence of rare extreme tendency residuals.

Use `--smoke-test` to run one epoch per stage. The YAML stage weights make it
possible to pretrain reconstruction, add latent dynamics, and finally fine-tune
the physical-space commutative losses. Validation selects each stage checkpoint;
the held-out test split is evaluated only after all stages finish.

The output directory contains the resolved configuration, checkpoint, raw and
weighted test metrics, CSV/JSON histories, training curves, FFNN/NNWI
reconstructions, process projections, NNWI weight functions, an FFNN
coalescence rollout, held-out process-error distributions, and a 4×3 latent
tendency parity figure with per-coordinate R² diagnostics.

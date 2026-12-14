# Unified all-process trainer

This trainer jointly learns:

- an FFNN encoder/decoder and coalescence operator in FFNN latent space;
- a number-aware NNWI encoder/decoder;
- analytic condensation projected through NNWI space; and
- a learned sedimentation operator in NNWI space.

The default configuration currently uses `chk10800Patches200m.nc`. Only its
first timestamp is used, and the resulting locations are randomly assigned to
train/validation/test sets using `data.split_seed`. Condensation uses the
theoretical target because this source does not contain `dgdt_cond`.

Run the default staged configuration from the repository root:

```bash
python training_scripts/all_processes/train_unified.py \
  --config training_scripts/all_processes/default.yaml
```

Use `--smoke-test` to run one epoch per stage. The YAML stage weights make it
possible to pretrain reconstruction, add latent dynamics, and finally fine-tune
the physical-space commutative losses. Validation selects each stage checkpoint;
the held-out test split is evaluated only after all stages finish.

The output directory contains the resolved configuration, checkpoint, raw and
weighted test metrics, CSV/JSON histories, training curves, FFNN/NNWI
reconstructions, process projections, NNWI weight functions, an FFNN
coalescence rollout, and held-out process-error distributions.

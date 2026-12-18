#!/usr/bin/env python3
"""Train the joint FFNN/NNWI surrogate on the filtered all-process dataset."""

from __future__ import annotations

import argparse
import copy
import csv
import json
import os
import sys
from datetime import datetime
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib.pyplot as plt
from matplotlib import colors as mcolors
import numpy as np
import torch
import yaml

from src import plotting, training_utils
from src.condensation_utils import (
    compute_dhdt,
    compute_theoretical_condensation,
    eulerian_from_lagrangian,
)
from src.unified_process_model import UnifiedProcessModel, _tendency_targets, compute_unified_loss


LOSS_NAMES = {
    "ff_recon", "nnwi_recon", "number_recon", "recon_agreement",
    "coal_latent", "coal_bin", "sed_latent", "sed_bin",
    "sed_nonnegative", "cond_bin",
}


def load_config(path):
    with open(path, encoding="utf-8") as stream:
        cfg = yaml.safe_load(stream)
    required = {"run", "data", "model", "loss", "stages", "diagnostics"}
    missing = required.difference(cfg or {})
    if missing:
        raise ValueError(f"Configuration is missing sections: {sorted(missing)}")
    if not cfg["stages"]:
        raise ValueError("At least one training stage is required")
    condensation_loss = cfg["loss"].get("condensation_loss", "mse")
    if condensation_loss not in ("mse", "huber"):
        raise ValueError("loss.condensation_loss must be 'mse' or 'huber'")
    if float(cfg["loss"].get("condensation_huber_delta", 1.0e-3)) <= 0.0:
        raise ValueError("loss.condensation_huber_delta must be positive")
    for stage in cfg["stages"]:
        unknown = set(stage.get("weights", {})).difference(LOSS_NAMES)
        if unknown:
            raise ValueError(f"Stage {stage.get('name')} has unknown loss weights: {sorted(unknown)}")
        if not any(float(v) != 0 for v in stage.get("weights", {}).values()):
            raise ValueError(f"Stage {stage.get('name')} has no nonzero loss weights")
    active = {
        name
        for stage in cfg["stages"]
        for name, weight in stage.get("weights", {}).items()
        if float(weight) != 0.0
    }
    nnwi_losses = {
        "nnwi_recon", "number_recon", "recon_agreement", "sed_latent",
        "sed_bin", "sed_nonnegative", "cond_bin",
    }
    sedimentation_losses = {"sed_latent", "sed_bin", "sed_nonnegative"}
    ffnn_losses = {"ff_recon", "recon_agreement", "coal_latent", "coal_bin"}
    coalescence_losses = {"coal_latent", "coal_bin"}
    if active & ffnn_losses and "ffnn" not in cfg["model"]:
        raise ValueError(f"Losses {sorted(active & ffnn_losses)} require model.ffnn")
    if active & coalescence_losses and "coalescence" not in cfg["model"]:
        raise ValueError(
            f"Losses {sorted(active & coalescence_losses)} require model.coalescence"
        )
    if active & nnwi_losses and "nnwi" not in cfg["model"]:
        raise ValueError(
            f"Losses {sorted(active & nnwi_losses)} require model.nnwi"
        )
    if active & sedimentation_losses and "sedimentation" not in cfg["model"]:
        raise ValueError(
            f"Losses {sorted(active & sedimentation_losses)} require model.sedimentation"
        )
    if "sedimentation" in cfg["model"] and "nnwi" not in cfg["model"]:
        raise ValueError("model.sedimentation requires model.nnwi")
    if "coalescence" in cfg["model"] and "ffnn" not in cfg["model"]:
        raise ValueError("model.coalescence requires model.ffnn")
    return cfg


def resolve_device(value):
    if value != "auto":
        return torch.device(value)
    if torch.cuda.is_available():
        return torch.device("cuda")
    # NWI currently creates one auxiliary tensor on CPU, so automatic MPS
    # selection is intentionally disabled. Explicit ``device: mps`` remains
    # available once that upstream architecture supports it fully.
    return torch.device("cpu")


def prepare(cfg):
    data_cfg = cfg["data"]
    path = Path(data_cfg["path"])
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    loader_params = {
        key: data_cfg[key]
        for key in ("batch_size", "eval_batch_size", "num_workers", "M_scale",
                    "N_scale", "coal_rate_scale", "v_scale", "split_seed",
                    "validation_fraction", "test_fraction")
        if key in data_cfg
    }
    for key in ("M_scale", "N_scale", "coal_rate_scale", "v_scale"):
        if key in loader_params:
            loader_params[key] = float(loader_params[key])
    for key in ("batch_size", "eval_batch_size", "num_workers"):
        if key in loader_params:
            loader_params[key] = int(loader_params[key])
    if "split_seed" in loader_params:
        loader_params["split_seed"] = int(loader_params["split_seed"])
    for key in ("validation_fraction", "test_fraction"):
        if key in loader_params:
            loader_params[key] = float(loader_params[key])
    nnwi_cfg = cfg["model"].get("nnwi")
    loader_params.update({
        "number_aware": nnwi_cfg.get("number_aware", True) if nnwi_cfg else False,
        "standardize_lmn": nnwi_cfg.get("standardize_lmn", True) if nnwi_cfg else False,
    })
    loaders, metadata = training_utils.setup_all_processes_dataloaders(loader_params, path)
    condensation_target = cfg["loss"].get("condensation_target", "theory")
    available = metadata.get("available_condensation_targets", ["theory", "erf"])
    if condensation_target not in available:
        raise ValueError(
            f"Condensation target {condensation_target!r} is unavailable in {path}; "
            f"choose one of {available}"
        )
    cfg["physical"] = {
        **metadata["normalization"],
        "dlnr": metadata["dlnr"],
        "rbin_median": metadata["rbin_median"],
        "lmn_clip": metadata["lmn_clip"],
    }
    return loaders, metadata


def run_epoch(model, loader, cfg, weights, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    sums, raw_sums, count = {}, {}, 0
    context = torch.enable_grad() if training else torch.no_grad()
    with context:
        for batch in loader:
            n = batch["M"].shape[0]
            batch = training_utils.move_batch_to_device(batch, device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            total, weighted, raw = compute_unified_loss(model, batch, cfg, device, weights)
            if not torch.isfinite(total):
                raise FloatingPointError("Non-finite total loss encountered")
            if training:
                total.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
                optimizer.step()
            count += n
            for name, value in weighted.items():
                sums[name] = sums.get(name, 0.0) + float(value.detach()) * n
            for name, value in raw.items():
                raw_sums[name] = raw_sums.get(name, 0.0) + float(value.detach()) * n
    return ({k: v / count for k, v in sums.items()},
            {k: v / count for k, v in raw_sums.items()})


def create_stage_optimizer(model, stage):
    """Create AdamW groups while exempting the NNWI encoder from weight decay."""
    learning_rate = float(stage["learning_rate"])
    weight_decay = float(stage.get("weight_decay", 0.0))
    nnwi_encoder = model.nnwi.encoder if model.nnwi is not None else None
    encoder_parameters = (
        [parameter for parameter in nnwi_encoder.parameters() if parameter.requires_grad]
        if nnwi_encoder is not None else []
    )
    encoder_parameter_ids = {id(parameter) for parameter in encoder_parameters}
    other_parameters = [
        parameter for parameter in model.parameters()
        if parameter.requires_grad and id(parameter) not in encoder_parameter_ids
    ]

    parameter_groups = []
    if encoder_parameters:
        parameter_groups.append({
            "name": "nnwi_encoder",
            "params": encoder_parameters,
            "weight_decay": 0.0,
        })
    if other_parameters:
        parameter_groups.append({
            "name": "other",
            "params": other_parameters,
            "weight_decay": weight_decay,
        })
    if not parameter_groups:
        raise ValueError("The model has no trainable parameters")
    return torch.optim.AdamW(parameter_groups, lr=learning_rate)


def train_stages(model, loaders, cfg, device):
    history, global_epoch = [], 0
    for stage_index, stage in enumerate(cfg["stages"]):
        name = stage.get("name", f"stage_{stage_index + 1}")
        weights = stage["weights"]
        optimizer = create_stage_optimizer(model, stage)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=0.5, patience=max(1, int(stage.get("lr_patience", 5)))
        )
        best_state, best_loss, stale = None, float("inf"), 0
        print(f"\nStage {stage_index + 1}/{len(cfg['stages'])}: {name}")
        for local_epoch in range(int(stage["epochs"])):
            train_weighted, train_raw = run_epoch(
                model, loaders["train"], cfg, weights, device, optimizer
            )
            val_weighted, val_raw = run_epoch(
                model, loaders["validate"], cfg, weights, device
            )
            val_total = val_weighted["total"]
            scheduler.step(val_total)
            row = {
                "epoch": global_epoch, "stage": name, "stage_epoch": local_epoch,
                "learning_rate": optimizer.param_groups[0]["lr"],
                **{f"train_{k}": v for k, v in train_weighted.items()},
                **{f"val_{k}": v for k, v in val_weighted.items()},
                **{f"train_raw_{k}": v for k, v in train_raw.items()},
                **{f"val_raw_{k}": v for k, v in val_raw.items()},
            }
            history.append(row)
            print(f"  epoch {local_epoch + 1:03d}/{stage['epochs']}: "
                  f"train={train_weighted['total']:.4e} val={val_total:.4e}")
            global_epoch += 1
            if val_total < best_loss:
                best_loss, stale = val_total, 0
                best_state = copy.deepcopy(model.state_dict())
            else:
                stale += 1
            if stale >= int(stage.get("patience", stage["epochs"])):
                print(f"  early stopping; restoring best {name} checkpoint")
                break
        if best_state is not None:
            model.load_state_dict(best_state)
    return history


def save_history(history, output_dir):
    keys = sorted({key for row in history for key in row})
    with open(output_dir / "history.csv", "w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        writer.writerows(history)
    with open(output_dir / "history.json", "w", encoding="utf-8") as stream:
        json.dump(history, stream, indent=2)


def plot_history(history, output_dir, dpi):
    epochs = np.asarray([row["epoch"] for row in history])
    fig, axes = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
    axes[0].semilogy(epochs, [row["train_total"] for row in history], label="train")
    axes[0].semilogy(epochs, [row["val_total"] for row in history], label="validation")
    axes[0].set(ylabel="weighted total loss", title="Staged training history")
    weighted_prefix = "val_"
    excluded_validation_keys = {"val_total"}
    weighted_names = sorted(
        key[len(weighted_prefix):]
        for row in history
        for key in row
        if key.startswith(weighted_prefix)
        and not key.startswith("val_raw_")
        and key not in excluded_validation_keys
    )
    weighted_names = sorted(set(weighted_names))
    for name in weighted_names:
        values = np.asarray([row.get(f"val_{name}", np.nan) for row in history])
        # Zero-weight terms are intentionally omitted from log plots. Terms
        # activated in later stages remain NaN before their first active epoch.
        values = np.where(values > 0, values, np.nan)
        if np.isfinite(values).any():
            axes[1].semilogy(epochs, values, label=name)
    stage_starts = {}
    for row in history:
        stage_starts.setdefault(row["stage"], row["epoch"])
    for ax in axes:
        for stage, start in stage_starts.items():
            ax.axvline(start, color="0.7", linewidth=0.8)
            if ax is axes[0]:
                ax.text(start, ax.get_ylim()[1], stage, rotation=90, va="top", fontsize=8)
        ax.grid(alpha=0.25)
        handles, labels = ax.get_legend_handles_labels()
        if handles:
            ax.legend(fontsize=8, ncol=3)
    axes[1].set(xlabel="global epoch", ylabel="weighted validation contribution")
    fig.tight_layout()
    fig.savefig(output_dir / "training_curves.png", dpi=dpi)
    plt.close(fig)


def projection_tensors(model, arrays, ids, cfg):
    batch = {
        key: torch.as_tensor(value[ids], dtype=torch.float32)
        for key, value in arrays.items() if key != "sample_index"
    }
    x = model.mass_state(batch)
    coal_target, sed_target = _tendency_targets(batch, cfg)
    z_ff = model.ffnn.encoder(x)
    coal_z = model.coalescence(z_ff)
    _, coal_pred = torch.func.jvp(model.ffnn.decoder, (z_ff,), (coal_z,))
    z_nw = model.encode_nnwi(x, batch["N"])
    sed_z = model.sedimentation(z_nw)
    _, sed_pred = torch.func.jvp(model.decode_nnwi, (z_nw,), (sed_z,))
    return batch, x, z_ff, coal_target, coal_pred, sed_target, sed_pred


def coalescence_projection_tensors(model, arrays, ids, cfg):
    """Build coalescence targets and decoder-JVP predictions without NNWI."""
    batch = {
        key: torch.as_tensor(value[ids], dtype=torch.float32)
        for key, value in arrays.items()
        if key not in ("sample_index", "next_dmdlnr")
    }
    x = model.mass_state(batch)
    coal_target, _ = _tendency_targets(batch, cfg)
    z_ff = model.ffnn.encoder(x)
    coal_z = model.coalescence(z_ff)
    _, coal_pred = torch.func.jvp(model.ffnn.decoder, (z_ff,), (coal_z,))
    return batch, x, z_ff, coal_target, coal_pred


def collect_error_distributions(model, arrays, cfg, max_samples):
    """Collect absolute RMSEs and relative integrated-L1 errors per sample."""
    n = min(len(arrays["M"]), int(max_samples))
    process_errors = {"coalescence": [], "condensation": [], "sedimentation": []}
    process_relative_errors = {
        "coalescence": [], "condensation": [], "sedimentation": [],
    }
    reconstruction_errors = {
        "FFNN": [], "NNWI": [], "FFNN → NNWI": [], "NNWI → FFNN": [],
    }
    reconstruction_relative_errors = {
        "FFNN": [], "NNWI": [], "FFNN → NNWI": [], "NNWI → FFNN": [],
    }

    def append_errors(absolute, relative, name, prediction, target):
        error = prediction - target
        absolute[name].append(
            torch.mean(error ** 2, dim=(-2, -1)).sqrt().detach()
        )
        # Use absolute target magnitude rather than the signed integral. In
        # particular, the signed coalescence tendency integrates to nearly zero.
        denominator = torch.sum(torch.abs(target), dim=(-2, -1))
        numerator = torch.sum(torch.abs(error), dim=(-2, -1))
        relative[name].append(
            torch.where(
                denominator > 0,
                numerator / denominator,
                torch.full_like(denominator, torch.nan),
            ).detach()
        )

    for start in range(0, n, 256):
        ids = np.arange(start, min(start + 256, n))
        batch, x, z_ff, ct, cp, st, sp = projection_tensors(model, arrays, ids, cfg)
        z_nw = model.encode_nnwi(x, batch["N"])

        append_errors(
            process_errors, process_relative_errors, "coalescence", cp, ct
        )
        append_errors(
            process_errors, process_relative_errors, "sedimentation", sp, st
        )

        # Analytic NNWI condensation tendency and its decoder-JVP projection.
        temperature = batch["temp"].reshape(-1, 1, 1)
        saturation = batch["rh"].reshape(-1, 1, 1)
        radius = torch.as_tensor(
            cfg["physical"]["rbin_median"], dtype=x.dtype
        ).reshape(1, 1, -1)
        cond_z = compute_dhdt(
            z_nw, temperature, saturation, radius,
            model.nnwi.encoder, model.decode_nnwi,
            m_scale=cfg["physical"]["M_scale"],
        )
        _, cond_prediction = torch.func.jvp(model.decode_nnwi, (z_nw,), (cond_z,))
        dlnr = torch.as_tensor(cfg["physical"]["dlnr"], dtype=x.dtype).reshape(1, 1, -1)
        condensation_target = cfg["loss"].get("condensation_target", "theory")
        form = cfg["loss"].get("condensation_form", "eulerian")
        if condensation_target == "theory":
            reconstructed_nw = model.decode_nnwi(z_nw)
            target_physical = compute_theoretical_condensation(
                reconstructed_nw.detach() * cfg["physical"]["M_scale"] / dlnr,
                temperature, saturation, radius, use_kohler=False, form=form,
                scheme=cfg["loss"].get("condensation_scheme", "central"),
            )
            cond_target = target_physical * dlnr / cfg["physical"]["M_scale"]
        else:
            cond_target = batch["dgdt_cond"].unsqueeze(1) * dlnr / cfg["physical"]["M_scale"]
            if form == "eulerian":
                uniform_dlnr = float(torch.log(radius[..., 1] / radius[..., 0]).item())
                cond_target = eulerian_from_lagrangian(cond_target, uniform_dlnr)
        append_errors(
            process_errors, process_relative_errors, "condensation",
            cond_prediction, cond_target,
        )

        # Direct reconstructions and valid two-autoencoder compositions. The
        # latent coordinates themselves are not interchangeable: NNWI moments
        # are positive and have a different meaning from FFNN coordinates.
        ff_reconstruction = model.ffnn.decoder(z_ff)
        nw_reconstruction = model.decode_nnwi(z_nw)
        ff_to_nw = model.decode_nnwi(
            model.encode_nnwi(ff_reconstruction, batch["N"])
        )
        nw_to_ff = model.ffnn.decoder(model.ffnn.encoder(nw_reconstruction))
        reconstructions = {
            "FFNN": ff_reconstruction,
            "NNWI": nw_reconstruction,
            "FFNN → NNWI": ff_to_nw,
            "NNWI → FFNN": nw_to_ff,
        }
        for name, reconstruction in reconstructions.items():
            append_errors(
                reconstruction_errors, reconstruction_relative_errors,
                name, reconstruction, x,
            )

    concatenate = lambda values: torch.cat(values).numpy()
    return (
        {name: concatenate(values) for name, values in process_errors.items()},
        {name: concatenate(values) for name, values in reconstruction_errors.items()},
        {name: concatenate(values) for name, values in process_relative_errors.items()},
        {name: concatenate(values) for name, values in reconstruction_relative_errors.items()},
    )


def plot_reconstructions(model, arrays, metadata, ids, output_dir, dpi):
    with torch.no_grad():
        batch = {k: torch.as_tensor(v[ids], dtype=torch.float32) for k, v in arrays.items() if k != "sample_index"}
        x = model.mass_state(batch)
        ff = model.ffnn.decoder(model.ffnn.encoder(x))
        nw = model.decode_nnwi(model.encode_nnwi(x, batch["N"]))
    r, dlnr = metadata["rbin_median"], metadata["dlnr"]
    scale = metadata["normalization"]["M_scale"]
    fig, axes = plt.subplots(1, len(ids), figsize=(4 * len(ids), 3.6), squeeze=False)
    for j, sample_id in enumerate(ids):
        ax = axes[0, j]
        ax.step(r, (x[j, 0] * scale / dlnr).detach().numpy(), where="mid", label="test")
        ax.step(r, (ff[j, 0] * scale / dlnr).detach().numpy(), where="mid", label="FFNN", linestyle="--")
        ax.step(r, (nw[j, 0] * scale / dlnr).detach().numpy(), where="mid", label="NNWI", linestyle=":")
        ax.set(xscale="log", title=f"sample {sample_id}", xlabel="r (m)")
        ax.grid(alpha=.25)
    axes[0, 0].set_ylabel(r"dm/dlnr (kg m$^{-3}$)")
    axes[0, 0].legend()
    fig.tight_layout(); fig.savefig(output_dir / "test_reconstructions.png", dpi=dpi); plt.close(fig)


def plot_ffnn_reconstructions(model, arrays, metadata, ids, output_dir, dpi):
    """Plot the only reconstruction available in a coalescence-only model."""
    with torch.no_grad():
        batch = {
            key: torch.as_tensor(value[ids], dtype=torch.float32)
            for key, value in arrays.items()
            if key not in ("sample_index", "next_dmdlnr")
        }
        x = model.mass_state(batch)
        reconstruction = model.ffnn.decoder(model.ffnn.encoder(x))
    radius = metadata["rbin_median"]
    dlnr = torch.as_tensor(metadata["dlnr"], dtype=x.dtype)
    scale = metadata["normalization"]["M_scale"]
    fig, axes = plt.subplots(1, len(ids), figsize=(4 * len(ids), 3.6), squeeze=False)
    for column, sample_id in enumerate(ids):
        ax = axes[0, column]
        ax.step(radius, (x[column, 0] * scale / dlnr).numpy(), where="mid", label="test")
        ax.step(
            radius, (reconstruction[column, 0] * scale / dlnr).numpy(),
            where="mid", label="FFNN", linestyle="--",
        )
        ax.set(xscale="log", title=f"sample {sample_id}", xlabel="r (m)")
        ax.grid(alpha=.25)
    axes[0, 0].set_ylabel(r"dm/dlnr (kg m$^{-3}$)")
    axes[0, 0].legend()
    fig.tight_layout()
    fig.savefig(output_dir / "test_reconstructions.png", dpi=dpi)
    plt.close(fig)


def plot_nnwi_reconstructions(model, arrays, metadata, ids, output_dir, dpi):
    """Plot NNWI reconstructions for runs without an FFNN representation."""
    with torch.no_grad():
        batch = {
            key: torch.as_tensor(value[ids], dtype=torch.float32)
            for key, value in arrays.items()
            if key not in ("sample_index", "next_dmdlnr")
        }
        x = model.mass_state(batch)
        reconstruction = model.decode_nnwi(model.encode_nnwi(x, batch["N"]))
    radius = metadata["rbin_median"]
    dlnr = torch.as_tensor(metadata["dlnr"], dtype=x.dtype)
    scale = metadata["normalization"]["M_scale"]
    fig, axes = plt.subplots(1, len(ids), figsize=(4 * len(ids), 3.6), squeeze=False)
    for column, sample_id in enumerate(ids):
        ax = axes[0, column]
        ax.step(radius, (x[column, 0] * scale / dlnr).numpy(), where="mid", label="test")
        ax.step(
            radius, (reconstruction[column, 0] * scale / dlnr).numpy(),
            where="mid", label="NNWI", linestyle="--",
        )
        ax.set(xscale="log", title=f"sample {sample_id}", xlabel="r (m)")
        ax.grid(alpha=.25)
    axes[0, 0].set_ylabel(r"dm/dlnr (kg m$^{-3}$)")
    axes[0, 0].legend()
    fig.tight_layout()
    fig.savefig(output_dir / "test_reconstructions.png", dpi=dpi)
    plt.close(fig)


def sedimentation_projection_tensors(model, arrays, ids, cfg):
    """Build sedimentation targets and decoder-JVP predictions in NNWI space."""
    batch = {
        key: torch.as_tensor(value[ids], dtype=torch.float32)
        for key, value in arrays.items()
        if key not in ("sample_index", "next_dmdlnr")
    }
    x = model.mass_state(batch)
    _, target = _tendency_targets(batch, cfg)
    z_nw = model.encode_nnwi(x, batch["N"])
    prediction_z = model.sedimentation(z_nw)
    _, prediction = torch.func.jvp(
        model.decode_nnwi, (z_nw,), (prediction_z,)
    )
    return batch, x, z_nw, target, prediction, prediction_z


def implied_terminal_velocity(flux, spectrum, minimum_fraction=1.0e-6):
    """Diagnose fall speed while masking bins with negligible mass spectrum."""
    if minimum_fraction < 0.0:
        raise ValueError("minimum_fraction must be nonnegative")
    peak = spectrum.amax(dim=-1, keepdim=True)
    threshold = peak * minimum_fraction
    valid = (spectrum > threshold) & (spectrum > 0.0)
    return torch.where(valid, flux / spectrum, torch.full_like(flux, torch.nan))


def plot_sedimentation_projection(model, arrays, metadata, ids, cfg, output_dir, dpi):
    """Plot mass spectra, physical mass fluxes, and implied terminal velocities."""
    _, x, z_nw, target, prediction, _ = sedimentation_projection_tensors(
        model, arrays, ids, cfg
    )
    reconstruction = model.decode_nnwi(z_nw).detach()
    radius = metadata["rbin_median"]
    dlnr = torch.as_tensor(metadata["dlnr"], dtype=x.dtype)
    scale = metadata["normalization"]["M_scale"]
    velocity_scale = metadata["normalization"]["v_scale"]
    data_spectrum = x.detach() * scale / dlnr
    reconstructed_spectrum = reconstruction * scale / dlnr
    target_flux = target.detach() * scale * velocity_scale / dlnr
    predicted_flux = prediction.detach() * scale * velocity_scale / dlnr
    minimum_fraction = float(
        cfg["diagnostics"].get("velocity_psd_fraction_threshold", 1.0e-6)
    )
    target_velocity = implied_terminal_velocity(
        target_flux, data_spectrum, minimum_fraction
    )
    # Deliberately divide modeled flux by the modeled reconstruction. Using the
    # data spectrum here would hide whether the learned flux/reconstruction pair
    # implies a physically feasible terminal velocity.
    predicted_velocity = implied_terminal_velocity(
        predicted_flux, reconstructed_spectrum, minimum_fraction
    )
    fig, axes = plt.subplots(
        3, len(ids), figsize=(4 * len(ids), 10), squeeze=False, sharex="col"
    )
    for column, sample_id in enumerate(ids):
        axes[0, column].step(
            radius, data_spectrum[column, 0], where="mid", label="target"
        )
        axes[0, column].step(
            radius, reconstructed_spectrum[column, 0],
            where="mid", linestyle="--", label="reconstruction",
        )
        axes[0, column].set(title=f"sample {sample_id}", xscale="log")
        axes[1, column].step(
            radius, target_flux[column, 0], where="mid", label="target flux"
        )
        axes[1, column].step(
            radius, predicted_flux[column, 0], where="mid",
            linestyle="--", label="projected flux",
        )
        axes[2, column].step(
            radius, target_velocity[column, 0], where="mid", label="target $v_t$"
        )
        axes[2, column].step(
            radius, predicted_velocity[column, 0], where="mid",
            linestyle="--", label="implied projected $v_t$",
        )
        axes[2, column].axhline(0.0, color="0.5", linewidth=.7)
        axes[2, column].set(xscale="log", xlabel="r (m)")
        for ax in axes[:, column]:
            ax.grid(alpha=.25)
    axes[0, 0].set_ylabel(r"dm/dlnr (kg m$^{-3}$)")
    axes[1, 0].set_ylabel(r"$v_t$ mass flux (kg m$^{-2}$ s$^{-1}$ per ln r)")
    axes[2, 0].set_ylabel(r"implied $v_t$ (m s$^{-1}$)")
    axes[0, 0].legend()
    axes[1, 0].legend()
    axes[2, 0].legend()
    fig.suptitle("Sedimentation mass-flux projection and implied terminal velocity")
    fig.tight_layout()
    fig.savefig(output_dir / "test_sedimentation_projection.png", dpi=dpi)
    plt.close(fig)


def plot_sedimentation_latent_tendency_parity(model, arrays, cfg, output_dir, dpi):
    """Plot target versus modeled sedimentation tendencies in NNWI space."""
    n = min(len(arrays["M"]), int(cfg["diagnostics"].get("max_scatter_samples", 2000)))
    actual, predicted, masses = [], [], []
    for start in range(0, n, 256):
        ids = np.arange(start, min(start + 256, n))
        batch, x, _, target, _, prediction_z = sedimentation_projection_tensors(
            model, arrays, ids, cfg
        )

        def encode_mass(mass):
            return model.encode_nnwi(mass, batch["N"])

        _, actual_z = torch.func.jvp(encode_mass, (x,), (target,))
        actual.append(actual_z.reshape(-1, actual_z.shape[-1]).detach())
        predicted.append(prediction_z.reshape(-1, prediction_z.shape[-1]).detach())
        masses.append(batch["M"] * cfg["physical"]["M_scale"])
    actual = torch.cat(actual).numpy()
    predicted = torch.cat(predicted).numpy()
    mass = torch.cat(masses).numpy()
    norm = mcolors.LogNorm(vmin=mass[mass > 0].min(), vmax=mass.max())
    latent_dim = actual.shape[1]
    columns = min(3, latent_dim)
    rows = int(np.ceil(latent_dim / columns))
    fig, axes = plt.subplots(rows, columns, figsize=(4.4 * columns, 4 * rows), squeeze=False,
                             constrained_layout=True)
    scatter = None
    for coordinate, ax in enumerate(axes.ravel()):
        if coordinate >= latent_dim:
            ax.axis("off"); continue
        truth, estimate = actual[:, coordinate], predicted[:, coordinate]
        scatter = ax.scatter(truth, estimate, c=mass, norm=norm, cmap="viridis",
                             s=9, alpha=.55, linewidths=0, rasterized=True)
        finite = np.isfinite(truth) & np.isfinite(estimate)
        lower = min(truth[finite].min(), estimate[finite].min())
        upper = max(truth[finite].max(), estimate[finite].max())
        padding = .04 * max(upper - lower, abs(upper), 1e-12)
        lower, upper = lower - padding, upper + padding
        ax.plot([lower, upper], [lower, upper], "k--", linewidth=1)
        ax.set_xlim(lower, upper); ax.set_ylim(lower, upper)
        denominator = np.sum((truth[finite] - truth[finite].mean()) ** 2)
        r2 = 1 - np.sum((estimate[finite] - truth[finite]) ** 2) / denominator if denominator > 0 else np.nan
        ax.set(title=f"Coordinate {coordinate + 1}\n$R^2={r2:.3f}$",
               xlabel="Target latent tendency", ylabel="Modeled latent tendency")
        ax.grid(alpha=.2)
    colorbar = fig.colorbar(scatter, ax=axes.ravel().tolist(), location="top", shrink=.8, pad=.03)
    colorbar.set_label(r"Total mass (kg m$^{-3}$)")
    fig.suptitle("Held-out sedimentation latent tendency parity", fontsize=15)
    fig.savefig(output_dir / "test_latent_tendency_parity.png", dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def plot_process_projections(model, arrays, metadata, ids, cfg, output_dir, dpi):
    _, _, _, ct, cp, st, sp = projection_tensors(model, arrays, ids, cfg)
    r = metadata["rbin_median"]
    labels = [(ct, cp, "coalescence", "FFNN"), (st, sp, "sedimentation", "NNWI")]
    for target, prediction, process, space in labels:
        fig, axes = plt.subplots(1, len(ids), figsize=(4 * len(ids), 3.6), squeeze=False)
        for j, sample_id in enumerate(ids):
            ax = axes[0, j]
            ax.step(r, target[j, 0].detach(), where="mid", label="target")
            ax.step(r, prediction[j, 0].detach(), where="mid", label="projected", linestyle="--")
            ax.axhline(0, color="0.6", linewidth=.7)
            ax.set(xscale="log", title=f"sample {sample_id}", xlabel="r (m)")
            ax.grid(alpha=.25)
        axes[0, 0].set_ylabel("scaled bin operator")
        axes[0, 0].legend()
        fig.suptitle(f"{process.title()} projection in {space} space")
        fig.tight_layout(); fig.savefig(output_dir / f"test_{process}_projection.png", dpi=dpi); plt.close(fig)


def plot_coalescence_projection(model, arrays, metadata, ids, cfg, output_dir, dpi):
    """Plot FFNN reconstructions and coalescence projections together."""
    _, x, z_ff, target, prediction = coalescence_projection_tensors(
        model, arrays, ids, cfg
    )
    reconstruction = model.ffnn.decoder(z_ff).detach()
    radius = metadata["rbin_median"]
    dlnr = torch.as_tensor(metadata["dlnr"], dtype=x.dtype)
    mass_scale = metadata["normalization"]["M_scale"]
    fig, axes = plt.subplots(
        2, len(ids), figsize=(4 * len(ids), 7.0), squeeze=False,
        sharex="col",
    )
    for column, sample_id in enumerate(ids):
        recon_ax = axes[0, column]
        recon_ax.step(
            radius, (x[column, 0] * mass_scale / dlnr).detach(),
            where="mid", label="target",
        )
        recon_ax.step(
            radius, (reconstruction[column, 0] * mass_scale / dlnr),
            where="mid", label="reconstruction", linestyle="--",
        )
        recon_ax.set(title=f"sample {sample_id}", xscale="log")
        recon_ax.grid(alpha=.25)

        tendency_ax = axes[1, column]
        tendency_ax.step(
            radius, target[column, 0].detach(), where="mid", label="target"
        )
        tendency_ax.step(
            radius, prediction[column, 0].detach(), where="mid",
            label="projected", linestyle="--",
        )
        tendency_ax.axhline(0, color="0.6", linewidth=.7)
        tendency_ax.set(xscale="log", xlabel="r (m)")
        tendency_ax.grid(alpha=.25)
    axes[0, 0].set_ylabel(r"dm/dlnr (kg m$^{-3}$)")
    axes[1, 0].set_ylabel("scaled bin operator")
    axes[0, 0].legend()
    axes[1, 0].legend()
    fig.suptitle("Coalescence projection in FFNN space")
    fig.tight_layout()
    fig.savefig(output_dir / "test_coalescence_projection.png", dpi=dpi)
    plt.close(fig)


def plot_latent_tendency_parity(model, arrays, cfg, output_dir, dpi):
    """Plot target versus modeled latent tendencies for all three processes."""
    n = min(
        len(arrays["M"]),
        int(cfg["diagnostics"].get("max_scatter_samples", 2000)),
    )
    actual = {name: [] for name in ("coalescence", "condensation", "sedimentation")}
    predicted = {name: [] for name in actual}
    masses, supersaturations = [], []

    for start in range(0, n, 256):
        ids = np.arange(start, min(start + 256, n))
        batch = {
            key: torch.as_tensor(value[ids], dtype=torch.float32)
            for key, value in arrays.items()
            if key not in ("sample_index", "next_dmdlnr")
        }
        x = model.mass_state(batch)
        coal_target, sed_target = _tendency_targets(batch, cfg)

        z_ff = model.ffnn.encoder(x)
        coal_prediction = model.coalescence(z_ff)
        _, coal_actual = torch.func.jvp(
            model.ffnn.encoder, (x,), (coal_target,)
        )

        def encode_nnwi_mass(mass_state):
            return model.encode_nnwi(mass_state, batch["N"])

        z_nw = encode_nnwi_mass(x)
        sed_prediction = model.sedimentation(z_nw)
        _, sed_actual = torch.func.jvp(
            encode_nnwi_mass, (x,), (sed_target,)
        )

        temperature = batch["temp"].reshape(-1, 1, 1)
        saturation = batch["rh"].reshape(-1, 1, 1)
        radius = torch.as_tensor(
            cfg["physical"]["rbin_median"], dtype=x.dtype
        ).reshape(1, 1, -1)
        cond_prediction = compute_dhdt(
            z_nw, temperature, saturation, radius,
            model.nnwi.encoder, model.decode_nnwi,
            m_scale=cfg["physical"]["M_scale"],
        )
        dlnr = torch.as_tensor(
            cfg["physical"]["dlnr"], dtype=x.dtype
        ).reshape(1, 1, -1)
        form = cfg["loss"].get("condensation_form", "eulerian")
        if cfg["loss"].get("condensation_target", "theory") == "theory":
            reconstructed = model.decode_nnwi(z_nw)
            cond_physical = compute_theoretical_condensation(
                reconstructed.detach() * cfg["physical"]["M_scale"] / dlnr,
                temperature, saturation, radius, use_kohler=False, form=form,
                scheme=cfg["loss"].get("condensation_scheme", "central"),
            )
            cond_target = cond_physical * dlnr / cfg["physical"]["M_scale"]
        else:
            cond_target = (
                batch["dgdt_cond"].unsqueeze(1) * dlnr
                / cfg["physical"]["M_scale"]
            )
            if form == "eulerian":
                uniform_dlnr = float(torch.log(radius[..., 1] / radius[..., 0]).item())
                cond_target = eulerian_from_lagrangian(cond_target, uniform_dlnr)
        # NNWI is linear, so encoding a tendency gives its latent tendency.
        cond_actual = model.nnwi.encoder(cond_target)

        # Plot the three shape coordinates and total mass. The appended total
        # number coordinate in number-aware NNWI states is intentionally omitted.
        for name, target, estimate in (
            ("coalescence", coal_actual, coal_prediction),
            ("condensation", cond_actual, cond_prediction[..., :4]),
            ("sedimentation", sed_actual[..., :4], sed_prediction[..., :4]),
        ):
            actual[name].append(target[..., :4].reshape(-1, 4).detach())
            predicted[name].append(estimate[..., :4].reshape(-1, 4).detach())
        masses.append(batch["M"].detach() * cfg["physical"]["M_scale"])
        supersaturations.append((batch["rh"].detach() - 1.0) * 100.0)

    actual = {name: torch.cat(values).numpy() for name, values in actual.items()}
    predicted = {name: torch.cat(values).numpy() for name, values in predicted.items()}
    mass = torch.cat(masses).numpy()
    supersaturation = torch.cat(supersaturations).numpy()
    positive_mass = mass[mass > 0]
    mass_norm = mcolors.LogNorm(vmin=positive_mass.min(), vmax=positive_mass.max())
    max_abs_supersaturation = max(float(np.max(np.abs(supersaturation))), 1.0e-6)
    saturation_norm = mcolors.TwoSlopeNorm(
        vmin=-max_abs_supersaturation, vcenter=0.0, vmax=max_abs_supersaturation
    )

    fig, axes = plt.subplots(4, 3, figsize=(13, 14), constrained_layout=True)
    processes = ("coalescence", "condensation", "sedimentation")
    scatters = []
    for column, process in enumerate(processes):
        colors = supersaturation if process == "condensation" else mass
        norm = saturation_norm if process == "condensation" else mass_norm
        cmap = "RdBu" if process == "condensation" else "viridis"
        for coordinate in range(4):
            ax = axes[coordinate, column]
            x_values = actual[process][:, coordinate]
            y_values = predicted[process][:, coordinate]
            scatter = ax.scatter(
                x_values, y_values, c=colors, norm=norm, cmap=cmap,
                s=9, alpha=0.55, linewidths=0, rasterized=True,
            )
            finite = np.isfinite(x_values) & np.isfinite(y_values)
            if finite.any():
                lower = min(x_values[finite].min(), y_values[finite].min())
                upper = max(x_values[finite].max(), y_values[finite].max())
                padding = 0.04 * max(upper - lower, abs(upper), 1.0e-12)
                lower, upper = lower - padding, upper + padding
                ax.plot([lower, upper], [lower, upper], "k--", linewidth=1)
                ax.set_xlim(lower, upper); ax.set_ylim(lower, upper)
                denominator = np.sum((x_values[finite] - x_values[finite].mean()) ** 2)
                r_squared = (
                    1.0 - np.sum((y_values[finite] - x_values[finite]) ** 2) / denominator
                    if denominator > 0 else np.nan
                )
            else:
                r_squared = np.nan
            coordinate_name = f"coordinate {coordinate + 1}" if coordinate < 3 else "total mass"
            ax.set_title(f"{process.title()} — {coordinate_name}\n$R^2={r_squared:.3f}$")
            if coordinate == 3:
                ax.set_xlabel("Target latent tendency")
            if column == 0:
                ax.set_ylabel("Modeled latent tendency")
            ax.grid(alpha=0.2)
        scatters.append(scatter)

    for column, (process, scatter) in enumerate(zip(processes, scatters)):
        label = (
            "Supersaturation RH − 100% (%)"
            if process == "condensation"
            else r"Total mass (kg m$^{-3}$)"
        )
        colorbar = fig.colorbar(
            scatter, ax=axes[:, column], location="top", shrink=0.82, pad=0.015
        )
        colorbar.set_label(label)
    fig.suptitle("Held-out latent tendency parity", fontsize=15)
    fig.savefig(output_dir / "test_latent_tendency_parity.png", dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def plot_coalescence_latent_tendency_parity(model, arrays, cfg, output_dir, dpi):
    """Plot target versus modeled tendencies for every FFNN latent coordinate."""
    n = min(
        len(arrays["M"]),
        int(cfg["diagnostics"].get("max_scatter_samples", 2000)),
    )
    actual, predicted, masses = [], [], []
    for start in range(0, n, 256):
        ids = np.arange(start, min(start + 256, n))
        batch = {
            key: torch.as_tensor(value[ids], dtype=torch.float32)
            for key, value in arrays.items()
            if key not in ("sample_index", "next_dmdlnr")
        }
        x = model.mass_state(batch)
        coal_target, _ = _tendency_targets(batch, cfg)
        z_ff = model.ffnn.encoder(x)
        coal_prediction = model.coalescence(z_ff)
        _, coal_actual = torch.func.jvp(
            model.ffnn.encoder, (x,), (coal_target,)
        )
        actual.append(coal_actual.reshape(-1, coal_actual.shape[-1]).detach())
        predicted.append(
            coal_prediction.reshape(-1, coal_prediction.shape[-1]).detach()
        )
        masses.append(batch["M"].detach() * cfg["physical"]["M_scale"])

    actual = torch.cat(actual).numpy()
    predicted = torch.cat(predicted).numpy()
    mass = torch.cat(masses).numpy()
    positive_mass = mass[mass > 0]
    mass_norm = mcolors.LogNorm(vmin=positive_mass.min(), vmax=positive_mass.max())
    latent_dim = actual.shape[1]
    n_columns = min(3, latent_dim)
    n_rows = int(np.ceil(latent_dim / n_columns))
    fig, axes = plt.subplots(
        n_rows, n_columns, figsize=(4.4 * n_columns, 4.0 * n_rows),
        squeeze=False, constrained_layout=True,
    )
    scatter = None
    for coordinate, ax in enumerate(axes.ravel()):
        if coordinate >= latent_dim:
            ax.axis("off")
            continue
        x_values = actual[:, coordinate]
        y_values = predicted[:, coordinate]
        scatter = ax.scatter(
            x_values, y_values, c=mass, norm=mass_norm, cmap="viridis",
            s=9, alpha=.55, linewidths=0, rasterized=True,
        )
        finite = np.isfinite(x_values) & np.isfinite(y_values)
        if finite.any():
            lower = min(x_values[finite].min(), y_values[finite].min())
            upper = max(x_values[finite].max(), y_values[finite].max())
            padding = .04 * max(upper - lower, abs(upper), 1.0e-12)
            lower, upper = lower - padding, upper + padding
            ax.plot([lower, upper], [lower, upper], "k--", linewidth=1)
            ax.set_xlim(lower, upper)
            ax.set_ylim(lower, upper)
            denominator = np.sum(
                (x_values[finite] - x_values[finite].mean()) ** 2
            )
            r_squared = (
                1.0 - np.sum((y_values[finite] - x_values[finite]) ** 2)
                / denominator
                if denominator > 0 else np.nan
            )
        else:
            r_squared = np.nan
        ax.set(
            title=f"Coordinate {coordinate + 1}\n$R^2={r_squared:.3f}$",
            xlabel="Target latent tendency",
            ylabel="Modeled latent tendency",
        )
        ax.grid(alpha=.2)
    if scatter is not None:
        colorbar = fig.colorbar(
            scatter, ax=axes.ravel().tolist(), location="top", shrink=.8,
            pad=.03,
        )
        colorbar.set_label(r"Total mass (kg m$^{-3}$)")
    fig.suptitle("Held-out coalescence latent tendency parity", fontsize=15)
    fig.savefig(
        output_dir / "test_latent_tendency_parity.png",
        dpi=dpi, bbox_inches="tight",
    )
    plt.close(fig)


def plot_coalescence_rollout(model, arrays, metadata, ids, cfg, output_dir, dpi):
    batch = {k: torch.as_tensor(v[ids], dtype=torch.float32) for k, v in arrays.items() if k != "sample_index"}
    z = model.ffnn.encoder(model.mass_state(batch))
    duration = int(cfg["diagnostics"].get("coalescence_duration_seconds", 300))
    dt_seconds = float(cfg["diagnostics"].get("coalescence_dt_seconds", 1.0))
    plot_interval = int(cfg["diagnostics"].get("coalescence_plot_interval_seconds", 60))
    if duration <= 0 or dt_seconds <= 0 or plot_interval <= 0:
        raise ValueError("Coalescence duration, dt, and plot interval must be positive")
    if duration % plot_interval:
        raise ValueError("coalescence_duration_seconds must be divisible by its plot interval")
    n_steps = int(round(duration / dt_seconds))
    plot_steps = {
        int(round(time / dt_seconds)): time
        for time in range(0, duration + 1, plot_interval)
    }
    if max(plot_steps) > n_steps:
        raise ValueError("Coalescence plotting times exceed the integration duration")
    # The learned derivative is with respect to tau=t*coal_rate_scale.
    dt_scaled = dt_seconds * float(cfg["physical"]["coal_rate_scale"])
    states = {0: model.ffnn.decoder(z).detach()}
    for step in range(1, n_steps + 1):
        z = z + dt_scaled * model.coalescence(z)
        if step in plot_steps:
            states[plot_steps[step]] = model.ffnn.decoder(z).detach()
    r = metadata["rbin_median"]
    dlnr = torch.as_tensor(metadata["dlnr"], dtype=z.dtype)
    scale = metadata["normalization"]["M_scale"]
    fig, axes = plt.subplots(
        1, len(ids), figsize=(4 * len(ids) + 1.0, 3.8), squeeze=False,
        constrained_layout=True,
    )
    time_norm = plt.Normalize(vmin=0.0, vmax=float(duration))
    color_map = plt.cm.viridis
    for j, sample_id in enumerate(ids):
        # Source spectra are physical dmdlnr. Plot them over the colored model
        # trajectories so both observed timestamps remain easy to identify.
        initial_dmdlnr = arrays["mass_dsd"][sample_id] * (
            arrays["M"][sample_id] * scale
        ) / dlnr
        axes[0, j].step(
            r, initial_dmdlnr, color="black", linewidth=2.0, where="mid",
            label=(
                f"data t={metadata['selected_patch_time']:g} s"
                if metadata.get("selected_patch_time") is not None
                else "data initial"
            ),
            zorder=4,
        )
        if "next_dmdlnr" in arrays and metadata.get("next_patch_time") is not None:
            axes[0, j].step(
                r, arrays["next_dmdlnr"][sample_id], color="black", linewidth=2.0,
                linestyle="--", where="mid",
                label=f"data t={metadata['next_patch_time']:g} s", zorder=4,
            )
        for time_seconds, state in states.items():
            axes[0, j].step(
                r, (state[j, 0] * scale / dlnr).numpy(),
                color=color_map(time_norm(time_seconds)), linewidth=1.3, where="mid",
                zorder=2,
            )
        axes[0, j].set(xscale="log", xlabel="r (m)", title=f"sample {sample_id}")
        axes[0, j].grid(alpha=.25)
    axes[0, 0].set_ylabel(r"dm/dlnr (kg m$^{-3}$)")
    axes[0, 0].legend(fontsize=8)
    time_map = plt.cm.ScalarMappable(norm=time_norm, cmap=color_map)
    time_map.set_array([])
    colorbar = fig.colorbar(
        time_map, ax=axes.ravel().tolist(), location="right", pad=0.035,
        fraction=0.025, aspect=30,
    )
    colorbar.set_label("Coalescence rollout time (s)")
    fig.suptitle(
        f"FFNN coalescence rollout: Δt={dt_seconds:g} s, duration={duration / 60:g} min"
    )
    fig.savefig(output_dir / "test_coalescence_rollout.png", dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def plot_error_distributions(model, arrays, cfg, output_dir, dpi):
    (process_errors, reconstruction_errors,
     process_relative_errors,
     reconstruction_relative_errors) = collect_error_distributions(
         model, arrays, cfg, cfg["diagnostics"].get("max_scatter_samples", 2000)
     )
    fig, axes = plt.subplots(2, 4, figsize=(16, 7.5))
    for ax, (name, values) in zip(axes[0], process_errors.items()):
        ax.hist(values, bins=40, alpha=0.8)
        ax.axvline(np.median(values), color="k", linestyle="--", label="median")
        ax.set(title=f"{name.title()} projection error", xlabel="per-sample scaled RMSE", ylabel="count")
        ax.legend(); ax.grid(alpha=.2)
    axes[0, 3].axis("off")
    for ax, (name, values) in zip(axes[1], reconstruction_errors.items()):
        ax.hist(values, bins=40, alpha=0.8, color="tab:orange")
        ax.axvline(np.median(values), color="k", linestyle="--", label="median")
        ax.set(title=f"{name} reconstruction error", xlabel="per-sample scaled RMSE", ylabel="count")
        ax.legend(); ax.grid(alpha=.2)
    fig.suptitle("Held-out process projection and reconstruction errors")
    fig.tight_layout()
    fig.savefig(output_dir / "test_process_error_distributions.png", dpi=dpi)
    plt.close(fig)

    fig, axes = plt.subplots(2, 4, figsize=(16, 7.5))
    for ax, (name, raw_values) in zip(axes[0], process_relative_errors.items()):
        values = raw_values[np.isfinite(raw_values)]
        if values.size:
            ax.hist(values, bins=40, alpha=0.8)
            ax.axvline(np.median(values), color="k", linestyle="--", label="median")
            ax.legend()
        else:
            ax.text(0.5, 0.5, "undefined\n(zero target magnitude)",
                    ha="center", va="center", transform=ax.transAxes)
        ax.set(title=f"{name.title()} relative projection error",
               xlabel=r"$\sum |\hat{y}-y|\,/\,\sum |y|$", ylabel="count")
        ax.set_xlim(0, 2)
        ax.grid(alpha=.2)
    axes[0, 3].axis("off")
    for ax, (name, raw_values) in zip(axes[1], reconstruction_relative_errors.items()):
        values = raw_values[np.isfinite(raw_values)]
        if values.size:
            ax.hist(values, bins=40, alpha=0.8, color="tab:orange")
            ax.axvline(np.median(values), color="k", linestyle="--", label="median")
            ax.legend()
        else:
            ax.text(0.5, 0.5, "undefined\n(zero target magnitude)",
                    ha="center", va="center", transform=ax.transAxes)
        ax.set(title=f"{name} relative reconstruction error",
               xlabel=r"$\sum |\hat{y}-y|\,/\,\sum |y|$", ylabel="count")
        ax.set_xlim(0, 2)
        ax.grid(alpha=.2)
    fig.suptitle("Held-out relative process projection and reconstruction errors")
    fig.tight_layout()
    fig.savefig(output_dir / "test_process_relative_error_distributions.png", dpi=dpi)
    plt.close(fig)


def plot_coalescence_error_distribution(model, arrays, cfg, output_dir, dpi):
    """Plot coalescence and FFNN errors for a coalescence-only model."""
    n = min(
        len(arrays["M"]),
        int(cfg["diagnostics"].get("max_scatter_samples", 2000)),
    )
    process_errors, process_relative = [], []
    reconstruction_errors, reconstruction_relative = [], []
    for start in range(0, n, 256):
        ids = np.arange(start, min(start + 256, n))
        _, x, z_ff, target, prediction = coalescence_projection_tensors(
            model, arrays, ids, cfg
        )
        reconstruction = model.ffnn.decoder(z_ff)
        for estimate, truth, absolute, relative in (
            (prediction, target, process_errors, process_relative),
            (reconstruction, x, reconstruction_errors, reconstruction_relative),
        ):
            error = estimate - truth
            absolute.append(torch.mean(error ** 2, dim=(-2, -1)).sqrt().detach())
            denominator = torch.sum(torch.abs(truth), dim=(-2, -1))
            numerator = torch.sum(torch.abs(error), dim=(-2, -1))
            relative.append(torch.where(
                denominator > 0,
                numerator / denominator,
                torch.full_like(denominator, torch.nan),
            ).detach())

    values = {
        "coalescence RMSE": torch.cat(process_errors).numpy(),
        "FFNN reconstruction RMSE": torch.cat(reconstruction_errors).numpy(),
        "coalescence relative L1": torch.cat(process_relative).numpy(),
        "FFNN reconstruction relative L1": torch.cat(reconstruction_relative).numpy(),
    }
    fig, axes = plt.subplots(2, 2, figsize=(10, 7.5))
    for ax, (name, raw_values) in zip(axes.ravel(), values.items()):
        finite = raw_values[np.isfinite(raw_values)]
        if finite.size:
            if "relative L1" in name:
                ax.hist(finite, bins=40, range=(0, 2), alpha=.8)
            else:
                ax.hist(finite, bins=40, alpha=.8)
            ax.axvline(np.median(finite), color="k", linestyle="--", label="median")
            ax.legend()
        ax.set(title=name, ylabel="count")
        if "relative L1" in name:
            ax.set_xlim(0, 2)
        ax.grid(alpha=.2)
    fig.tight_layout()
    fig.savefig(output_dir / "test_coalescence_error_distributions.png", dpi=dpi)
    plt.close(fig)


def generate_diagnostics(model, loaders, metadata, cfg, output_dir):
    model.cpu().eval()
    arrays = loaders["test"].dataset.arrays
    rng = np.random.default_rng(cfg["run"]["seed"])
    n = min(int(cfg["diagnostics"]["n_samples"]), len(arrays["M"]))
    ids = np.sort(rng.choice(len(arrays["M"]), n, replace=False))
    dpi = int(cfg["diagnostics"].get("dpi", 150))
    final_weights = cfg["stages"][-1]["weights"]
    condensation_active = float(final_weights.get("cond_bin", 0.0)) != 0.0
    sedimentation_active = any(
        float(final_weights.get(name, 0.0)) != 0.0
        for name in ("sed_latent", "sed_bin", "sed_nonnegative")
    )
    if model.ffnn is not None and model.nnwi is None:
        plot_ffnn_reconstructions(model, arrays, metadata, ids, output_dir, dpi)
        plot_coalescence_projection(model, arrays, metadata, ids, cfg, output_dir, dpi)
        plot_coalescence_latent_tendency_parity(
            model, arrays, cfg, output_dir, dpi
        )
    elif model.ffnn is not None and model.nnwi is not None:
        plot_reconstructions(model, arrays, metadata, ids, output_dir, dpi)
        plot_process_projections(model, arrays, metadata, ids, cfg, output_dir, dpi)
        plot_latent_tendency_parity(model, arrays, cfg, output_dir, dpi)
        plot_error_distributions(model, arrays, cfg, output_dir, dpi)
    else:
        plot_nnwi_reconstructions(model, arrays, metadata, ids, output_dir, dpi)
        if sedimentation_active:
            plot_sedimentation_projection(
                model, arrays, metadata, ids, cfg, output_dir, dpi
            )
            plot_sedimentation_latent_tendency_parity(
                model, arrays, cfg, output_dir, dpi
            )

    if model.coalescence is not None:
        plot_coalescence_rollout(model, arrays, metadata, ids, cfg, output_dir, dpi)
    if model.nnwi is None:
        plot_coalescence_error_distribution(model, arrays, cfg, output_dir, dpi)
    if model.nnwi is None:
        return
    cond_cfg = cfg["loss"]
    if condensation_active:
        for target in metadata.get("available_condensation_targets", ("erf", "theory")):
            fig = plotting.plot_condensation_projections(
                model.nnwi, ids, arrays, metadata, target=target,
                form=cond_cfg.get("condensation_form", "eulerian"),
                scheme=cond_cfg.get("condensation_scheme", "central"),
            )
            fig.savefig(output_dir / f"test_condensation_{target}_projection.png", dpi=dpi)
            plt.close(fig)
    fig = plotting.plot_nnwi_weights(model.nnwi, metadata["rbin_median"])
    fig.savefig(output_dir / "nnwi_weights.png", dpi=dpi); plt.close(fig)


def jsonable(obj):
    if isinstance(obj, dict): return {k: jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)): return [jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray): return obj.tolist()
    if isinstance(obj, np.generic): return obj.item()
    return obj


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("default.yaml"))
    parser.add_argument("--smoke-test", action="store_true", help="run one epoch per stage")
    args = parser.parse_args()
    cfg = load_config(args.config)
    if args.smoke_test:
        for stage in cfg["stages"]:
            stage["epochs"] = 1
            stage["patience"] = 1
    seed = int(cfg["run"]["seed"])
    np.random.seed(seed); torch.manual_seed(seed)
    device = resolve_device(cfg["run"].get("device", "auto"))
    loaders, metadata = prepare(cfg)
    model = UnifiedProcessModel(cfg, metadata["n_bins"]).to(device)
    print(f"Using {device}; {sum(p.numel() for p in model.parameters()):,} parameters")
    print(f"Splits: {metadata['split_sizes']}")
    history = train_stages(model, loaders, cfg, device)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = Path(cfg["run"]["output_dir"])
    if not output_dir.is_absolute(): output_dir = PROJECT_ROOT / output_dir
    output_dir = output_dir / f"{timestamp}_{cfg['run']['name']}"
    output_dir.mkdir(parents=True, exist_ok=False)
    save_history(history, output_dir)
    plot_history(history, output_dir, int(cfg["diagnostics"].get("dpi", 150)))
    final_weights = cfg["stages"][-1]["weights"]
    test_weighted, test_raw = run_epoch(model, loaders["test"], cfg, final_weights, device)
    with open(output_dir / "test_metrics.json", "w", encoding="utf-8") as stream:
        json.dump({"weighted": test_weighted, "raw": test_raw}, stream, indent=2)
    with open(output_dir / "config_resolved.yaml", "w", encoding="utf-8") as stream:
        yaml.safe_dump(jsonable(cfg), stream, sort_keys=False)
    if cfg["run"].get("save", True):
        torch.save({"model_state_dict": model.state_dict(), "config": jsonable(cfg),
                    "metadata": jsonable(metadata), "test_metrics": test_raw}, output_dir / "model.pt")
    if cfg["run"].get("plots", True):
        generate_diagnostics(model, loaders, metadata, cfg, output_dir)
    print(f"Artifacts written to {output_dir}")


if __name__ == "__main__":
    main()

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
    for stage in cfg["stages"]:
        unknown = set(stage.get("weights", {})).difference(LOSS_NAMES)
        if unknown:
            raise ValueError(f"Stage {stage.get('name')} has unknown loss weights: {sorted(unknown)}")
        if not any(float(v) != 0 for v in stage.get("weights", {}).values()):
            raise ValueError(f"Stage {stage.get('name')} has no nonzero loss weights")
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
    loader_params.update({
        "number_aware": cfg["model"]["nnwi"].get("number_aware", True),
        "standardize_lmn": cfg["model"]["nnwi"].get("standardize_lmn", True),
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


def train_stages(model, loaders, cfg, device):
    history, global_epoch = [], 0
    for stage_index, stage in enumerate(cfg["stages"]):
        name = stage.get("name", f"stage_{stage_index + 1}")
        weights = stage["weights"]
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=float(stage["learning_rate"]),
            weight_decay=float(stage.get("weight_decay", 0.0)),
        )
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
    raw_prefix = "val_raw_"
    raw_names = sorted(
        key[len(raw_prefix):]
        for row in history
        for key in row
        if key.startswith(raw_prefix)
    )
    raw_names = sorted(set(raw_names))
    for name in raw_names:
        values = np.asarray([row.get(f"val_raw_{name}", np.nan) for row in history])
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
    axes[1].set(xlabel="global epoch", ylabel="raw validation loss")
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


def collect_error_distributions(model, arrays, cfg, max_samples):
    """Collect process-projection and reconstruction RMSEs in scaled bin space."""
    n = min(len(arrays["M"]), int(max_samples))
    process_errors = {"coalescence": [], "condensation": [], "sedimentation": []}
    reconstruction_errors = {
        "FFNN": [], "NNWI": [], "FFNN → NNWI": [], "NNWI → FFNN": [],
    }
    for start in range(0, n, 256):
        ids = np.arange(start, min(start + 256, n))
        batch, x, z_ff, ct, cp, st, sp = projection_tensors(model, arrays, ids, cfg)
        z_nw = model.encode_nnwi(x, batch["N"])

        process_errors["coalescence"].append(
            torch.mean((cp - ct) ** 2, dim=(-2, -1)).sqrt().detach()
        )
        process_errors["sedimentation"].append(
            torch.mean((sp - st) ** 2, dim=(-2, -1)).sqrt().detach()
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
        process_errors["condensation"].append(
            torch.mean((cond_prediction - cond_target) ** 2, dim=(-2, -1)).sqrt().detach()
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
            reconstruction_errors[name].append(
                torch.mean((reconstruction - x) ** 2, dim=(-2, -1)).sqrt().detach()
            )

    concatenate = lambda values: torch.cat(values).numpy()
    return (
        {name: concatenate(values) for name, values in process_errors.items()},
        {name: concatenate(values) for name, values in reconstruction_errors.items()},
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
    r, dlnr = metadata["rbin_median"], metadata["dlnr"]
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
            label=f"data t={metadata['selected_patch_time']:g} s",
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
        axes[0, j].set(
            xscale="log", yscale="log", xlabel="r (m)", title=f"sample {sample_id}"
        )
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
    process_errors, reconstruction_errors = collect_error_distributions(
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


def generate_diagnostics(model, loaders, metadata, cfg, output_dir):
    model.cpu().eval()
    arrays = loaders["test"].dataset.arrays
    rng = np.random.default_rng(cfg["run"]["seed"])
    n = min(int(cfg["diagnostics"]["n_samples"]), len(arrays["M"]))
    ids = np.sort(rng.choice(len(arrays["M"]), n, replace=False))
    dpi = int(cfg["diagnostics"].get("dpi", 150))
    plot_reconstructions(model, arrays, metadata, ids, output_dir, dpi)
    plot_process_projections(model, arrays, metadata, ids, cfg, output_dir, dpi)
    plot_coalescence_rollout(model, arrays, metadata, ids, cfg, output_dir, dpi)
    plot_error_distributions(model, arrays, cfg, output_dir, dpi)
    cond_cfg = cfg["loss"]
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

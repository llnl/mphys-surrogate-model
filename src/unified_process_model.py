"""Joint FFNN/NNWI model and losses for all warm-rain processes."""

from __future__ import annotations

import torch
from torch import nn

from src import model_factory
from src.recon_condensation_losses import (
    compute_condensation_erf_term,
    compute_condensation_theory_term,
)
from src.reconstruction_losses import (
    _reconstruction_losses,
    number_reconstruction_losses,
    spectrum_kl,
)


class UnifiedProcessModel(nn.Module):
    """Two representations with process operators in their intended spaces."""

    def __init__(self, params, n_bins):
        super().__init__()
        ff = params["model"].get("ffnn")
        nw = params["model"].get("nnwi")
        coal = params["model"].get("coalescence")
        sed = params["model"].get("sedimentation")

        self.ffnn = None
        self.coalescence = None
        self.nnwi = None
        self.sedimentation = None
        if ff is not None:
            ff_params = {**params["physical"], **ff, "process": "coalescence"}
            self.ffnn = model_factory.create_model(
                "ffnn", "ffnn", "none", ff_params, n_bins
            )
            if coal is not None:
                self.coalescence = model_factory.create_dynamics(
                    coal.get("type", "nn_dzdt"), ff["latent_dim"],
                    {**coal, "process": "coalescence", "number_aware": False},
                )
        if nw is not None:
            nw_params = {
                **params["physical"],
                **nw,
                "process": "condensation",
                "number_aware": nw.get("number_aware", True),
            }
            self.nnwi = model_factory.create_model(
                "nwi", nw.get("decoder_type", "nwi_deep"), "none", nw_params, n_bins
            )
            if sed is not None:
                self.sedimentation = model_factory.create_dynamics(
                    sed.get("type", "nn_dzdt"), nw["latent_dim"],
                    {**sed, "process": "sedimentation", "number_aware": nw_params["number_aware"]},
                )

    @staticmethod
    def mass_state(batch):
        return batch["mass_dsd"].unsqueeze(1) * batch["M"].reshape(-1, 1, 1)

    def encode_nnwi(self, x, number):
        if self.nnwi is None:
            raise RuntimeError("The model has no NNWI component")
        if self.nnwi.number_aware:
            return self.nnwi.encode_with_number(x, number.reshape(-1, 1))
        return self.nnwi.encoder(x)

    def decode_nnwi(self, z):
        if self.nnwi is None:
            raise RuntimeError("The model has no NNWI component")
        return self.nnwi.decode_mass(z) if self.nnwi.number_aware else self.nnwi.decoder(z)


def _tendency_targets(batch, params):
    """Convert per-ln(r) normalized targets to scaled mass-bin operators."""
    dlnr = torch.as_tensor(
        params["physical"]["dlnr"],
        dtype=batch["mass_dsd"].dtype,
        device=batch["mass_dsd"].device,
    ).reshape(1, 1, -1)
    mass = batch["M"].reshape(-1, 1, 1)
    coal = batch["dgdt_coal"].unsqueeze(1) * mass * dlnr
    sedimentation = batch["vt_mass_flux"].unsqueeze(1) * mass * dlnr
    return coal, sedimentation


def compute_unified_loss(model, batch, params, device, weights):
    """Compute raw diagnostics and combine them with the active stage weights.

    ``*_latent`` losses train an operator in encoded space. ``*_bin`` losses
    close the encode/operator/decode commutative diagram in physical bin space.
    """
    tol = params["loss"]["tol"]
    physical = params["physical"]
    x = model.mass_state(batch)
    coal_target, sed_target = _tendency_targets(batch, params)

    active = lambda *names: any(float(weights.get(name, 0.0)) != 0.0 for name in names)

    raw = {}
    needs_ff = active("ff_recon", "recon_agreement", "coal_latent", "coal_bin")
    needs_nw = active(
        "nnwi_recon", "number_recon", "recon_agreement", "sed_latent",
        "sed_bin", "sed_nonnegative", "cond_bin",
    )
    z_ff = model.ffnn.encoder(x) if needs_ff else None
    recon_ff = model.ffnn.decoder(z_ff) if active("ff_recon", "recon_agreement") else None
    z_nw = model.encode_nnwi(x, batch["N"]) if needs_nw else None
    recon_nw = model.decode_nnwi(z_nw) if active(
        "nnwi_recon", "number_recon", "recon_agreement", "cond_bin"
    ) else None
    if active("ff_recon"):
        raw["ff_recon"] = spectrum_kl(recon_ff, batch["mass_dsd"].unsqueeze(1), tol)
    if active("nnwi_recon"):
        raw["nnwi_recon"] = spectrum_kl(recon_nw, batch["mass_dsd"].unsqueeze(1), tol)
    if active("recon_agreement"):
        raw["recon_agreement"] = spectrum_kl(recon_ff, recon_nw.detach(), tol) \
            + spectrum_kl(recon_nw, recon_ff.detach(), tol)
    if active("number_recon") and model.nnwi.number_aware:
        _, raw["number_recon"] = number_reconstruction_losses(
            model.nnwi, recon_nw, batch["number_dsd"].unsqueeze(1), tol
        )

    # Coalescence in FFNN coordinates.
    if active("coal_latent", "coal_bin"):
        coal_pred_z = model.coalescence(z_ff)
        if active("coal_latent"):
            _, coal_true_z = torch.func.jvp(model.ffnn.encoder, (x,), (coal_target,))
            raw["coal_latent"] = torch.nn.functional.mse_loss(coal_pred_z, coal_true_z)
        if active("coal_bin"):
            _, coal_pred_x = torch.func.jvp(model.ffnn.decoder, (z_ff,), (coal_pred_z,))
            raw["coal_bin"] = torch.nn.functional.mse_loss(coal_pred_x, coal_target)

    # Sedimentation in NNWI coordinates. N is held fixed for the flux JVP.
    def encode_nw_mass(mass):
        return model.encode_nnwi(mass, batch["N"])

    if active("sed_latent", "sed_bin", "sed_nonnegative"):
        sed_pred_z = model.sedimentation(z_nw)
        if active("sed_latent"):
            _, sed_true_z = torch.func.jvp(encode_nw_mass, (x,), (sed_target,))
            raw["sed_latent"] = torch.nn.functional.mse_loss(sed_pred_z, sed_true_z)
        if active("sed_bin", "sed_nonnegative"):
            _, sed_pred_x = torch.func.jvp(model.decode_nnwi, (z_nw,), (sed_pred_z,))
            if active("sed_bin"):
                raw["sed_bin"] = torch.nn.functional.mse_loss(sed_pred_x, sed_target)
            if active("sed_nonnegative"):
                raw["sed_nonnegative"] = torch.relu(-sed_pred_x).mean()

    # Condensation is analytic in NNWI coordinates and projected through its decoder.
    if active("cond_bin"):
        cond_type = params["loss"].get("condensation_target", "theory")
        cond_params = {
            **physical,
            "tol": tol,
            "cond_target": params["loss"].get("condensation_form", "eulerian"),
            "cond_theory_scheme": params["loss"].get("condensation_scheme", "central"),
            "cond_loss": params["loss"].get("condensation_loss", "mse"),
            "cond_huber_delta": params["loss"].get(
                "condensation_huber_delta", 1.0e-3
            ),
        }
        if cond_type == "theory":
            raw["cond_bin"] = compute_condensation_theory_term(
                model.nnwi, batch, z_nw, recon_nw, cond_params, device
            )
        elif cond_type == "erf":
            raw["cond_bin"] = compute_condensation_erf_term(
                model.nnwi, batch, z_nw, cond_params, device
            )
        else:
            raise ValueError("loss.condensation_target must be 'theory' or 'erf'")

    total = x.new_zeros(())
    weighted = {}
    for name, value in raw.items():
        weighted[name] = float(weights.get(name, 0.0)) * value
        total = total + weighted[name]
    return total, {"total": total, **weighted}, raw

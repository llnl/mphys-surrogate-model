"""Shape and gradient checks for the joint all-process model."""

import numpy as np
import torch

from src.models import FFNNDecoder
from src.nwi import DeepDecoder
from src.unified_process_model import UnifiedProcessModel, compute_unified_loss
from training_scripts.all_processes.train_unified import implied_terminal_velocity


def config(n_bins=8):
    radii = np.geomspace(1.0e-6, 1.0e-4, n_bins)
    return {
        "model": {
            "ffnn": {"latent_dim": 2},
            "nnwi": {
                "latent_dim": 2, "decoder_type": "nwi_deep", "hidden_size": 16,
                "num_blocks": 1, "number_aware": True, "standardize_lmn": True,
            },
            "coalescence": {"type": "nn_dzdt", "layer_size": [8, 8, 8]},
            "sedimentation": {"type": "nn_dzdt", "layer_size": [8, 8, 8]},
        },
        "physical": {
            "M_scale": 1.0e-3, "N_scale": 1.0e6, "coal_rate_scale": 1 / 600,
            "v_scale": 1.0, "lmn_mean": -20.0, "lmn_std": 1.0, "lmn_clip": 6.0,
            "rbin_median": radii, "dlnr": np.full(n_bins, 0.2),
        },
        "loss": {
            "tol": 1.0e-8, "condensation_target": "theory",
            "condensation_form": "eulerian", "condensation_scheme": "central",
        },
    }


def batch(batch_size=3, n_bins=8):
    mass = torch.rand(batch_size, n_bins) + 0.1
    number = torch.rand(batch_size, n_bins) + 0.1
    return {
        "mass_dsd": mass / mass.sum(-1, keepdim=True),
        "number_dsd": number / number.sum(-1, keepdim=True),
        "M": torch.full((batch_size,), 0.5),
        "N": torch.full((batch_size,), 0.8),
        "temp": torch.full((batch_size,), 280.0),
        "rh": torch.full((batch_size,), 1.01),
        "dgdt_cond": torch.zeros(batch_size, n_bins),
        "vt_mass_flux": torch.rand(batch_size, n_bins) * 0.1,
        "dgdt_coal": torch.randn(batch_size, n_bins) * 0.01,
    }


def test_deep_decoder_preserves_batch_and_time_axes():
    decoder = DeepDecoder(8, 2, hidden_features=16, num_blocks=1, condition_on_number=True)
    output = decoder(torch.rand(3, 1, 4) + 0.1)
    assert output.shape == (3, 1, 8)


def test_ffnn_decoder_supports_three_wide_hidden_layers():
    decoder = FFNNDecoder(8, 2, hidden_size=128, num_hidden_layers=3)
    assert [(layer.in_features, layer.out_features) for layer in decoder.layers] == [
        (2, 128), (128, 128), (128, 128), (128, 8)
    ]
    assert decoder(torch.rand(3, 1, 3)).shape == (3, 1, 8)


def test_every_unified_loss_has_finite_gradients():
    cfg = config()
    model = UnifiedProcessModel(cfg, 8)
    weights = {
        "ff_recon": 1, "nnwi_recon": 1, "number_recon": 1,
        "recon_agreement": 1, "coal_latent": 1, "coal_bin": 1,
        "sed_latent": 1, "sed_bin": 1, "sed_nonnegative": 1,
        "cond_bin": 1,
    }
    loss, weighted, raw = compute_unified_loss(model, batch(), cfg, "cpu", weights)
    assert set(raw) == set(weights)
    assert set(weighted) == {"total", *weights}
    assert torch.isfinite(loss)
    loss.backward()
    gradients = [parameter.grad for parameter in model.parameters() if parameter.grad is not None]
    assert gradients
    assert all(torch.isfinite(gradient).all() for gradient in gradients)


def test_coalescence_only_model_does_not_require_nnwi():
    cfg = config()
    del cfg["model"]["nnwi"]
    del cfg["model"]["sedimentation"]
    model = UnifiedProcessModel(cfg, 8)
    weights = {"ff_recon": 1, "coal_latent": 1, "coal_bin": 10}
    loss, weighted, raw = compute_unified_loss(model, batch(), cfg, "cpu", weights)
    assert model.nnwi is None
    assert model.sedimentation is None
    assert set(raw) == set(weights)
    assert set(weighted) == {"total", *weights}
    assert torch.isfinite(loss)
    loss.backward()


def test_nnwi_only_model_does_not_require_ffnn():
    cfg = config()
    del cfg["model"]["ffnn"]
    del cfg["model"]["coalescence"]
    model = UnifiedProcessModel(cfg, 8)
    weights = {"nnwi_recon": 1, "sed_latent": .1, "sed_bin": 10}
    loss, weighted, raw = compute_unified_loss(model, batch(), cfg, "cpu", weights)
    assert model.ffnn is None
    assert model.coalescence is None
    assert set(raw) == set(weights)
    assert set(weighted) == {"total", *weights}
    assert torch.isfinite(loss)
    loss.backward()


def test_implied_terminal_velocity_uses_corresponding_spectrum_and_masks_empty_bins():
    flux = torch.tensor([[[2.0, 3.0, 4.0]]])
    spectrum = torch.tensor([[[1.0, 0.5, 1.0e-9]]])
    velocity = implied_terminal_velocity(flux, spectrum, minimum_fraction=1.0e-6)
    torch.testing.assert_close(velocity[..., :2], torch.tensor([[[2.0, 6.0]]]))
    assert torch.isnan(velocity[..., 2]).all()


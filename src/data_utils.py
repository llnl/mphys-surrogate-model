from itertools import combinations_with_replacement
from pathlib import Path

import numpy as np
import torch
import xarray as xr
from scipy.integrate import solve_ivp
from scipy.special import binom
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset

from src.constants import DIV_TOLERANCE


DEFAULT_ALL_PROCESSES_PATH = (
    Path(__file__).parent.parent
    / "data"
    / "erf_data"
    / "congestus"
    / "all_processes_split_v2.nc"
)


DEFAULT_M_SCALE = 1.0e-3  # kg / m^3
DEFAULT_N_SCALE = 1.0e6  # 1 / m^3
DEFAULT_COAL_RATE_SCALE = 1.0 / 600.0  # 1 / s
DEFAULT_V_SCALE = 1.0  # m / s
DEFAULT_LMN_CLIP = 6.0


class AllProcessesDataset(Dataset):
    """Samples containing spectra and all three warm-rain process targets."""

    _tensor_fields = (
        "mass_dsd",
        "number_dsd",
        "M",
        "N",
        "temp",
        "rh",
        "dgdt_cond",
        "vt_mass_flux",
        "dgdt_coal",
    )

    def __init__(self, arrays):
        self.arrays = arrays

    def __len__(self):
        return len(self.arrays["M"])

    def __getitem__(self, idx):
        sample = {
            name: torch.as_tensor(self.arrays[name][idx], dtype=torch.float32)
            for name in self._tensor_fields
        }
        sample["sample_index"] = torch.as_tensor(
            self.arrays["sample_index"][idx], dtype=torch.long
        )
        return sample


def prepare_all_processes_dataset(
    ds,
    M_scale=DEFAULT_M_SCALE,
    N_scale=DEFAULT_N_SCALE,
    coal_rate_scale=DEFAULT_COAL_RATE_SCALE,
    v_scale=DEFAULT_V_SCALE,
):
    """Prepare the combined ERF process dataset with fixed physical scales.

    The mass and number spectra are converted to per-bin fractions and normalized
    independently for every sample, so each spectrum sums to one. Total mass
    ``M`` and number ``N`` include the bin widths in log-radius and are divided
    by fixed physical scales. Temperature and relative humidity remain in
    physical space.

    Coalescence and sedimentation targets are scaled as::

        dgdt_coal_normalized = dgdt_coal / (M * coal_rate_scale)
        flux_normalized = vt_mass_flux / (M * v_scale)

    The condensation tendency is returned in its original physical units because
    no fixed condensation time scale is defined here.

    Args:
        ds: Combined :class:`xarray.Dataset` with a ``sample`` dimension and
            preassigned ``split`` labels.
        M_scale: Characteristic total mass concentration in kg/m^3.
        N_scale: Characteristic total number concentration in 1/m^3.
        coal_rate_scale: Characteristic coalescence rate in 1/s.
        v_scale: Sedimentation velocity scale in m/s.

    Returns:
        Dictionary with ``datasets`` (train/validate/test PyTorch datasets),
        ``arrays`` (their backing NumPy arrays), and normalization/bin metadata.
    """
    required = {
        "split",
        "dmdlnr",
        "dndlnr",
        "dgdt_cond",
        "vt_mass_flux",
        "dgdt_coal",
        "temp",
        "rh",
        "rbin_l",
        "rbin_r",
    }
    missing = required.difference(ds.variables)
    if missing:
        raise ValueError(f"Dataset is missing required variables: {sorted(missing)}")

    split_labels = np.asarray(ds["split"].values).astype(str)
    # The source file currently uses "val"; expose the less ambiguous public
    # name "validate" while accepting either spelling in future files.
    split_masks = {
        "train": split_labels == "train",
        "validate": np.isin(split_labels, ("val", "validate")),
        "test": split_labels == "test",
    }
    empty = [name for name, mask in split_masks.items() if not mask.any()]
    if empty:
        raise ValueError(f"Dataset has no samples for split(s): {empty}")

    scales = {
        "M_scale": M_scale,
        "N_scale": N_scale,
        "coal_rate_scale": coal_rate_scale,
        "v_scale": v_scale,
    }
    invalid_scales = [name for name, value in scales.items() if not np.isfinite(value) or value <= 0]
    if invalid_scales:
        raise ValueError(f"Normalization scales must be positive and finite: {invalid_scales}")

    rbin_l = ds["rbin_l"].to_numpy()
    rbin_r = ds["rbin_r"].to_numpy()
    dlnr = np.log(rbin_r / rbin_l)
    dmdlnr = ds["dmdlnr"].transpose("sample", "bin").to_numpy()
    dndlnr = ds["dndlnr"].transpose("sample", "bin").to_numpy()
    M = (dmdlnr * dlnr[None, :]).sum(axis=1)
    N = (dndlnr * dlnr[None, :]).sum(axis=1)
    if np.any(M <= 0) or np.any(N <= 0):
        raise ValueError("Every sample must have positive total mass M and number N")

    # Fit decoder-conditioning statistics on the training split only.  Use the
    # physical totals: this is equivalent to undoing M_scale and N_scale after
    # they are applied below, but avoids coupling these statistics to those
    # user-configurable scales.
    train_lmn = np.log(M[split_masks["train"]] / N[split_masks["train"]])
    lmn_mean = float(train_lmn.mean())
    lmn_std = float(train_lmn.std())
    if not np.isfinite(lmn_mean) or not np.isfinite(lmn_std):
        raise ValueError("Training log(M/N) statistics must be finite")
    # A unit scale is the least surprising behavior for tiny or degenerate
    # datasets where every training sample has the same mean droplet mass.
    if lmn_std <= np.finfo(np.float64).eps:
        lmn_std = 1.0
    lmn_clip_count = int(
        np.count_nonzero(np.abs((train_lmn - lmn_mean) / lmn_std) > DEFAULT_LMN_CLIP)
    )
    scales["lmn_mean"] = lmn_mean
    scales["lmn_std"] = lmn_std

    dgdt_cond = ds["dgdt_cond"].transpose("sample", "bin").to_numpy()
    dgdt_coal = ds["dgdt_coal"].transpose("sample", "bin").to_numpy()
    vt_mass_flux = ds["vt_mass_flux"].transpose("sample", "bin").to_numpy()

    all_arrays = {}
    datasets = {}
    for split_name, mask in split_masks.items():
        indices = np.flatnonzero(mask)
        split_M = M[mask]
        split_N = N[mask]
        arrays = {
            "mass_dsd": (
                dmdlnr[mask] * dlnr[None, :] / split_M[:, None]
            ).astype(np.float32),
            "number_dsd": (
                dndlnr[mask] * dlnr[None, :] / split_N[:, None]
            ).astype(np.float32),
            "M": (split_M / M_scale).astype(np.float32),
            "N": (split_N / N_scale).astype(np.float32),
            "temp": ds["temp"].values[mask].astype(np.float32),
            "rh": ds["rh"].values[mask].astype(np.float32),
            "dgdt_cond": dgdt_cond[mask].astype(np.float32),
            "vt_mass_flux": (
                vt_mass_flux[mask] / (split_M[:, None] * v_scale)
            ).astype(np.float32),
            "dgdt_coal": (
                dgdt_coal[mask] / (split_M[:, None] * coal_rate_scale)
            ).astype(np.float32),
            "sample_index": indices.astype(np.int64),
        }
        all_arrays[split_name] = arrays
        datasets[split_name] = AllProcessesDataset(arrays)

    metadata = {
        "n_bins": int(ds.sizes["bin"]),
        "rbin_l": rbin_l,
        "rbin_r": rbin_r,
        "rbin_median": np.sqrt(rbin_l * rbin_r),
        "dlnr": dlnr,
        "spectra_representation": "normalized_bin_fraction",
        "split_sizes": {name: int(mask.sum()) for name, mask in split_masks.items()},
        "normalization": scales,
        "lmn_clip": DEFAULT_LMN_CLIP,
        "lmn_train_clip_count": lmn_clip_count,
    }
    return {"datasets": datasets, "arrays": all_arrays, "metadata": metadata}


def prepare_patch_process_dataset(
    ds,
    M_scale=DEFAULT_M_SCALE,
    N_scale=DEFAULT_N_SCALE,
    coal_rate_scale=DEFAULT_COAL_RATE_SCALE,
    v_scale=DEFAULT_V_SCALE,
    split_seed=1,
    validation_fraction=0.2,
    test_fraction=0.2,
):
    """Adapt the first timestamp of an ERF patch file to the combined schema.

    The locations at ``t=0`` are randomly assigned to train, validation, and
    test splits using ``split_seed``. These patch files do not contain an ERF
    condensation tendency; a zero field is supplied to keep batches uniform,
    while metadata records that only the theoretical target is available.
    """
    required = {
        "dmdlnr", "dndlnr", "dgdt_coal_mass", "vt_mass_flux", "temp", "rh",
        "rbin_l", "rbin_r",
    }
    missing = required.difference(ds.variables)
    if missing:
        raise ValueError(f"Patch dataset is missing required variables: {sorted(missing)}")
    if not 0 < validation_fraction < 1 or not 0 < test_fraction < 1:
        raise ValueError("validation_fraction and test_fraction must be between zero and one")
    if validation_fraction + test_fraction >= 1:
        raise ValueError("validation_fraction + test_fraction must be less than one")

    if ds.sizes["t"] == 0:
        raise ValueError("Patch dataset contains no timestamps")
    selected_time = ds["t"].values[0]
    next_time = ds["t"].values[1] if ds.sizes["t"] > 1 else None
    next_dmdlnr = (
        ds["dmdlnr"].isel(t=1).transpose("loc", "bin").to_numpy()
        if next_time is not None else None
    )
    ds = ds.isel(t=0, drop=True)
    n_locations = ds.sizes["loc"]
    rng = np.random.default_rng(split_seed)
    shuffled = rng.permutation(n_locations)
    n_test = max(1, round(test_fraction * n_locations))
    n_validate = max(1, round(validation_fraction * n_locations))
    location_labels = np.full(n_locations, "train", dtype="U8")
    location_labels[shuffled[:n_test]] = "test"
    location_labels[shuffled[n_test:n_test + n_validate]] = "validate"

    adapted = xr.Dataset(
        {
            "dmdlnr": ds["dmdlnr"].transpose("loc", "bin").rename(loc="sample"),
            "dndlnr": ds["dndlnr"].transpose("loc", "bin").rename(loc="sample"),
            "dgdt_coal": ds["dgdt_coal_mass"].transpose("loc", "bin").rename(loc="sample"),
            "vt_mass_flux": ds["vt_mass_flux"].transpose("loc", "bin").rename(loc="sample"),
            "temp": ds["temp"].rename(loc="sample"),
            "rh": ds["rh"].rename(loc="sample"),
            "rbin_l": ds["rbin_l"],
            "rbin_r": ds["rbin_r"],
        }
    ).transpose("sample", "bin", missing_dims="ignore")
    adapted["split"] = ("sample", location_labels)
    adapted["dgdt_cond"] = xr.zeros_like(adapted["dgdt_coal"])
    result = prepare_all_processes_dataset(
        adapted, M_scale, N_scale, coal_rate_scale, v_scale
    )
    result["metadata"]["source_schema"] = "erf_patch"
    result["metadata"]["available_condensation_targets"] = ["theory"]
    result["metadata"]["split_by"] = "random_location"
    result["metadata"]["split_seed"] = int(split_seed)
    result["metadata"]["selected_patch_time"] = selected_time
    result["metadata"]["next_patch_time"] = next_time
    if next_dmdlnr is not None:
        # Diagnostic-only physical spectra. AllProcessesDataset ignores fields
        # outside _tensor_fields, so these never enter a training batch.
        for arrays in result["arrays"].values():
            arrays["next_dmdlnr"] = next_dmdlnr[arrays["sample_index"]].astype(np.float32)
    return result


def adapt_all_processes_v2(ds):
    """Map the v2 pre-split dataset names onto the unified training schema."""
    filter_applied = "filter" in ds
    if filter_applied:
        ds = ds.where(ds["filter"], drop=True)
    aliases = {
        "dgdt_coal_mass": "dgdt_coal",
    }
    for source, destination in aliases.items():
        if destination not in ds and source in ds:
            ds = ds.rename({source: destination})
    if "dgdt_cond" not in ds:
        # The v2 source has thermodynamics but no diagnosed ERF condensation
        # tendency. Keep batches uniform; only the theoretical target is valid.
        ds["dgdt_cond"] = xr.zeros_like(ds["dgdt_coal"])
    ds.attrs["unified_filter_applied"] = filter_applied
    return ds


def open_all_processes_dataset(
    path=DEFAULT_ALL_PROCESSES_PATH,
    M_scale=DEFAULT_M_SCALE,
    N_scale=DEFAULT_N_SCALE,
    coal_rate_scale=DEFAULT_COAL_RATE_SCALE,
    v_scale=DEFAULT_V_SCALE,
    split_seed=1,
    validation_fraction=0.2,
    test_fraction=0.2,
):
    """Open either the combined pre-split data or an ERF patch process file."""
    with xr.open_dataset(path) as ds:
        if "split" not in ds and {"loc", "t"}.issubset(ds.dims):
            return prepare_patch_process_dataset(
                ds, M_scale, N_scale, coal_rate_scale, v_scale,
                split_seed, validation_fraction, test_fraction,
            )
        is_v2 = "dgdt_coal_mass" in ds and "split" in ds
        if is_v2:
            ds = adapt_all_processes_v2(ds)
        elif "sample_start_t" in ds:
            ds = ds.where(ds["sample_start_t"] >= 5400.0, drop=True)
        result = prepare_all_processes_dataset(
            ds, M_scale, N_scale, coal_rate_scale, v_scale
        )
        if is_v2:
            result["metadata"].update(
                {
                    "source_schema": "all_processes_v2",
                    "available_condensation_targets": ["theory"],
                    "filter_applied": bool(ds.attrs.get("unified_filter_applied", False)),
                }
            )
        return result


def denormalize_all_processes(data, metadata):
    """Convert combined-dataset arrays or a loader batch back to physical units.

    This reverses the normalization performed by
    :func:`prepare_all_processes_dataset`. The normalized spectra are per-bin
    fractions, not densities, so reconstructing ``dmdlnr`` and ``dndlnr``
    requires division by each bin's ``dlnr``::

        M = M_normalized * M_scale
        N = N_normalized * N_scale
        dmdlnr = mass_bin_fraction * M / dlnr
        dndlnr = number_bin_fraction * N / dlnr
        dgdt_coal = dgdt_coal_normalized * M * coal_rate_scale
        vt_mass_flux = flux_normalized * M * v_scale

    Temperature, relative humidity, and ``dgdt_cond`` are already stored in
    physical space and are returned unchanged. ``data`` may be a dictionary of
    NumPy arrays from ``result["arrays"][split]`` or a dictionary of PyTorch
    tensors produced by a DataLoader. Leading batch dimensions are preserved.

    Args:
        data: Normalized sample or batch dictionary.
        metadata: Metadata returned by :func:`open_all_processes_dataset`.

    Returns:
        A new dictionary with physical M, N, spectra, coalescence tendency, and
        sedimentation mass flux. Input data are not modified.
    """
    required = {
        "mass_dsd",
        "number_dsd",
        "M",
        "N",
        "dgdt_coal",
        "vt_mass_flux",
    }
    missing = required.difference(data)
    if missing:
        raise ValueError(f"Normalized data are missing required fields: {sorted(missing)}")

    scales = metadata["normalization"]
    dlnr = metadata["dlnr"]
    reference_spectrum = data["mass_dsd"]
    if torch.is_tensor(reference_spectrum):
        dlnr = torch.as_tensor(
            dlnr,
            dtype=reference_spectrum.dtype,
            device=reference_spectrum.device,
        )
    else:
        dlnr = np.asarray(dlnr, dtype=reference_spectrum.dtype)

    M = data["M"] * scales["M_scale"]
    N = data["N"] * scales["N_scale"]
    physical = dict(data)
    physical.update(
        {
            "M": M,
            "N": N,
            "dmdlnr": data["mass_dsd"] * M[..., None] / dlnr,
            "dndlnr": data["number_dsd"] * N[..., None] / dlnr,
            "dgdt_coal": (
                data["dgdt_coal"]
                * M[..., None]
                * scales["coal_rate_scale"]
            ),
            "vt_mass_flux": (
                data["vt_mass_flux"] * M[..., None] * scales["v_scale"]
            ),
        }
    )
    return physical


def open_box_dataset():
    """
    Open box dataset. Paths are hardcoded but relative.

    This legacy dataset has two splits only. The file historically named
    ``box64_test.nc`` is therefore the validation split, not a held-out test
    split.

    :return: X train, mass train, X validation, mass validation, radius bin edges, number of bins, DSD time
    """
    # Set path
    dpath = Path(__file__).parent.parent / "data" / "pysdm"

    # Train dataset
    ds_all = xr.open_dataset(dpath / "box64_train.nc", decode_timedelta=True)
    r_bins_edges = ds_all["mass_bin"]
    m_train = ds_all["dvdlnr"].sum(dim="mass_bin_idx")
    m_scale = m_train.max().item()
    # x_train is now unnormalized DSD (but scaled by m_scale)
    x_train = (
        ds_all["dvdlnr"].transpose("run", "time", "mass_bin_idx").to_numpy() / m_scale
    )
    m_train = m_train.to_numpy() / m_scale
    n_bins = x_train.shape[2]
    dsd_time = (ds_all["time"] / np.timedelta64(1, "s")).to_numpy()

    # Validation dataset. Keep the historical filename for data compatibility.
    ds_validate = xr.open_dataset(dpath / "box64_test.nc", decode_timedelta=True)
    m_validate = ds_validate["dvdlnr"].sum(dim="mass_bin_idx")
    x_validate = (
        ds_validate["dvdlnr"].transpose("run", "time", "mass_bin_idx").to_numpy() / m_scale
    )
    m_validate = m_validate.to_numpy() / m_scale

    return (x_train, m_train, x_validate, m_validate, r_bins_edges, n_bins, dsd_time)


def open_erf_dataset(path=None, sample_time=None):
    """
    Open ERF dataset. Paths are hardcoded but relative.

    :param path: Optional path to read from different location
    :param sample_time: Optional specific sample time to read
    The legacy ERF coalescence data has two splits only. Its ``*_test.nc``
    file is used as validation data during training and evaluation.

    :return: X train, mass train, X validation, mass validation, radius bin edges, number of bins, DSD time
    """
    if path is None:
        path = Path(__file__).parent.parent / "data"
        ds_all = xr.open_dataset(path / "congestus_coal_200m_train.nc")
        ds_validate = xr.open_dataset(path / "congestus_coal_200m_test.nc")
    else:
        ds_all = xr.open_dataset(path + "_train.nc")
        ds_validate = xr.open_dataset(path + "_test.nc")
    if sample_time is not None:
        ds_all = ds_all.isel(t=sample_time)
        ds_validate = ds_validate.isel(t=sample_time)
    r_bins_edges = ds_all["rbin_l"]
    m_train = ds_all["dmdlnr"].sum(dim="bin").transpose("loc", "t")
    m_scale = m_train.max().item()
    # x_train is now unnormalized DSD (scaled by m_scale)
    x_train = ds_all["dmdlnr"].transpose("loc", "t", "bin").to_numpy() / m_scale
    m_train = m_train.to_numpy() / m_scale
    n_bins = x_train.shape[2]
    dsd_time = ds_all["t"].to_numpy()
    dsd_time = dsd_time - dsd_time[0]
    m_validate = ds_validate["dmdlnr"].sum(dim="bin").transpose("loc", "t")
    x_validate = ds_validate["dmdlnr"].transpose("loc", "t", "bin").to_numpy() / m_scale
    m_validate = m_validate.to_numpy() / m_scale

    return (x_train, m_train, x_validate, m_validate, r_bins_edges, n_bins, dsd_time)

def open_sed_datasets(path=None):
    """
    Open ERF dataset. Paths are hardcoded but relative.

    :param path: Optional path to read from different location
    :param sample_time: Optional specific sample time to read
    This legacy dataset has no independent test split; ``test_data.nc`` is the
    validation source retained under its historical filename.
    """
    if path is None:
        path = Path(__file__).parent.parent / "data/erf_data/sed_congestus"
        ds_all = xr.open_dataset(path / "train_data.nc")
        ds_validate = xr.open_dataset(path / "test_data.nc")
    else:
        ds_all = xr.open_dataset(path / "train_data.nc")
        ds_validate = xr.open_dataset(path / "test_data.nc")

    # Training datasets: mass, UNnormalized DSD, and sedimentation flux
    m_train = ds_all["dmdlnr"].sum(dim="bin").to_numpy()
    x_train = ds_all["dmdlnr"].transpose("loc", "bin").to_numpy()
    flux_train = ds_all["vt_mass_flux"].transpose("loc", "bin").to_numpy()
    m_validate = ds_validate["dmdlnr"].sum(dim="bin").to_numpy()
    x_validate = ds_validate["dmdlnr"].transpose("loc", "bin").to_numpy()
    flux_validate = ds_validate["vt_mass_flux"].transpose("loc", "bin").to_numpy()

    # Scale based on training data
    m_scale = m_train.max()
    vt_train = flux_train / (x_train + DIV_TOLERANCE) # tolerance to avoid overflow in case DSD is very small
    vt_scale = vt_train.max()  # Scale terminal velocity to help with training stability
    flux_scale = vt_scale * m_scale

    m_train = m_train / m_scale
    x_train = x_train / m_scale
    flux_train = flux_train / flux_scale
    m_validate = m_validate / m_scale
    x_validate = x_validate / m_scale
    flux_validate = flux_validate / flux_scale

    # gather outputs
    outputs = {
        "x_train": x_train,
        "m_train": m_train,
        "flux_train": flux_train,
        "x_validate": x_validate,
        "m_validate": m_validate,
        "flux_validate": flux_validate,
        "evaluation_split": "validate",
        "r_bins_edges": ds_all["rbin_l"].to_numpy(),
        "r_bins_edges_r": ds_all["rbin_r"].to_numpy(),
        "n_bins": x_train.shape[-1],
        "m_scale": m_scale,
        "flux_scale": flux_scale,
    }
    return outputs


def open_congestus_5400_dataset(
    validation_size=0.2,
    random_state=1,
    filename="5400_filtered_100m.nc",
    *,
    test_size=None,
):
    """
    Open congestus 5400s filtered 100m dataset for condensation modeling.

    This dataset contains:
    - dmdlnr: Mass distribution (kg/m³/ln(R))
    - dgdt_cond: Condensation tendency from ERF (kg/m³/s/ln(R))
    - temp: Temperature (K)
    - sat_ratio: Saturation ratio (dimensionless)
    - rh: Relative humidity (dimensionless)

    Args:
        validation_size: Fraction of data to use for validation (default 0.2).
            This legacy dataset has no independent test split.
        random_state: Random seed for train/validation split (default 1)
        filename: File in data/erf_data/congestus, e.g. "5400_filtered_200m.nc"
            (smoother spectra; preferable for the theory loss)
        test_size: Deprecated alias for ``validation_size`` retained for old
            notebooks whose two-way split was historically called test.

    Returns:
        Dictionary with train/validation splits and metadata
    """
    if test_size is not None:
        validation_size = test_size

    # Load dataset
    dpath = Path(__file__).parent.parent / "data" / "erf_data" / "congestus"
    ds = xr.open_dataset(dpath / filename)

    # This legacy source has two splits only.
    ds_train, train_idx, ds_validate, validate_idx = split_by_index(
        ds, "loc", validation_size, random_state
    )

    # Extract and compute scales from training data
    # DSD mass scale
    m_train = ds_train["dmdlnr"].sum(dim="bin")
    m_scale = m_train.max().item()

    # Condensation tendency scale
    dgdt_train_raw = ds_train["dgdt_cond"]
    cond_scale = np.abs(dgdt_train_raw).max().item()

    # Prepare training data
    x_train = ds_train["dmdlnr"].transpose("loc", "t", "bin").to_numpy()[:, 0, :] / m_scale
    m_train = m_train.transpose("loc", "t").to_numpy()[:, 0] / m_scale
    dgdt_train = dgdt_train_raw.transpose("loc", "t", "bin").to_numpy()[:, 0, :] / cond_scale
    temp_train = ds_train["temp"].transpose("loc", "t").to_numpy()[:, 0]
    sat_ratio_train = ds_train["sat_ratio"].transpose("loc", "t").to_numpy()[:, 0]

    # Prepare validation data
    m_validate = ds_validate["dmdlnr"].sum(dim="bin")
    x_validate = ds_validate["dmdlnr"].transpose("loc", "t", "bin").to_numpy()[:, 0, :] / m_scale
    m_validate = m_validate.transpose("loc", "t").to_numpy()[:, 0] / m_scale
    dgdt_validate = ds_validate["dgdt_cond"].transpose("loc", "t", "bin").to_numpy()[:, 0, :] / cond_scale
    temp_validate = ds_validate["temp"].transpose("loc", "t").to_numpy()[:, 0]
    sat_ratio_validate = ds_validate["sat_ratio"].transpose("loc", "t").to_numpy()[:, 0]

    # Bin information
    r_bins_edges = ds["rbin_l"].to_numpy()
    r_bins_edges_r = ds["rbin_r"].to_numpy()
    # Geometric bin center as representative radius for v_cond = G (S - 1) / r^2.
    # (Previously the right edge, which biases v_cond low by exp(-dlnr) ~ 0.875.)
    rbin_median = np.sqrt(r_bins_edges * r_bins_edges_r)
    n_bins = x_train.shape[-1]

    outputs = {
        "x_train": x_train,  # [n_train, n_bins]
        "m_train": m_train,  # [n_train]
        "dgdt_train": dgdt_train,  # [n_train, n_bins]
        "temp_train": temp_train,  # [n_train]
        "sat_ratio_train": sat_ratio_train,  # [n_train]
        "x_validate": x_validate,
        "m_validate": m_validate,
        "dgdt_validate": dgdt_validate,
        "temp_validate": temp_validate,
        "sat_ratio_validate": sat_ratio_validate,
        "evaluation_split": "validate",
        "r_bins_edges": r_bins_edges,  # [n_bins]
        "r_bins_edges_r": r_bins_edges_r,  # [n_bins]
        "rbin_median": rbin_median,  # [n_bins] geometric centers
        "rbin_eval": "center",  # recorded in params.json so checkpoints know which radius was used
        "n_bins": n_bins,  # 64
        "m_scale": m_scale,
        "cond_scale": cond_scale,
    }

    return outputs


def split_by_index(ds: xr.Dataset, dim: str, test_size: float, random_state: int = 0):
    """
    Splits a Dataset along one integer dimension into train/test.

    :param ds: Dataset to split
    :param dim: Which dimension to split
    :param test_size: Fraction of dataset to use for testing, between 0 and 1
    :param random_state: Random state to use for splitting
    :return: Train data set, train data indices, test data set, test indices
    """
    idx = np.arange(ds.sizes[dim])
    train_idx, test_idx = train_test_split(
        idx, test_size=test_size, random_state=random_state
    )
    return ds.isel({dim: train_idx}), train_idx, ds.isel({dim: test_idx}), test_idx


def prepare(ds_sub: xr.Dataset, m_scale: float):
    """
    From a dataset returns (x, m) arrays:
    x[loc, t, bin] = unnormalized DSD (scaled by m_scale)
    m[loc, t]      = mass fraction / m_scale

    :param ds_sub: Dataset to prepare
    :param m_scale: Scaling factor for mass
    :return: unnormalized DSD and mass fraction
    """
    dmdlnr = ds_sub["dmdlnr"]
    # sum over bin → shape (t, loc); then transpose → (loc, t)
    m = dmdlnr.sum(dim="bin").transpose("loc", "t")
    # x has shape (loc, t, bin) - unnormalized DSD scaled by m_scale
    x = dmdlnr.transpose("loc", "t", "bin").to_numpy() / m_scale
    return x, m.to_numpy() / m_scale


def open_mass_dataset(
    name,
    data_dir,
    filepath=None,
    sample_time=None,
    test_size=0.2,
    calib_size=None,
    random_state=1952,
    m_scale=None,
):
    """
    Open the mass dataset. Primarily used for conformal prediction work.

    :param name: Dataset name
    :param data_dir: Directory to read data from
    :param filepath: Used instead name and data_dir
    :param sample_time: Optional specific sample time to read
    :param test_size: Fraction of dataset to use for testing, between 0 and 1
    :param calib_size: Fraction of dataset to use for calibration, between 0 and 1
    :param random_state: Random state to use for splitting
    :param m_scale: Scaling factor for mass
    :return: Dictionary of named outputs
    """
    # 1) load
    if filepath is None:
        filepath = (data_dir / Path(name)).with_suffix(".nc")
    ds = xr.open_dataset(filepath)

    # 2) optional subsample in time
    if sample_time is not None:
        ds = ds.isel(t=sample_time)

    # 3) train/test split on 'loc'
    ds_train, idx_train, ds_test, idx_test = split_by_index(
        ds, dim="loc", test_size=test_size, random_state=random_state
    )

    # 4) calibration split from ds_train if requested
    ds_calib = None
    if calib_size is not None:
        # convert calib_size relative to the full dataset → relative to train only
        calib_size = calib_size / (1 - test_size)
        ds_train, idx_train, ds_calib, idx_calib = split_by_index(
            ds_train, dim="loc", test_size=calib_size, random_state=random_state
        )

    # 5) compute global m_scale from full ds_train (before calib‐split)
    if m_scale is None:
        ds_for_scale = (
            ds_train if ds_calib is None else xr.concat([ds_train, ds_calib], dim="loc")
        )
        m_scale = (
            ds_for_scale["dmdlnr"]
            .sum(dim="bin")
            .transpose("loc", "t")
            .max()
            .item()  # scalar
        )

    x_train, m_train = prepare(ds_train, m_scale)
    x_test, m_test = prepare(ds_test, m_scale)

    # gather outputs
    outputs = {
        "x_train": x_train,
        "m_train": m_train,
        "idx_train": idx_train,
        "x_test": x_test,
        "m_test": m_test,
        "idx_test": idx_test,
        "r_bins_edges": ds["rbin_l"].to_numpy(),
        "r_bins_edges_r": ds["rbin_r"].to_numpy(),
        "n_bins": x_train.shape[-1],
        "dsd_time": ds["t"].to_numpy() - ds["t"].to_numpy()[0],
        "m_scale": m_scale,
        "ds_test": ds_test,
    }

    if ds_calib is not None:
        x_calib, m_calib = prepare(ds_calib, m_scale)
        outputs.update({"x_calib": x_calib, "m_calib": m_calib, "idx_calib": idx_calib})

    return outputs


def open_congestus_dataset(
    sample_time=None,
    test_size=0.2,
    calib_size=None,
    random_state=1952,
    data_dir=Path(__file__).parent.parent / "data" / "erf_data" / "congestus",
):
    """
    Wrapper for `open_mass_dataset` to specifically open the mass dataset.

    :param sample_time: Optional specific sample time to read
    :param test_size: Fraction of dataset to use for testing, between 0 and 1
    :param calib_size: Fraction of dataset to use for calibration, between 0 and 1
    :param random_state: Random state to use for splitting
    :param data_dir: Directory to read data from
    :return: Dictionary of named outputs
    """
    return open_mass_dataset(
        name="noadv_coal_200m",
        data_dir=data_dir,
        sample_time=sample_time,
        test_size=test_size,
        calib_size=calib_size,
        random_state=random_state,
    )


def open_rico_dataset(
    sample_time=None,
    test_size=0.2,
    calib_size=None,
    random_state=1952,
    data_dir=Path(__file__).parent.parent / "data" / "rico",
):
    """
    Wrapper for `open_mass_dataset` to specifically open the rico dataset.

    :param sample_time: Optional specific sample time to read
    :param test_size: Fraction of dataset to use for testing, between 0 and 1
    :param calib_size: Fraction of dataset to use for calibration, between 0 and 1
    :param random_state: Random state to use for splitting
    :param data_dir: Directory to read data from
    :return: Dictionary of named outputs
    """
    return open_mass_dataset(
        name="rico_coal_200m",
        data_dir=data_dir,
        sample_time=sample_time,
        test_size=test_size,
        calib_size=calib_size,
        random_state=random_state,
    )


# Train and calibrate on congestus, test on RICO
def open_congestus_calib_train_rico_test(
    calib_size=0.3,
    sample_time=None,
    random_state=1952,
    data_dir=Path(__file__).parent.parent / "data",
):
    """
    1) Loads congestus_coal_200m.nc and splits *all* of it into train/calib
       according to calib_size.
    2) Loads rico_coal_200m.nc in full as the sacred test set.
    3) Computes m_scale from the entire congestus dataset (train+calib).
    4) Returns dict of numpy arrays:
       x_train, m_train, x_calib, m_calib, x_test, m_test, r_bins, n_bins, dsd_time
    """
    # --- 1) load both datasets
    cong_path = (data_dir / "erf_data" / "congestus" / "noadv_coal_200m").with_suffix(
        ".nc"
    )
    rico_path = (data_dir / "rico" / "rico_coal_200m").with_suffix(".nc")

    ds_cong = xr.open_dataset(cong_path)
    ds_rico = xr.open_dataset(rico_path)

    # --- 2) optional time‐subsample
    if sample_time is not None:
        ds_cong = ds_cong.isel(t=sample_time)
        ds_rico = ds_rico.isel(t=sample_time)
    else:
        # default: keep all congestus timesteps, trim rico to match
        nt_cong = ds_cong.sizes["t"]
        ds_rico = ds_rico.isel(t=slice(0, nt_cong))

    # --- 3) split congestus into train/calib
    ds_train, idx_train, ds_calib, idx_calib = split_by_index(
        ds_cong, dim="loc", test_size=calib_size, random_state=random_state
    )

    # --- 4) test set is the *entire* rico dataset
    ds_test = ds_rico

    # --- 5) compute global m_scale from congestus only
    m_scale = ds_cong["dmdlnr"].sum(dim="bin").transpose("loc", "t").max().item()

    # --- 6) prepare arrays
    x_train, m_train = prepare(ds_train, m_scale)
    x_calib, m_calib = prepare(ds_calib, m_scale)
    x_test, m_test = prepare(ds_test, m_scale)

    # --- 7) other metadata
    r_bins = ds_cong["rbin_l"].to_numpy()
    n_bins = x_train.shape[-1]
    dsd_time = ds_cong["t"].to_numpy() - ds_cong["t"].to_numpy()[0]

    return {
        "x_train": x_train,
        "m_train": m_train,
        "idx_train": idx_train,
        "x_calib": x_calib,
        "m_calib": m_calib,
        "idx_calib": idx_calib,
        "x_test": x_test,
        "m_test": m_test,
        "r_bins_edges": r_bins,
        "n_bins": n_bins,
        "dsd_time": dsd_time,
    }


# Train on congestus, calibrate and test on RICO
def open_congestus_train_rico_calib_test(
    test_size=0.3,
    sample_time=None,
    random_state=1952,
    data_dir=Path(__file__).parent.parent / "data",
):
    """
    1) Loads congestus_coal_200m.nc as the *entire* training set.
    2) Loads rico_coal_200m.nc and splits it into calib/test by test_size.
    3) Computes m_scale from (congestus + rico_calib).
    4) Returns dict of numpy arrays:
       x_train, m_train, x_calib, m_calib, x_test, m_test, r_bins, n_bins, dsd_time
    """
    cong_path = (data_dir / "erf_data" / "congestus" / "noadv_coal_200m").with_suffix(
        ".nc"
    )
    rico_path = (data_dir / "rico" / "rico_coal_200m").with_suffix(".nc")

    ds_cong = xr.open_dataset(cong_path)
    ds_rico = xr.open_dataset(rico_path)

    if sample_time is not None:
        ds_cong = ds_cong.isel(t=sample_time)
        ds_rico = ds_rico.isel(t=sample_time)
    else:
        nt_cong = ds_cong.sizes["t"]
        ds_rico = ds_rico.isel(t=slice(0, nt_cong))

    # train = all congestus
    ds_train = ds_cong

    # split rico into calib / test
    rico_calib, idx_calib, rico_test, idx_test = split_by_index(
        ds_rico, dim="loc", test_size=test_size, random_state=random_state
    )
    ds_calib = rico_calib
    ds_test = rico_test

    # m_scale from everything except the sacred test set
    ds_for_scale = xr.concat([ds_train, ds_calib], dim="loc")
    m_scale = ds_for_scale["dmdlnr"].sum(dim="bin").transpose("loc", "t").max().item()

    x_train, m_train = prepare(ds_train, m_scale)
    x_calib, m_calib = prepare(ds_calib, m_scale)
    x_test, m_test = prepare(ds_test, m_scale)

    r_bins = ds_cong["rbin_l"].to_numpy()
    n_bins = x_train.shape[-1]
    dsd_time = ds_cong["t"].to_numpy() - ds_cong["t"].to_numpy()[0]

    return {
        "x_train": x_train,
        "m_train": m_train,
        "x_calib": x_calib,
        "m_calib": m_calib,
        "idx_calib": idx_calib,
        "x_test": x_test,
        "m_test": m_test,
        "idx_test": idx_test,
        "r_bins_edges": r_bins,
        "n_bins": n_bins,
        "dsd_time": dsd_time,
    }


def open_congestus_train_rico_test(
    sample_time=None, random_state=1952, data_dir=Path(__file__).parent.parent / "data"
):
    """
    1) Load all congestus_coal_200m.nc (61 timesteps).
    2) Load all rico_coal_200m.nc (101 timesteps).
    3) If sample_time is provided, apply to both. Otherwise trim RICO
       to the first nt_cong timesteps (default nt_cong=61).
    4) Compute m_scale from congestus only.
    5) Prepare and return numpy arrays:
       x_train, m_train, x_test, m_test, r_bins_edges, r_bins_edges_r, n_bins, dsd_time
    """
    cong_path = (data_dir / "erf_data" / "congestus" / "noadv_coal_200m").with_suffix(
        ".nc"
    )
    rico_path = (data_dir / "rico" / "rico_coal_200m").with_suffix(".nc")

    ds_cong = xr.open_dataset(cong_path)
    ds_rico = xr.open_dataset(rico_path)

    # --- time alignment ---
    if sample_time is not None:
        ds_cong = ds_cong.isel(t=sample_time)
        ds_rico = ds_rico.isel(t=sample_time)
    else:
        # trim rico to first nt_cong timesteps
        nt_cong = ds_cong.sizes["t"]
        ds_rico = ds_rico.isel(t=slice(0, nt_cong))

    # --- define train/test sets ---
    ds_train = ds_cong
    ds_test = ds_rico

    # --- compute normalization scale from congestus only ---
    m_scale = ds_train["dmdlnr"].sum(dim="bin").transpose("loc", "t").max().item()

    # --- prepare numpy arrays ---
    x_train, m_train = prepare(ds_train, m_scale)
    x_test, m_test = prepare(ds_test, m_scale)

    # --- metadata ---
    r_bins_edges = ds_cong["rbin_l"].to_numpy()
    n_bins = x_train.shape[-1]
    # relative time axis (seconds or minutes as in the file)
    dsd_time = ds_cong["t"].to_numpy() - ds_cong["t"].to_numpy()[0]

    return {
        "x_train": x_train,  # shape: (n_train_loc, nt, n_bins)
        "m_train": m_train,  # shape: (n_train_loc, nt)
        "x_test": x_test,  # shape: (n_test_loc,  nt, n_bins)
        "m_test": m_test,  # shape: (n_test_loc,  nt)
        "r_bins_edges": r_bins_edges,  # 1D array, length = n_bins+1 or n_bins
        "n_bins": n_bins,
        "dsd_time": dsd_time,  # 1D array, length = nt
    }


def resampled_indices(test_data):
    return np.random.randint(0, len(test_data), size=len(test_data))


class NormedBinDatasetDzDt(Dataset):
    def __init__(self, dmdlnr_normed, dsd_time, M):
        """
        Normed binned dataset pytorch class

        :param dmdlnr_normed: Original normed dmdlnr data
        :param dsd_time: Time
        :param M: Mass
        """
        self.nbin = dmdlnr_normed.shape[2]
        self.t = dsd_time
        self.dt = self.t[1] - self.t[0]
        self.x = dmdlnr_normed.reshape(-1, 1, self.nbin).astype(np.float32)
        self.dx = np.gradient(dmdlnr_normed, axis=1).reshape(-1, 1, self.nbin).astype(
            np.float32
        ) / self.dt.astype(np.float32)
        self.M = M.reshape(-1, 1, 1).astype(np.float32)

    def __len__(self):
        return int(self.x.shape[0])

    def __getitem__(self, idx):
        return self.x[idx, :], self.dx[idx, :], self.M[idx]


class NormedBinDatasetAR(Dataset):
    def __init__(self, dmdlnr_normed, M, lag=1):
        """
        Normed binned dataset pytorch class for AR model

        :param dmdlnr_normed: Original normed dmdlnr data
        :param M: Mass
        :param lag: Lags to use for AR model
        """
        self.nbin = dmdlnr_normed.shape[2]
        self.lag = lag
        self.bin0 = (
            []
        )  # dmdlnr_normed.astype(np.float32)[:,:-1*lag,:].reshape([-1, 1, self.nbin])
        self.bin1 = (
            []
        )  # dmdlnr_normed.astype(np.float32)[:,lag:,:].reshape([-1, 1, self.nbin])
        self.M = []  # M.astype(np.float32).reshape([-1, 1, 1])

        for i in range(dmdlnr_normed.shape[1] - lag):
            self.bin0.append(dmdlnr_normed[:, i : i + lag, :].astype(np.float32))
            self.bin1.append(dmdlnr_normed[:, i + lag, :].astype(np.float32))
            self.M.append(M[:, i + lag].astype(np.float32))

        self.bin0 = np.array(self.bin0).reshape([-1, lag, self.nbin])
        self.bin1 = np.array(self.bin1).reshape([-1, 1, self.nbin])
        self.M = np.array(self.M).reshape([-1, 1, 1])

    def __len__(self):
        return int(self.bin0.shape[0])

    def __getitem__(self, idx):
        return self.bin0[idx, :], self.bin1[idx, :], self.M[idx]


class BinDatasetSed(Dataset):
    def __init__(self, dmdlnr, flux, M):
        """
        Normed binned dataset pytorch class for sedimentation flux prediction

        Note: Unlike DzDt dataset, sedimentation data has no time dimension -
        each sample is a single snapshot with its corresponding flux.

        :param dmdlnr_normed: Normalized dmdlnr data (shape: [n_samples, n_bins])
        :param flux: Sedimentation flux data (shape: [n_samples, n_bins])
        :param M: Mass (shape: [n_samples])
        """
        self.nbin = dmdlnr.shape[1]
        self.x = dmdlnr.reshape(-1, 1, self.nbin).astype(np.float32)
        self.flux = flux.reshape(-1, 1, self.nbin).astype(np.float32)
        self.M = M.reshape(-1, 1, 1).astype(np.float32)

    def __len__(self):
        return int(self.x.shape[0])

    def __getitem__(self, idx):
        return self.x[idx, :], self.flux[idx, :], self.M[idx]


class CondensationDataset(Dataset):
    def __init__(self, x, dgdt, temp, sat_ratio, m):
        """
        Dataset for condensation tendency prediction.

        Args:
            x: Normalized DSD data (shape: [n_samples, n_bins])
            dgdt: Condensation tendency data (shape: [n_samples, n_bins])
            temp: Temperature data (shape: [n_samples])
            sat_ratio: Saturation ratio data (shape: [n_samples])
            m: Total mass (shape: [n_samples])
        """
        self.nbin = x.shape[1]
        self.x = x.reshape(-1, 1, self.nbin).astype(np.float32)
        self.dgdt = dgdt.reshape(-1, 1, self.nbin).astype(np.float32)
        self.temp = temp.reshape(-1, 1, 1).astype(np.float32)
        self.sat_ratio = sat_ratio.reshape(-1, 1, 1).astype(np.float32)
        self.M = m.reshape(-1, 1, 1).astype(np.float32)

    def __len__(self):
        return int(self.x.shape[0])

    def __getitem__(self, idx):
        return (
            self.x[idx, :],
            self.dgdt[idx, :],
            self.temp[idx, :],
            self.sat_ratio[idx, :],
            self.M[idx]
        )


def sindy_library_tensor(z, latent_dim, poly_order):
    """
    Create SINDy "library" tensor

    :param z: Latent variables
    :param latent_dim: Latent dimension
    :param poly_order: Polynomial order used in SINDy
    :return: Matrix representing SINDy library
    """
    library_dim = library_size(latent_dim, poly_order)
    if len(z.shape) == 1:
        z = z.unsqueeze(0)
    if len(z.shape) == 2:
        z = z.unsqueeze(1)
    # Create tensor on same device and dtype as input z
    new_library = torch.zeros(
        z.shape[0], z.shape[1], library_dim, device=z.device, dtype=z.dtype
    )

    # i = 0: constant
    idx = 0
    new_library[:, :, idx] = 1.0

    idx += 1
    # i = 1:nl + 1 -> first order
    if poly_order >= 1:
        for i in range(latent_dim):
            new_library[:, :, idx + i] = z[:, :, i]

    idx += latent_dim
    # second order
    if poly_order >= 2:
        for i in range(latent_dim):
            for j in range(i, latent_dim):
                new_library[:, :, idx] = z[:, :, i] * z[:, :, j]
                idx += 1

    # third order+
    for order in range(3, poly_order + 1):
        for idxs in combinations_with_replacement(range(latent_dim), order):
            term = z[:, :, idxs[0]]
            for i in idxs[1:]:
                term = term * z[:, :, i]
            new_library[:, :, idx] = term
            idx += 1

    return new_library


def library_size(n, poly_order):
    """
    Calculate size of SINDy library

    :param n:
    :param poly_order: Polynomial order used in SINDy
    :return: SINDy library size
    """
    l = 0
    for k in range(poly_order + 1):
        l += int(binom(n + k - 1, k))
    return l


def simulate(z0, T, dz_network, z_lim):
    """
    Simulate the DSD evolution using the latent space predictions

    :param z0: Initial latent variables
    :param T: Time
    :param dz_network: Network to calculate dz
    :param z_lim:
    :return:
    """

    def f(t, z):
        n_latent = z.size
        dz = dz_network(torch.Tensor(z)).squeeze().detach().numpy()
        for il in range(n_latent):
            if (z[il] >= z_lim[il][1]) or (z[il] <= z_lim[il][0]):
                dz[il] = 0.0
        return dz

    Z = np.zeros((z0.shape[0], T.shape[0], z0.shape[1]))
    for i in range(z0.shape[0]):
        sol = solve_ivp(f, [T[0], T[-1]], z0[i], method="RK45", t_eval=T)
        Z[i,:,:] = sol.y.T
    return Z


def simulate_damped(z0, T, dz_network, eps, p):
    """
    z0: (D,) initial state (latent L plus mass 1)
    T:  (T,) time grid
    dz_network: callable taking torch tensor (1, D) or (D,) -> returning (1, D) or (D,)
    eps: damping coefficient (>0)
    p:   odd integer exponent (e.g., 3, 5)
    """
    z0 = np.asarray(z0, dtype=float)
    D = z0.shape[0]

    if p <= 0 or p % 2 == 0:
        raise ValueError("p must be a positive odd integer")

    def f(t, z):
        # evaluate network derivative
        dz = dz_network(torch.as_tensor(z, dtype=torch.float32).unsqueeze(0))
        dz = np.asarray(dz.detach().cpu().numpy()).ravel()
        if dz.shape[0] != D:
            raise ValueError(
                f"dz_network returned length {dz.shape[0]} but expected {D}"
            )

        # apply damping to *all* coordinates (latent and mass)
        dz -= eps * z * (np.abs(z) ** (p - 1))
        return dz

    sol = solve_ivp(f, [float(T[0]), float(T[-1])], z0, method="LSODA", t_eval=T)
    return sol.y.T


def champion_calculate_weights(ds, lambda1_metaweight=0.5, lambda3=1.0):
    """
    Calculate weights (lambdas) for loss terms.
    See Champion et al. supplementary materials for information on how these
    are calculated.

    :param ds: Training dataset
    :param lambda1_metaweight: lambda1 is specified as "slightly less than", this sets that
    :param lambda3: Reconstruction weight, currently just set to 1.0 but this function allows this to be
                    programmatically changed.
    :return: lambda1, lambda2, lambda3
    """
    xx = np.squeeze(ds.x)
    dx = np.squeeze(ds.dx)
    xxl2 = np.linalg.norm(xx, ord=2, axis=1) ** 2
    dxl2 = np.linalg.norm(dx, ord=2, axis=1) ** 2
    lambda1 = xxl2.sum() / dxl2.sum() * lambda1_metaweight
    lambda2 = lambda1 / 1e2  # 2 orders of magnitude smaller
    return lambda1, lambda2, lambda3

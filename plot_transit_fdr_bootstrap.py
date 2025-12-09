
#!/usr/bin/env python3
"""
Circular block bootstrap + FDR significance for climate model differences.

- Works with inputs shaped (time, lat) or (time, lat, lon).
- Computes NEW - CTRL differences.
- Optional linear detrending and seasonal-cycle removal (for monthly data).
- Circular Block Bootstrap across time (preserves serial correlation).
- Benjamini-Hochberg FDR across spatial points.

Dependencies:
  pip install xarray netcdf4 scipy statsmodels arch matplotlib cartopy pandas
"""
import numpy as np
import xarray as xr
import matplotlib.pyplot as plt
from statsmodels.stats.multitest import fdrcorrection
from arch.bootstrap import CircularBlockBootstrap
import cartopy.crs as ccrs
import argparse

def _normalize_resampled_to_TM(arr, M):
    import numpy as _np
    # unwrap tuples/lists that sometimes appear from arch
    if isinstance(arr, (list, tuple)):
        # if it's a tuple like (data, idx) keep the first that is ndarray-like
        for item in arr:
            try:
                a = _np.asarray(item)
                if a.size > 0:
                    arr = a
                    break
            except Exception:
                continue
    a = _np.asarray(arr)
    # ensure we can find the M dimension
    if M not in a.shape:
        # try to flatten and reshape if total size divisible by M
        if a.size % M != 0:
            raise ValueError("Resampled array has shape {a.shape} which does not contain M={M} and is not divisible by M.")
        a = a.reshape(-1, M)
        return a
    # move the M-sized axis to the last
    axis_m = list(a.shape).index(M)
    a = _np.moveaxis(a, axis_m, -1)
    # collapse leading dims into time
    a = a.reshape(-1, M)
    return a


# ----------------- utilities -----------------

def detrend_linear(da: xr.DataArray, time_dim: str = "time") -> xr.DataArray:
    """Remove a linear trend along time_dim per grid cell."""
    pf = da.polyfit(dim=time_dim, deg=1, skipna=True)
    trend = xr.polyval(da[time_dim], pf.polyfit_coefficients)
    return da - trend

def remove_seasonal_cycle(da: xr.DataArray, time_dim: str = "time") -> xr.DataArray:
    """Remove monthly climatology from a monthly time series."""
    clim = da.groupby(f"{time_dim}.month").mean(time_dim, skipna=True)
    return da.groupby(f"{time_dim}.month") - clim

def fdr_mask_nd(pvals_da: xr.DataArray, alpha: float = 0.05, time_dim: str = "time") -> xr.DataArray:
    """FDR mask across all non-time dims; returns boolean DataArray matching pvals_da."""
    space_dims = [d for d in pvals_da.dims if d != time_dim]
    if not space_dims:
        return xr.full_like(pvals_da, True, dtype=bool)
    stacked = pvals_da.stack(z=space_dims)  # (time, z) if time present; else just (z)
    if time_dim in stacked.dims:
        p = stacked.values
        reject = np.zeros_like(p, dtype=bool)
        for ti in range(p.shape[0]):
            row = p[ti]
            valid = np.isfinite(row)
            if valid.any():
                rej_valid, _ = fdrcorrection(row[valid], alpha=alpha)
                tmp = np.zeros_like(row, dtype=bool)
                tmp[valid] = rej_valid
                reject[ti] = tmp
            else:
                reject[ti] = False
        out = xr.DataArray(reject, dims=("time","z"), coords={"time": stacked["time"], "z": stacked["z"]}).unstack("z")
    else:
        row = stacked.values
        valid = np.isfinite(row)
        rej = np.zeros_like(row, dtype=bool)
        if valid.any():
            rej_valid, _ = fdrcorrection(row[valid], alpha=alpha)
            rej[valid] = rej_valid
        out = xr.DataArray(rej, dims=("z",), coords={"z": stacked["z"]}).unstack("z")
    return out

def field_mean_diff_bootstrap_ctrl_new(
    ctrl: xr.DataArray,
    new: xr.DataArray,
    block_size: int = 10,
    n_boot: int = 1000,
    detrend: bool = True,
    remove_seasonal: bool = False,
    time_dim: str = "time",
) -> xr.Dataset:
    """Circular-block bootstrap test of mean difference (NEW - CTRL) preserving autocorrelation."""
    # align & preprocess
    ctrl, new = xr.align(ctrl, new, join="inner")
    Xp, Yp = ctrl, new
    if remove_seasonal:
        Xp = remove_seasonal_cycle(Xp, time_dim)
        Yp = remove_seasonal_cycle(Yp, time_dim)
    if detrend:
        Xp = detrend_linear(Xp, time_dim)
        Yp = detrend_linear(Yp, time_dim)

    # Build difference
    D = Yp - Xp  # (time, ...)
    space_dims = [d for d in D.dims if d != time_dim]
    # mask complete valid pixels along time
    valid = np.isfinite(D).all(time_dim)

    # Stack space
    D_stacked = D.where(valid).stack(z=space_dims)  # (time, z)
    # Drop any columns that still contain NaNs
    good_cols = np.isfinite(D_stacked).all(time_dim)
    D_stacked = D_stacked[:, good_cols]
    if D_stacked.size == 0:
        raise ValueError("No valid grid points after masking.")

    # N x M
    D_np = D_stacked.to_numpy()
    T, M = D_np.shape
    mean_obs = np.nanmean(D_np, axis=0)

    # Bootstrap
    bs = CircularBlockBootstrap(block_size, D_np)
    boot_means = np.empty((n_boot, M), dtype=float)
    for i, boot in enumerate(bs.bootstrap(n_boot)):
        D_resampled = boot[0]
        D_resampled = _normalize_resampled_to_TM(D_resampled, M)
        boot_means[i] = np.nanmean(D_resampled, axis=0)

    # Two-sided empirical p-values
    greater = (boot_means >= mean_obs[None, :]).mean(axis=0)
    lesser  = (boot_means <= mean_obs[None, :]).mean(axis=0)
    p_emp   = 2 * np.minimum(greater, lesser)
    p_emp   = np.clip(p_emp, 0, 1)

    # Percentile CI
    ci_low  = np.percentile(boot_means,  2.5, axis=0)
    ci_high = np.percentile(boot_means, 97.5, axis=0)

    # Build back DataArrays on stacked z then unstack
    coords_z = D_stacked["z"]
    mean_da = xr.DataArray(mean_obs, dims=("z",), coords={"z": coords_z}).unstack("z")
    p_da    = xr.DataArray(p_emp,    dims=("z",), coords={"z": coords_z}).unstack("z")
    lo_da   = xr.DataArray(ci_low,   dims=("z",), coords={"z": coords_z}).unstack("z")
    hi_da   = xr.DataArray(ci_high,  dims=("z",), coords={"z": coords_z}).unstack("z")

    return xr.Dataset({"mean_diff": mean_da, "p_boot": p_da, "ci_low": lo_da, "ci_high": hi_da})

# ----------------- plotting helper -----------------

def plot_map_or_section(mean_diff: xr.DataArray, reject: xr.DataArray, title: str, ax):
    """Plot mean_diff masked by reject (boolean) on given matplotlib axis."""
    masked = mean_diff.where(reject)
    dims = set(masked.dims)
    if "lon" in dims and "lat" in dims and masked.ndim == 2:
        # map (no projection by default; user can wrap with cartopy externally if needed)
        im = masked.plot(ax=ax, cmap="RdBu_r", center=0, add_colorbar=True)
        ax.set_title(title)
        return im
    elif "time" in dims and "lat" in dims and masked.ndim == 2:
        im = masked.plot(ax=ax, cmap="RdBu_r", center=0, add_colorbar=True)
        ax.set_title(title)
        return im
    elif "lat" in dims and masked.ndim == 1:
        im = masked.plot(ax=ax)
        ax.set_title(title)
        return im
    else:
        im = masked.plot(ax=ax, cmap="RdBu_r", center=0, add_colorbar=True)
        ax.set_title(title)
        return im

# ----------------- demo to replicate your seasons loop -----------------

def run_demo(block_size=10, n_boot=500, alpha=0.05, detrend=True, remove_seasonal=False):
    seasons = ['yearly','DJF','MAM','SON','JJA','MJJASO','NDJFMA']
    fig, axes = plt.subplots(nrows=4, ncols=2, figsize=(12, 16), constrained_layout=True)
    axes = axes.ravel()

    for i, s in enumerate(seasons):
        ctrl = xr.open_dataset(f"EC_transit/TAS_EC-Earth_control1_{s}_series.nc").mean('lon')['tas']
        new  = xr.open_dataset(f"EC_transit/TAS_EC-Earth_blowing_snow1_{s}_series.nc").mean('lon')['tas']

        stats_ds = field_mean_diff_bootstrap_ctrl_new(
            ctrl, new,
            block_size=block_size, n_boot=n_boot,
            detrend=detrend, remove_seasonal=remove_seasonal, time_dim="time"
        )

        # FDR across spatial dims PER TIME; then build a conservative any-time mask
        p = stats_ds["p_boot"]
        # Per-time FDR
        reject_time = fdr_mask_nd(p, alpha=alpha, time_dim="time")
        # Collapse to "any significant time" (conservative marker for plotting a mean)
        reject_any = (reject_time.any("time")).rename("reject_any")

        mean_over_time = stats_ds["mean_diff"].mean("time")
        plot_map_or_section(mean_over_time, reject_any, title=s, ax=axes[i])

    axes[-1].set_visible(False)
    plt.suptitle("Mean difference (NEW - CTRL), FDR-significant (any-time)", fontsize=14)
    plt.show()

def main():
    ap = argparse.ArgumentParser(description="Circular Block Bootstrap + FDR for climate model differences.")
    ap.add_argument("--ctrl", help="Control NetCDF path.")
    ap.add_argument("--new",  help="New-parameterization NetCDF path.")
    ap.add_argument("--var",  help="Variable name present in both files.")
    ap.add_argument("--out",  help="Optional NetCDF output path to save stats.")
    ap.add_argument("--block", type=int, default=10, help="Block size for circular block bootstrap (in time steps).")
    ap.add_argument("--nboot", type=int, default=1000, help="Number of bootstrap replicates.")
    ap.add_argument("--alpha", type=float, default=0.05, help="FDR alpha.")
    ap.add_argument("--no-detrend", action="store_true", help="Disable linear detrending.")
    ap.add_argument("--remove-seasonal", action="store_true", help="Remove monthly seasonal cycle before detrending.")
    ap.add_argument("--demo", action="store_true", help="Run demo across predefined seasons (paths as in your script).")
    args = ap.parse_args()

    detrend = not args.no_detrend

    if args.demo or (args.ctrl is None and args.new is None):
        run_demo(block_size=args.block, n_boot=args.nboot, alpha=args.alpha,
                 detrend=detrend, remove_seasonal=args.remove_seasonal)
        return

    if not (args.ctrl and args.new and args.var):
        raise SystemExit("Provide --ctrl, --new, and --var for single-case mode, or use --demo.")

    ds_ctrl = xr.open_dataset(args.ctrl)[args.var]
    ds_new  = xr.open_dataset(args.new)[args.var]

    stats_ds = field_mean_diff_bootstrap_ctrl_new(
        ds_ctrl, ds_new,
        block_size=args.block, n_boot=args.nboot,
        detrend=detrend, remove_seasonal=args.remove_seasonal, time_dim="time"
    )

    reject = fdr_mask_nd(stats_ds["p_boot"], alpha=args.alpha, time_dim="time")
    stats_ds = stats_ds.assign(reject_fdr=reject)

    if args.out:
        encoding = {v: {"zlib": True, "complevel": 4} for v in stats_ds.data_vars}
        stats_ds.to_netcdf(args.out, encoding=encoding)
        print(f"Saved stats to {args.out}")

    # Quicklook plot: mean over time with any-time significance
    pmin = stats_ds["p_boot"].min("time")
    reject_any = fdr_mask_nd(pmin.expand_dims(time=[0]).rename({"time":"time"}), alpha=args.alpha, time_dim="time").squeeze("time")
    mean_over_time = stats_ds["mean_diff"].mean("time")

    fig, ax = plt.subplots(figsize=(8, 4))
    plot_map_or_section(mean_over_time, reject_any, title="Mean difference (NEW - CTRL), FDR-significant", ax=ax)
    plt.show()

if __name__ == "__main__":
    main()

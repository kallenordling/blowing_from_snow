import numpy as np
import xarray as xr
import matplotlib.pyplot as plt
from scipy import stats
from statsmodels.stats.multitest import fdrcorrection
import matplotlib.patches as mpatches


def _get_lat_time_dims(da: xr.DataArray):
    lat_name = "lat" if "lat" in da.dims else ("latitude" if "latitude" in da.dims else None)
    if lat_name is None or "time" not in da.dims:
        raise ValueError("DataArray must have 'time' and 'lat' (or 'latitude') dims.")
    return lat_name, "time"

def _fdr_along_time(pvals_row, alpha=0.05):
    valid = np.isfinite(pvals_row)
    out = np.zeros_like(valid, dtype=bool)
    if valid.any():
        rej, _ = fdrcorrection(pvals_row[valid], alpha=alpha)
        out[valid] = rej
    return out

from scipy import stats
import numpy as np
import xarray as xr

def _hac_pvals_rolling(diff: xr.DataArray, time_dim="time", window=9, hac_max_lag=None):
    """
    Newey–West / HAC p-values for the rolling mean of `diff`,
    using Bartlett kernel up to lag L (hac_max_lag).
    Returns xr.DataArray (lat,time) of two-sided p-values.
    """
    # Build explicit rolling windows: dims (..., time) -> (..., time, win)
    roll = diff.rolling({time_dim: window}, center=True).construct(window_dim="win")  # dims: lat,time,win

    def pval_hac_1d(x, L):
        # x: 1D array for one window (length = window)
        x = np.asarray(x, dtype=float)
        mask = np.isfinite(x)
        x = x[mask]
        n = x.size
        if n < 3:
            return np.nan

        m = x.mean()
        x0 = x - m

        # sample autocovariances gamma_k (dividing by n, not n-k, is standard for HAC)
        def autocov(k):
            return np.dot(x0[k:], x0[:-k]) / n if k > 0 else np.dot(x0, x0) / n

        # choose bandwidth L if not given
        if L is None:
            # a common rule-of-thumb; you can swap for int(np.floor(n/3)) if preferred
            L_eff = max(1, int(np.floor(n ** (1/3))))
        else:
            L_eff = max(1, int(min(L, n - 1)))

        gamma0 = autocov(0)
        s = gamma0
        for k in range(1, L_eff + 1):
            w = 1.0 - k / (L_eff + 1.0)  # Bartlett kernel
            gk = autocov(k)
            s += 2.0 * w * gk

        # variance of the sample mean under HAC:
        var_mean = s / n
        if not np.isfinite(var_mean) or var_mean <= 0:
            return np.nan

        z = m / np.sqrt(var_mean)
        # Normal approx (z-test). For large n, this is standard with HAC SEs.
        p = 2.0 * (1.0 - stats.norm.cdf(abs(z)))
        return p

    pvals = xr.apply_ufunc(
        pval_hac_1d, roll,  # pass the windowed data
        input_core_dims=[["win"]],
        output_core_dims=[[]],
        kwargs={"L": hac_max_lag},
        vectorize=True,
        dask="parallelized",
        output_dtypes=[float],
    )
    return pvals

def significance_map(a: xr.DataArray,
                     b: xr.DataArray,
                     *,
                     alpha=0.05,
                     member_dim="member",
                     rolling_window=7,
                     autocorr_mode="hac",     # <-- new: "hac" or "none"
                     hac_max_lag=None,        # <-- new: max lag L for HAC (None → auto)
                     pvals: xr.DataArray | None = None,
                     use_pvals_only: bool = False,
                     apply_fdr: bool = True):
    """
    Return (diff, pvals_out, reject). See earlier docstring.
    """
    # Align
    a, b = xr.align(a, b, join="inner")
    lat_dim = "lat" if "lat" in a.dims else "latitude"
    time_dim = "time"

    diff = a - b

    if use_pvals_only:
        if pvals is None:
            raise ValueError("use_pvals_only=True requires 'pvals'.")
        pvals_out = xr.align(diff, pvals, join="inner")[1]

    else:
        if member_dim in a.dims and member_dim in b.dims:
            # ENSEMBLES: one-sample t-test across members
            d = a - b
            def ttest_1samp_0(x, axis):
                t, p = stats.ttest_1samp(x, popmean=0.0, axis=axis, nan_policy="omit")
                return p
            pvals_out = xr.apply_ufunc(
                ttest_1samp_0, d,
                input_core_dims=[[member_dim]],
                output_core_dims=[[]],
                kwargs={"axis": 0},
                vectorize=True,
                dask="parallelized",
                output_dtypes=[float],
            )
        else:
            # SINGLE RUNS: rolling mean significance with/without HAC
            if autocorr_mode == "hac":
                pvals_out = _hac_pvals_rolling(diff, time_dim=time_dim,
                                               window=int(rolling_window),
                                               hac_max_lag=hac_max_lag)
            elif autocorr_mode == "none":
                # original plain rolling t-test (assumes independence)
                n = int(rolling_window)
                roll = diff.rolling({time_dim: n}, center=True)
                roll_mean = roll.mean()
                roll_std  = roll.std()
                sem = roll_std / np.sqrt(n)
                t_stat = roll_mean / sem
                df = max(n - 1, 1)
                pvals_out = xr.apply_ufunc(
                    lambda t: 2 * stats.t.sf(np.abs(t), df=df),
                    t_stat,
                    dask="parallelized",
                    output_dtypes=[float],
                )
            else:
                raise ValueError("autocorr_mode must be 'hac' or 'none'.")

    # FDR along time per latitude
    from statsmodels.stats.multitest import fdrcorrection
    def _fdr_row(p_row):
        valid = np.isfinite(p_row)
        out = np.zeros_like(valid, dtype=bool)
        if valid.any():
            rej, _ = fdrcorrection(p_row[valid], alpha=alpha)
            out[valid] = rej
        return out

    if apply_fdr:
        reject = xr.apply_ufunc(
            _fdr_row, pvals_out,
            input_core_dims=[[time_dim]],
            output_core_dims=[[time_dim]],
            vectorize=True,
            dask="parallelized",
            output_dtypes=[bool],
        )
    else:
        reject = pvals_out < alpha

    return diff, pvals_out, reject
    
def plot_lat_time_significance(a: xr.DataArray, b: xr.DataArray,
                               alpha=0.05, member_dim="member",
                               rolling_window=7,
                               title="a - b (zonal means)",
                               hatch="///",
                               cmap="RdBu_r"):
    """
    Plot latitude–time Hovmöller of (a-b) with hatched overlay
    showing statistically significant regions (FDR < alpha)
    using pcolor for the hatch layer.
    """
    lat_dim, time_dim = _get_lat_time_dims(a)

    # Compute difference and significance
    diff, pvals, reject = significance_map(
        a, b, alpha=alpha, member_dim=member_dim, rolling_window=rolling_window
    )

    lat = diff[lat_dim].values
    time = diff[time_dim].values

    # ----- base color plot -----
    fig, ax = plt.subplots(figsize=(10, 5))
    pcm = ax.pcolormesh(time, lat, diff.transpose(lat_dim, time_dim),
                        cmap=cmap, shading="auto")
    cbar = plt.colorbar(pcm, ax=ax, pad=0.02)
    unit = diff.attrs.get("units", "")
    cbar.set_label(f"a - b ({unit})" if unit else "a - b")

    # ----- hatch overlay -----
    # Mask non-significant points; use transparent facecolor, hatched edge
    sig_mask = reject.transpose(lat_dim, time_dim).values
    hatch_data = np.where(sig_mask, 1, np.nan)
    sig = reject.transpose(lat_dim, time_dim).values
    sig_masked = np.ma.masked_where(~sig, sig)  # keep only True cells

    cs = ax.contourf(
        time, lat, sig_masked,
        levels=[0.5, 1.5],      # binary mask
        colors="none",          # no fill color
        hatches=["///"],        # your hatch pattern
        linewidths=0,
        zorder=5
    )

    # ----- labels and cosmetics -----
    ax.set_ylabel("Latitude")
    ax.set_xlabel("Time")
    if member_dim in a.dims:
        subtitle = f"(ensembles; per-lat FDR α={alpha})"
    else:
        subtitle = f"(rolling {rolling_window} steps; per-lat FDR α={alpha})"
    ax.set_title(f"{title} {subtitle}")

    # Legend patch showing hatch style
    hatch_patch = mpatches.Patch(facecolor='none', hatch=hatch, edgecolor='k',
                                 label=f"Significant (FDR < {alpha})")
    ax.legend(handles=[hatch_patch], loc="upper right", frameon=True)

    plt.tight_layout()
    plt.show()
# --- your input ---
s = "yearly"  # or whatever season identifier you loop over

# Load and take zonal means (lon-mean)
ctrl = xr.open_dataset(f"EC_transit/TAS_EC-Earth_control1_{s}_series.nc").mean("lon")["tas"]
exp  = xr.open_dataset(f"EC_transit/TAS_EC-Earth_blowing_snow1_{s}_series.nc").mean("lon")["tas"]

#ctrl=xr.open_dataset("EC_transit/od550ss_AERmon_EC-Earth_control1_"+s+"_series.nc").mean('lon')['od550ss']
#exp=xr.open_dataset("EC_transit/od550ss_AERmon_EC-Earth_blowing_snow1_"+s+"_series.nc").mean('lon')['od550ss']

# Ensure they share coords and same dims
ctrl, exp = xr.align(ctrl, exp)

# --- call the function from previous cell ---
plot_lat_time_significance(
    exp, ctrl,
    alpha=0.05,
    rolling_window=10,
    title=f"TAS (blowing snow – control) {s}",
    hatch="///"  # or "xx", "\\", "oo", etc.
)

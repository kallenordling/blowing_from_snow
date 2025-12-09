import numpy as np 

from scipy.special import erf

import matplotlib.pyplot as plt 

#import netCDF4 as nc 
#from mpl_toolkits.basemap import Basemap
import xarray as xr
import matplotlib as mpl
import matplotlib
from matplotlib.colors import LogNorm
import pandas as pd
import datetime
import os
#from xclim import ensembles
import glob
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from cartopy.mpl.gridliner import LONGITUDE_FORMATTER, LATITUDE_FORMATTER
import matplotlib.patches as mpatches
import matplotlib.colors as mcolors
from statsmodels.stats.multitest import multipletests
from scipy.stats import ttest_ind
from matplotlib.colors import ListedColormap, BoundaryNorm
import seaborn as sns
from statsmodels.stats.multitest import fdrcorrection
from scipy.stats import ttest_rel
from arch.bootstrap import CircularBlockBootstrap
import numpy as np
import xarray as xr
from scipy import stats

def _lag1_autocorr(x):
    """Lag-1 autocorrelation for a 1D array with NaNs dropped."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n = x.size
    if n < 3:
        return np.nan
    x = x - x.mean()
    # denom based on n-1 to avoid zero with constant arrays
    denom = np.dot(x, x)
    if denom <= 0:
        return np.nan
    num = np.dot(x[1:], x[:-1])
    return num / denom

def _twosample_t_ar1_1d(a, b):
    """
    Welch t-test for two samples with AR(1) correction via effective sample size:
      n_eff ≈ n * (1 - rho) / (1 + rho)
    Then use Welch-Satterthwaite df with n_eff in place of n.
    Returns (diff_mean, t_stat, df, p_val, n_eff_a, n_eff_b).
    """
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    a = a[np.isfinite(a)]
    b = b[np.isfinite(b)]
    na, nb = a.size, b.size
    if na < 3 or nb < 3:
        return (np.nan, np.nan, np.nan, np.nan, np.nan, np.nan)

    ma, mb = a.mean(), b.mean()
    va, vb = a.var(ddof=1), b.var(ddof=1)

    rho_a = _lag1_autocorr(a)
    rho_b = _lag1_autocorr(b)

    # Effective sample sizes for AR(1) (Bretherton/Quenouille-style)
    def neff(n, rho):
        if not np.isfinite(rho):
            return n
        # clip rho to (-0.99, 0.99) for stability
        rho = float(np.clip(rho, -0.99, 0.99))
        n_eff = n * (1.0 - rho) / (1.0 + rho)
        # keep within sensible bounds
        return float(np.clip(n_eff, 2.0, n))

    n_eff_a = neff(na, rho_a)
    n_eff_b = neff(nb, rho_b)

    # Welch t with AR(1)-inflated SE via n_eff
    se2 = va / n_eff_a + vb / n_eff_b
    if not np.isfinite(se2) or se2 <= 0:
        return (np.nan, np.nan, np.nan, np.nan, n_eff_a, n_eff_b)

    t_stat = (ma - mb) / np.sqrt(se2)

    # Welch–Satterthwaite df with n_eff playing the role of n
    # Guard df terms: need >1
    df_num = se2 ** 2
    term_a = (va / n_eff_a) ** 2 / max(n_eff_a - 1.0, 1.0)
    term_b = (vb / n_eff_b) ** 2 / max(n_eff_b - 1.0, 1.0)
    df_den = term_a + term_b
    df = df_num / df_den if df_den > 0 and np.isfinite(df_den) else np.nan

    # Two-sided p-value
    p_val = 2.0 * stats.t.sf(np.abs(t_stat), df) if np.isfinite(df) else np.nan

    return (ma - mb, t_stat, df, p_val, n_eff_a, n_eff_b)

def ttest_2samp(x, y, axis=-1):
    """Two-sample, two-sided t-test along a given axis."""
    t_stat, p_val = stats.ttest_ind(x, y, axis=axis, equal_var=False, nan_policy='omit')
    return p_val

def ttest_2samp_lon(a: xr.DataArray,
                        b: xr.DataArray,
                        sample_dim: str = "lon"):
    """
    Two-sample, two-sided Welch t-test along `sample_dim` with AR(1) correction (lag-1)
    via effective sample size. Returns an xr.Dataset with dims of a,b minus `sample_dim`:

      - diff_mean: mean(a) - mean(b)
      - t_stat
      - df
      - p_val
      - n_eff_a, n_eff_b

    Notes:
      - NaNs are ignored within each test.
      - Replace `sample_dim` with "time" or any axis you want.
    """
    a, b = xr.align(a, b, join="inner")

    out = xr.apply_ufunc(
        ttest_2samp,
        a, b,
        input_core_dims=[[sample_dim], [sample_dim]],
        output_core_dims=[[]],
        vectorize=True,
        dask="parallelized",
        output_dtypes=[float],
    )



    return xr.Dataset(
        {

            "p_val": out,

        }
    )

def ttest_2samp_lon_ar1(a: xr.DataArray,
                        b: xr.DataArray,
                        sample_dim: str = "lon"):
    """
    Two-sample, two-sided Welch t-test along `sample_dim` with AR(1) correction (lag-1)
    via effective sample size. Returns an xr.Dataset with dims of a,b minus `sample_dim`:

      - diff_mean: mean(a) - mean(b)
      - t_stat
      - df
      - p_val
      - n_eff_a, n_eff_b

    Notes:
      - NaNs are ignored within each test.
      - Replace `sample_dim` with "time" or any axis you want.
    """
    a, b = xr.align(a, b, join="inner")

    out = xr.apply_ufunc(
        _twosample_t_ar1_1d,
        a, b,
        input_core_dims=[[sample_dim], [sample_dim]],
        output_core_dims=[[], [], [], [], [], []],
        vectorize=True,
        dask="parallelized",
        output_dtypes=[float, float, float, float, float, float],
    )

    diff_mean, t_stat, df, p_val, n_eff_a, n_eff_b = out

    return xr.Dataset(
        {
            "diff_mean": diff_mean,
            "t_stat": t_stat,
            "df": df,
            "p_val": p_val,
            "n_eff_a": n_eff_a,
            "n_eff_b": n_eff_b,
        }
    )

def fdr_xarray(pvals: xr.DataArray, dim: str, alpha: float = 0.01, method: str = "indep"):
    """
    Apply FDR (Benjamini–Hochberg) along one dimension of a p-value DataArray.

    Parameters
    ----------
    pvals : xr.DataArray
        P-values (e.g., result of res["p_val"]).
    dim : str
        The dimension along which to control FDR (e.g., "time" or "lat").
    alpha : float, default 0.05
        FDR level.
    method : {"indep","negcorr"}
        fdrcorrection's dependency assumption (BH under independence or positive dependence).
        Use "negcorr" if you want the Benjamini–Yekutieli variant (more conservative).

    Returns
    -------
    reject : xr.DataArray[bool]  # True where significant after FDR
    qvals  : xr.DataArray[float] # FDR-adjusted p-values (aka. q-values)
    """
    def _fdr_1d(p):
        p = np.asarray(p, float)
        valid = np.isfinite(p)
        rej = np.zeros_like(p, dtype=bool)
        q = np.full_like(p, np.nan, dtype=float)
        if valid.any():
            r, qv = fdrcorrection(p[valid], alpha=alpha, method=method)
            rej[valid] = r
            q[valid] = qv
        return rej, q

    reject, qvals = xr.apply_ufunc(
        _fdr_1d,
        pvals,
        input_core_dims=[[dim]],
        output_core_dims=[[dim], [dim]],
        vectorize=True,
        dask="parallelized",
        output_dtypes=[bool, float],
    )
    return reject, qvals


def fdr_xarray(pvals: xr.DataArray, dim: str, alpha: float = 0.01, method: str = "indep"):
    """
    Apply Benjamini–Hochberg FDR along one dimension of an xarray DataArray.
    Returns (reject, qvals) with the same dims as pvals.
    """
    def _fdr_1d(p):
        p = np.asarray(p, float)
        valid = np.isfinite(p)
        rej = np.zeros_like(p, dtype=bool)
        q = np.full_like(p, np.nan, dtype=float)
        if valid.any():
            r, qv = fdrcorrection(p[valid], alpha=alpha, method=method)
            rej[valid] = r
            q[valid] = qv
        return rej, q

    reject, qvals = xr.apply_ufunc(
        _fdr_1d,
        pvals,
        input_core_dims=[[dim]],
        output_core_dims=[[dim], [dim]],
        vectorize=True,
        dask="parallelized",
        output_dtypes=[bool, float],
    )
    return reject, qvals


def get_ec_earth_filename(name, folder="EC_transit"):
	target = f"{name}_EC-Earth_blowing_snow1_annual_cycle.nc".lower()
	target2 = f"{name}_EC-Earth_control1_annual_cycle.nc".lower()
	folder_path = os.path.abspath(folder)
	ctrl=""
	exp=""
	try:
		for file in os.listdir(folder_path):
			file_lower = file.lower()
			print(file_lower)
			if file_lower == target:  # case-sensitive match
				ctrl= os.path.join(folder_path, file)
			if file_lower == target2:  # case-sensitive match
				exp= os.path.join(folder_path, file)
								
	except FileNotFoundError:
		raise FileNotFoundError(f"Folder '{folder}' does not exist.")
	return ctrl,exp
def calcMean(ds):
	weights = np.cos(np.deg2rad(ds.lat))
	ds_weighted = ds.weighted(weights)
	return ds_weighted.mean(("lon", "lat"))
	
def fdr_all_views(pvals: xr.DataArray,
                  time_dim: str = "time",
                  lat_dim: str = "lat",
                  alpha: float = 0.01,
                  method: str = "indep") -> xr.Dataset:
    """
    Run FDR in three ways for pvals(time, lat[, ...]):
      1) Across TIME separately for each latitude (reject_time, q_time).
      2) Across LAT separately for each time (reject_lat, q_lat).
      3) Globally across BOTH time & lat (reject_global, q_global).

    Returns an xr.Dataset with these six fields (missing ones omitted if dims not present).
    """
    out = {}

    # 1) Per-latitude over time
    if time_dim in pvals.dims:
        reject_t, q_t = fdr_xarray(pvals, dim=time_dim, alpha=alpha, method=method)
        out["reject_time"] = reject_t
        out["q_time"] = q_t

    # 2) Per-time over latitude
    if lat_dim in pvals.dims:
        reject_lat, q_lat = fdr_xarray(pvals, dim=lat_dim, alpha=alpha, method=method)
        out["reject_lat"] = reject_lat
        out["q_lat"] = q_lat

    # 3) Global over both time & lat (only if both dims exist)
    if time_dim in pvals.dims and lat_dim in pvals.dims:
        p_stack = pvals.stack(z=(time_dim, lat_dim))
        reject_z, q_z = fdr_xarray(p_stack, dim="z", alpha=alpha, method=method)
        out["reject_global"] = reject_z.unstack("z")
        out["q_global"] = q_z.unstack("z")

    if not out:
        raise ValueError("`pvals` must contain at least one of the specified dims to run FDR.")

    return xr.Dataset(out)

plt.rcParams.update({
    'font.size': 20,          # Default text
    'axes.titlesize': 20,     # Axes title
    'axes.labelsize': 30,     # X/Y labels
    'xtick.labelsize': 30,    # X tick labels
    'ytick.labelsize': 30,    # Y tick labels
    'legend.fontsize': 20,    # Legend
    'figure.titlesize': 20    # Figure title
})



var_list=['tas','lwp','clivi','cllow']#,'od550ss']
seasons=['monthly']
#titles={'tas':['a) Temperature','°C'],'od550ss':['b) Seasalt optical depth',''],'lwp':,'clivi':,'cllow':}
fig, axes = plt.subplots(
    nrows=len(var_list), ncols=2, figsize=(30, 15),  # big figure → big subplots
    constrained_layout=True              # auto spacing
)
#axes = axes.ravel()
for i,v in enumerate(var_list):
	for j,s in enumerate(seasons):

		#ctrl=xr.open_dataset("EC_transit/PR_EC-Earth_control1_"+s+"_series.nc").mean('lon')['pr']
		#exp=xr.open_dataset("EC_transit/PR_EC-Earth_blowing_snow1_"+s+"_series.nc").mean('lon')['pr']
		if v == "tas":
			ctrl=xr.open_dataset("EC_transit/TAS_EC-Earth_control1_"+s+"_series.nc")['tas'].groupby('time.month').mean()
			ctrl_artctic= calcMean(ctrl.sel(lat=slice(90,60)))
			ctrl_anrtctic= calcMean(ctrl.sel(lat=slice(-60,-90)))			
			#ctrl= ctrl.sel(time=ctrl['time.month'].isin([12]))
			exp=xr.open_dataset("EC_transit/TAS_EC-Earth_blowing_snow1_"+s+"_series.nc")['tas'].groupby('time.month').mean()
			exp_artctic= calcMean(exp.sel(lat=slice(90,60)))
			exp_anrtctic=calcMean(exp.sel(lat=slice(-60,-90)))
			#exp=exp.sel(time=exp['time.month'].isin([12]))
		elif v == "od550ss":
			ctrl=xr.open_dataset("EC_transit/od550ss_AERmon_EC-Earth_control1_"+s+"_series.nc")['od550ss']
			exp=xr.open_dataset("EC_transit/od550ss_AERmon_EC-Earth_blowing_snow1_"+s+"_series.nc")['od550ss']
		else:
			ctrl,exp = get_ec_earth_filename(v)
			print(ctrl)
			print(exp)
			ctrl=xr.open_dataset(ctrl)[v].groupby('time.month').mean()
			exp=xr.open_dataset(exp)[v].groupby('time.month').mean()
			exp_artctic= calcMean(exp.sel(lat=slice(90,60)))
			exp_anrtctic=calcMean(exp.sel(lat=slice(-60,-90)))
			ctrl_artctic= calcMean(ctrl.sel(lat=slice(90,60)))
			ctrl_anrtctic= calcMean(ctrl.sel(lat=slice(-60,-90)))
				
		print(ctrl.sel(lat=slice(90,60)))
		print(ctrl.sel(lat=slice(-60,-90)))
		diff_artctic= (exp_artctic-ctrl_artctic)#.groupby('time.month').mean()
		diff_anrtctic= (exp_anrtctic-ctrl_anrtctic)#.groupby('time.month').mean()
		print(diff_artctic)

		#diff.plot(ax=axes[i])
		ctrl_anrtctic.plot(ax=axes[i,0],linewidth=5,label='Antartic CTRL')
		exp_anrtctic.plot(ax=axes[i,0],linewidth=5,label='Antartic EXP')
		ctrl_artctic.plot(ax=axes[i,0],linewidth=5,label='Arctic CTRL')
		exp_artctic.plot(ax=axes[i,0],linewidth=5,label='Arctic EXP')
				
		diff_anrtctic.plot(ax=axes[i,1],linewidth=5,label='Antartic')
		diff_artctic.plot(ax=axes[i,1],linewidth=5,label='Arctic')		

		#axes.set_title(titles[v][0],ha="left",fontsize=25,loc='left')
		#axes.set_ylabel(v)
		#axes.set_xlabel("Month")
axes[0,0].legend()
axes[0,1].legend()
plt.savefig("figures/zonal_means/transit_annualy_cycle.png")


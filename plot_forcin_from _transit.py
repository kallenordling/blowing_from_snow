import numpy as np
import xarray as xr
import matplotlib.pyplot as plt
import matplotlib
import os

# ---------------------------------------------------------------------
# 1. Season selection helper
# ---------------------------------------------------------------------

def select_season(data, season):
    """
    Select 'winter' (DJF), 'summer' (JJA), or 'annual' from a DataArray or Dataset
    with a 'time' coordinate. For 'annual', returns the original data.
    """
    if 'time' not in data.coords:
        raise ValueError("Input data must have a 'time' coordinate.")

    s = season.lower()
    if s == 'winter':
        months = [12, 1, 2]
    elif s == 'summer':
        months = [6, 7, 8]
    else:
        # 'annual' or anything else -> no filtering
        return data

    return data.sel(time=data['time.month'].isin(months))

# ---------------------------------------------------------------------
# 2. File loading helpers for EC-Earth output (one flux per file)
# ---------------------------------------------------------------------

def load_single_flux(var_name, run, season, base_dir="./ec_data"):
    """
    Load a single flux variable from a file with naming:
        <var_name>_EC-Earth_<run>_annual_cycle.nc

    Example:
        var_name = "rsds"
        run = "blowing_snow1"
        -> "./ec_data/rsds_EC-Earth_blowing_snow1_annual_cycle.nc"

    Returns:
        xarray.DataArray with the appropriate variable.
    """
    fname = os.path.join(base_dir, f"{var_name}_EC-Earth_{run}_annual_cycle.nc")
    if not os.path.exists(fname):
        raise FileNotFoundError(f"File not found: {fname}")

    ds = xr.open_dataset(fname)

    # Try to grab the variable by name, with a couple of fallbacks
    for cand in [var_name, var_name.upper(), var_name.lower()]:
        if cand in ds:
            da = ds[cand]
            break
    else:
        # Fallback to the first data variable
        if len(ds.data_vars) == 0:
            raise ValueError(f"No data variables in file {fname}")
        first_var = list(ds.data_vars)[0]
        da = ds[first_var]

    # Apply seasonal selection (no-op for 'annual')
    da = select_season(da, season)

    return da


def load_vars(run, season, base_dir="./EC_transit"):
    """
    Load all required flux variables for a run and season, when *each flux
    is stored in a separate file*.

    Required variables (each in its own file):
      rsds   : surface downwelling shortwave
      rsus   : surface upwelling shortwave
      rsnscs : net shortwave clear-sky (down - up)
      rlds   : surface downwelling longwave
      rlus   : surface upwelling longwave
      rlnscs : net longwave clear-sky (down - up)
    """
    vars_dict = {}
    for v in ["rsds", "rsus", "rsnscs", "rlds", "rlus", "rlnscs"]:
        vars_dict[v] = load_single_flux(v.upper(), run, season, base_dir=base_dir)

    return vars_dict

# ---------------------------------------------------------------------
# 3. Derived surface flux components
# ---------------------------------------------------------------------

def compute_flux_component(vkey, vars_dict):
    """
    Compute surface flux components using variable names:
      rsds, rsus, rsnscs, rlds, rlus, rlnscs.

    vkey can be one of:
      'ssr'           : net SW all-sky at surface      (rsds - rsus)
      'str'           : net LW all-sky at surface      (rlds - rlus)
      'ssrc'          : net SW clear-sky at surface    (rsnscs)
      'strc'          : net LW clear-sky at surface    (rlnscs)
      'cloud_solar'   : cloud SW radiative effect      (CRE_SW)
      'cloud_thermal' : cloud LW radiative effect      (CRE_LW)

    All fluxes are in W m-2, with positive downward.
    """

    rsds   = vars_dict["rsds"]
    rsus   = vars_dict["rsus"]
    rsnscs = vars_dict["rsnscs"]
    rlds   = vars_dict["rlds"]
    rlus   = vars_dict["rlus"]
    rlnscs = vars_dict["rlnscs"]

    if vkey == "ssr":        # NET SW all-sky: down - up
        return rsds - rsus

    elif vkey == "str":      # NET LW all-sky: down - up
        return rlds - rlus

    elif vkey == "ssrc":     # NET SW clear-sky (already net)
        return rsnscs

    elif vkey == "strc":     # NET LW clear-sky (already net)
        return rlnscs

    elif vkey == "cloud_solar":
        # CRE_SW = (SW all-sky) − (SW clear-sky)
        return (rsds - rsus) - rsnscs

    elif vkey == "cloud_thermal":
        # CRE_LW = (LW all-sky) − (LW clear-sky)
        return (rlds - rlus) - rlnscs

    else:
        raise ValueError(f"Unknown flux key {vkey}")

# ---------------------------------------------------------------------
# 4. Zonal-mean ERF plotting
# ---------------------------------------------------------------------

def main():
    # Names of your experiment and control runs
    exp_run  = "blowing_snow1"
    base_run = "control1"

    # Which derived flux components we plot
    var_list = ['ssr', 'str', 'ssrc', 'strc', 'cloud_solar', 'cloud_thermal']

    # column index, line style, legend label
    axis = {
        'ssr':           [0, '-',  'Solar'],
        'str':           [0, '--', 'Thermal'],
        'ssrc':          [1, '-',  'Solar'],
        'strc':          [1, '--', 'Thermal'],
        'cloud_solar':   [2, '-',  'Solar'],
        'cloud_thermal': [2, '--', 'Thermal'],
    }

    titles_col = {
        '0': 'Surface NET',
        '1': 'Surface Clear-sky',
        '2': 'Surface Cloud',
    }

    labels = ['(a)', '(b)', '(c)']

    matplotlib.rcParams.update({'font.size': 25})

    os.makedirs("figures/zonal_means", exist_ok=True)

    for season in ['winter', 'summer', 'annual']:
        print("Processing season:", season)

        colors = {'Solar': 'blue', 'Thermal': 'orange', 'Net': 'green'}
        # sums for NET curve in each column (0: all-sky, 1: clear-sky, 2: cloud)
        sums = {'0': None, '1': None, '2': None}

        fig, ax = plt.subplots(1, 3, figsize=(35, 16), sharex=True, sharey=True)
        ax = ax.flatten()

        # Load once per season per run (each flux from its own file)
        vars_exp  = load_vars(exp_run,  season, base_dir="./EC_transit")
        vars_base = load_vars(base_run, season, base_dir="./EC_transit")

        lat = None

        for vkey in var_list:
            # Compute derived flux (all-sky/clear-sky/cloud) for each run
            exp_da  = compute_flux_component(vkey, vars_exp)
            base_da = compute_flux_component(vkey, vars_base)

            # ERF component = EXP - BASE, time mean, zonal mean
            F   = (exp_da - base_da).mean('time')
            zon = F.mean('lon')

            if lat is None:
                lat = zon['lat']

            col_idx, linestyle, label_key = axis[vkey]

            # Initialize the column sum on first use
            if sums[str(col_idx)] is None:
                sums[str(col_idx)] = zon.copy(deep=True) * 0.0
            sums[str(col_idx)] = sums[str(col_idx)] + zon

            ax[col_idx].plot(
                lat,
                zon,
                linewidth=8,
                linestyle=linestyle,
                label=label_key,
                color=colors[label_key],
            )
            ax[col_idx].grid(True)

        # Add NET curve and cosmetics per column
        for col in range(3):
            ax[col].plot(
                lat,
                sums[str(col)],
                linewidth=8,
                color='green',
                label='Net',
            )
            ax[col].axhline(0, color="k", linestyle="--", linewidth=8)
            ax[col].set_title(f"{labels[col]} {titles_col[str(col)]}", ha="right")
            ax[col].set_ylabel("W/m²")
            ax[col].set_xticks(np.arange(-90, 91, 20))
            ax[col].legend()

        plt.suptitle(season)
        plt.subplots_adjust(
            left=0.05, right=0.95,
            bottom=0.15, top=0.85,
            wspace=0.1, hspace=0.3,
        )

        outname = f"figures/zonal_means/forcing_surface_{season}.png"
        plt.savefig(outname)
        plt.close(fig)
        print("Saved:", outname)


if __name__ == "__main__":
    main()


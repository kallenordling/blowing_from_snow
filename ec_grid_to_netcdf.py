import xarray as xr
import numpy as np
import xesmf as xe


def reshape_ifs(ds):
    """
    Muuntaa IFS cfgrib-datasetin (time, values) → (time, y, x),
    jossa ruudukko on reduced Gaussian: eri leveysasteilla eri määrä pisteitä.
    Tyhjät kohdat täytetään NaN:illa.
    """

    # 1D lat/lon vektorit (dims: values)
    lat = ds["latitude"].values
    lon = ds["longitude"].values

    # Järjestetään pisteet: laskeva lat, nouseva lon
    order = np.lexsort((lon, -lat))
    lat_sorted = lat[order]
    lon_sorted = lon[order]
    print(lon_sorted)
    target_grid = xr.Dataset(
        {
            "lat": (["lat"], lat_sorted),
            "lon": (["lon"], lon_sorted),
        }
    )


    # Uniikit leveysasteet ja niihin kuuluvien pisteiden määrät
    unique_lats, counts = np.unique(lat_sorted, return_counts=True)
    ny = unique_lats.size
    nx = counts.max()   # pisin "rivi" määrää x-dimension

    print(f"Detected reduced Gaussian grid: ny={ny}, nx(max)={nx}, n_points={lat.size}")

    # Rakennetaan lat/lon 2D-ruudukko (NaN-padattu)
    lat2d = np.full((ny, nx), np.nan, dtype=float)
    lon2d = np.full((ny, nx), np.nan, dtype=float)

    start = 0
    row_indices = []  # talletetaan jokaisen rivin indeksit myöhempää käyttöä varten
    for j, (ulat, cnt) in enumerate(zip(unique_lats, counts)):
        idxs = np.arange(start, start + cnt)
        row_indices.append(idxs)
        start += cnt

        lat2d[j, :cnt] = ulat
        lon2d[j, :cnt] = lon_sorted[idxs]

    data_vars_out = {}

    for var in ['tclw','tciw','tcw','tcwv']:#ds.data_vars:
        da = ds[var]
        print(ds[var].attrs.get('long_name', 'no long_name found'),var)
        # Käsitellään vain muuttujat, joilla on (time, values)-rakenteen
        
        if ("values" in da.dims) and ("time" in da.dims):
            print(f"Reshaping variable {var}...")

            # Haetaan arvot ja järjestetään samaan orderiin kuin lat/lon
            arr = da.values[:, order]     # shape: (time, n_points)
            nt = arr.shape[0]

            # Valmistellaan uusi (time, ny, nx) array
            arr2d = np.full((nt, ny, nx), np.nan, dtype=arr.dtype)

            # Täytetään riveittäin
            for j, idxs in enumerate(row_indices):
                cnt = idxs.size
                arr2d[:, j, :cnt] = arr[:, idxs]

            data_vars_out[var] = (("time", "y", "x"), arr2d)
        else:
            # Jätetään muut muuttujat ennalleen
            data_vars_out[var] = da
        #regridder = xe.Regridder(da, target_grid, method="bilinear", periodic=True)
        #data_vars_out[var] = regridder(data_vars_out[var])

    # Koordinaatit: time, y(lat), x(lon) + 2D lat/lon
    new = xr.Dataset(
        data_vars=data_vars_out,
        coords={
            "time": ds["time"],
            "y": np.arange(ny),
            "x": np.arange(nx),
            "lat": (("y", "x"), lat2d),
            "lon": (("y", "x"), lon2d),
        },
        attrs=ds.attrs,
    )

    return new
    
ifile="/fmi/scratch/project_2001927/nordlin1/ECEARTH-RUNS/e001/output/ifs/003/ICMGGe001+198205"
ds=xr.open_dataset(ifile, engine="cfgrib", backend_kwargs={"indexpath": ""})
ds=reshape_ifs(ds)
lats=ds['lat'][:,0]
lons=ds['lon'][0,:]
print(lats)
print(lons)
#print(ds)

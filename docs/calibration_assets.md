# Calibration assets

This page is for developers of eismaps. It lists the calibration files that come with the package and explains how to refresh them from SolarSoft.

The calibration code reads files in `eismaps/calibration_data/`, and the non-thermal velocity code reads `eismaps/eis_width2velocity.dat`. They are copies of files in a local SolarSoft (SSW) tree, under `hinode/eis/response` and `hinode/eis/idl/atest/hwarren`.

## What is in the package

| File | Where it comes from in SSW | Used by |
|------|----------------------------|---------|
| `fit_eis_ea_YYYY-MM-DD.sav` | `hinode/eis/idl/atest/hwarren/calibration/new/fit_eis_ea_*.sav` (latest) | `del_zanna_2025` time-interpolated effective area |
| `EIS_EffArea_A.004` | `hinode/eis/response/EIS_EffArea_A.004` (exact) | `del_zanna_2013` (long-wave pinned ground area) |
| `EIS_EffArea_B.004` | `hinode/eis/response/EIS_EffArea_B.004` (exact) | `del_zanna_2013` (short-wave pinned ground area) |
| `EIS_EffArea_A.NNN`, `EIS_EffArea_B.NNN` | `hinode/eis/response/EIS_EffArea_*.*` (latest) | `warren_2014` and `del_zanna_2025` (pre-flight area in the calibration factor); `del_zanna_2013` if the `.004` files are missing |
| `eis_width2velocity.dat` (package root) | `hinode/eis/idl/atest/hwarren/eis_width2velocity.dat` | Non-thermal velocity helper (`eismaps.utils.width2velocity`) |
| `sources.json` | written by the sync helper | Provenance manifest of the copied files |

The Warren 2014 NRL coefficients and the Del Zanna 2013 spline points are not files: they are constants in `eismaps/calibration.py` (`WARREN_2014_*` and `GDZ_2013_*`). SSW's `eis_ltds.pro` also holds the Del Zanna 2013 points in its source, while `eis_ea_nrl.pro` reads the Warren 2014 coefficients from `nrl_ea_coeff_v1.3.genx`. Both sets are stable: the Warren 2014 NRL set is at v1.3 (the coefficients of the paper, dated March 2014 and in SSW since February 2016) and the GDZ 2013 set has not been revised.

## Refreshing the assets from SolarSoft

To update the files from a local SSW tree (`$SSW`), run:

```bash
eismaps-sync-calibration --ssw-root "$SSW"
```

Or call the helper from Python:

```python
from eismaps.calibration import sync_solarsoft_calibration_data

manifest = sync_solarsoft_calibration_data(ssw_root='/path/to/ssw')
print(manifest['copied'])
```

This:

1. Copies the latest `fit_eis_ea_*.sav` into `calibration_data/`.
2. Copies the latest `EIS_EffArea_A.*` and `EIS_EffArea_B.*` text tables into `calibration_data/`.
3. Copies `EIS_EffArea_A.004` and `EIS_EffArea_B.004` by name, as the Del Zanna 2013 model is defined against these versions.
4. Copies `eis_width2velocity.dat` into the package root, next to `__init__.py`.
5. Writes a manifest, `calibration_data/sources.json`, with the source and destination paths, the SSW root and the UTC time of the sync.

The Warren 2014 coefficients are not copied, as they are constants in the source (see above).

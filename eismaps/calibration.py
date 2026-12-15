"""Intensity calibration of Hinode/EIS maps.

The methods follow the SolarSoft (SSW) EIS routines closely. The calibration
files are copied from an SSW tree into `eismaps/calibration_data` with the
`eismaps-sync-calibration` command.
"""

import argparse
import datetime
import json
import os
import re
import shutil
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from astropy.time import Time
from scipy.io import readsav
import sunpy.map

from eismaps.utils import apply_default_plot_settings

PACKAGE_ROOT = Path(__file__).resolve().parent
CALIBRATION_DATA_PATH = PACKAGE_ROOT / 'calibration_data'
CALIBRATION_MANIFEST_FILE = CALIBRATION_DATA_PATH / 'sources.json'
WIDTH2VELOCITY_FILE = PACKAGE_ROOT / 'eis_width2velocity.dat'

FIT_EA_PATTERN = 'fit_eis_ea_*.sav'
RAW_PREFLIGHT_SHORT_PATTERN = 'EIS_EffArea_B.*'
RAW_PREFLIGHT_LONG_PATTERN = 'EIS_EffArea_A.*'
GDZ_2013_SHORT_RESPONSE_FILE = CALIBRATION_DATA_PATH / 'EIS_EffArea_B.004'
GDZ_2013_LONG_RESPONSE_FILE = CALIBRATION_DATA_PATH / 'EIS_EffArea_A.004'
SSW_FIT_EA_DIR = Path('hinode/eis/idl/atest/hwarren/calibration/new')
SSW_WIDTH2VELOCITY_DIR = Path('hinode/eis/idl/atest/hwarren')
SSW_RESPONSE_DIR = Path('hinode/eis/response')

__all__ = [
    'apply_calibration',
    'calib_2014',
    'calib_del_zanna_2013',
    'calib_del_zanna_2025',
    'calibrate_map',
    'calibration_factor',
    'eis_ltds',
    'interpol_eis_ea',
    'eis_ea',
    'sync_solarsoft_calibration_data',
    'sync_solarsoft_calibration_data_cli',
]

CALIBRATION_LABELS = {
    'ground': 'Ground',
    'ground_cal': 'Ground',
    'preflight': 'Preflight',
    'del_zanna_2013': 'Del Zanna 2013',
    'warren_2014': 'Warren 2014',
    'del_zanna_2025': 'Del Zanna 2025',
}

DEFAULT_INTENSITY_BUNIT = 'erg / (s sr cm2)'

GDZ_2013_SW_WAVELENGTHS = np.array([
    165.0, 171.0, 174.5, 177.2, 178.1, 180.4, 182.2, 184.5, 185.2,
    186.9, 188.3, 190.0, 192.4, 192.8, 193.5, 194.7, 195.1, 196.6,
    197.4, 200.0, 201.1, 202.0, 202.7, 204.9, 208.0, 209.9, 211.3,
], dtype=float)
GDZ_2013_SW_EFFECTIVE_AREA = np.array([
    0.000174973 / 1.5,
    0.000255772 / 1.5,
    0.00158207 / 1.5,
    0.00476608 / 1.55,
    0.00705735 / 1.5,
    0.0168637 / 1.45,
    0.0316499 / 1.4,
    0.0647319 / 1.35,
    0.0779082 / 1.35,
    0.115240 / 1.4,
    0.150199 / 1.45,
    0.194897 / 1.25,
    0.255993 / 1.13,
    0.264945 / 1.1,
    0.279607 / 1.05,
    0.298884 / 1.02,
    0.302737,
    0.301859 / 1.05,
    0.287675 / 1.15,
    0.174608 * 1.05,
    0.119586,
    0.0838537,
    0.0635698,
    0.0332376,
    0.0189209,
    0.0133581,
    0.0105513,
], dtype=float)
GDZ_2013_LW_WAVELENGTHS = np.array([
    245.0, 252.0, 255.0, 257.0, 259.0, 263.0, 265.0, 268.0, 270.0,
    272.0, 274.0, 277.0, 281.0, 286.0, 292.0,
], dtype=float)
GDZ_2013_LW_EFFECTIVE_AREA = np.array([
    0.022673 * 0.8,
    0.03908 * 0.75,
    0.05065 * 0.78,
    0.0588 * 0.8,
    0.06738 * 0.85,
    0.0861 * 0.9,
    0.09551 * 0.95,
    0.106984,
    0.110764 * 1.02,
    0.10944 * 1.03,
    0.1026 * 1.03,
    0.084775 * 0.9,
    0.05718 * 0.87,
    0.0333 * 0.85,
    0.01679 * 0.85,
], dtype=float) / 1.1
GDZ_2013_REFERENCE_DATE = '2006-09-22T21:36:00.000'
GDZ_2013_LAST_DATE = '2012-09-14T00:00:00.000'
GDZ_2013_LW_COEFFICIENTS = np.array([1.0326230, -5.2495791e-09, 1.2055185e-17], dtype=float)

# Warren 2014 NRL coefficients, version 1.3 (file dated March 2014, in SSW
# since February 2016): the model coefficients in nrl_ea_coeff_v1.3.genx,
# which SSW's eis_ea_nrl.pro reads into a common block. Reference: Warren,
# Ugarte-Urra & Landi 2014, ApJS 213, 11.
WARREN_2014_VERSION = '1.3'
WARREN_2014_REFERENCE_DATE = '2006-09-22T00:00:00.000'
WARREN_2014_WAVE_KNOTS_SW = np.array(
    [165.0, 173.0, 181.0, 189.0, 197.0, 205.0, 213.0], dtype=float)
WARREN_2014_A0_SW = np.array([
    1.4233487e-04, 8.9400879e-04, 1.9436385e-02, 2.0717900e-01,
    3.8475943e-01, 5.0214089e-02, 1.3078585e-02,
], dtype=float)
WARREN_2014_TAU_SW = np.array([
    96.65425, 96.65471, 41.419804, 78.653114, 53.04953, -39.259445, -15.668934,
], dtype=float)
WARREN_2014_WAVE_KNOTS_LW = np.array(
    [245.0, 252.83333, 260.66666, 268.5, 276.33334, 284.16666, 292.0], dtype=float)
WARREN_2014_A0_LW = np.array([
    0.02530108, 0.0504537, 0.12446866, 0.19408692,
    0.14705566, 0.06746493, 0.01753202,
], dtype=float)
WARREN_2014_TAU_LW = np.array([
    11.218151, 13.9550705, 10.418322, 7.549609, 8.580216, 8.016686, 14.805959,
], dtype=float)


def _latest_matching_file(directory, pattern):
    """Return the lexicographically latest file matching `pattern` in `directory`, or None."""
    matches = sorted(Path(directory).glob(pattern))
    return matches[-1] if matches else None


def _resolve_fit_ea_file(ea_file=None):
    """Return `ea_file`, or else the latest packaged fit_eis_ea_*.sav file."""
    if ea_file is not None:
        return Path(ea_file)

    resolved_file = _latest_matching_file(CALIBRATION_DATA_PATH, FIT_EA_PATTERN)
    if resolved_file is None:
        raise FileNotFoundError(
            'No SolarSoft fit_eis_ea_*.sav file is available in calibration_data. '
            'Run eismaps-sync-calibration to copy the latest SSW calibration assets.'
        )
    return resolved_file


def _resolve_response_file(short=False, long=False):
    """Return the latest packaged pre-flight effective-area file for one channel."""
    if short == long:
        raise ValueError('Exactly one of short=True or long=True must be set.')

    pattern = RAW_PREFLIGHT_SHORT_PATTERN if short else RAW_PREFLIGHT_LONG_PATTERN
    resolved_file = _latest_matching_file(CALIBRATION_DATA_PATH, pattern)
    if resolved_file is not None:
        return resolved_file

    channel = 'short-wave' if short else 'long-wave'
    raise FileNotFoundError(
        f'No {channel} effective-area file is available in calibration_data. '
        'Run eismaps-sync-calibration to copy the latest SSW response files.'
    )


def _resolve_del_zanna_2013_response_file(short=False, long=False):
    """Return the effective-area file for the Del Zanna 2013 degradation model.

    EIS_EffArea_B.004 (short) or EIS_EffArea_A.004 (long), or the latest file
    of that channel if it is missing.
    """
    if short == long:
        raise ValueError('Exactly one of short=True or long=True must be set.')

    preferred_file = GDZ_2013_SHORT_RESPONSE_FILE if short else GDZ_2013_LONG_RESPONSE_FILE
    if preferred_file.exists():
        return preferred_file
    return _resolve_response_file(short=short, long=long)


def _load_warren_2014_coefficients():
    """Return the Warren 2014 NRL coefficients as a dict.

    The values are the WARREN_2014_* constants, laid out like the common block
    of SSW's eis_ea_nrl.pro. Reference: Warren, Ugarte-Urra & Landi 2014,
    ApJS 213, 11.
    """
    return {
        'version': WARREN_2014_VERSION,
        't0': WARREN_2014_REFERENCE_DATE,
        'wave_knots_sw': WARREN_2014_WAVE_KNOTS_SW,
        'a0_sw': WARREN_2014_A0_SW,
        'tau_sw': WARREN_2014_TAU_SW,
        'wave_knots_lw': WARREN_2014_WAVE_KNOTS_LW,
        'a0_lw': WARREN_2014_A0_LW,
        'tau_lw': WARREN_2014_TAU_LW,
    }


def _read_effective_area_table(file_path):
    """Read wavelengths and effective areas from a SolarSoft EIS_EffArea text file."""
    resolved_file = Path(file_path)
    wave, area = np.loadtxt(resolved_file, comments='#', unpack=True)
    return np.asarray(wave, dtype=float), np.asarray(area, dtype=float)


def _resolve_ssw_root(ssw_root=None):
    """Return the SolarSoft root, from `ssw_root` or the SSW environment variable."""
    if ssw_root is not None:
        resolved_root = Path(ssw_root).expanduser().resolve()
    else:
        ssw_env = Path(os.environ['SSW']).expanduser() if 'SSW' in os.environ else None
        if ssw_env is None:
            raise ValueError('An SSW root was not provided and the SSW environment variable is not set.')
        resolved_root = ssw_env.resolve()

    if not resolved_root.exists():
        raise FileNotFoundError(f'SSW root does not exist: {resolved_root}')

    return resolved_root


def _spline_interpolate(x_values, y_values, target_values):
    """Sample a calibration curve as IDL's ``INTERPOL(v, x, u, /SPLINE)`` does.

    The SSW calibration routines (eis_ea.pro, interpol_eis_ea.pro,
    eis_ltds.pro) all interpolate this way. For each target, IDL takes the
    four tabulated points around it (starting one below the interval that
    contains it, kept inside the table) and evaluates the natural cubic
    spline through them. Targets outside the table use the four points at
    that end. Tables of fewer than four points are interpolated linearly
    with ``np.interp``. `x_values` must be increasing.
    """
    from scipy.interpolate import CubicSpline

    x_values = np.asarray(x_values, dtype=float)
    y_values = np.asarray(y_values, dtype=float)
    target_values = np.atleast_1d(np.asarray(target_values, dtype=float))
    m = x_values.size
    if m < 4:
        return np.interp(target_values, x_values, y_values)

    # VALUE_LOCATE, clipped to [0, m-2] and then to [1, m-3] as INTERPOL does.
    interval = np.clip(np.searchsorted(x_values, target_values, side='right') - 1, 0, m - 2)
    start = np.clip(interval, 1, m - 3) - 1
    sampled = np.empty(target_values.shape, dtype=float)
    for s0 in np.unique(start):
        use = start == s0
        spline = CubicSpline(x_values[s0:s0 + 4], y_values[s0:s0 + 4], bc_type='natural')
        sampled[use] = spline(target_values[use])
    return sampled


def _idl_tension_spline(x_values, y_values, target_values, sigma=1.0):
    """Interpolate as IDL's SPLINE function does: a cubic spline under tension.

    This follows IDL 8.8's lib/spline.pro step for step. `sigma` is the
    tension, 1 by default as in IDL; the end slopes come from quadratics
    through the three points at each end, and targets outside the table use
    the end intervals. `x_values` must be increasing and hold at least three
    points. A single target gives a float.
    """
    x = np.asarray(x_values, dtype=float)
    y = np.asarray(y_values, dtype=float)
    n = min(x.size, y.size)
    if n < 3:
        raise ValueError('x_values and y_values must have 3 or more elements.')
    x, y = x[:n], y[:n]
    targets = np.atleast_1d(np.asarray(target_values, dtype=float))
    sigma = max(float(sigma), 0.001)
    nm1 = n - 1

    # Slopes at the two ends.
    delx1 = x[1] - x[0]
    dx1 = (y[1] - y[0]) / delx1
    delx2 = x[2] - x[1]
    delx12 = x[2] - x[0]
    c1 = -(delx12 + delx1) / delx12 / delx1
    c2 = delx12 / delx1 / delx2
    c3 = -delx1 / delx12 / delx2
    slpp1 = c1 * y[0] + c2 * y[1] + c3 * y[2]
    deln = x[nm1] - x[nm1 - 1]
    delnm1 = x[nm1 - 1] - x[nm1 - 2]
    delnn = x[nm1] - x[nm1 - 2]
    c1 = (delnn + deln) / delnn / deln
    c2 = -delnn / deln / delnm1
    c3 = deln / delnn / delnm1
    slppn = c3 * y[nm1 - 2] + c2 * y[nm1 - 1] + c1 * y[nm1]

    # Tridiagonal system for the second-derivative terms.
    yp = np.zeros(2 * n)
    sigmap = sigma * nm1 / (x[nm1] - x[0])
    dels = sigmap * delx1
    exps = np.exp(dels)
    sinhs = 0.5 * (exps - 1.0 / exps)
    sinhin = 1.0 / (delx1 * sinhs)
    diag1 = sinhin * (dels * 0.5 * (exps + 1.0 / exps) - sinhs)
    diagin = 1.0 / diag1
    yp[0] = diagin * (dx1 - slpp1)
    spdiag = sinhin * (sinhs - dels)
    yp[n] = diagin * spdiag

    delx2 = np.diff(x)
    dx2 = np.diff(y) / delx2
    dels = sigmap * delx2
    exps = np.exp(dels)
    sinhs = 0.5 * (exps - 1.0 / exps)
    sinhin = 1.0 / (delx2 * sinhs)
    diag2 = sinhin * (dels * (0.5 * (exps + 1.0 / exps)) - sinhs)
    diag2 = np.concatenate([[0.0], diag2[:-1] + diag2[1:]])
    dx2nm1 = dx2[nm1 - 1]
    dx2 = np.concatenate([[0.0], dx2[1:] - dx2[:-1]])
    spdiag = sinhin * (sinhs - dels)
    for i in range(1, nm1):
        diagin = 1.0 / (diag2[i] - spdiag[i - 1] * yp[i + n - 1])
        yp[i] = diagin * (dx2[i] - spdiag[i - 1] * yp[i - 1])
        yp[i + n] = diagin * spdiag[i]
    # IDL uses the first interval's diagonal term here.
    diagin = 1.0 / (diag1 - spdiag[nm1 - 1] * yp[n + nm1 - 1])
    yp[nm1] = diagin * (slppn - dx2nm1 - spdiag[nm1 - 1] * yp[nm1 - 1])
    for i in range(n - 2, -1, -1):
        yp[i] = yp[i] - yp[i + n] * yp[i + 1]

    # Evaluate on the interval holding each target.
    subs = np.clip(np.searchsorted(x, targets, side='right'), 1, nm1)
    subs1 = subs - 1
    del1 = targets - x[subs1]
    del2 = x[subs] - targets
    dels = x[subs] - x[subs1]
    exps1 = np.exp(sigmap * del1)
    sinhd1 = 0.5 * (exps1 - 1.0 / exps1)
    exps = np.exp(sigmap * del2)
    sinhd2 = 0.5 * (exps - 1.0 / exps)
    exps = exps1 * exps
    sinhs = 0.5 * (exps - 1.0 / exps)
    spl = ((yp[subs] * sinhd1 + yp[subs1] * sinhd2) / sinhs
           + ((y[subs] - yp[subs]) * del1 + (y[subs1] - yp[subs1]) * del2) / dels)
    return float(spl[0]) if np.ndim(target_values) == 0 else spl


def _calibrated_meta(map_obj, method, factor=None):
    """Return the metadata of a calibrated intensity or intensity uncertainty map.

    The measurement becomes ``Intensity (<label>)`` or
    ``Intensity uncertainty (<label>)``, with the method's label from
    CALIBRATION_LABELS (e.g. 'Del Zanna 2025'). The method is recorded in
    `calib` and the factor, if given, in `calfact`. An empty `bunit` is set
    to 'erg / (s sr cm2)'.
    """
    calibration_label = CALIBRATION_LABELS.get(method, method.replace('_', ' ').title())
    base_measurement = str(map_obj.meta.get('measrmnt', '')).strip()
    if ' (' in base_measurement:
        base_measurement = base_measurement.split(' (', 1)[0]
    is_uncertainty = 'uncertainty' in base_measurement.lower()
    base_measurement = 'Intensity uncertainty' if is_uncertainty else 'Intensity'

    calibrated_meta = map_obj.meta.copy()
    calibrated_meta['measrmnt'] = f'{base_measurement} ({calibration_label})'
    calibrated_meta['calib'] = method
    if factor is not None:
        calibrated_meta['calfact'] = float(factor)

    current_bunit = str(calibrated_meta.get('bunit', '')).strip()
    if not current_bunit:
        calibrated_meta['bunit'] = DEFAULT_INTENSITY_BUNIT

    return calibrated_meta


def sync_solarsoft_calibration_data(ssw_root=None, destination_dir=CALIBRATION_DATA_PATH, overwrite=True):
    """Copy the SolarSoft EIS calibration files used by this package.

    The latest fit_eis_ea_*.sav, EIS_EffArea_A.* and EIS_EffArea_B.* files,
    and EIS_EffArea_A.004 and EIS_EffArea_B.004 by name, go to
    `destination_dir`. eis_width2velocity.dat goes to the package directory,
    and the manifest is written to `calibration_data/sources.json` in the
    package. A file that cannot be found raises FileNotFoundError.

    Parameters
    ----------
    ssw_root : str or pathlib.Path, optional
        Root of the local SolarSoft tree. Defaults to the `SSW` environment
        variable.
    destination_dir : str or pathlib.Path, optional
        Directory for the copied files. Defaults to the package's
        `calibration_data` directory.
    overwrite : bool, default=True
        Replace existing files.

    Returns
    -------
    dict
        Manifest of the copied files.
    """
    resolved_root = _resolve_ssw_root(ssw_root)
    destination_dir = Path(destination_dir)
    destination_dir.mkdir(parents=True, exist_ok=True)

    # Each entry: (source_directory, glob_pattern, destination_directory, mode).
    # mode='latest' copies the lexicographically latest match, and mode='exact'
    # copies the named file, for code that needs a specific version (e.g. Del
    # Zanna 2013 needs EIS_EffArea_B.004).
    source_specs = {
        'fit_ea':                          (resolved_root / SSW_FIT_EA_DIR,       FIT_EA_PATTERN,              destination_dir, 'latest'),
        'preflight_long':                  (resolved_root / SSW_RESPONSE_DIR,     RAW_PREFLIGHT_LONG_PATTERN,  destination_dir, 'latest'),
        'preflight_short':                  (resolved_root / SSW_RESPONSE_DIR,     RAW_PREFLIGHT_SHORT_PATTERN, destination_dir, 'latest'),
        'del_zanna_2013_preflight_short':  (resolved_root / SSW_RESPONSE_DIR,     'EIS_EffArea_B.004',         destination_dir, 'exact'),
        'del_zanna_2013_preflight_long':   (resolved_root / SSW_RESPONSE_DIR,     'EIS_EffArea_A.004',         destination_dir, 'exact'),
        'width2velocity':                  (resolved_root / SSW_WIDTH2VELOCITY_DIR, 'eis_width2velocity.dat',  PACKAGE_ROOT,    'exact'),
    }

    copied = {}
    for key, (directory, pattern, dest_dir, mode) in source_specs.items():
        if mode == 'exact':
            candidate = directory / pattern
            source_file = candidate if candidate.exists() else None
        else:
            source_file = _latest_matching_file(directory, pattern)
        if source_file is None:
            raise FileNotFoundError(f'Could not find {pattern} under {directory}')

        dest_dir.mkdir(parents=True, exist_ok=True)
        destination_file = dest_dir / source_file.name
        if overwrite or not destination_file.exists():
            shutil.copy2(source_file, destination_file)

        copied[key] = {
            'source': str(source_file),
            'destination': str(destination_file),
        }

    manifest = {
        'synced_at_utc': datetime.datetime.now(datetime.timezone.utc).replace(microsecond=0).isoformat().replace('+00:00', 'Z'),
        'ssw_root': str(resolved_root),
        'copied': copied,
        'notes': [
            'fit_eis_ea_*.sav drives the Del Zanna 2025-style time-interpolated calibration.',
            'EIS_EffArea_A.* and EIS_EffArea_B.* (text format) are the ground/preflight effective areas read by eis_ea.',
            'EIS_EffArea_A.004 and EIS_EffArea_B.004 are pinned because the Del Zanna 2013 degradation model is defined against those exact versions.',
            'eis_width2velocity.dat is the Mazzotta/Landini ion equilibrium table used by the non-thermal velocity helper.',
            'Warren 2014 NRL coefficients are inlined in calibration.py (WARREN_2014_*). They are not synced because the SSW source is a .genx file with no pure-Python reader, and the irreducible content is 43 floats + 1 date string.',
        ],
    }
    CALIBRATION_MANIFEST_FILE.write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
    return manifest


def sync_solarsoft_calibration_data_cli():
    """Command-line entry point (eismaps-sync-calibration) of sync_solarsoft_calibration_data."""
    parser = argparse.ArgumentParser(description='Sync EIS calibration assets from SolarSoft into eismaps.')
    parser.add_argument('--ssw-root', help='Path to the local SolarSoft checkout. Defaults to the SSW environment variable.')
    parser.add_argument('--destination', default=str(CALIBRATION_DATA_PATH), help='Destination directory for copied assets.')
    parser.add_argument('--no-overwrite', action='store_true', help='Do not overwrite destination files that already exist.')
    args = parser.parse_args()

    manifest = sync_solarsoft_calibration_data(
        ssw_root=args.ssw_root,
        destination_dir=args.destination,
        overwrite=not args.no_overwrite,
    )
    print(json.dumps(manifest, indent=2))

def anytim2tai(time_str):
    """Seconds since 1958-01-01 TAI for a timestamp, as SSW's anytim2tai gives.

    Leap seconds are counted and fractional seconds are dropped. The date and
    time must be separated by 'T' or a space.
    """
    time_str = re.sub(r'[^\w\s.]', '', time_str)
    time_str, _, fractional_part = time_str.partition('.')
    if 'T' in time_str:
        date_str, time_str = time_str.split('T')
        time_str = f"{date_str} {time_str}"
    else:
        time_str = re.sub(r'[^\w\s]', '', time_str)
    dt = datetime.datetime.strptime(time_str, '%Y%m%d %H%M%S')
    # Leap seconds are counted, as by SSW's anytim2tai.
    return float((Time(dt, scale='utc').tai - Time('1958-01-01T00:00:00', scale='tai')).to_value('s'))

def interpol_eis_ea(date, wavelength, short=False, long=False, radcal=False, ea_file=None, quiet=False):
    """Del Zanna fit-based effective areas for one observation date.

    The areas in the latest fit_eis_ea_*.sav file (or `ea_file`) are
    interpolated linearly in time, held at the first or last calibrated date
    outside that range, and spline-interpolated to `wavelength` in Angstrom.
    All wavelengths must be in one band: short (165-213) or long (245-292).
    With `short` or `long`, the areas of that channel at the file's
    wavelengths are returned. With `radcal`, the factors converting DN/s to
    erg/(sr cm^2 s) are returned instead; exposure time and slit size may
    still need to be applied.
    """
    if np.size(date) != 1:
        raise ValueError('ERROR: please input a single date')

    wavelength = np.atleast_1d(wavelength)
    
    in_tai = anytim2tai(date)

    if not quiet and in_tai < anytim2tai('2006-10-20T10:20:00.000'):
        print('WARNING: Selected date is before the start of normal EIS science operations. Output values may be inaccurate.')

    if not short and not long:
        n_input_wave = np.size(wavelength)
        loc_short = np.where((wavelength >= 165) & (wavelength <= 213))[0]
        loc_long = np.where((wavelength >= 245) & (wavelength <= 292))[0]
        if (len(loc_short) + len(loc_long) < n_input_wave) or (len(loc_short) > 0 and len(loc_long) > 0):
            raise ValueError('ERROR: Invalid wavelength(s). Please only select values in either the short (165 - 213) or long (245 - 292) wavelength bands.')

    if short:
        wavelength = 1
    elif long:
        wavelength = 1000

    ea_file = _resolve_fit_ea_file(ea_file)
    fit_ea = readsav(ea_file)['fit_ea']
    fit_dates = fit_ea.date_obs[0].astype(str)
    fit_easw = fit_ea.sw_ea[0]
    fit_ealw = fit_ea.lw_ea[0]
    sw_wave = fit_ea.sw_wave[0]
    lw_wave = fit_ea.lw_wave[0]

    ref_tai = np.array([anytim2tai(date) for date in fit_dates])

    if in_tai < ref_tai[0]:
        if not quiet:
            print(f"WARNING: Selected date is before the first calibrated date on {fit_ea.date_obs[0]}. Returning first fit calibration")
        in_tai = ref_tai[0]

    if in_tai > ref_tai[-1]:
        if not quiet:
            print(f"WARNING: Selected date is after the last calibrated date on {fit_ea.date_obs[-1][-1]}. Returning last fit calibration")
        in_tai = ref_tai[-1]

    if short or (np.size(wavelength) > 0 and np.max(wavelength) < 220):
        ref_ea = fit_easw
        ref_wave = sw_wave
    else:
        ref_ea = fit_ealw
        ref_wave = lw_wave

    n_ref_waves = len(ref_wave)
    new_ea = np.zeros(n_ref_waves)
    for w in range(n_ref_waves):
        ea_values = ref_ea[w, :]
        new_ea[w] = np.interp(in_tai, ref_tai, ea_values)

    if not short and not long:
        out_ea = _spline_interpolate(ref_wave, new_ea, wavelength)
    else:
        wavelength = ref_wave
        out_ea = new_ea

    if radcal:
        sr_factor = (725.0 / 1.496e8) ** 2
        ergs_to_photons = 6.626e-27 * 2.998e10 * 1.e8
        gain = 6.3
        phot_to_elec = 12398.5 / 3.65
        tau_sensitivity = 1894.0

        print('Returning radcal values for converting [DN/s] to [ergs/(sr cm^2 s)]')
        print('   Note: You may still need to adjust for exposure time and slitsize.')

        radcal = (wavelength * gain) / (out_ea * phot_to_elec)
        radcal = radcal * ergs_to_photons / wavelength / sr_factor
        out_ea = radcal

    return out_ea


def eis_ltds(date, wavelengths, quiet=False, undecay=False):
    """Return Del Zanna 2013 correction factors for ground-calibrated intensities.

    Wavelengths not strictly between 165 and 212 or 245 and 292 Angstrom get
    1, and ValueError is raised if all of them are outside. Dates before
    2006-09-22 21:36 give 1. After 2012-09-14 the long-wave degradation is
    held at its value on that date.

    Parameters
    ----------
    date : str
        Observation time.
    wavelengths : float or array-like
        EIS wavelengths in Angstrom.
    quiet : bool, default=False
        Suppress informational messages.
    undecay : bool, default=False
        Undo the older global 1894-day exponential decay correction.

    Returns
    -------
    float or numpy.ndarray
        Multiplicative correction factors at `wavelengths`.
    """
    wavelength_array = np.atleast_1d(np.asarray(wavelengths, dtype=float))
    short_mask = (wavelength_array > 165.0) & (wavelength_array < 212.0)
    long_mask = (wavelength_array > 245.0) & (wavelength_array < 292.0)

    if not np.any(short_mask | long_mask):
        raise ValueError('No input wavelengths fall within the EIS spectral bands.')

    eff_lw_wave, eff_lw_area = _read_effective_area_table(_resolve_del_zanna_2013_response_file(long=True))
    eff_sw_wave, eff_sw_area = _read_effective_area_table(_resolve_del_zanna_2013_response_file(short=True))
    effa_sw = _spline_interpolate(GDZ_2013_SW_WAVELENGTHS, GDZ_2013_SW_EFFECTIVE_AREA, eff_sw_wave)
    effa_lw = _spline_interpolate(GDZ_2013_LW_WAVELENGTHS, GDZ_2013_LW_EFFECTIVE_AREA, eff_lw_wave)

    xtime = anytim2tai(date)
    xtime_save = xtime
    xtime_ref = anytim2tai(GDZ_2013_REFERENCE_DATE)
    xtime_last = anytim2tai(GDZ_2013_LAST_DATE)
    corrections = np.ones(wavelength_array.size, dtype=float)

    if xtime < xtime_ref:
        if not quiet:
            print('% EIS_LTDS: input time before launch date. Returning unity correction factors.')
        return corrections[0] if np.isscalar(wavelengths) else corrections

    if xtime > xtime_last:
        if not quiet:
            print('% EIS_LTDS: input time is after 14-Sep-2012. Freezing the LW degradation at that date.')
        xtime = xtime_last

    lw_corr = np.polyval(GDZ_2013_LW_COEFFICIENTS[::-1], xtime - xtime_ref)
    effa_lw = lw_corr * effa_lw

    if np.any(short_mask):
        corrections[short_mask] = (
            _spline_interpolate(eff_sw_wave, eff_sw_area, wavelength_array[short_mask])
            / _spline_interpolate(eff_sw_wave, effa_sw, wavelength_array[short_mask])
        )

    if np.any(long_mask):
        corrections[long_mask] = (
            _spline_interpolate(eff_lw_wave, eff_lw_area, wavelength_array[long_mask])
            / _spline_interpolate(eff_lw_wave, effa_lw, wavelength_array[long_mask])
        )

    if undecay:
        dt_days = (xtime_save - xtime_ref) / 86400.0
        decay_factor = np.exp(-dt_days / 1894.0)
        if not quiet:
            print('% EIS_LTDS: undoing the historic 1894-day universal exponential decay correction.')
        corrections = corrections * decay_factor

    if np.isscalar(wavelengths):
        return corrections[0]
    return corrections


def _map_line_wavelength(map_obj):
    """Return the rest wavelength parsed from a map's ``line_id``."""
    match = re.search(r'\d+\.\d+', str(map_obj.meta.get('line_id', '')))
    if match is None:
        raise ValueError('The map metadata does not contain a parsable line_id wavelength.')
    return float(match.group())


CALIBRATION_METHODS = ('ground', 'ground_cal', 'preflight', 'del_zanna_2013', 'warren_2014', 'del_zanna_2025')


def calibration_factor(date, wavelength, method='del_zanna_2025'):
    """Return the factor that converts a pre-flight EISPAC intensity to `method`.

    EISPAC intensities use the pre-flight (ground) radiometric calibration.
    Multiplying them, or their uncertainties, by this factor gives the
    intensity in the chosen calibration. 'ground', 'ground_cal' and
    'preflight' return 1, and an unknown method raises ValueError.

    Parameters
    ----------
    date : str
        Observation time (ISO format).
    wavelength : float
        Rest wavelength of the line in Angstrom.
    method : str, default='del_zanna_2025'
        One of CALIBRATION_METHODS.
    """
    if method in ('ground', 'ground_cal', 'preflight'):
        return 1.0
    if method == 'del_zanna_2013':
        return float(eis_ltds(date, wavelength, quiet=True))
    if method == 'warren_2014':
        return float(eis_ea(wavelength) / eis_ea_nrl(date, wavelength))
    if method == 'del_zanna_2025':
        return float(np.squeeze(eis_ea(wavelength) / interpol_eis_ea(date, wavelength, quiet=True)))
    raise ValueError(f'Unknown calibration method: {method}. Choose from {sorted(CALIBRATION_METHODS)}')


def _calibrate_with_method(map, method):
    """Multiply a map by its calibration factor and record the calibration in its metadata.

    Raises ValueError for a map whose `measrmnt` is not an intensity or its
    uncertainty, such as a velocity map.
    """
    measurement = str(map.meta.get('measrmnt', '')).strip()
    if measurement and 'intensity' not in measurement.lower():
        raise ValueError(f"Only intensity maps can be calibrated, not a '{measurement}' map.")
    if method in ('ground', 'ground_cal', 'preflight'):
        factor = 1.0
    else:
        wavelength = _map_line_wavelength(map)
        factor = calibration_factor(map.date.isot, wavelength, method)
        print(f'Calibration ratio for {wavelength} A: {factor} using map date {map.date.isot} was applied.')
    calibrated_map = sunpy.map.Map(np.asarray(map.data, dtype=float) * factor, _calibrated_meta(map, method, factor))
    return apply_default_plot_settings(calibrated_map)


def calib_del_zanna_2013(map):
    """Calibrate a map with the Del Zanna 2013 time-dependent sensitivity model."""
    return _calibrate_with_method(map, 'del_zanna_2013')


def calib_del_zanna_2025(map):
    """Calibrate a map with the fit-based Del Zanna 2025 sensitivity model."""
    return _calibrate_with_method(map, 'del_zanna_2025')


def calib_2014(map):
    """Calibrate a map with the Warren 2014 sensitivity model."""
    return _calibrate_with_method(map, 'warren_2014')


def calibrate_map(map, method='del_zanna_2025'):
    """Calibrate an intensity map with one of the supported methods.

    The methods are 'ground', 'ground_cal', 'preflight', 'del_zanna_2013',
    'warren_2014' and 'del_zanna_2025'. Intensity uncertainty maps (`int_err`
    from :func:`eismaps.make_maps`) are scaled by the same factor. Maps of
    other measurements raise ValueError.
    """
    if method not in CALIBRATION_METHODS:
        raise ValueError(f'Unknown calibration method: {method}. Choose from {sorted(CALIBRATION_METHODS)}')
    return _calibrate_with_method(map, method)

def eis_ea(input_wave, short=False, long=False):
    """Return the pre-flight (ground) effective area at one or more wavelengths.

    The area is interpolated from the latest EIS_EffArea file of each band as
    a spline in log area. Wavelengths outside the EIS bands get 0, and a
    single wavelength gives a float. With `short` or `long`, the channel's
    tabulated areas are returned and `input_wave` is ignored.
    """
    if short:
        wave, ea = eis_effective_area_read(short=True)
        input_wave = wave
        return ea

    if long:
        wave, ea = eis_effective_area_read(long=True)
        input_wave = wave
        return ea

    if isinstance(input_wave, (int, float)):
        input_wave = np.array([input_wave])

    nWave = len(input_wave)
    ea = np.zeros(nWave)

    for i in range(nWave):
        short, long = is_eis_wavelength(input_wave[i])

        if not short and not long:
            ea[i] = 0.0
        else:
            wave, area = eis_effective_area_read(long=long, short=short)
            ea[i] = np.exp(_spline_interpolate(wave, np.log(area), input_wave[i])[0])

    if nWave == 1:
        ea = ea[0]

    return ea

def eis_ea_nrl(date, wave, short=False, long=False):
    """Return Warren 2014 effective areas for one date and one or more wavelengths.

    Based on SSW's eis_ea_nrl.pro. At each wavelength knot the area is
    ``A0 * exp(-t / TAU)``, where ``t`` is the time in years since the
    reference date. A negative ``TAU`` makes the area grow at that knot; the
    published Warren 2014 fit has two such SW knots, which compensate the
    dominant decay. The log area is interpolated between knots with IDL's
    tension spline (see _idl_tension_spline), as eis_ea_nrl.pro does.
    Wavelengths outside the EIS bands get 0. With `short` or `long`, the
    areas at that channel's knots are returned.
    """
    eis = _load_warren_2014_coefficients()
    t = (get_time_tai(date) - get_time_tai(eis['t0'])) / (86400 * 365.25)
    ea_knots_SW = eis['a0_sw'] * np.exp(-t / eis['tau_sw'])
    ea_knots_LW = eis['a0_lw'] * np.exp(-t / eis['tau_lw'])

    if short:
        wave = eis['wave_knots_sw']
    elif long:
        wave = eis['wave_knots_lw']

    if isinstance(wave, (int, float)):
        wave = np.array([wave])

    nWave = len(wave)
    ea_out = np.zeros(nWave)

    for i in range(nWave):
        band = eis_get_band(wave[i])
        if band == 'SW':
            w = eis['wave_knots_sw']
            e = np.log(ea_knots_SW)
        elif band == 'LW':
            w = eis['wave_knots_lw']
            e = np.log(ea_knots_LW)
        else:
            print(f"WAVELENGTH OUT OF BOUNDS {wave[i]}")
            continue

        ea_out[i] = np.exp(_idl_tension_spline(w, e, wave[i]))

    if nWave == 1:
        ea_out = ea_out[0]

    return ea_out

def get_time_tai(date_string):
    """Return seconds since 1979-01-01 UTC for an ISO timestamp, for the Warren 2014 model."""
    # Only differences between two calls are used, so the epoch does not
    # matter. The date is read as UTC, not in the local time zone.
    return float((Time(date_string, scale='utc') - Time('1979-01-01T00:00:00', scale='utc')).to_value('s'))

def eis_get_band(wave):
    """Return 'SW' for 165-213 Angstrom, 'LW' for 245-292 Angstrom, else ''."""
    if 165 <= wave <= 213:
        return 'SW'
    elif 245 <= wave <= 292:
        return 'LW'
    else:
        return ''

def eis_effective_area_read(short=False, long=False):
    """Read the latest pre-flight effective-area table of the short or long channel."""
    if short:
        response_file = _resolve_response_file(short=True)
    elif long:
        response_file = _resolve_response_file(long=True)
    else:
        raise ValueError('Either short=True or long=True must be set.')

    return _read_effective_area_table(response_file)

def is_eis_wavelength(input_wave):
    """Return ``(short, long)``: whether a wavelength is in 165-213 or 245-292 Angstrom."""
    wave_sw_min = 165
    wave_sw_max = 213
    wave_lw_min = 245
    wave_lw_max = 292

    short = long = False

    if wave_sw_min <= input_wave <= wave_sw_max:
        short = True
    if wave_lw_min <= input_wave <= wave_lw_max:
        long = True

    return short, long


def _resolve_ncpu(ncpu):
    """Return a validated worker count from ``ncpu`` input."""
    if ncpu in (None, 'max'):
        return max(1, os.cpu_count() or 1)
    if isinstance(ncpu, int) and ncpu > 0:
        return ncpu
    raise ValueError("ncpu must be a positive integer or 'max'.")


def apply_calibration(maps, *, method='del_zanna_2025', ncpu='max'):
    """Apply a named calibration to a map, a list of maps, or a dict of maps.

    Parameters
    ----------
    maps : sunpy.map.Map, list, dict, or path-like
        A map, a map file path, a list or MapSequence of maps, or a dict of
        any of these, whose entries are calibrated in turn. All must be
        intensity or intensity uncertainty maps.
    method : str, default='del_zanna_2025'
        Calibration method passed to :func:`calibrate_map`.
    ncpu : int or str, default='max'
        Number of parallel threads for a list of maps. 'max' uses all
        available CPUs.

    Returns
    -------
    sunpy.map.Map, list or dict
        A calibrated map for a map or path, a dict with the same keys for a
        dict, and a list of maps for a list or MapSequence.
    """
    if isinstance(maps, Mapping):
        return {
            name: apply_calibration(map_collection, method=method, ncpu=ncpu)
            for name, map_collection in maps.items()
        }
    if isinstance(maps, (str, os.PathLike)):
        return calibrate_map(sunpy.map.Map(maps), method=method)
    if hasattr(maps, 'data') and hasattr(maps, 'meta'):
        return calibrate_map(maps, method=method)

    map_items = list(maps)
    workers = _resolve_ncpu(ncpu)
    if workers == 1 or len(map_items) <= 1:
        return [calibrate_map(m, method=method) for m in map_items]

    with ThreadPoolExecutor(max_workers=workers) as executor:
        return list(executor.map(lambda m: calibrate_map(m, method=method), map_items))


if __name__ == '__main__':
    sync_solarsoft_calibration_data_cli()
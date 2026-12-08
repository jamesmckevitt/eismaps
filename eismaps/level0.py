"""Reading EIS level 0 FITS files for quicklook images.

Level 0 data are raw counts (DN), with no dark subtraction, calibration,
cleaning or wavelength correction. The binary table has one row per exposure,
`NEXP` in all, with the `NEXP_PRP` exposures of each position in turn, and one
column per window. A sit-and-stare observation has `NRASTER` 1 and many
positions in time.
"""

import re
from dataclasses import dataclass

import numpy as np
from astropy.io import fits

# The spacecraft clock in the TI_1 column counts 1/512 s and wraps at 2^32.
TICKS_PER_SECOND = 512
CLOCK_WRAP = 2 ** 32

# Counts at or above this are saturated (14-bit converter).
SATURATED = 16383

# A pointing further than this from Sun centre, in arcsec, is impossible.
MAX_POINTING = 3600.0


@dataclass
class Level0Window:
    """One window of a level 0 raster.

    Attributes
    ----------
    title : str
        Window title.
    low, high : float
        Wavelength range in Angstrom.
    wavelength : np.ndarray
        Wavelength of each pixel in Angstrom, shape (n_wave,).
    rate : np.ndarray
        Counts per second, shape (n_y, n_x, n_wave), NaN for missing and
        saturated pixels. Raster columns run from east to west.
    """

    title: str
    low: float
    high: float
    wavelength: np.ndarray
    rate: np.ndarray


@dataclass
class Level0Raster:
    """A level 0 raster read for quicklook images.

    Attributes
    ----------
    windows : list[Level0Window]
        Windows in their order in the file.
    extent : tuple
        Left, right, bottom and top of the maps.
    labels : tuple of str
        X and Y axis labels.
    equal : bool
        True if X and Y are both in arcsec.
    slit : str
        Slit or slot, e.g. '2"'.
    """

    windows: list
    extent: tuple
    labels: tuple
    equal: bool
    slit: str


def _column(table, name):
    """Return a table column by name, whatever its case."""
    names = {n.lower(): n for n in table.columns.names}
    return np.asarray(table.data.field(names[name]), dtype=float)


def _first_number(text):
    """Return the first number in a keyword value such as '(0.0223,1.0,1.0)'."""
    return float(re.search(r'[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?', str(text)).group())


def _upper_median(values):
    return float(np.sort(values)[np.size(values) // 2])


def _pointing(primary):
    """Return the pointing centre and field of view in arcsec, or None if unreadable or off the Sun."""
    try:
        values = [float(primary[key]) for key in ('XCEN', 'YCEN', 'FOVX', 'FOVY')]
    except (KeyError, TypeError, ValueError, fits.VerifyError):
        return None
    x_centre, y_centre, width, height = values
    edges = [x_centre - 0.5 * width, x_centre + 0.5 * width, y_centre - 0.5 * height, y_centre + 0.5 * height]
    if not np.all(np.isfinite(edges)) or np.max(np.abs(edges)) > MAX_POINTING:
        return None
    return x_centre, y_centre, width, height


def read_level0(path):
    """Read a level 0 file.

    For several exposures per position, the longest is used. Maps use the
    pointing in the header. An observation stopped early can end part way
    through a position or before its last position. Exposures not taken
    are missing, and positions not reached are blank in a scan and left out
    of a sit-and-stare observation. Pixel axes are used where the pointing
    is unreadable, off the Sun, or where the position of the only column
    of a stopped scan is unknown.

    Parameters
    ----------
    path : str
        Level 0 FITS file, which may be gzipped.

    Returns
    -------
    Level0Raster

    Raises
    ------
    ValueError
        If the number of rows does not match the exposures.
    """
    with fits.open(path) as hdul:
        primary, table = hdul[0].header, hdul[1]
        n_raster = int(primary['NRASTER'])
        n_exposures = int(primary.get('NEXP_PRP') or 1)
        n_rows = len(table.data)
        if n_rows != int(primary.get('NEXP', n_rows)):
            raise ValueError(f'{n_rows} rows for {primary.get("NEXP")} exposures')
        n_positions = -(-n_rows // n_exposures)

        # MHC_DUR is in microseconds. Where it is missing, EXP_DUR is used, in 10 ms.
        # Exposures not taken get no duration.
        duration = np.zeros(n_positions * n_exposures)
        duration[:n_rows] = _column(table, 'mhc_dur') / 1e6
        names = {n.lower() for n in table.columns.names}
        if 'exp_dur' in names:
            duration[:n_rows] = np.where(duration[:n_rows] > 0, duration[:n_rows], _column(table, 'exp_dur') / 100)
        duration = duration.reshape(n_positions, n_exposures)
        medians = [_upper_median(d[d > 0]) if (d > 0).any() else 0.0 for d in duration.T]
        exposure = int(np.argmax(medians))
        rows = np.arange(n_positions * n_exposures).reshape(n_positions, n_exposures)[:, exposure]
        if n_raster == 1 and n_positions > 1:
            # Times of the exposures not taken are unknown.
            rows = rows[rows < n_rows]
        reached = rows < n_rows
        read = np.minimum(rows, n_rows - 1)
        seconds = np.where(reached, duration.ravel()[rows], 0.0)
        per_second = np.where(seconds > 0, 1.0 / np.where(seconds > 0, seconds, 1.0), np.nan)

        step_x = float(primary.get('CDELT1') or 0.0)
        # The fine mirror position grows as a scan steps from west to east, so
        # such scans are reversed to run east to west. The sign of CDELT1 does
        # not say this in early files.
        # Every position reached has its first exposure, which gives its mirror position.
        mirror = _column(table, 'fmirr')[np.arange(n_positions) * n_exposures]
        known = mirror.size > 1
        order = slice(None, None, -1) if n_raster > 1 and known and mirror[-1] > mirror[0] else slice(None)
        # Positions not reached in a scan are blank, unless where the scan
        # started is unknown, as for a single column.
        blank = n_raster - rows.size if n_raster > rows.size and known else 0

        windows = []
        header = table.header
        for iwin in range(int(primary['NWIN'])):
            counts = np.asarray(table.data.field(iwin)[read], dtype=float)
            counts = np.where((counts > 0) & (counts < SATURATED), counts, np.nan)
            rate = counts * per_second[:, None, None]
            if blank:
                rate = np.concatenate([rate, np.full((blank, *rate.shape[1:]), np.nan)])
            rate = rate.transpose(1, 0, 2)[:, order]
            low = float(header[f'TWMIN{iwin + 1}'])
            step = _first_number(header[f'TDELT{iwin + 1}'])
            wavelength = low + step * np.arange(rate.shape[-1])
            windows.append(Level0Window(table.columns.names[iwin], low, float(header[f'TWMAX{iwin + 1}']),
                                        wavelength, rate))

        n_y, n_x = windows[0].rate.shape[:2] if windows else (0, 0)
        pointing = _pointing(primary)
        slit = str(primary.get('SLIT_ID', '')).strip()
        if pointing is not None:
            x_centre, y_centre, width, height = pointing
            bottom, top = y_centre - 0.5 * height, y_centre + 0.5 * height
            y_label = 'Solar-Y (arcsec)'
        else:
            bottom, top, y_label = -0.5, n_y - 0.5, 'Slit position (pixels)'
        if n_raster > 1 and (pointing is None or n_x != n_raster):
            extent = (-0.5, n_x - 0.5, bottom, top)
            labels, equal = ('Raster position (pixels)', y_label), False
        elif n_raster > 1:
            extent = (x_centre - 0.5 * width, x_centre + 0.5 * width, bottom, top)
            labels, equal = ('Solar-X (arcsec)', y_label), True
        elif n_x == 1 and pointing is not None:
            strip = _first_number(slit) if re.match(r'\s*\d', slit) else abs(step_x)
            extent = (x_centre - 0.5 * strip, x_centre + 0.5 * strip, bottom, top)
            labels, equal = ('Solar-X (arcsec)', y_label), True
        elif n_x == 1:
            extent = (-0.5, 0.5, bottom, top)
            labels, equal = ('Raster position (pixels)', y_label), False
        else:
            ticks = _column(table, 'ti_1')[rows]
            minutes = ((ticks - ticks[0]) % CLOCK_WRAP) / TICKS_PER_SECOND / 60.0
            span = float(minutes.max())
            half = 0.5 * span / (minutes.size - 1) if span > 0 else 0.5
            extent = (-half, span + half, bottom, top)
            labels, equal = ('Time since first exposure (minutes)', y_label), False
    return Level0Raster(windows, extent, labels, equal, slit)

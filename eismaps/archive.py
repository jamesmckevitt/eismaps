"""Finding and downloading EIS level 1 HDF5 files and level 0 FITS files.

Level 1 files are taken from the MSSL mirror if a complete copy is there, and
from NRL otherwise. Some files on the mirror are truncated, so each download is
opened before it is accepted. Level 0 files come from the archive at RAL.

On a machine that holds a copy of the mirror or of the level 0 archive, give
its directory as `level1_dir` or `level0_dir`. Files there are read in place,
in the same `YYYY/MM/DD` layout as the servers, and files missing or
incomplete there are downloaded instead.
"""

import http.client
import os
import re
import ssl
import time
import urllib.error
import urllib.request
import warnings
import zlib

import certifi
import h5py
from astropy.io import fits

MIRROR_SERVER = 'https://vsolar.mssl.ucl.ac.uk/eispac/hdf5'
NRL_SERVER = 'https://eis.nrl.navy.mil/level1/hdf5'
SERVERS = (MIRROR_SERVER, NRL_SERVER)
LEVEL0_SERVER = 'http://solar.ads.rl.ac.uk/MSSL-data/eis/level0'
TIMEOUT = 120  # seconds

# A day listing refused by a busy server is tried this many times, this many
# seconds apart. Listings of busy days can take a minute, and a busy server
# then answers with a gateway error.
LISTING_ATTEMPTS = 3
LISTING_WAIT = 60

# Largest part of a level 0 file read to find its primary header, in bytes.
MAX_HEADER_BYTES = 1 << 20

# certifi's trusted roots are added to the system's, as some systems lack the
# root that signs NRL's certificate.
CONTEXT = ssl.create_default_context()
CONTEXT.load_verify_locations(cafile=certifi.where())


class RasterUnavailable(Exception):
    """No complete file for a raster on any server."""


def _day_path(timestamp):
    return f'{timestamp[:4]}/{timestamp[4:6]}/{timestamp[6:8]}'


def _servers(level1_dir):
    """Return the level 1 servers to use; a local copy of the mirror replaces the mirror."""
    return (NRL_SERVER,) if level1_dir is not None else SERVERS


def _local_names(root, day):
    """Return the file names in a local copy's directory for a day, none if it has no directory."""
    directory = os.path.join(root, _day_path(day))
    return os.listdir(directory) if os.path.isdir(directory) else []


def _local_level0(level0_dir, timestamp):
    """Return the path of a raster's level 0 file in a local copy, or None if it is not there."""
    if level0_dir is None:
        return None
    for name in (f'eis_l0_{timestamp}.fits.gz', f'eis_l0_{timestamp}.fits'):
        path = os.path.join(level0_dir, _day_path(timestamp), name)
        if os.path.exists(path):
            return path
    return None


def list_rasters(date, level1_dir=None, level0_dir=None):
    """Return the timestamps of the rasters of a day on any server.

    Rasters with only a level 0 file are included.

    Parameters
    ----------
    date : str
        Day as 'YYYYMMDD' or 'YYYY-MM-DD'.
    level1_dir : str, optional
        Local copy of the MSSL mirror, listed in place of the mirror. NRL is
        still listed, for files missing from the copy. If NRL cannot be
        listed, a warning is given and the local listing is used.
    level0_dir : str, optional
        Local copy of the level 0 archive, listed in place of RAL.

    Returns
    -------
    list[str]
        Sorted timestamps such as '20130116_093720'.

    Raises
    ------
    ConnectionError
        If a server does not answer, as the day could then be incomplete.
    """
    day = date.replace('-', '')
    level1 = r'eis_(\d{8}_\d{6})\.data\.h5'
    level0 = r'eis_l0_(\d{8}_\d{6})\.fits(?:\.gz)?'
    found = set()
    for server in _servers(level1_dir):
        try:
            found.update(re.findall(level1, _listing(server, day, date) or ''))
        except ConnectionError as error:
            # With a local copy, the rasters missing from it are found on a later run.
            if level1_dir is None:
                raise
            warnings.warn(f'{error}. Only the local copy was listed.', stacklevel=2)
    if level0_dir is None:
        found.update(re.findall(level0 + '"', _listing(LEVEL0_SERVER, day, date) or ''))
    for root, pattern in ((level1_dir, level1), (level0_dir, level0)):
        if root is not None:
            found.update(m.group(1) for name in _local_names(root, day) if (m := re.fullmatch(pattern, name)))
    return sorted(found)


def _listing(server, day, date):
    """Return a server's listing of a day, or None if the day has no directory.

    A listing refused with a server error (5xx), 408 or 429 is tried up to
    `LISTING_ATTEMPTS` times. Other failures are reported at once.

    Raises
    ------
    ConnectionError
        If the server still does not give the listing.
    """
    for attempt in range(LISTING_ATTEMPTS):
        if attempt:
            time.sleep(LISTING_WAIT)
        try:
            with urllib.request.urlopen(f'{server}/{_day_path(day)}/', timeout=TIMEOUT, context=CONTEXT) as response:
                return response.read().decode('utf-8', 'replace')
        except urllib.error.HTTPError as error:
            # A day with no observations has no directory.
            if error.code == 404:
                return None
            failure = ConnectionError(f'{server} gave status {error.code} for {date}')
            if error.code < 500 and error.code not in (408, 429):
                raise failure from error
            failure.__cause__ = error
        except (urllib.error.URLError, http.client.HTTPException, OSError) as error:
            raise ConnectionError(f'{server} did not answer for {date}') from error
    raise failure


def _download(url, path):
    """Download a file, replacing `path` only when complete."""
    partial = path + '.part'
    with urllib.request.urlopen(url, timeout=TIMEOUT, context=CONTEXT) as response, open(partial, 'wb') as output:
        while True:
            block = response.read(1 << 22)
            if not block:
                break
            output.write(block)
    os.replace(partial, path)


def _readable(path):
    """Return True if an HDF5 file opens, which fails if it is truncated."""
    try:
        with h5py.File(path, 'r'):
            return True
    except OSError:
        return False


def fetch_raster(timestamp, directory, level1_dir=None):
    """Find or download the data and header files of a raster.

    Parameters
    ----------
    timestamp : str
        Raster start time as 'YYYYMMDD_HHMMSS'.
    directory : str
        Directory for downloaded files.
    level1_dir : str, optional
        Local copy of the MSSL mirror. Complete files there are used in place,
        and are not copied.

    Returns
    -------
    str
        Path of the data file.

    Raises
    ------
    RasterUnavailable
        If every server answers but none has complete files.
    ConnectionError
        If no server has complete files and one did not answer, so that the
        raster can be tried again later.
    """
    if level1_dir is not None:
        local = {kind: os.path.join(level1_dir, _day_path(timestamp), f'eis_{timestamp}.{kind}.h5')
                 for kind in ('data', 'head')}
        if all(os.path.exists(p) and _readable(p) for p in local.values()):
            return local['data']
    os.makedirs(directory, exist_ok=True)
    paths = {kind: os.path.join(directory, f'eis_{timestamp}.{kind}.h5') for kind in ('data', 'head')}
    if all(os.path.exists(p) and _readable(p) for p in paths.values()):
        return paths['data']
    failures = []
    for server in _servers(level1_dir):
        try:
            for kind, path in paths.items():
                _download(f'{server}/{_day_path(timestamp)}/eis_{timestamp}.{kind}.h5', path)
        except urllib.error.HTTPError as error:
            if error.code != 404:
                failures.append(f'{server} gave status {error.code}')
            continue
        except (urllib.error.URLError, http.client.HTTPException, OSError):
            failures.append(f'{server} did not answer')
            continue
        if all(_readable(p) for p in paths.values()):
            return paths['data']
    for path in paths.values():
        if os.path.exists(path):
            os.remove(path)
    if failures:
        raise ConnectionError(f'No complete HDF5 files for {timestamp}, as ' + ' and '.join(failures))
    raise RasterUnavailable(f'No complete HDF5 files for {timestamp}')


def _level0_url(timestamp):
    return f'{LEVEL0_SERVER}/{_day_path(timestamp)}/eis_l0_{timestamp}.fits.gz'


def level0_header(timestamp, level0_dir=None):
    """Return the primary header of a raster's level 0 file without downloading all of it.

    A readable file in the local copy `level0_dir` is used if there is one.

    Raises
    ------
    RasterUnavailable
        If the file cannot be read.
    """
    local = _local_level0(level0_dir, timestamp)
    if local is not None:
        try:
            return fits.getheader(local)
        except (OSError, ValueError, EOFError):
            pass
    end = b'END'.ljust(80)
    inflate = zlib.decompressobj(wbits=31)
    text = b''
    read = 0
    try:
        with urllib.request.urlopen(_level0_url(timestamp), timeout=TIMEOUT, context=CONTEXT) as response:
            while read < MAX_HEADER_BYTES:
                block = response.read(1 << 16)
                if not block:
                    break
                read += len(block)
                text += inflate.decompress(block)
                cards = [text[i:i + 80] for i in range(0, len(text) - 79, 80)]
                if end in cards:
                    return fits.Header.fromstring(text[:80 * (cards.index(end) + 1)].decode('ascii', 'replace'))
    except (urllib.error.URLError, http.client.HTTPException, OSError, zlib.error, ValueError) as error:
        raise RasterUnavailable(f'No level 0 file for {timestamp}') from error
    raise RasterUnavailable(f'No level 0 header found for {timestamp}')


def _readable_level0(path):
    """Return True if a level 0 file opens and its data can be read."""
    try:
        with fits.open(path) as hdul:
            hdul[1].data.field(0)
        return True
    except (OSError, ValueError, IndexError, EOFError, TypeError):
        return False


def fetch_level0(timestamp, directory, level0_dir=None):
    """Find or download the level 0 file of a raster.

    Parameters
    ----------
    timestamp : str
        Raster start time as 'YYYYMMDD_HHMMSS'.
    directory : str
        Directory for a downloaded file.
    level0_dir : str, optional
        Local copy of the level 0 archive. A complete file there is used in
        place, and is not copied.

    Returns
    -------
    str
        Path of the level 0 file.

    Raises
    ------
    RasterUnavailable
        If there is no complete file.
    """
    local = _local_level0(level0_dir, timestamp)
    if local is not None and _readable_level0(local):
        return local
    os.makedirs(directory, exist_ok=True)
    path = os.path.join(directory, f'eis_l0_{timestamp}.fits.gz')
    try:
        _download(_level0_url(timestamp), path)
    except (urllib.error.URLError, http.client.HTTPException, OSError) as error:
        raise RasterUnavailable(f'No level 0 file for {timestamp}') from error
    if not _readable_level0(path):
        os.remove(path)
        raise RasterUnavailable(f'Incomplete level 0 file for {timestamp}')
    return path

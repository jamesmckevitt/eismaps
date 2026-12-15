"""Tests of raster listing and download."""

import io
import urllib.error

import gzip

import h5py
import numpy as np
import pytest
from astropy.io import fits

from eismaps import archive


def listing_of(names):
    def urlopen(url, timeout, context=None):
        return io.BytesIO(''.join(f'<a href="{n}">{n}</a>' for n in names).encode())
    return urlopen


def http_error(code):
    def urlopen(url, timeout, context=None):
        raise urllib.error.HTTPError(url, code, 'error', None, None)
    return urlopen


def test_list_rasters(monkeypatch):
    names = ['eis_20130116_093720.data.h5', 'eis_20130116_093720.head.h5', 'eis_20130116_104840.data.h5']
    monkeypatch.setattr('urllib.request.urlopen', listing_of(names))
    assert archive.list_rasters('2013-01-16') == ['20130116_093720', '20130116_104840']


def test_day_with_no_directory_is_empty(monkeypatch):
    monkeypatch.setattr('urllib.request.urlopen', http_error(404))
    assert archive.list_rasters('2010-06-15') == []


def test_outage_is_not_an_empty_day(monkeypatch):
    monkeypatch.setattr(archive, 'LISTING_WAIT', 0)
    monkeypatch.setattr('urllib.request.urlopen', http_error(503))
    with pytest.raises(ConnectionError):
        archive.list_rasters('2013-01-16')


def test_one_server_down_is_an_outage(monkeypatch):
    monkeypatch.setattr(archive, 'LISTING_WAIT', 0)
    # A 404 from one server says nothing about a day the other could not list.
    def urlopen(url, timeout, context=None):
        if 'mssl' in url:
            raise urllib.error.HTTPError(url, 404, 'error', None, None)
        raise urllib.error.URLError('timed out')

    monkeypatch.setattr('urllib.request.urlopen', urlopen)
    with pytest.raises(ConnectionError):
        archive.list_rasters('2013-01-16')


def test_truncated_file_is_refused_and_the_next_server_used(tmp_path, monkeypatch):
    good = tmp_path / 'good.h5'
    with h5py.File(good, 'w') as f:
        f['x'] = [1, 2, 3]
    whole = good.read_bytes()

    def urlopen(url, timeout, context=None):
        return io.BytesIO(whole[:200] if 'mssl' in url else whole)

    monkeypatch.setattr('urllib.request.urlopen', urlopen)
    path = archive.fetch_raster('20251002_200728', str(tmp_path / 'raster'))
    with h5py.File(path, 'r') as f:
        assert f['x'].shape == (3,)


def test_no_complete_copy_raises(tmp_path, monkeypatch):
    monkeypatch.setattr('urllib.request.urlopen', lambda url, timeout, context=None: io.BytesIO(b'not hdf5'))
    with pytest.raises(archive.RasterUnavailable):
        archive.fetch_raster('20251002_200728', str(tmp_path))


def test_requests_use_the_certifi_roots(tmp_path, monkeypatch):
    contexts = []

    def urlopen(url, timeout, context=None):
        contexts.append(context)
        return io.BytesIO(b'')

    monkeypatch.setattr('urllib.request.urlopen', urlopen)
    archive.list_rasters('2013-01-16')
    assert contexts and all(c is archive.CONTEXT for c in contexts)


def test_rasters_with_only_a_level0_file_are_listed(monkeypatch):
    def urlopen(url, timeout, context=None):
        if 'level0' in url:
            return io.BytesIO(b'<a href="eis_l0_20130116_093720.fits.gz">x</a><a href="eis_l0_20130116_120000.fits.gz">y</a>')
        return io.BytesIO(b'<a href="eis_20130116_093720.data.h5">z</a>')

    monkeypatch.setattr('urllib.request.urlopen', urlopen)
    assert archive.list_rasters('2013-01-16') == ['20130116_093720', '20130116_120000']


def level0_bytes(tmp_path):
    primary = fits.PrimaryHDU()
    primary.header['SLIT_ID'] = '40"'
    primary.header['NWIN'] = 1
    table = fits.BinTableHDU.from_columns([fits.Column(name='Fe XII 195.120', format='4I', array=np.ones((3, 4), dtype=np.int16))])
    path = tmp_path / 'eis_l0_20130116_093720.fits.gz'
    fits.HDUList([primary, table]).writeto(path)
    return path.read_bytes()


def test_level0_header_is_read_from_the_start_of_the_file(tmp_path, monkeypatch):
    whole = level0_bytes(tmp_path)
    monkeypatch.setattr('urllib.request.urlopen', lambda url, timeout, context=None: io.BytesIO(whole))
    assert archive.level0_header('20130116_093720')['SLIT_ID'] == '40"'


def test_truncated_level0_file_is_refused(tmp_path, monkeypatch):
    whole = level0_bytes(tmp_path)
    monkeypatch.setattr('urllib.request.urlopen', lambda url, timeout, context=None: io.BytesIO(whole[:len(whole) // 2]))
    with pytest.raises(archive.RasterUnavailable):
        archive.fetch_level0('20130116_093720', str(tmp_path / 'download'))
    monkeypatch.setattr('urllib.request.urlopen', lambda url, timeout, context=None: io.BytesIO(whole))
    path = archive.fetch_level0('20130116_093720', str(tmp_path / 'download'))
    assert path.endswith('eis_l0_20130116_093720.fits.gz')


def test_server_that_does_not_answer_is_an_outage(tmp_path, monkeypatch):
    # The raster must be tried again later rather than made from level 0.
    def urlopen(url, timeout, context=None):
        if 'mssl' in url:
            raise urllib.error.HTTPError(url, 404, 'error', None, None)
        raise urllib.error.URLError('timed out')

    monkeypatch.setattr('urllib.request.urlopen', urlopen)
    with pytest.raises(ConnectionError):
        archive.fetch_raster('20251002_200728', str(tmp_path))


def test_missing_everywhere_is_unavailable(tmp_path, monkeypatch):
    monkeypatch.setattr('urllib.request.urlopen', http_error(404))
    with pytest.raises(archive.RasterUnavailable):
        archive.fetch_raster('20251002_200728', str(tmp_path))


def test_listing_is_tried_again_after_a_server_error(monkeypatch):
    calls = []
    good = listing_of(['eis_20070705_000013.data.h5'])

    def urlopen(url, timeout, context=None):
        calls.append(url)
        if 'mssl' in url and len(calls) == 1:
            raise urllib.error.HTTPError(url, 502, 'Proxy Error', None, None)
        return good(url, timeout, context)

    monkeypatch.setattr(archive, 'LISTING_WAIT', 0)
    monkeypatch.setattr('urllib.request.urlopen', urlopen)
    assert archive.list_rasters('2007-07-05') == ['20070705_000013']
    assert sum('mssl' in url for url in calls) == 2


def test_refused_listing_is_not_tried_again(monkeypatch):
    calls = []

    def urlopen(url, timeout, context=None):
        calls.append(url)
        raise urllib.error.HTTPError(url, 403, 'Forbidden', None, None)

    monkeypatch.setattr(archive, 'LISTING_WAIT', 0)
    monkeypatch.setattr('urllib.request.urlopen', urlopen)
    with pytest.raises(ConnectionError):
        archive.list_rasters('2007-07-05')
    assert len(calls) == 1


def local_raster(root, timestamp, size=3):
    """Write a level 1 data and header file pair in a local copy of the mirror."""
    day = root / timestamp[:4] / timestamp[4:6] / timestamp[6:8]
    day.mkdir(parents=True, exist_ok=True)
    for kind in ('data', 'head'):
        with h5py.File(day / f'eis_{timestamp}.{kind}.h5', 'w') as f:
            f['x'] = np.arange(size)
    return day / f'eis_{timestamp}.data.h5'


def test_local_mirror_is_listed_in_place_of_the_mirror_server(tmp_path, monkeypatch):
    local_raster(tmp_path, '20130116_093720')
    urls = []

    def urlopen(url, timeout, context=None):
        urls.append(url)
        if 'nrl' in url:
            return io.BytesIO(b'<a href="eis_20130116_104840.data.h5">x</a>')
        return io.BytesIO(b'')

    monkeypatch.setattr('urllib.request.urlopen', urlopen)
    assert archive.list_rasters('2013-01-16', level1_dir=str(tmp_path)) == ['20130116_093720', '20130116_104840']
    assert not any('mssl' in url for url in urls)


def test_complete_local_files_are_read_in_place(tmp_path, monkeypatch):
    data = local_raster(tmp_path / 'mirror', '20130116_093720')

    def urlopen(url, timeout, context=None):
        raise AssertionError('nothing should be downloaded')

    monkeypatch.setattr('urllib.request.urlopen', urlopen)
    assert archive.fetch_raster('20130116_093720', str(tmp_path / 'work'), str(tmp_path / 'mirror')) == str(data)
    assert not (tmp_path / 'work').exists()


def test_truncated_local_file_is_downloaded_from_nrl(tmp_path, monkeypatch):
    data = local_raster(tmp_path / 'mirror', '20130116_093720')
    whole = data.read_bytes()
    data.write_bytes(whole[:200])
    urls = []

    def urlopen(url, timeout, context=None):
        urls.append(url)
        return io.BytesIO(whole)

    monkeypatch.setattr('urllib.request.urlopen', urlopen)
    path = archive.fetch_raster('20130116_093720', str(tmp_path / 'work'), str(tmp_path / 'mirror'))
    assert path == str(tmp_path / 'work' / 'eis_20130116_093720.data.h5')
    assert urls and all(url.startswith(archive.NRL_SERVER) for url in urls)


def test_local_level0_file_is_used_in_place(tmp_path, monkeypatch):
    whole = level0_bytes(tmp_path)
    day = tmp_path / 'level0' / '2013' / '01' / '16'
    day.mkdir(parents=True)
    (day / 'eis_l0_20130116_093720.fits.gz').write_bytes(whole)

    def urlopen(url, timeout, context=None):
        raise AssertionError('nothing should be downloaded')

    monkeypatch.setattr('urllib.request.urlopen', urlopen)
    level0_dir = str(tmp_path / 'level0')
    assert archive.level0_header('20130116_093720', level0_dir)['SLIT_ID'] == '40"'
    path = archive.fetch_level0('20130116_093720', str(tmp_path / 'work'), level0_dir)
    assert path == str(day / 'eis_l0_20130116_093720.fits.gz')


def test_local_level0_copy_is_listed_in_place_of_ral(tmp_path, monkeypatch):
    day = tmp_path / 'level0' / '2013' / '01' / '16'
    day.mkdir(parents=True)
    (day / 'eis_l0_20130116_120000.fits.gz').write_bytes(b'')
    urls = []

    def urlopen(url, timeout, context=None):
        urls.append(url)
        return io.BytesIO(b'')

    monkeypatch.setattr('urllib.request.urlopen', urlopen)
    assert archive.list_rasters('2013-01-16', level0_dir=str(tmp_path / 'level0')) == ['20130116_120000']
    assert not any(url.startswith(archive.LEVEL0_SERVER) for url in urls)


def test_nrl_outage_with_a_local_mirror_lists_the_local_copy(tmp_path, monkeypatch):
    local_raster(tmp_path, '20130116_093720')

    def urlopen(url, timeout, context=None):
        if 'nrl' in url:
            raise urllib.error.URLError('timed out')
        return io.BytesIO(b'')

    monkeypatch.setattr('urllib.request.urlopen', urlopen)
    with pytest.warns(UserWarning, match='Only the local copy'):
        assert archive.list_rasters('2013-01-16', level1_dir=str(tmp_path)) == ['20130116_093720']

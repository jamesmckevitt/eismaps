"""Tests of thumbnail names, exposure choice and rendering."""

import datetime
import json
import os

import h5py
import numpy as np
import pytest
from matplotlib.figure import Figure
from PIL import Image

import eismaps.thumbnails as thumbnails

from eismaps.thumbnails import (MAP_AREA, _scale, fitted_maps, MAX_MAP_RATIO, _arcsec, _column_zero_point, _map_rectangle,
                                _one_exposure_copy, _exposure_choice, _exposure_factor, _is_done,
                                _axes, _centre_tick, _count_rates, _detector_norm, _is_full_ccd, _process, _record_path, _slit_width,
                                _summed_intensity, make_thumbnails, process_raster, render_full_ccd, render_thumbnail, RasterUnavailable, thumbnail_path)


def test_path_follows_the_archive():
    path = thumbnail_path('root', '20230429_105920', 8, 'Fe XII 195.120', 'vel')
    assert path == ('root/2023/04/29/eis_l0_20230429_105920.fits/'
                    'eis_l0_20230429_105920.fits_line_08_Fe_XII_195.120.vel.gif')


def test_path_keeps_trailing_spaces_as_underscores():
    assert thumbnail_path('r', '20061122_224822', 2, 'LINE 2  ', 'int').endswith('_line_02_LINE_2__.int.gif')


def test_path_has_no_slash_from_the_title():
    assert thumbnail_path('r', '20251002_200728', 13, 'Fe XXIII/SX 264.010', 'int').endswith(
        '_line_13_Fe_XXIII_SX_264.010.int.gif')


def write_durations(tmp_path, durations):
    with h5py.File(tmp_path / 'eis_20090310_122513.head.h5', 'w') as head:
        head['exposure_times/duration'] = np.asarray(durations, dtype=float)
    return str(tmp_path / 'eis_20090310_122513.data.h5')


def test_one_exposure_needs_no_choice(tmp_path):
    assert _exposure_choice(write_durations(tmp_path, [[30.0] * 5])) == (None, 30.0, False)


def test_longest_exposure_is_chosen_and_the_median_is_the_reference(tmp_path):
    # The calibration in the header is for 50 s here, the median of 50, 5 and 655 s.
    assert _exposure_choice(write_durations(tmp_path, [[50.0] * 4, [5.0] * 4, [655.0] * 4])) == (2, 50.0, False)


def test_two_exposures_use_the_longer_as_reference(tmp_path):
    # The calibration in the header is for the longer of two exposures.
    assert _exposure_choice(write_durations(tmp_path, [[30.0] * 4, [90.0] * 4])) == (1, 90.0, False)


def test_no_durations_give_no_reference(tmp_path):
    assert _exposure_choice(write_durations(tmp_path, [[0.0] * 4]))[1] is None


def test_single_position_is_flagged(tmp_path):
    assert _exposure_choice(write_durations(tmp_path, [[30.0], [90.0]])) == (1, 90.0, True)


def test_one_exposure_copy_changes_only_the_copy(tmp_path):
    source = tmp_path / 'source'
    source.mkdir()
    data = source / 'eis_20070315_111949.data.h5'
    with h5py.File(data, 'w') as f:
        f['x'] = [1]
    head = source / 'eis_20070315_111949.head.h5'
    with h5py.File(head, 'w') as f:
        f['index/nexp'] = [2]
    head.chmod(0o444)
    copy = tmp_path / 'copy'
    copy.mkdir()
    path = _one_exposure_copy(str(data), str(copy))
    assert path.endswith('.head.h5')
    with h5py.File(path, 'r') as f:
        assert f['index/nexp'][0] == 1
    with h5py.File(head, 'r') as f:
        assert f['index/nexp'][0] == 2
    assert (copy / 'eis_20070315_111949.data.h5').is_symlink()


class FakeCube:
    def __init__(self, duration):
        self.data = np.zeros((2, len(duration), 3))
        self.meta = {'duration': np.asarray(duration, dtype=float)}


def test_columns_are_scaled_for_their_own_exposure():
    # Automatic exposure control can shorten exposures part way through a raster.
    factor = _exposure_factor(FakeCube([60.0, 60.0, 10.0, 0.0]), 60.0)
    assert factor[:3].tolist() == [1.0, 1.0, 6.0]
    assert np.isnan(factor[3])


def test_summed_intensity_integrates_over_wavelength():
    wave = np.arange(10.0)[None, None, :] * 0.0223 + np.zeros((2, 3, 1))
    inten = np.full((2, 3, 10), 5.0)
    errs = np.ones_like(inten)
    errs[1, 2, :] = 0.0
    summed = _summed_intensity(wave, inten, errs)
    assert np.allclose(summed[0, 0], 5.0 * 10 * 0.0223)
    assert np.isnan(summed[1, 2])


def test_summed_intensity_allows_for_missing_points():
    wave = np.arange(10.0)[None, None, :] * 0.0223 + np.zeros((1, 1, 1))
    inten = np.full((1, 1, 10), 5.0)
    errs = np.ones_like(inten)
    errs[..., :3] = 0.0
    assert np.allclose(_summed_intensity(wave, inten, errs), 5.0 * 10 * 0.0223)


def test_column_with_few_pixels_uses_its_neighbours():
    # One bright pixel in the middle column must keep its velocity.
    velocity = np.full((20, 3), np.nan)
    velocity[:, 0] = 2.0
    velocity[:, 2] = 4.0
    velocity[3, 1] = -50.0
    assert _column_zero_point(velocity).tolist() == [2.0, 3.0, 4.0]


def test_long_column_needs_more_than_a_few_pixels():
    # Five pixels of a flare kernel in a 512-pixel column are not a zero point.
    velocity = np.full((512, 3), np.nan)
    velocity[:, 0] = 2.0
    velocity[:, 2] = 4.0
    velocity[:5, 1] = -100.0
    assert _column_zero_point(velocity)[1] == 3.0


def test_short_window_still_removes_column_drift():
    velocity = np.array([[1.0, 5.0], [1.0, 5.0], [1.0, 5.0], [1.0, 5.0]])
    assert _column_zero_point(velocity).tolist() == [1.0, 5.0]


def test_arcsec_wraps_both_ways():
    # The WCS returned -359.9938 degrees for a raster crossing Solar-X = 0.
    assert np.allclose(_arcsec([-0.0102, -359.9938, 359.99, 0.01]), [-36.72, 22.32, -36.0, 36.0])


def test_single_row_keeps_differences_between_columns():
    velocity = np.array([[1.0, 2.0, 9.0]])
    assert _column_zero_point(velocity).tolist() == [2.0, 2.0, 2.0]


def test_blank_map_has_a_zero_point():
    assert _column_zero_point(np.full((4, 3), np.nan)).tolist() == [0.0, 0.0, 0.0]


def test_rasters_with_errors_are_not_done(tmp_path):
    root = str(tmp_path)
    timestamp = '20130116_093720'
    assert not _is_done(root, timestamp)
    path = _record_path(root, timestamp)
    os.makedirs(os.path.dirname(path))
    with open(path, 'w') as output:
        json.dump({'timestamp': timestamp, 'windows': [{'iwin': 0, 'fit_error': 'bad template'}]}, output)
    assert not _is_done(root, timestamp)
    with open(path, 'w') as output:
        json.dump({'timestamp': timestamp, 'windows': [{'iwin': 0}]}, output)
    assert _is_done(root, timestamp)


def test_failure_does_not_replace_a_good_record(tmp_path, monkeypatch):
    root = str(tmp_path / 'out')
    timestamp = '20130116_093720'
    path = _record_path(root, timestamp)
    os.makedirs(os.path.dirname(path))
    with open(path, 'w') as output:
        json.dump({'timestamp': timestamp, 'windows': []}, output)

    def unavailable(*args):
        raise RasterUnavailable('server down')

    monkeypatch.setattr('eismaps.thumbnails.fetch_raster', unavailable)
    monkeypatch.setattr('eismaps.thumbnails.level0_header', unavailable)
    record = process_raster(timestamp, root, str(tmp_path))
    assert record['error'].startswith('server down')
    assert _is_done(root, timestamp)
    assert os.path.exists(path + '.error')


def test_one_failed_raster_does_not_stop_a_batch():
    # A name with no time raises in process_raster, and must come back as a record.
    record = _process(('nonsense', 'out', None, 'del_zanna_2025'))
    assert 'error' in record


class InlinePool:
    """Stands in for `multiprocessing.Pool`, running jobs in this process."""

    def __init__(self, processes):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def imap_unordered(self, function, jobs):
        return map(function, jobs)


def test_raster_given_twice_is_made_once(tmp_path, monkeypatch):
    made = []
    monkeypatch.setattr(thumbnails.multiprocessing, 'Pool', InlinePool)
    monkeypatch.setattr(thumbnails, '_process',
                        lambda job: made.append(job[0]) or {'timestamp': job[0], 'seconds': 0.0, 'windows': []})
    thumbnails.main(['20130116_093720', 'eis_20130116_093720.data.h5', '--output', str(tmp_path)])
    assert made == ['20130116_093720']


def test_raster_without_a_time_is_a_usage_error(tmp_path):
    with pytest.raises(SystemExit):
        thumbnails.main(['nonsense', '--output', str(tmp_path)])


def test_thumbnail_is_a_768_pixel_gif(tmp_path):
    image = np.random.default_rng(1).normal(size=(40, 30))
    image[5, 5] = np.nan
    path = tmp_path / 'a' / 'b.gif'
    render_thumbnail(image, (0, 10, 0, 20), ('x', 'y'), 'title', 'subtitle', 'vel', str(path))
    with Image.open(path) as gif:
        assert gif.format == 'GIF'
        assert gif.size == (768, 768)


def test_equal_scales_in_x_and_y():
    # In a square image, the sides of the map must have the ratio of the extent.
    left, bottom, width, height = _map_rectangle((0, 200, 0, 400), True)
    assert width / height == 0.5
    assert height == MAP_AREA[3]


def test_wide_map_fills_the_width():
    left, bottom, width, height = _map_rectangle((0, 400, 0, 100), True)
    assert width == MAP_AREA[2]
    assert width / height == 4.0


def test_very_narrow_map_is_stretched_to_the_limit():
    left, bottom, width, height = _map_rectangle((0, 10, 0, 512), True)
    assert width / height == 1 / MAX_MAP_RATIO


def test_very_wide_map_is_stretched_to_the_limit():
    left, bottom, width, height = _map_rectangle((0, 512, 0, 10), True)
    assert width / height == MAX_MAP_RATIO


def test_map_stays_in_its_area():
    for extent in ((0, 1, 0, 1), (0, 10, 0, 512), (0, 512, 0, 10), (0, 491, 0, 512)):
        left, bottom, width, height = _map_rectangle(extent, True)
        assert left >= MAP_AREA[0] and bottom >= MAP_AREA[1]
        assert left + width <= MAP_AREA[0] + MAP_AREA[2] + 1e-12
        assert bottom + height <= MAP_AREA[1] + MAP_AREA[3] + 1e-12


def test_degenerate_extent_fills_the_area():
    for extent in ((5, 5, 3, 3), (0, 10, 5, 5), (0, float('nan'), 0, 1)):
        assert _map_rectangle(extent, True) == MAP_AREA


def test_stretched_and_wide_maps_render(tmp_path):
    image = np.random.default_rng(1).normal(size=(10, 10))
    for name, extent in (('wide', (0, 512, 0, 10)), ('narrow', (0, 10, 0, 512))):
        path = tmp_path / f'{name}.gif'
        render_thumbnail(image, extent, ('x', 'y'), 't', 's', 'int', str(path), equal=True)
        assert path.exists()


def test_time_axis_fills_the_area():
    assert _map_rectangle((0, 8, -100, 200), False) == MAP_AREA


CENTROID_LIMITS = {'value': 195.119, 'limited': [1, 1], 'limits': [195.04, 195.2]}
WIDTH_LIMITS = {'limited': [1, 1], 'limits': [0.019, 0.05]}


class FakeFit:
    """Fit of `rows` spectra in one column, with a line at 195.13 A."""

    def __init__(self, rows=40):
        params = np.tile([100.0, 195.13, 0.03, 10.0], (rows, 1, 1))
        perror = np.tile([5.0, 0.002, 0.002, 1.0], (rows, 1, 1))
        self.fit = {'params': params, 'perror': perror, 'status': np.ones((rows, 1)), 'chi2': np.ones((rows, 1))}
        self.parinfo = [{}, dict(CENTROID_LIMITS), dict(WIDTH_LIMITS), {}]


def test_values_on_template_limits_are_shown():
    fit = FakeFit()
    fit.fit['params'][0, 0, 2] = 0.05
    fit.fit['perror'][0, 0, 2] = 0.0
    fit.fit['params'][1, 0, 1] = 195.2
    fit.fit['perror'][1, 0, 1] = 0.0
    velocity, width, velocity_off_limit, width_off_limit = fitted_maps(fit, 0)
    assert width[0, 0] == 0.05
    assert velocity[1, 0] == pytest.approx(107.6, abs=0.2)
    assert not width_off_limit[0, 0] and not velocity_off_limit[1, 0]


def test_weak_peak_is_blank():
    fit = FakeFit()
    fit.fit['params'][2, 0, 0] = 1.0
    velocity, width = fitted_maps(fit, 0)[:2]
    assert np.isnan(velocity[2, 0]) and np.isnan(width[2, 0])


def test_unconstrained_parameter_is_blank():
    # A zero error off the limits means the fit did not constrain the parameter.
    fit = FakeFit()
    fit.fit['perror'][3, 0, 1] = 0.0
    fit.fit['perror'][3, 0, 2] = 0.0
    velocity, width = fitted_maps(fit, 0)[:2]
    assert np.isnan(velocity[3, 0]) and np.isnan(width[3, 0])


def test_zero_point_ignores_pixels_on_a_limit():
    # Most of the column on the limit must not set its zero point.
    fit = FakeFit()
    fit.fit['params'][:25, 0, 1] = 195.2
    fit.fit['perror'][:25, 0, 1] = 0.0
    velocity = fitted_maps(fit, 0)[0]
    assert velocity[30, 0] == pytest.approx(0.0, abs=1e-6)
    assert velocity[0, 0] == pytest.approx((195.2 - 195.13) / 195.119 * 2.9979e5, rel=1e-3)


def test_tied_parameters_of_a_second_component():
    # The second Gaussian has its centroid and width tied to the first, as in fe_12_195_179.2c.
    rows = 40
    params = np.tile([100.0, 195.13, 0.03, 50.0, 195.19, 0.03, 10.0], (rows, 1, 1))
    perror = np.tile([5.0, 0.002, 0.002, 4.0, 0.0, 0.0, 1.0], (rows, 1, 1))
    fit = FakeFit()
    fit.fit['params'], fit.fit['perror'] = params, perror
    fit.parinfo = [{}, dict(CENTROID_LIMITS), dict(WIDTH_LIMITS), {},
                   {'value': 195.179, 'tied': 'p[1]+0.06'}, {'tied': 'p[2]'}, {}]
    velocity, width, velocity_off_limit, width_off_limit = fitted_maps(fit, 1)
    assert np.isfinite(velocity).all()
    assert (width == 0.03).all()
    assert velocity_off_limit.all() and width_off_limit.all()


def test_colour_scale_can_ignore_pixels(tmp_path):
    image = np.full((10, 10), 0.03)
    image[0, :] = 0.05
    assert _scale(image[image < 0.04], 'wid')[1].vmax < 0.04
    assert _scale(image, 'wid')[1].vmax > 0.04
    path = tmp_path / 'c.gif'
    render_thumbnail(image, (0, 1, 0, 1), ('x', 'y'), 't', 's', 'wid', str(path), scale_pixels=image < 0.04)
    assert path.exists()


def test_intensity_scale_follows_a_small_range():
    image = np.linspace(1000.0, 2000.0, 400).reshape(20, 20)
    norm = _scale(image, 'int')[1]
    assert norm.vmin == pytest.approx(np.percentile(image, 5))
    assert norm.vmax == pytest.approx(np.percentile(image, 99.5))


def test_flat_intensity_map_has_a_scale():
    norm = _scale(np.full((5, 5), 3.0), 'int')[1]
    assert norm.vmax > norm.vmin


def test_narrow_map_tick_is_rounded():
    axes = Figure().add_subplot()
    _centre_tick(axes, (200.1, 221.458, 0, 1))
    assert [label.get_text() for label in axes.get_xticklabels()] == ['210.8']


def test_narrow_map_tick_at_zero_has_no_sign():
    axes = Figure().add_subplot()
    _centre_tick(axes, (-0.1, 0.02, 0, 1))
    assert [label.get_text() for label in axes.get_xticklabels()] == ['0.0']


def test_all_blank_map_still_renders(tmp_path):
    path = tmp_path / 'b.gif'
    render_thumbnail(np.full((4, 4), np.nan), (0, 1, 0, 1), ('x', 'y'), 't', 's', 'int', str(path))
    assert path.exists()


def test_peak_cut_can_be_lowered_or_removed():
    fit = FakeFit()
    fit.fit['params'][2, 0, 0] = 8.0
    fit.fit['params'][3, 0, 0] = 2.0
    assert np.isnan(fitted_maps(fit, 0)[0][2, 0])
    velocity = fitted_maps(fit, 0, min_peak_snr=1.5)[0]
    assert np.isfinite(velocity[2, 0]) and np.isnan(velocity[3, 0])
    assert np.isfinite(fitted_maps(fit, 0, min_peak_snr=0)[0][3, 0])


def test_good_fraction_can_be_lowered():
    wave = np.arange(10.0)[None, None, :] * 0.0223 + np.zeros((1, 1, 1))
    inten = np.full((1, 1, 10), 5.0)
    errs = np.ones_like(inten)
    errs[..., :7] = 0.0
    assert np.isnan(_summed_intensity(wave, inten, errs)[0, 0])
    assert np.allclose(_summed_intensity(wave, inten, errs, 0.25), 5.0 * 10 * 0.0223)
    errs[...] = 0.0
    assert np.isnan(_summed_intensity(wave, inten, errs, 1e-9)[0, 0])


def test_nonpositive_intensity_can_take_the_darkest_colour(tmp_path):
    image = np.full((20, 20), 100.0)
    image[:5] = -3.0
    image[5:8] = np.nan
    colours = {}
    for choice in ('grey', 'darkest'):
        path = tmp_path / f'{choice}.gif'
        render_thumbnail(image, (0, 1, 0, 1), ('x', 'y'), 't', 's', 'int', str(path), nonpositive=choice)
        with Image.open(path) as gif:
            pixels = np.asarray(gif.convert('RGB')).astype(int)
        # Centre of the bottom rows of the map, and of the missing rows.
        left, bottom, width, height = MAP_AREA
        x = int((left + 0.5 * width) * 768)
        colours[choice] = (tuple(pixels[int((1 - bottom - 0.1 * height) * 768), x]),
                           tuple(pixels[int((1 - bottom - 0.32 * height) * 768), x]))
    assert colours['grey'][0] == colours['grey'][1]
    assert colours['darkest'][0] != colours['darkest'][1]
    assert sum(colours['darkest'][0]) < sum(colours['darkest'][1])


def test_bad_options_are_refused():
    for options in ({'min_peak_snr': -1}, {'min_good_fraction': 0}, {'min_good_fraction': 1.5},
                    {'nonpositive': 'black'}):
        with pytest.raises(ValueError):
            make_thumbnails('eis_20170407_000335.data.h5', 'out', **options)


class FakeSlitCube:
    def __init__(self, slit_id):
        self.meta = {'mod_index': {'slit_id': slit_id}}


def test_slit_width_comes_from_the_header():
    assert _slit_width(FakeSlitCube('1"')) == 1.0
    assert _slit_width(FakeSlitCube('266"')) == 266.0
    assert _slit_width(FakeSlitCube('')) is None


class FakeWCS:
    world_axis_physical_types = ['em.wl', 'custom:pos.helioprojective.lon', 'custom:pos.helioprojective.lat']

    def pixel_to_world_values(self, wave, column, row):
        return np.zeros(3), (-0.44 + 1.0 * np.asarray(column)) / 3600, (-1401.2 + np.asarray(row)) / 3600


class FakeColumnCube:
    """One exposure at one slit position, as in a full-CCD study."""

    def __init__(self, columns=1):
        self.data = np.zeros((512, columns, 1024))
        self.wcs = FakeWCS()
        self.meta = {'mod_index': {'slit_id': '1"', 'obs_type': 'sit-and-stare'},
                     'date_obs': np.array(['2017-04-07T00:03:35'] * columns)}


def test_one_column_is_a_strip_as_wide_as_the_slit():
    extent, x_label, y_label, order, equal = _axes(FakeColumnCube())
    assert extent[:2] == pytest.approx((-0.94, 0.06))
    assert extent[2:] == pytest.approx((-1401.7, -889.7))
    assert x_label == 'Solar-X (arcsec)' and equal and order == slice(None)
    left, bottom, width, height = _map_rectangle(extent, equal)
    assert width / height == pytest.approx(1 / MAX_MAP_RATIO)


def test_sit_and_stare_leaves_out_exposures_not_taken():
    cube = FakeColumnCube(columns=5)
    cube.meta['date_obs'] = np.array(['2016-04-07T15:00:00', '2016-04-07T15:01:00', '2016-04-07T15:02:00',
                                      '2016-04-16T23:18:01', '2016-04-16T23:18:01'])
    cube.meta['duration'] = np.array([30.0, 30.0, 30.0, 0.0, 0.0])
    extent, x_label, y_label, order, equal = _axes(cube)
    assert list(order) == [0, 1, 2]
    assert extent[:2] == pytest.approx((-0.5, 2.5))
    assert x_label.startswith('Time') and not equal


def test_sit_and_stare_running_backwards_is_put_in_time_order():
    cube = FakeColumnCube(columns=3)
    cube.meta['date_obs'] = np.array(['2016-04-07T15:02:00', '2016-04-07T15:01:00', '2016-04-07T15:00:00'])
    assert list(_axes(cube)[3]) == [2, 1, 0]


def test_full_ccd_windows():
    assert _is_full_ccd('CCDBSHRT 0 177.540', 1024)
    assert _is_full_ccd('CCDBSHRT 0 178.880', 904)
    assert _is_full_ccd('FE XII 195.120', 1024)
    assert _is_full_ccd('ccdbsmod 0 181.750', 672)
    assert not _is_full_ccd('Fe XII 195.120', 272)
    assert not _is_full_ccd('Fe XII 195.120', 32)
    assert not _is_full_ccd('LINE 3  ', 200)


class FakeCounts:
    def __init__(self, duration):
        self.data = np.full((2, len(duration), 3), 30.0)
        self.meta = {'duration': np.asarray(duration, dtype=float)}


def test_count_rates_use_the_exposure_of_each_column():
    errs = np.ones((2, 3, 3))
    errs[0, 0, 1] = 0.0
    rate = _count_rates(FakeCounts([10.0, 30.0, 0.0]), errs)
    assert rate[1, 0, 0] == 3.0 and rate[1, 1, 0] == 1.0
    assert np.isnan(rate[0, 0, 1])
    assert np.isnan(rate[:, 2]).all()


def test_count_rates_need_an_exposure_for_each_column():
    with pytest.raises(ValueError):
        _count_rates(FakeCounts([10.0, 30.0]), np.ones((2, 3, 3)))


def test_detector_scale_ignores_hot_pixels():
    image = np.random.default_rng(1).uniform(0.5, 1.5, size=(100, 100))
    # 9 of 10000 pixels, below the 0.1% that the scale leaves out.
    image[:3, :3] = 1e5
    norm = _detector_norm(image)
    assert norm.vmax < 1e5 and 0.5 < norm.vmin < 1.5


def test_full_ccd_thumbnails_render(tmp_path):
    rate = np.random.default_rng(1).normal(1.0, 1.0, size=(50, 1, 64))
    rate[3, 0, 3] = np.nan
    wavelength = 170.0 + 0.0223 * np.arange(64)
    for name, data, extent, equal in (('one', rate, (-1, 1, 0, 50), True),
                                      ('many', np.repeat(rate, 6, axis=1), (0, 12, 0, 50), True),
                                      ('blank', np.full((50, 6, 64), np.nan), (0, 12, 0, 50), False)):
        path = tmp_path / f'{name}.gif'
        render_full_ccd(data, wavelength, extent, ('x', 'y'), 't', 's', str(path), equal)
        with Image.open(path) as gif:
            assert gif.size == (768, 768)


def test_full_ccd_window_uses_uncalibrated_rates_in_time_order(tmp_path, monkeypatch):
    # Columns of 10 s and 30 s with 30 photons give 3 and 1 photons/s, reversed to run forwards in time.
    counts = FakeCounts([10.0, 30.0])
    counts.data = np.full((2, 2, 1024), 30.0)
    wave = np.tile(170.0 + 0.0223 * np.arange(1024), (2, 2, 1))
    wininfo = np.array([(0, 'CCDBSHRT 0 177.540', 166.0, 189.0)],
                       dtype=[('iwin', int), ('line_id', 'U32'), ('wvl_min', float), ('wvl_max', float)])
    radcal, drawn = [], {}

    def read(data_file, iwin, exposure, apply_radcal=True):
        radcal.append(apply_radcal)
        return counts

    def draw(rate, wavelength, *args):
        drawn.update(rate=rate, wavelength=wavelength)

    monkeypatch.setattr(thumbnails.eispac, 'read_wininfo', lambda data_file: wininfo)
    monkeypatch.setattr(thumbnails, '_read_cube', read)
    monkeypatch.setattr(thumbnails, 'cube_arrays', lambda cube: (wave, cube.data, np.ones_like(cube.data)))
    monkeypatch.setattr(thumbnails, '_axes', lambda cube: ((0, 1, 0, 1), 'x', 'y', slice(None, None, -1), False))
    monkeypatch.setattr(thumbnails, '_pointing_possible', lambda cube: True)
    monkeypatch.setattr(thumbnails, 'render_full_ccd', draw)
    options = {'min_peak_snr': 3.0, 'min_good_fraction': 0.5, 'nonpositive': 'darkest'}
    record = thumbnails._raster_thumbnails('eis_20170407_000335.data.h5', str(tmp_path), 'del_zanna_2025', None, 300.0,
                                            options, str(tmp_path))
    assert radcal == [True, False]
    assert drawn['rate'][0, :, 0].tolist() == [1.0, 3.0]
    assert drawn['wavelength'].shape == (1024,)
    assert record['windows'][0]['units'] == 'photons/s' and record['windows'][0]['fit'] is None


def test_centred_pointing_copy_changes_only_the_copy(tmp_path):
    data = tmp_path / 'eis_20090623_214004.data.h5'
    with h5py.File(data, 'w') as f:
        f['x'] = [1]
    head = tmp_path / 'eis_20090623_214004.head.h5'
    with h5py.File(head, 'w') as f:
        for name, value in (('xcen', 307.5), ('ycen', 1.4745546e7), ('offset_x', -2.5), ('offset_y', 37.2)):
            f[f'pointing/{name}'] = np.array([value], dtype=np.float32)
    path = thumbnails._centred_pointing_copy(str(data), str(tmp_path / 'centred'))
    with h5py.File(path, 'r') as f:
        assert [f[f'pointing/{n}'][0] for n in ('xcen', 'ycen', 'offset_x', 'offset_y')] == [0, 0, 0, 0]
    with h5py.File(head, 'r') as f:
        assert f['pointing/ycen'][0] == np.float32(1.4745546e7)
    assert (tmp_path / 'centred' / 'eis_20090623_214004.data.h5').resolve() == data.resolve()


def test_header_copy_of_a_header_copy(tmp_path):
    # A raster with one position and impossible pointing gets a copy of the one-exposure copy.
    data = tmp_path / 'eis_20090623_214004.data.h5'
    with h5py.File(data, 'w') as f:
        f['x'] = [1]
    with h5py.File(tmp_path / 'eis_20090623_214004.head.h5', 'w') as f:
        f['index/nexp'] = [2]
        f['pointing/ycen'] = np.array([1e7], dtype=np.float32)
    first = _one_exposure_copy(str(data), str(tmp_path / 'one'))
    second = thumbnails._header_copy(first, str(tmp_path / 'two'), {'pointing/ycen': 0.0})
    with h5py.File(second, 'r') as f:
        assert f['index/nexp'][0] == 1 and f['pointing/ycen'][0] == 0
    assert (tmp_path / 'two' / 'eis_20090623_214004.data.h5').resolve() == data.resolve()


def test_raster_with_impossible_pointing_is_drawn_in_pixels(tmp_path, monkeypatch):
    wininfo = np.array([(0, 'Fe XII 195.120', 194.8, 195.4)],
                       dtype=[('iwin', int), ('line_id', 'U32'), ('wvl_min', float), ('wvl_max', float)])
    cube = FakeColumnCube(columns=4)
    cube.meta['mod_index']['obs_type'] = 'scan'
    cube.data = np.ones((512, 4, 24))
    cube.meta['duration'] = np.full(4, 30.0)
    wave = np.tile(194.85 + 0.0223 * np.arange(24), (512, 4, 1))
    read, drawn = [], {}

    def fake_read(data_file, iwin, exposure, apply_radcal=True):
        read.append(data_file)
        if 'centred' not in data_file:
            raise ValueError('EISPAC could not read window 0')
        return cube

    def fake_render(image, extent, labels, *args, **kwargs):
        drawn.update(extent=extent, labels=labels)

    monkeypatch.setattr(thumbnails.eispac, 'read_wininfo', lambda data_file: wininfo)
    monkeypatch.setattr(thumbnails, '_read_cube', fake_read)
    monkeypatch.setattr(thumbnails, '_centred_pointing_copy', lambda data_file, directory: directory + '/x.head.h5')
    monkeypatch.setattr(thumbnails, 'cube_arrays', lambda c: (wave, c.data, np.ones_like(c.data)))
    monkeypatch.setattr(thumbnails, 'choose_fit', lambda *args: None)
    monkeypatch.setattr(thumbnails, 'render_thumbnail', fake_render)
    options = {'min_peak_snr': 3.0, 'min_good_fraction': 0.5, 'nonpositive': 'darkest'}
    record = thumbnails._raster_thumbnails('eis_20090623_214004.data.h5', str(tmp_path), 'del_zanna_2025', None, 30.0,
                                            options, str(tmp_path))
    assert record['windows'][0]['pixel_axes'] and 'error' not in record['windows'][0]
    assert read == ['eis_20090623_214004.data.h5', str(tmp_path) + '/centred/x.head.h5']
    assert drawn['labels'] == ('Raster position (pixels)', 'Slit position (pixels)')
    assert drawn['extent'] == (-0.5, 3.5, -0.5, 511.5)


def test_nan_wavelength_spoils_only_its_own_pixel():
    wave = np.arange(10.0)[None, None, :] * 0.0223 + np.zeros((3, 4, 1))
    inten = np.full((3, 4, 10), 5.0)
    errs = np.ones_like(inten)
    wave[1, 2, 4] = np.nan
    errs[1, 2, 4] = 0.0
    assert np.isfinite(thumbnails._summed_intensity(wave, inten, errs)).all()
    assert np.isfinite(thumbnails._mean_spectrum(wave, inten, errs)[0]).all()


def test_exposure_times_within_a_set_use_the_upper_median(tmp_path):
    assert _exposure_choice(write_durations(tmp_path, [[60.0] * 10 + [10.0] * 10]))[1] == 60.0


def level0_file(path):
    from test_level0 import write_level0
    counts = np.full((4, 6, 16), 550)
    counts[:, :, 7:9] += 200
    return write_level0(path, counts, [2_000_000] * 4, n_raster=4)


def test_level0_intensity_is_counted_above_the_spectrum_median():
    # A pedestal of 275 DN/s with a line of 100 DN/s in two pixels sums to 200 DN/s.
    rate = np.full((2, 3, 16), 275.0)
    rate[..., 7:9] += 100.0
    above = thumbnails._above_median(rate)
    assert np.allclose(thumbnails._window_sum(above, np.isfinite(above), 0.5), 200.0)


def test_level0_thumbnails(tmp_path):
    path = level0_file(tmp_path / 'eis_l0_20130116_093720.fits.gz')
    record = thumbnails.make_level0_thumbnails(path, str(tmp_path / 'out'))
    window = record['windows'][0]
    assert record['level'] == 0 and 'error' not in window and window['units'] == 'DN/s'
    with Image.open(thumbnail_path(str(tmp_path / 'out'), '20130116_093720', 0, window['title'], 'int')) as gif:
        assert gif.size == (768, 768)


def test_missing_level1_falls_back_to_level0(tmp_path, monkeypatch):
    source = tmp_path / 'source'
    source.mkdir()
    path = level0_file(source / 'eis_l0_20130116_093720.fits.gz')

    def unavailable(*args):
        raise RasterUnavailable('No complete HDF5 files for 20130116_093720')

    monkeypatch.setattr(thumbnails, 'fetch_raster', unavailable)
    monkeypatch.setattr(thumbnails, 'level0_header', lambda timestamp, *args: {'SLIT_ID': '2"'})
    monkeypatch.setattr(thumbnails, 'fetch_level0', lambda timestamp, directory, *args: path)
    record = thumbnails.process_raster('20130116_093720', str(tmp_path / 'out'))
    assert record['level'] == 0 and record['level1'].startswith('No complete HDF5')
    # Made again on the next run, in case the level 1 file has arrived.
    assert not thumbnails._is_done(str(tmp_path / 'out'), '20130116_093720')


def test_slot_observation_is_skipped_and_counts_as_done(tmp_path, monkeypatch):
    def unavailable(*args):
        raise RasterUnavailable('No complete HDF5 files for 20130116_093720')

    monkeypatch.setattr(thumbnails, 'fetch_raster', unavailable)
    monkeypatch.setattr(thumbnails, 'level0_header', lambda timestamp, *args: {'SLIT_ID': '40"'})
    record = thumbnails.process_raster('20130116_093720', str(tmp_path))
    assert 'skipped' in record and 'error' not in record
    assert thumbnails._is_done(str(tmp_path), '20130116_093720')


def test_level0_file_given_directly(tmp_path):
    path = level0_file(tmp_path / 'eis_l0_20130116_093720.fits.gz')
    record = thumbnails.process_raster(path, str(tmp_path / 'out'))
    assert record['level'] == 0 and 'error' not in record


def test_unreadable_level0_file_gives_an_error_record(tmp_path, monkeypatch):
    def unavailable(*args):
        raise RasterUnavailable('No complete HDF5 files for 20130116_093720')

    def broken(path):
        raise KeyError('NWIN')

    monkeypatch.setattr(thumbnails, 'fetch_raster', unavailable)
    monkeypatch.setattr(thumbnails, 'level0_header', lambda timestamp, *args: {'SLIT_ID': '2"'})
    monkeypatch.setattr(thumbnails, 'fetch_level0', lambda timestamp, directory, *args: 'eis_l0_20130116_093720.fits.gz')
    monkeypatch.setattr(thumbnails, 'read_level0', broken)
    record = thumbnails.process_raster('20130116_093720', str(tmp_path))
    assert 'NWIN' in record['error']
    assert os.path.exists(thumbnails._record_path(str(tmp_path), '20130116_093720') + '.error')


def test_outage_is_retried_not_made_from_level0(tmp_path, monkeypatch):
    message = 'No complete HDF5 files for 20130116_093720, as a server did not answer'
    level0_requests = []

    def outage(*args):
        raise ConnectionError(message)

    monkeypatch.setattr(thumbnails, 'fetch_raster', outage)
    monkeypatch.setattr(thumbnails, 'level0_header', lambda timestamp, *args: level0_requests.append(timestamp))
    record = thumbnails.process_raster('20130116_093720', str(tmp_path))
    assert record['error'] == message
    assert level0_requests == []
    assert not thumbnails._is_done(str(tmp_path), '20130116_093720')


def test_local_level0_slot_file_is_skipped(tmp_path):
    from test_level0 import write_level0
    counts = np.full((2, 3, 4), 500)
    path = write_level0(tmp_path / 'eis_l0_20130116_093720.fits.gz', counts, [1_000_000] * 2, n_raster=2, slit='40"')
    record = thumbnails.process_raster(path, str(tmp_path / 'out'))
    assert 'skipped' in record and 'error' not in record


def test_engineering_level0_file_is_skipped(tmp_path, monkeypatch):
    def unavailable(*args):
        raise RasterUnavailable('No complete HDF5 files for 20250326_040012')

    monkeypatch.setattr(thumbnails, 'fetch_raster', unavailable)
    monkeypatch.setattr(thumbnails, 'level0_header', lambda timestamp, *args: {'SLIT_ID': '1"', 'SCI_OBJ': 'ENG', 'STUD_ACR': 'regcal074'})
    record = thumbnails.process_raster('20250326_040012', str(tmp_path))
    assert 'engineering' in record['skipped'] and 'error' not in record


class FarWCS(FakeWCS):
    """Pointing that puts the raster 44 degrees from Sun centre."""

    def pixel_to_world_values(self, wave, column, row):
        return np.zeros(3), (158400.0 + 2.0 * np.asarray(column)) / 3600, (-1000.0 + np.asarray(row)) / 3600


def test_raster_far_from_the_sun_is_drawn_in_pixels(tmp_path, monkeypatch):
    wininfo = np.array([(0, 'Fe XII 195.120', 194.8, 195.4)],
                       dtype=[('iwin', int), ('line_id', 'U32'), ('wvl_min', float), ('wvl_max', float)])
    cube = FakeColumnCube(columns=4)
    cube.wcs = FarWCS()
    cube.meta['mod_index']['obs_type'] = 'scan'
    cube.data = np.ones((512, 4, 24))
    cube.meta['duration'] = np.full(4, 30.0)
    wave = np.tile(194.85 + 0.0223 * np.arange(24), (512, 4, 1))
    drawn = {}

    def fake_render(image, extent, labels, *args, **kwargs):
        drawn.update(extent=extent, labels=labels)

    monkeypatch.setattr(thumbnails.eispac, 'read_wininfo', lambda data_file: wininfo)
    monkeypatch.setattr(thumbnails, '_read_cube', lambda *args, **kwargs: cube)
    monkeypatch.setattr(thumbnails, 'cube_arrays', lambda c: (wave, c.data, np.ones_like(c.data)))
    monkeypatch.setattr(thumbnails, 'choose_fit', lambda *args: None)
    monkeypatch.setattr(thumbnails, 'render_thumbnail', fake_render)
    options = {'min_peak_snr': 3.0, 'min_good_fraction': 0.5, 'nonpositive': 'darkest'}
    record = thumbnails._raster_thumbnails('eis_20161214_145824.data.h5', str(tmp_path), 'del_zanna_2025', None, 30.0,
                                            options, str(tmp_path))
    assert record['windows'][0]['pixel_axes'] and 'error' not in record['windows'][0]
    assert drawn['labels'] == ('Raster position (pixels)', 'Slit position (pixels)')
    assert drawn['extent'] == (-0.5, 3.5, -0.5, 511.5)


def test_pointing_far_from_the_sun_is_impossible():
    cube = FakeColumnCube(columns=4)
    assert thumbnails._pointing_possible(cube)
    cube.wcs = FarWCS()
    assert not thumbnails._pointing_possible(cube)


class WrappedWCS(FakeWCS):
    """Pointing just east of Sun centre, given as a longitude just below 360 degrees."""

    def pixel_to_world_values(self, wave, column, row):
        return np.zeros(3), 360.0 - (36.0 - np.asarray(column)) / 3600, (-1000.0 + np.asarray(row)) / 3600


def test_longitude_just_below_360_degrees_is_possible():
    cube = FakeColumnCube(columns=4)
    cube.wcs = WrappedWCS()
    assert thumbnails._pointing_possible(cube)


def test_engineering_level0_files_are_found_from_the_header():
    def skip(**header):
        return thumbnails._level0_skip({'SLIT_ID': '1"', **header}, 'No level 1 file')

    assert 'engineering' in skip(SCI_OBJ='', TARGET='Engineering ', STUD_ACR='regcal071')
    assert 'engineering' in skip(SCI_OBJ='ENG,LMB &', TARGET='Quiet Sun')
    assert skip(SCI_OBJ='QS,LMB &', TARGET='Engineering') is None
    assert skip(SCI_OBJ='', TARGET='Quiet Sun') is None


class CrossingWCS(FakeWCS):
    """A raster crossing Sun centre, whose west columns come back near -360 degrees."""

    def pixel_to_world_values(self, wave, column, row):
        arcsec = -11.0 + 3.0 * np.asarray(column)
        return np.zeros(3), np.where(arcsec > 0, arcsec - 1296000.0, arcsec) / 3600, (65.0 + np.asarray(row)) / 3600


def test_raster_crossing_sun_centre_is_possible():
    cube = FakeColumnCube(columns=87)
    cube.wcs = CrossingWCS()
    assert thumbnails._pointing_possible(cube)


class LatitudeWCS(FakeWCS):
    """A latitude near -360 degrees, which cannot be a real pointing."""

    def pixel_to_world_values(self, wave, column, row):
        return np.zeros(3), np.asarray(column) / 3600, -359.99 + np.asarray(row) / 3600


def test_latitude_does_not_wrap():
    cube = FakeColumnCube(columns=4)
    cube.wcs = LatitudeWCS()
    assert not thumbnails._pointing_possible(cube)


def test_sit_and_stare_with_no_x_step_is_read_with_the_slit_width(tmp_path):
    def raster(name, n_raster, step):
        data = tmp_path / f'eis_{name}.data.h5'
        with h5py.File(data, 'w') as f:
            f['x'] = [1]
        with h5py.File(tmp_path / f'eis_{name}.head.h5', 'w') as f:
            f['pointing/x_scale'] = [step]
            f['index/nraster'] = [n_raster]
            f['index/slit_id'] = [b'2"      ']
        return str(data)

    path = thumbnails._readable_copy(raster('20061130_123046', 1, 0.0), str(tmp_path / 'copy'))
    with h5py.File(path, 'r') as f:
        assert f['pointing/x_scale'][0] == 2.0
    assert thumbnails._readable_copy(raster('20061130_105431', 1, 1.0), str(tmp_path / 'b')) is None
    assert thumbnails._readable_copy(raster('20061130_090000', 30, 0.0), str(tmp_path / 'c')) is None


def test_header_without_slit_needs_no_copy(tmp_path):
    with h5py.File(tmp_path / 'eis_20061130_123046.head.h5', 'w') as f:
        f['pointing/x_scale'] = [0.0]
        f['index/nraster'] = [1]
    assert thumbnails._readable_copy(str(tmp_path / 'eis_20061130_123046.data.h5'), str(tmp_path / 'copy')) is None


def test_bytes_outside_ascii_in_the_index_are_replaced(tmp_path):
    with h5py.File(tmp_path / 'eis_20081219_020026.data.h5', 'w') as f:
        f['x'] = [1]
    with h5py.File(tmp_path / 'eis_20081219_020026.head.h5', 'w') as f:
        f['pointing/x_scale'] = [2.0]
        f['index/nraster'] = [30]
        f['index/slit_id'] = [b'2"      ']
        f['index/ll_acr'] = np.array([b'test_qs\xa7'], dtype='S8')
    path = thumbnails._readable_copy(str(tmp_path / 'eis_20081219_020026.data.h5'), str(tmp_path / 'copy'))
    with h5py.File(path, 'r') as f:
        assert f['index/ll_acr'][0] == b'test_qs?'
        assert f['pointing/x_scale'][0] == 2.0


def test_header_text_is_mended_without_the_step_fields(tmp_path):
    with h5py.File(tmp_path / 'eis_20081219_020026.data.h5', 'w') as f:
        f['x'] = [1]
    with h5py.File(tmp_path / 'eis_20081219_020026.head.h5', 'w') as f:
        f['index/ll_acr'] = np.array(b'test_qs\xa7', dtype='S8')
        f['wininfo/win00/line_id'] = np.array([b'Fe XII\xa7', b'Fe XIII'], dtype='S8')
    path = thumbnails._readable_copy(str(tmp_path / 'eis_20081219_020026.data.h5'), str(tmp_path / 'copy'))
    with h5py.File(path, 'r') as f:
        assert f['index/ll_acr'][()] == b'test_qs?'
        assert f['wininfo/win00/line_id'][:].tolist() == [b'Fe XII?', b'Fe XIII']


def test_leap_second_times_are_moved_into_the_previous_second(tmp_path):
    with h5py.File(tmp_path / 'eis_20120630_223116.data.h5', 'w') as f:
        f['x'] = [1]
    with h5py.File(tmp_path / 'eis_20120630_223116.head.h5', 'w') as f:
        f['times/date_obs'] = np.array([b'2012-06-30T23:59:59.465', b'2012-06-30T23:59:60.465',
                                        b'2012-07-01T00:00:00.465'], dtype='S23')
        f['index/date_end'] = np.array([b'2012-06-30T23:59:60'], dtype='S19')
    path = thumbnails._readable_copy(str(tmp_path / 'eis_20120630_223116.data.h5'), str(tmp_path / 'copy'))
    with h5py.File(path, 'r') as f:
        assert f['times/date_obs'][:].tolist() == [b'2012-06-30T23:59:59.465', b'2012-06-30T23:59:59.999',
                                                   b'2012-07-01T00:00:00.465']
        assert f['index/date_end'][0] == b'2012-06-30T23:59:59'


def test_leap_second_is_mended_only_in_times(tmp_path):
    with h5py.File(tmp_path / 'eis_20120630_223116.data.h5', 'w') as f:
        f['x'] = [1]
    with h5py.File(tmp_path / 'eis_20120630_223116.head.h5', 'w') as f:
        f['index/date_obs'] = np.array([b'2012-06-30 23:59:60.465'], dtype='S23')
        f['index/obstitle'] = np.array([b'Run T10:20:60 \xa7'], dtype='S15')
    path = thumbnails._readable_copy(str(tmp_path / 'eis_20120630_223116.data.h5'), str(tmp_path / 'copy'))
    with h5py.File(path, 'r') as f:
        assert f['index/date_obs'][0] == b'2012-06-30 23:59:59.999'
        assert f['index/obstitle'][0] == b'Run T10:20:60 ?'


def write_record(root, timestamp, record, suffix=''):
    path = _record_path(root, timestamp) + suffix
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as output:
        json.dump(record, output)
    return path


def test_only_level0_records_wait_for_level1(tmp_path):
    root = str(tmp_path)
    write_record(root, '20250326_040012', {'windows': [{'iwin': 0}], 'level': 0, 'level1': 'No complete HDF5 files'})
    write_record(root, '20250326_050012', {'windows': [], 'skipped': 'No complete HDF5 files for 20250326_050012, '
                                           'and the level 0 file is not for the 1" or 2" slit (SLIT_ID 40")'})
    write_record(root, '20250326_060012', {'windows': [{'iwin': 0}]})
    assert not _is_done(root, '20250326_040012')
    assert _is_done(root, '20250326_050012')
    assert _is_done(root, '20250326_060012')


def test_success_removes_an_old_error_record(tmp_path, monkeypatch):
    root = str(tmp_path / 'out')
    timestamp = '20130116_093720'
    error = write_record(root, timestamp, {'timestamp': timestamp, 'error': 'server down'}, '.error')
    monkeypatch.setattr(thumbnails, 'fetch_raster', lambda *args: 'eis_20130116_093720.data.h5')
    monkeypatch.setattr(thumbnails, 'make_thumbnails', lambda *args: {'timestamp': timestamp, 'windows': []})
    record = process_raster(timestamp, root, str(tmp_path))
    assert 'error' not in record and _is_done(root, timestamp)
    assert not os.path.exists(error)
    assert not [name for name in os.listdir(os.path.dirname(error)) if name.endswith('.part')]


def test_last_days_lists_each_day_up_to_today(tmp_path, monkeypatch):
    listed = []
    monkeypatch.setattr(thumbnails, 'list_rasters', lambda date, *args: listed.append(date) or [])
    thumbnails.main(['--last-days', '3', '--output', str(tmp_path)])
    today = datetime.datetime.now(datetime.timezone.utc).date()
    assert listed == [(today - datetime.timedelta(days=n)).isoformat() for n in range(3)]


def test_level0_thumbnails_are_kept_until_level1_arrives(tmp_path, monkeypatch):
    root = str(tmp_path / 'out')
    timestamp = '20130116_093720'
    stored = {'timestamp': timestamp, 'level': 0, 'level1': 'No complete HDF5 files',
              'windows': [{'iwin': 0, 'files': ['eis_l0_20130116_093720.fits_line_00_Fe_XII_195.120.int.gif']}]}
    write_record(root, timestamp, stored)

    def unavailable(*args):
        raise RasterUnavailable('No complete HDF5 files for 20130116_093720')

    def no_level0(*args):
        raise AssertionError('the level 0 file should not be read again')

    monkeypatch.setattr(thumbnails, 'fetch_raster', unavailable)
    monkeypatch.setattr(thumbnails, 'level0_header', no_level0)
    record = process_raster(timestamp, root, str(tmp_path))
    assert record['windows'] == stored['windows'] and record['level'] == 0


def test_remake_removes_thumbnails_no_longer_made(tmp_path, monkeypatch):
    root = str(tmp_path / 'out')
    timestamp = '20130116_093720'
    old = ['eis_l0_20130116_093720.fits_line_00_FE_XII_195.120.int.gif',
           'eis_l0_20130116_093720.fits_line_00_Fe_XII_195.120.int.gif']
    record_path = write_record(root, timestamp, {'timestamp': timestamp, 'level': 0, 'windows': [{'iwin': 0, 'files': old}]})
    folder = os.path.dirname(record_path)
    for name in old:
        open(os.path.join(folder, name), 'w').close()
    new = {'timestamp': timestamp, 'windows': [{'iwin': 0, 'files': [old[1], old[1].replace('.int.', '.vel.')]}]}
    monkeypatch.setattr(thumbnails, 'fetch_raster', lambda *args: 'eis_20130116_093720.data.h5')
    monkeypatch.setattr(thumbnails, 'make_thumbnails', lambda *args: new)
    process_raster(timestamp, root, str(tmp_path))
    assert not os.path.exists(os.path.join(folder, old[0]))
    assert os.path.exists(os.path.join(folder, old[1]))

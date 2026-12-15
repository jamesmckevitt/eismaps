"""Tests of reading level 0 files, on small files written here."""

import numpy as np
import pytest
from astropy.io import fits

from eismaps.level0 import CLOCK_WRAP, SATURATED, TICKS_PER_SECOND, read_level0


def write_level0(path, counts, durations, n_raster, n_exposures=1, step_x=-2.0, ticks=None, slit='2"', mirror=None,
                 exp_dur=None, xcen=100.0):
    """Write a one-window level 0 file. `counts` has shape (n_rows, n_y, n_wave)."""
    n_rows, n_y, n_wave = counts.shape
    primary = fits.PrimaryHDU()
    primary.header.update(NWIN=1, NRASTER=n_raster, NEXP=n_rows, NEXP_PRP=n_exposures, CDELT1=step_x, XCEN=xcen,
                          YCEN=-50.0, FOVX=abs(step_x) * n_raster, FOVY=float(n_y), SLIT_ID=slit)
    columns = [fits.Column(name='Fe XII 195.120', format=f'{n_y * n_wave}I', dim=f'({n_wave},{n_y})',
                           array=counts.astype(np.int16)),
               fits.Column(name='mhc_dur', format='J', array=np.asarray(durations, dtype=np.int32)),
               fits.Column(name='exp_dur', format='J', array=np.asarray(durations, dtype=np.int64) // 10_000
                           if exp_dur is None else np.asarray(exp_dur, dtype=np.int32)),
               fits.Column(name='TI_1', format='D', array=np.zeros(n_rows) if ticks is None else np.asarray(ticks)),
               fits.Column(name='FMIRR', format='I', array=np.repeat(np.arange(n_rows // n_exposures) * 4 + 1000, n_exposures)
                           if mirror is None else np.asarray(mirror))]
    table = fits.BinTableHDU.from_columns(columns)
    table.header.update(TWMIN1=194.8, TWMAX1=195.4, TDELT1='(0.022318068,1.00000,1.00000)')
    fits.HDUList([primary, table]).writeto(path)
    return str(path)


def test_scan_columns_run_east_to_west(tmp_path):
    # Rows are in time order from west to east, so the first row becomes the last column.
    counts = np.stack([np.full((3, 4), 100 * (row + 1)) for row in range(5)])
    raster = read_level0(write_level0(tmp_path / 'a.fits.gz', counts, [1_000_000] * 5, n_raster=5))
    rate = raster.windows[0].rate
    assert rate.shape == (3, 5, 4)
    assert rate[0, :, 0].tolist() == [500.0, 400.0, 300.0, 200.0, 100.0]
    assert raster.extent == (95.0, 105.0, -51.5, -48.5)
    assert raster.equal


def test_longest_exposure_and_missing_rows(tmp_path):
    # Two exposures per position, 1 s and 3 s; the second position's 3 s exposure is missing.
    counts = np.full((6, 3, 4), 300)
    counts[0::2] = 100
    counts[3] = 0
    durations = [1_000_000, 3_000_000, 1_000_000, 0, 1_000_000, 3_000_000]
    rate = read_level0(write_level0(tmp_path / 'b.fits.gz', counts, durations, n_raster=3, n_exposures=2)).windows[0].rate
    assert rate[0, :, 0].tolist()[0] == 100.0 and rate[0, :, 0].tolist()[2] == 100.0
    assert np.isnan(rate[:, 1]).all()


def test_zero_and_saturated_counts_are_missing(tmp_path):
    counts = np.full((2, 3, 4), 500)
    counts[0, 1, 2] = 0
    counts[1, 2, 3] = SATURATED
    rate = read_level0(write_level0(tmp_path / 'c.fits.gz', counts, [2_000_000] * 2, n_raster=2)).windows[0].rate
    assert np.isnan(rate).sum() == 2
    assert np.nanmax(rate) == 250.0


def test_sit_and_stare_has_time_along_x(tmp_path):
    # The clock wraps between the second and third exposures.
    ticks = [CLOCK_WRAP - TICKS_PER_SECOND * 60, 0.0, TICKS_PER_SECOND * 60]
    counts = np.full((3, 3, 4), 500)
    raster = read_level0(write_level0(tmp_path / 'd.fits.gz', counts, [1_000_000] * 3, n_raster=1, ticks=ticks))
    assert raster.labels[0] == 'Time since first exposure (minutes)'
    assert raster.extent[:2] == pytest.approx((-0.5, 2.5))
    assert not raster.equal


def test_one_exposure_is_a_strip_as_wide_as_the_slit(tmp_path):
    counts = np.full((1, 3, 4), 500)
    raster = read_level0(write_level0(tmp_path / 'e.fits.gz', counts, [1_000_000], n_raster=1, slit='1"'))
    assert raster.extent[:2] == (99.5, 100.5)
    assert raster.equal


def test_rows_must_match_the_exposures(tmp_path):
    path = write_level0(tmp_path / 'f.fits', np.full((4, 3, 4), 500), [1_000_000] * 4, n_raster=4)
    fits.setval(path, 'NEXP', value=6)
    with pytest.raises(ValueError):
        read_level0(path)


def test_scan_order_comes_from_the_mirror_not_cdelt1(tmp_path):
    # Early files give a positive CDELT1 for scans that still step west to east.
    counts = np.stack([np.full((3, 4), 100 * (row + 1)) for row in range(3)])
    raster = read_level0(write_level0(tmp_path / 'g.fits.gz', counts, [1_000_000] * 3, n_raster=3, step_x=1.0))
    assert raster.windows[0].rate[0, :, 0].tolist() == [300.0, 200.0, 100.0]
    # A scan with the mirror stepping the other way is kept in time order.
    raster = read_level0(write_level0(tmp_path / 'h.fits.gz', counts, [1_000_000] * 3, n_raster=3, mirror=[1008, 1004, 1000]))
    assert raster.windows[0].rate[0, :, 0].tolist() == [100.0, 200.0, 300.0]


def test_exp_dur_is_used_where_mhc_dur_is_missing(tmp_path):
    # Some files give MHC_DUR -1; EXP_DUR 200 is 2 s in units of 10 ms.
    counts = np.full((2, 3, 4), 500)
    raster = read_level0(write_level0(tmp_path / 'i.fits.gz', counts, [-1, -1], n_raster=2, exp_dur=[200, 200]))
    assert np.allclose(raster.windows[0].rate, 250.0)


def test_scan_stopped_part_way_through_its_first_position(tmp_path):
    # Six of the eight exposures of the first position were taken.
    counts = np.stack([np.full((3, 4), 100 * (row + 1)) for row in range(6)])
    durations = [1_000_000 * (row + 1) for row in range(6)]
    raster = read_level0(write_level0(tmp_path / 'e.fits.gz', counts, durations, n_raster=5, n_exposures=8,
                                      mirror=[1000] * 6))
    rate = raster.windows[0].rate
    assert rate.shape == (3, 1, 4)
    assert rate[0, 0, 0] == 100.0
    assert raster.labels == ('Raster position (pixels)', 'Solar-Y (arcsec)')
    assert raster.extent == (-0.5, 0.5, -51.5, -48.5) and not raster.equal


def test_positions_a_stopped_scan_did_not_reach_are_blank(tmp_path):
    # Three of five positions, stepping west to east, so the blank ones come first.
    counts = np.stack([np.full((3, 4), 100 * (row + 1)) for row in range(3)])
    raster = read_level0(write_level0(tmp_path / 'f.fits.gz', counts, [1_000_000] * 3, n_raster=5,
                                      mirror=[1000, 1004, 1008]))
    rate = raster.windows[0].rate
    assert rate.shape == (3, 5, 4)
    assert np.isnan(rate[0, :2, 0]).all() and rate[0, 2:, 0].tolist() == [300.0, 200.0, 100.0]
    assert raster.extent == (95.0, 105.0, -51.5, -48.5) and raster.equal


def test_sit_and_stare_stopped_part_way_leaves_out_the_last_position(tmp_path):
    counts = np.full((5, 3, 4), 300)
    durations = [1_000_000, 3_000_000] * 2 + [1_000_000]
    ticks = TICKS_PER_SECOND * 60 * np.arange(5)
    raster = read_level0(write_level0(tmp_path / 'g.fits.gz', counts, durations, n_raster=1, n_exposures=2,
                                      ticks=ticks, mirror=[1000] * 5))
    assert raster.windows[0].rate.shape == (3, 2, 4)
    assert raster.labels[0] == 'Time since first exposure (minutes)'
    assert raster.extent[:2] == pytest.approx((-1.0, 3.0))


def test_unreadable_or_impossible_pointing_gives_pixel_axes(tmp_path):
    counts = np.full((2, 3, 4), 500)
    for name, xcen in (('h', 'junk'), ('i', -9891.95)):
        raster = read_level0(write_level0(tmp_path / f'{name}.fits.gz', counts, [1_000_000] * 2, n_raster=2, xcen=xcen))
        assert raster.labels == ('Raster position (pixels)', 'Slit position (pixels)')
        assert raster.extent == (-0.5, 1.5, -0.5, 2.5) and not raster.equal


def test_scan_stopped_inside_its_second_position_keeps_its_direction(tmp_path):
    # The longest exposure, the third, was not taken at the second position.
    counts = np.stack([np.full((3, 4), 300 * (row + 1)) for row in range(4)])
    durations = [1_000_000, 2_000_000, 3_000_000, 1_000_000]
    raster = read_level0(write_level0(tmp_path / 'j.fits.gz', counts, durations, n_raster=2, n_exposures=3,
                                      mirror=[1000, 1000, 1000, 1004]))
    rate = raster.windows[0].rate
    assert rate.shape == (3, 2, 4)
    assert np.isnan(rate[0, 0, 0]) and rate[0, 1, 0] == 300.0
    assert raster.extent == (98.0, 102.0, -51.5, -48.5) and raster.equal


def test_more_positions_than_the_raster_get_pixel_axes(tmp_path):
    raster = read_level0(write_level0(tmp_path / 'k.fits.gz', np.full((6, 3, 4), 500), [1_000_000] * 6, n_raster=2))
    assert raster.windows[0].rate.shape == (3, 6, 4)
    assert raster.labels[0] == 'Raster position (pixels)' and not raster.equal

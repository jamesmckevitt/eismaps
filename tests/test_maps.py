"""Tests of raster maps from fit results."""

import types

import numpy as np
import sunpy.map

from eismaps import maps


def test_in_memory_fit_is_named_after_its_main_component():
    fit_res = types.SimpleNamespace(
        meta={'date_obs': np.array(['2013-01-16T09:37:20.000', '2013-01-16T09:38:20.000'])},
        fit={'line_ids': np.array(['Fe XII 195.119', 'Fe XII 195.179']), 'main_component': 1})
    assert maps._default_fit_filename(fit_res) == 'eis_20130116_093720.fe_12_195_179.fit.h5'


def test_chi2_map_does_not_share_the_fit_array():
    chi2 = np.ones((3, 4))
    fit_res = types.SimpleNamespace(
        fit={'chi2': chi2, 'main_component': 0},
        get_map=lambda component, measurement: sunpy.map.Map(np.ones((3, 4)), {'cdelt1': 1.0, 'cdelt2': 1.0}))
    chi2_map = maps.get_chi2_map(fit_res)
    chi2_map.data[0, 0] = np.nan
    assert np.isfinite(chi2).all()

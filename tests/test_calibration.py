"""Tests of intensity calibration of maps."""

import numpy as np
import pytest
import sunpy.map

from eismaps.calibration import apply_calibration

HEADER = {'cdelt1': 1.0, 'cdelt2': 1.0, 'cunit1': 'arcsec', 'cunit2': 'arcsec', 'ctype1': 'HPLN-TAN',
          'ctype2': 'HPLT-TAN', 'date-obs': '2013-01-16T09:37:20'}


def map_of(measurement):
    return sunpy.map.Map(np.ones((2, 2)), {**HEADER, 'measrmnt': measurement})


def test_intensity_maps_are_calibrated():
    calibrated = apply_calibration({'int': map_of('intensity'), 'int_err': map_of('intensity uncertainty')},
                                   method='ground')
    assert calibrated['int'].meta['measrmnt'] == 'Intensity (Ground)'
    assert calibrated['int_err'].meta['measrmnt'] == 'Intensity uncertainty (Ground)'


def test_velocity_maps_are_not_calibrated():
    with pytest.raises(ValueError, match='Only intensity maps'):
        apply_calibration({'int': map_of('intensity'), 'vel': map_of('velocity')}, method='ground')

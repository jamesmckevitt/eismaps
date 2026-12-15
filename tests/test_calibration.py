"""Tests of intensity calibration of maps."""

import numpy as np
import pytest
import sunpy.map

from eismaps.calibration import apply_calibration


def map_of(measurement):
    return sunpy.map.Map(np.ones((2, 2)), {'cdelt1': 1.0, 'cdelt2': 1.0, 'measrmnt': measurement})


def test_intensity_maps_are_calibrated():
    calibrated = apply_calibration({'int': map_of('intensity'), 'int_err': map_of('intensity uncertainty')},
                                   method='ground')
    assert calibrated['int'].meta['measrmnt'] == 'Intensity (Ground)'
    assert calibrated['int_err'].meta['measrmnt'] == 'Intensity uncertainty (Ground)'


def test_velocity_maps_are_not_calibrated():
    with pytest.raises(ValueError, match='Only intensity maps'):
        apply_calibration({'int': map_of('intensity'), 'vel': map_of('velocity')}, method='ground')

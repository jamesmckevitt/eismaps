"""Tests of full-disk mosaics."""

import numpy as np
import pytest

from eismaps import full_disk


def test_overlap_names_are_checked(tmp_path):
    with pytest.raises(ValueError, match='overlap'):
        full_disk.make_helioprojective_map([str(tmp_path / 'map.fits')], 'Max')
    assert np.isnan(full_disk._check_overlap('nan'))
    assert full_disk._check_overlap(-999.0) == -999.0


def test_unreadable_reference_map_gives_none_for_each_result(tmp_path):
    missing = str(tmp_path / 'missing.fits')
    assert full_disk.make_helioprojective_map([missing], 'max') == (None, None)
    result = full_disk.make_helioprojective_map([missing], 'max', uncertainty=[missing])
    assert result == (None, None, None)

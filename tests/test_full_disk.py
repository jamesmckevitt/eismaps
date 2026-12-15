"""Tests of full-disk mosaics."""

from eismaps import full_disk


def test_unreadable_reference_map_gives_none_for_each_result(tmp_path):
    missing = str(tmp_path / 'missing.fits')
    assert full_disk.make_helioprojective_map([missing], 'max') == (None, None)
    result = full_disk.make_helioprojective_map([missing], 'max', uncertainty=[missing])
    assert result == (None, None, None)

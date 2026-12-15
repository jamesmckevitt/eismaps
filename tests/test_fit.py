"""Tests of batch fitting with saved fit files."""

import importlib
import types

import eispac

# The package exports a function named fit, which hides the module.
fit_module = importlib.import_module('eismaps.fit')


def setup_one_window(tmp_path, monkeypatch, fitted):
    data_file = tmp_path / 'eis_20130116_093720.data.h5'
    monkeypatch.setattr(eispac, 'read_wininfo', lambda file: [{'line_id': 'Fe XII 195.120'}])
    monkeypatch.setattr(eispac.core, 'match_templates', lambda file: [['fe_12_195_119.1c.template.h5']])
    monkeypatch.setattr(fit_module, '_template_line_ids', lambda path: ['fe_12_195_119'])
    monkeypatch.setattr(eispac.core, 'read_fit', lambda path: types.SimpleNamespace(fit={}, path=path))

    def fit_specific_line(file, iwin, template, **kwargs):
        fitted.append(kwargs)
        return types.SimpleNamespace(fit={})
    monkeypatch.setattr(fit_module, 'fit_specific_line', fit_specific_line)
    return str(data_file)


def test_saved_fit_beside_the_data_is_loaded(tmp_path, monkeypatch):
    fitted = []
    data_file = setup_one_window(tmp_path, monkeypatch, fitted)
    (tmp_path / 'eis_20130116_093720.fe_12_195_119.fit.h5').touch()
    results = fit_module.fit([data_file], save=True)
    assert fitted == []
    assert len(results) == 1 and results[0].path.endswith('.fe_12_195_119.fit.h5')


def test_saved_fit_is_fitted_again_without_skip_done(tmp_path, monkeypatch):
    fitted = []
    data_file = setup_one_window(tmp_path, monkeypatch, fitted)
    (tmp_path / 'eis_20130116_093720.fe_12_195_119.fit.h5').touch()
    results = fit_module.fit([data_file], output_dir=str(tmp_path), skip_done=False)
    assert len(fitted) == 1 and fitted[0]['skip_done'] is False
    assert len(results) == 1

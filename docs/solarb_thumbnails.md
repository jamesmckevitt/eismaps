# SolarB thumbnails

eismaps makes the quicklook thumbnails of the [MSSL SolarB archive](https://solarb.mssl.ucl.ac.uk/SolarB/). This page describes what the thumbnails show and how to make them, first for a few rasters and then every day on the archive server.

## What the thumbnails show

Each raster gets one GIF per spectral window and quantity, in the archive's layout:

```text
YYYY/MM/DD/eis_l0_<time>.fits/eis_l0_<time>.fits_line_NN_<title>.<int|vel|wid>.gif
```

- `int` is the window summed over wavelength, calibrated with Del Zanna (2025) by default.
- `vel` and `wid` are the Doppler velocity and width from a Gaussian fit of the line named in the window title. Velocities are relative to the median of each raster column.

In a narrow window whose named ion has no template, the peak at the title's wavelength is fitted, and in a narrow window named after no ion, the strongest line. Full-CCD windows get a detector image and spectrum in photons/s instead.

Rasters with no complete level 1 file get `int` thumbnails from their level 0 file. These show the counts per second above the median of each spectrum, without calibration. The 40 and 266 arcsec slot observations and engineering observations are skipped.

The fits use `eismaps.batched_fit.fit_cube`, which fits all the spectra of a window at once. It takes an EISPAC template and its parinfo, and returns an EISPAC fit result.

## Making thumbnails

To make the thumbnails of one raster from Python:

```python
from eismaps import make_thumbnails

record = make_thumbnails('eis_20130116_093720.data.h5', 'thumbnails')
```

The returned record says what was done for each window. From the command line you can give rasters by time, whole days or files. To make the thumbnails of every raster of a day:

```bash
eismaps-solarb-thumbnails --date 2013-01-16 --output thumbnails --processes 8
```

Files are downloaded from the MSSL mirror, or from NRL, and deleted afterwards. A JSON file beside each raster's thumbnails records what was done, and rasters already done are skipped unless `--overwrite` is given.

These options are also keywords of `make_thumbnails()`, with underscores:

- `--min-peak-snr`: smallest fitted peak, in units of its error, for a velocity or width to be shown (default 3).
- `--min-good-fraction`: fraction of good points a pixel needs for its summed intensity (default 0.5).
- `--nonpositive`: `darkest` (default) or `grey`, the colour of summed intensities at or below zero.

## Making the thumbnails every day

The rest of this page is for the people who run the archive. It explains how to set up eismaps on the archive server and run it every day, so that new EIS rasters get their thumbnails.

### Installing

We recommend a virtual environment of its own, so that updates to other software on the server do not change the thumbnails. To create one and install eismaps into it:

```bash
python3 -m venv /path/to/thumbnails-venv
/path/to/thumbnails-venv/bin/python -m pip install git+https://github.com/jamesmckevitt/eismaps.git eispac==0.99.4
```

The archive's thumbnails were made with EISPAC 0.99.4, so install that version to get the same results. This gives you the command `eismaps-solarb-thumbnails` in `/path/to/thumbnails-venv/bin`.

### Making the thumbnails of recent days

To make the thumbnails of every raster from the last 60 days:

```bash
/path/to/thumbnails-venv/bin/eismaps-solarb-thumbnails --last-days 60 \
    --output /path/to/eis_gifs \
    --level1-dir /path/to/hdf5 \
    --level0-dir /path/to/level0 \
    --work /path/to/scratch \
    --processes 8
```

- `--output` is the top of the thumbnail tree, the directory that holds the `YYYY/MM/DD` folders.
- `--level1-dir` is the local copy of the level 1 HDF5 files, laid out as `YYYY/MM/DD/eis_<time>.data.h5` with the `.head.h5` file beside it. Files there are read in place, and nothing is written to that directory.
- `--level0-dir` is the local copy of the level 0 files, laid out as `YYYY/MM/DD/eis_l0_<time>.fits.gz`. Leave it out if there is no local copy, and the files are read from RAL instead.
- `--work` is a directory for downloads. A file missing from the local copies, or one that cannot be opened, is downloaded there from NRL or RAL. Each raster's downloads are deleted as soon as the raster is done, so the directory holds at most one raster for each process. Small copies of the header files are written to the system temporary directory and removed in the same way.

The rasters of each day are found in the local copies and at NRL. A raster that is at NRL but not yet in the local copy is downloaded, so it is not missed. If NRL cannot be listed, the run warns you and goes on with the local copy, and the rest are found on a later run.

We use the last 60 days because NRL makes the level 1 files some days or weeks after the observations. Rasters that are already done are skipped, so a daily run spends most of its time listing days and finishes quickly. You can add older days with `--date YYYY-MM-DD`, given once for each day.

### What is made again

Next to each raster's thumbnails is a JSON file that records what was done, for example `eis_l0_20130116_093720.fits.json`. The command uses these files to decide what to do, so keep them. If they are deleted, every raster in the chosen days is made again.

- A raster made without errors is not made again.
- A raster that failed, for example because a server did not answer, is tried again on the next run. Its failure is recorded in a file ending in `.json.error`, which is removed once the raster is made.
- A raster with no level 1 file yet gets an intensity thumbnail from its level 0 file. Each run looks for its level 1 file again, and makes its full thumbnails once the file arrives. Any level 0 thumbnail that is not made again is then removed.
- Slot and engineering observations with no level 1 file are skipped, and are not tried again.

When NRL reprocesses level 1 files that already have thumbnails, run the affected days with `--date` and `--overwrite` to make them again.

Each GIF and JSON file is written under a temporary name ending in `.part` and then renamed. This means the website never shows a file that is only partly written.

### Running it from cron

You can run the command every night with cron. To do this, add a line like this one with `crontab -e`:

```text
17 3 * * * flock -n /path/to/thumbnails.lock /path/to/thumbnails-venv/bin/eismaps-solarb-thumbnails --last-days 60 --output /path/to/eis_gifs --level1-dir /path/to/hdf5 --level0-dir /path/to/level0 --work /path/to/scratch --processes 8 >> /path/to/thumbnails.log 2>&1
```

This runs at 03:17 each night. `flock -n` skips a run if the one before it has not finished, so two runs never work on the same files at once.

The log has one line for each raster that was made, with its time, the seconds it took, and either the number of windows that failed or the reason it failed or was skipped. If a server could not list a day, the run ends with a line starting `No listing for` and exits with status 1. That day is tried again on the next run. A raster that fails does not change the exit status, so look for `error` in the log to find failed rasters.

### Time and space

With 8 processes a day of rasters takes about 5 minutes, and its thumbnails take about 100 MB. A run that finds nothing new is mostly spent listing the days at NRL, which takes a few seconds for each day.

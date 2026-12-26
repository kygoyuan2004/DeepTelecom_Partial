# Third-party notices

## Weather reference data

The weather calculations implement [ITU-R P.676-13](https://www.itu.int/rec/R-REC-P.676-13-202208-I/en),
[P.838-3](https://www.itu.int/rec/R-REC-P.838-3-200503-I/en) and
[P.840-9](https://www.itu.int/rec/R-REC-P.840-9-202308-I/en). Spectral parameters
and numerical validation examples are derived from ITU publications.
The [validation index](src/weather/references/validation/sources.json) records
sources and checksums. ITU retains rights to its publications.

## Generator dependencies

The `generator/` source code written for DeepTelecom is distributed under the repository's [Apache License 2.0](../LICENSE). No third-party Python source, binary package, mesh, generated dataset, or scene asset is copied into this directory.

Running the generator installs or imports third-party projects, including:

- [Sionna](https://github.com/NVlabs/sionna) and [Sionna RT](https://nvlabs.github.io/sionna/rt/), including the built-in Étoile scene;
- [TensorFlow](https://github.com/tensorflow/tensorflow);
- [Mitsuba 3](https://github.com/mitsuba-renderer/mitsuba3) and [Dr.Jit](https://github.com/mitsuba-renderer/drjit), normally installed as transitive Sionna RT dependencies;
- [NumPy](https://github.com/numpy/numpy), [SciPy](https://github.com/scipy/scipy), [Matplotlib](https://github.com/matplotlib/matplotlib), and [Pillow](https://github.com/python-pillow/Pillow).

Those projects and their assets are governed by their respective licenses and notices, not by the DeepTelecom license. Before redistribution, inspect the license metadata of the exact installed versions and retain all notices required by the upstream projects. The pinned package versions in `requirements.txt` describe the tested environment; they do not alter upstream license terms.


# Stratomica documentation source

Sphinx sources for the Stratomica user and API documentation, published at
https://stratomica.readthedocs.io.

## Build

The API pages import the `stratomica` packages, so the environment that builds
the docs needs the library and the Sphinx dependencies. From the repository
root:

```bash
python -m pip install . -r docs/requirements.txt
sphinx-build -b html docs docs/_build/html
```

Open `docs/_build/html/index.html` in a browser.

## Layout

- `index.md`, `installation.md`, `quickstart.md`, `algorithms.md`: user guide.
- `api/`: API reference pages (autodoc).

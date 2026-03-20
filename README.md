# cv_compare

![PyPI version](https://img.shields.io/pypi/v/cv_compare.svg)

Tool to quickly compare the performance of a set of baseline ML methodologies. 

* [GitHub](https://github.com/hprich80/cv_compare/) | [PyPI](https://pypi.org/project/cv_compare/) | [Documentation](https://hprich80.github.io/cv_compare/)
* Created by [Harry Hesketh-Prichard](https://audrey.feldroy.com/) | GitHub [@hprich80](https://github.com/hprich80) | PyPI [@hprich80](https://pypi.org/user/hprich80/)
* MIT License

## Features

* TODO

## Documentation

Documentation is built with [Zensical](https://zensical.org/) and deployed to GitHub Pages.

* **Live site:** https://hprich80.github.io/cv_compare/
* **Preview locally:** `just docs-serve` (serves at http://localhost:8000)
* **Build:** `just docs-build`

API documentation is auto-generated from docstrings using [mkdocstrings](https://mkdocstrings.github.io/).

Docs deploy automatically on push to `main` via GitHub Actions. To enable this, go to your repo's Settings > Pages and set the source to **GitHub Actions**.

## Development

To set up for local development:

```bash
# Clone your fork
git clone git@github.com:your_username/cv_compare.git
cd cv_compare

# Install in editable mode with live updates
uv tool install --editable .
```

This installs the CLI globally but with live updates - any changes you make to the source code are immediately available when you run `cv_compare`.

Run tests:

```bash
uv run pytest
```

Run quality checks (format, lint, type check, test):

```bash
just qa
```

## Author

cv_compare was created in 2026 by Harry Hesketh-Prichard.

Built with [Cookiecutter](https://github.com/cookiecutter/cookiecutter) and the [audreyfeldroy/cookiecutter-pypackage](https://github.com/audreyfeldroy/cookiecutter-pypackage) project template.

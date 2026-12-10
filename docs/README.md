# BOBE Documentation

This directory contains the ReadTheDocs-style documentation for BOBE.

## Quick Start

To build the documentation locally:

```bash
# Install documentation dependencies
pip install -e ".[docs]"

# Build documentation
cd docs
make html

# View documentation
open build/html/index.html
```

## Documentation Structure

- **source/**: Source files for documentation
  - **index.rst**: Main documentation page
  - **installation.rst**: Installation guide
  - **examples/**: Quick start, Himmelblau tutorial, and cosmology example
  - **user guide/**: In-depth guides (GPs, initialization, acquisition, convergence, advanced usage)
  - **api/**: API documentation
  - **conf.py**: Sphinx configuration

- **build/**: Generated documentation (git-ignored)
- **../.readthedocs.yaml**: ReadTheDocs configuration (at repository root)
- **../pyproject.toml**: Documentation dependencies under `[project.optional-dependencies] docs`

## Features

- **ReadTheDocs Theme**: Professional, responsive theme
- **API Documentation**: Automatically generated from docstrings
- **Cross-references**: Automatic linking between modules
- **Math Support**: LaTeX rendering with MathJax
- **Code Highlighting**: Syntax highlighting for code blocks
- **Search**: Full-text search capability
- **Multiple Formats**: HTML, PDF, ePub support

## Writing Documentation

### RST Format

Most documentation uses reStructuredText (RST):

```rst
Section Title
=============

Subsection
----------

**Bold text** and *italic text*.

.. code-block:: python

   # Code example
   import BOBE
   
.. note::
   
   This is a note block.
```

### Markdown Support

Markdown is also supported via MyST parser:

```markdown
# Section Title

## Subsection

**Bold text** and *italic text*.

```python
# Code example
import BOBE
```

```{note}
This is a note block.
```

### Docstrings

Use NumPy-style docstrings:

```python
def my_function(param1, param2=None):
    """
    Brief description.
    
    Parameters
    ----------
    param1 : type
        Description of param1.
    param2 : type, optional
        Description of param2.
        
    Returns
    -------
    type
        Description of return value.
    """
```

## Building Options

```bash
# Clean build
make clean html

# Build and serve locally
make html && python -m http.server 8000 -d build/html

# Check for broken links
make linkcheck

# Build PDF (requires LaTeX)
make latexpdf
```

## ReadTheDocs Integration

The documentation is configured for ReadTheDocs with:

- **../.readthedocs.yaml**: Main configuration (installs `.[docs]`)
- **../pyproject.toml**: Package and documentation dependencies

## GitHub Actions

Automatic documentation building is set up via `.github/workflows/docs.yml`:

- Builds HTML documentation on pushes and pull requests to `main`/`master`
- Uploads the built HTML output as a workflow artifact

## Configuration

Key configuration in `source/conf.py`:

- **Theme**: `sphinx_rtd_theme`
- **Extensions**: autodoc, autosummary, napoleon, intersphinx, mathjax, sphinx_autodoc_typehints, etc.
- **Cross-references**: Links to Python, NumPy, SciPy, and JAX docs
- **Custom CSS**: Enhanced styling in `source/_static/custom.css`

## Contributing

When adding new modules or features:

1. Add docstrings following NumPy style
2. Update relevant RST files in `source/api/`
3. Add or update examples in `source/examples/`
4. Update guides in `source/user guide/` if needed
5. Build locally to test: `make html`

## Troubleshooting

Common issues:

- **Import errors**: Ensure package is installed: `pip install -e .`
- **Missing dependencies**: Install docs deps: `pip install -e ".[docs]"`
- **Build warnings**: Check docstring formatting and cross-references
- **Theme issues**: Clear build cache: `make clean html`

For more help, see the [Sphinx documentation](https://www.sphinx-doc.org/).

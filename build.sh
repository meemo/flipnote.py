#!/bin/bash
# Builds and uploads the source distribution. Platform wheels are built by
# the "wheels" GitHub workflow (cibuildwheel) and can be downloaded from there
# into dist/ before running this, so they are uploaded together.
set -e

VENV_DIR=".venv"

# The sdist must carry the libugomemo sources or nobody gets C acceleration
if [ ! -f lib/libugomemo/Makefile ]; then
    echo "lib/libugomemo is empty: run 'git submodule update --init' first" >&2
    exit 1
fi

# Release only what is committed: the sdist is built from the working tree
if [ -n "$(git status --porcelain --untracked-files=no)" ] ||
   [ -n "$(git -C lib/libugomemo status --porcelain --untracked-files=no)" ]; then
    echo "Uncommitted changes in this repository or in lib/libugomemo: commit them first" >&2
    exit 1
fi

# A compiled library left in the package directory must never be shipped
if ls src/flipnote/*ugomemo.* >/dev/null 2>&1; then
    echo "Remove the compiled library from src/flipnote/ first:" >&2
    ls src/flipnote/*ugomemo.* >&2
    exit 1
fi

# Create venv if it doesn't exist
if [ ! -d "$VENV_DIR" ]; then
    echo "Creating virtual environment..."
    python3 -m venv "$VENV_DIR"
fi

# Activate venv
source "$VENV_DIR/bin/activate"

# Install build tools
pip install -U build twine

python3 -m build --sdist

# Check the archive before anything is uploaded
if tar tzf dist/flipnote-*.tar.gz | grep -E '\.(so|dylib|dll|o)$'; then
    echo "The sdist contains compiled files (listed above), refusing to upload" >&2
    exit 1
fi
python3 -m twine check dist/*

# Upload package to PyPi.org
python3 -m twine upload --repository pypi dist/*

# Move uploaded package files to the archive folder
mkdir -p dist_archive
mv dist/* dist_archive/

echo "Done."

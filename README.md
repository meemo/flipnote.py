# flipnote.py

Python library for parsing Nintendo Flipnote Studio animations.

Supports PPM (Flipnote Studio, DSi) and KWZ (Flipnote Studio 3D) formats.

Accelerated by [libugomemo](https://github.com/meemo/libugomemo) when build dependencies are available, otherwise falls back to pure Python+numpy.

## Installation

```sh
pip install flipnote
```

Decoding is done by [libugomemo](https://github.com/meemo/libugomemo), a C library bundled with the package, which decodes much faster than the pure Python decoders (around 50x for KWZ frames). Where a prebuilt wheel exists for your platform it is already inside the wheel. Otherwise pip compiles it during the install, which only needs a C compiler (no other libraries or headers). If that fails, the install still succeeds and everything works in pure Python, just slower.

To check which one you got:

```sh
python -c "import flipnote; print(flipnote.NATIVE_AVAILABLE, flipnote.NATIVE_UNAVAILABLE_REASON)"
```

If libugomemo is loaded but rejects a particular file, a `flipnote.NativeFallbackWarning` is emitted and that file is decoded in pure Python.

Environment variables:

| Variable | Effect |
|---|---|
| `FLIPNOTE_NO_NATIVE=1` | never load libugomemo (pure Python) |
| `FLIPNOTE_LIBUGOMEMO=/path/to/libugomemo.so` | load this library instead of the bundled one |
| `FLIPNOTE_REQUIRE_NATIVE=1` | at install time: fail instead of falling back when libugomemo cannot be compiled |

pip caches the wheel it builds. If an install fell back to pure Python and you have since installed a compiler, reinstall with `pip install --no-cache-dir --force-reinstall flipnote`.

### Working from a git checkout

```sh
git clone --recursive https://github.com/meemo/flipnote.py
cd flipnote.py
pip install -e ".[test]"
make -C lib/libugomemo shared    # editable installs load the library from here
pytest
```

## Usage

```python
from flipnote.ppm import Parser as PPM
from flipnote.kwz import Parser as KWZ

# Parse a PPM file (gzip-compressed files are handled too)
with PPM.open("animation.ppm") as ppm:
    print(f"{ppm.frame_count} frames by {ppm.current_author_name}")

    # Decode a frame to RGB numpy array (192, 256, 3)
    frame = ppm.decode_frame(0)

    # Decode an audio track to int16 numpy array
    audio = ppm.decode_audio_track(0)  # 0=BGM, 1-3=SE

    # Was the file signed by the app?
    print(ppm.signature_valid)

# Parse a KWZ file
with KWZ.open("animation.kwz") as kwz:
    print(f"{kwz.frame_count} frames by {kwz.current_author_name}")

    # Decode a frame to RGB numpy array (240, 320, 3)
    frame = kwz.decode_frame(0)

    # Decode audio (variable-width ADPCM)
    audio = kwz.decode_audio_track(0)
```

Parsers also load from memory, with the same C acceleration: `PPM().load(data)` and `KWZ(data)` take `bytes` or a binary file object.

Malformed or truncated files raise `flipnote.FlipnoteFormatError` (a `ValueError`). A parser is not thread safe; use one per thread.

Timestamps count seconds from 2000-01-01 00:00:00 on the console's own clock. The files store no time zone, so `ppm.timestamp` (labelled UTC) and the KWZ timestamps are really the console's local time.

## Schema utilities

```python
from flipnote.schema import verifyPPMFSID, convertKWZFSIDToPPM

verifyPPMFSID("59A643D0A30FD688")  # True
convertKWZFSIDToPPM("00A45FDC21928E8CC700")  # "C78C8E9221DC5FA4"
```

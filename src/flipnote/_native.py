"""
Optional ctypes wrapper for the libugomemo C library.

If the shared library can be loaded, NATIVE_AVAILABLE is True and frames and
audio are decoded in C. Otherwise everything falls back to pure Python.

NATIVE_LIBRARY_PATH is the path of the loaded library (or None),
NATIVE_LIBRARY_VERSION its version string, and NATIVE_UNAVAILABLE_REASON
says why it was not loaded.
"""

import ctypes
import os
import sys

NATIVE_AVAILABLE = False
NATIVE_LIBRARY_PATH = None
NATIVE_LIBRARY_VERSION = None
NATIVE_UNAVAILABLE_REASON = None
_lib = None

# First libugomemo release with the memory-safety fixes and the API used here
# (ugomemo_version, *_open_mem). Older builds are not used.
_MIN_VERSION = (0, 0, 3)


class NativeFallbackWarning(RuntimeWarning):
    """libugomemo is loaded but could not be used for a file; pure Python is used instead."""


def _library_name():
    if sys.platform == "darwin":
        return "libugomemo.dylib"
    if sys.platform == "win32":
        return "ugomemo.dll"
    return "libugomemo.so"


def _candidates():
    """Places to look for the library, most specific first."""
    name = _library_name()

    # 1. Explicit override
    override = os.environ.get("FLIPNOTE_LIBUGOMEMO")
    if override:
        return [override]

    paths = []

    # 2. Bundled inside the installed package (built at install time or shipped in a wheel)
    pkg_dir = os.path.dirname(os.path.abspath(__file__))
    paths.append(os.path.join(pkg_dir, name))

    # 3. Source checkout: the submodule's own build output. Only considered
    #    when this really is a checkout, so an installed package never picks
    #    up a library from an unrelated directory.
    repo_dir = os.path.dirname(os.path.dirname(pkg_dir))
    submodule = os.path.join(repo_dir, "lib", "libugomemo")
    if os.path.isfile(os.path.join(submodule, "Makefile")):
        paths.append(os.path.join(submodule, "build", "shared", name))

    return paths


def _build_error():
    """Why the install-time build of libugomemo failed, if it did."""
    try:
        from flipnote import _build_info
        return getattr(_build_info, "NATIVE_BUILD_ERROR", None)
    except Exception:
        return None


def _parse_version(text):
    try:
        return tuple(int(p) for p in text.split(".")[:3])
    except ValueError:
        return None


def _init():
    global NATIVE_AVAILABLE, NATIVE_LIBRARY_PATH, NATIVE_LIBRARY_VERSION
    global NATIVE_UNAVAILABLE_REASON, _lib

    if os.environ.get("FLIPNOTE_NO_NATIVE"):
        NATIVE_UNAVAILABLE_REASON = "disabled by FLIPNOTE_NO_NATIVE"
        return

    path = next((p for p in _candidates() if os.path.isfile(p)), None)
    if path is None:
        reason = "libugomemo shared library not found"
        build_error = _build_error()
        if build_error:
            reason += " (it failed to build at install time: %s)" % build_error
        NATIVE_UNAVAILABLE_REASON = reason
        return

    try:
        lib = ctypes.CDLL(path)
    except OSError as e:
        NATIVE_UNAVAILABLE_REASON = "failed to load %s: %s" % (path, e)
        return

    try:
        lib.ugomemo_version.restype = ctypes.c_char_p
        lib.ugomemo_version.argtypes = []
        version_text = lib.ugomemo_version().decode("ascii", "replace")
        required = (lib.ugomemo_free, lib.ppm_open_mem, lib.kwz_open_mem)  # noqa: F841
    except AttributeError:
        NATIVE_UNAVAILABLE_REASON = "%s is older than libugomemo %s" % (
            path, ".".join(map(str, _MIN_VERSION)))
        return

    version = _parse_version(version_text)
    if version is None or version < _MIN_VERSION:
        NATIVE_UNAVAILABLE_REASON = "%s is libugomemo %s, need %s or newer" % (
            path, version_text, ".".join(map(str, _MIN_VERSION)))
        return

    c_void_p, c_int, c_uint, c_size_t = ctypes.c_void_p, ctypes.c_int, ctypes.c_uint, ctypes.c_size_t
    u32_p = ctypes.POINTER(ctypes.c_uint32)

    lib.ugomemo_free.restype = None
    lib.ugomemo_free.argtypes = [c_void_p]

    for prefix, layers in (("ppm", 2), ("kwz", 3)):
        open_mem = getattr(lib, prefix + "_open_mem")
        open_mem.restype = c_void_p
        open_mem.argtypes = [ctypes.c_char_p, c_size_t]
        close = getattr(lib, prefix + "_close")
        close.restype = None
        close.argtypes = [c_void_p]
        # int *_decode_frame(ctx, index, output, prev layers..., layers out...)
        decode = getattr(lib, prefix + "_decode_frame")
        decode.restype = c_int
        decode.argtypes = [c_void_p, c_uint] + [c_void_p] * (1 + 2 * layers)
        valid = getattr(lib, prefix + "_get_signature_valid")
        valid.restype = ctypes.c_bool
        valid.argtypes = [c_void_p]

    # Returned as void pointers so the address is kept for ugomemo_free()
    lib.ppm_decode_track_alloc.restype = c_void_p
    lib.ppm_decode_track_alloc.argtypes = [c_void_p, c_int, u32_p]
    lib.kwz_decode_track_alloc.restype = c_void_p
    lib.kwz_decode_track_alloc.argtypes = [c_void_p, c_int, c_int, u32_p]

    _lib = lib
    NATIVE_AVAILABLE = True
    NATIVE_LIBRARY_PATH = path
    NATIVE_LIBRARY_VERSION = version_text


class _FrameDecoder:
    """Stateful frame decoder on top of the C per-frame decode functions.

    Frames are diffs against the previous frame. This keeps the previous
    layers between calls, so walking frames in order decodes each one once.
    Going backwards restarts from frame 0.

    Not thread safe: one decoder (one Parser) per thread.
    """

    def __init__(self, ctx, decode_fn, width, height, layer_count):
        import numpy as np
        self._ctx = ctx
        self._fn = decode_fn
        self._out = np.zeros((height, width, 3), dtype=np.uint8)
        self._cur = [np.zeros(width * height, dtype=np.uint8) for _ in range(layer_count)]
        self._prev = [np.zeros(width * height, dtype=np.uint8) for _ in range(layer_count)]
        self._args = ([self._out.ctypes.data]
                      + [a.ctypes.data for a in self._prev]
                      + [a.ctypes.data for a in self._cur])
        self._last = -1       # index of the frame held in _out / _prev
        self._last_ok = False

    def decode(self, index):
        """Returns a new (H, W, 3) uint8 array, or None if the frame failed to decode."""
        if index == self._last:
            return self._out.copy() if self._last_ok else None

        if index < self._last:
            for a in self._prev:
                a.fill(0)
            self._last = -1

        res = 1
        for i in range(self._last + 1, index + 1):
            res = self._fn(self._ctx, i, *self._args)
            # Later frames diff against whatever this one produced, even if it was cut short.
            for prev, cur in zip(self._prev, self._cur):
                prev[:] = cur

        self._last = index
        self._last_ok = (res == 0)
        return self._out.copy() if self._last_ok else None


def _open(fn, data):
    if not NATIVE_AVAILABLE:
        return None
    ctx = fn(data, len(data))
    return ctx if ctx else None


def _decode_track(alloc_fn, ctx, *args):
    """Call a *_decode_track_alloc function. Returns an int16 numpy array or None."""
    if not NATIVE_AVAILABLE or not ctx:
        return None
    import numpy as np
    count = ctypes.c_uint32(0)
    address = alloc_fn(ctx, *args, ctypes.byref(count))
    if not address:
        return None
    try:
        buf = (ctypes.c_int16 * count.value).from_address(address)
        return np.frombuffer(buf, dtype=np.int16).copy()
    finally:
        _lib.ugomemo_free(address)


# PPM

def native_ppm_open(data):
    """Parse PPM file contents (bytes) in C. Returns a context handle or None."""
    return _open(_lib.ppm_open_mem, data) if NATIVE_AVAILABLE else None


def native_ppm_close(ctx):
    if ctx and NATIVE_AVAILABLE:
        _lib.ppm_close(ctx)


def native_ppm_frame_decoder(ctx, width=256, height=192):
    if not NATIVE_AVAILABLE or not ctx:
        return None
    return _FrameDecoder(ctx, _lib.ppm_decode_frame, width, height, 2)


def native_ppm_decode_track(ctx, track):
    """Decode a PPM audio track via C. Returns numpy array of int16 or None."""
    return _decode_track(_lib.ppm_decode_track_alloc, ctx, track) if NATIVE_AVAILABLE else None


def native_ppm_signature_valid(ctx):
    return bool(_lib.ppm_get_signature_valid(ctx)) if NATIVE_AVAILABLE and ctx else None


# KWZ

def native_kwz_open(data):
    """Parse KWZ file contents (bytes) in C. Returns a context handle or None."""
    return _open(_lib.kwz_open_mem, data) if NATIVE_AVAILABLE else None


def native_kwz_close(ctx):
    if ctx and NATIVE_AVAILABLE:
        _lib.kwz_close(ctx)


def native_kwz_frame_decoder(ctx, width=320, height=240):
    if not NATIVE_AVAILABLE or not ctx:
        return None
    return _FrameDecoder(ctx, _lib.kwz_decode_frame, width, height, 3)


def native_kwz_decode_track(ctx, track, step_index=0):
    """Decode a KWZ audio track via C. Returns numpy array of int16 or None."""
    return (_decode_track(_lib.kwz_decode_track_alloc, ctx, track, step_index)
            if NATIVE_AVAILABLE else None)


def native_kwz_signature_valid(ctx):
    return bool(_lib.kwz_get_signature_valid(ctx)) if NATIVE_AVAILABLE and ctx else None


# Initialize on import
_init()

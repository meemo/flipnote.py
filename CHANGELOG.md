# Changelog

## 0.3.0: Working C acceleration, decoder fixes, signature checks
Packaging
- Fix packaging so libugomemo is actually used: 0.2.x published a
  `py3-none-any` wheel containing a macOS `libugomemo.dylib`, so every
  platform installed that wheel and silently ran pure Python. Wheels are now
  tagged for their platform, and the source distribution compiles libugomemo
  at install time.
- Compiling libugomemo only needs a C compiler: OpenSSL, GMP and zlib are no
  longer required (libugomemo 0.0.3 has its own hashing and RSA code, and gzip
  is handled in Python).
- The library is compiled into the build directory, never into the source
  tree, and a compiled library can no longer end up in the source distribution.
- `FLIPNOTE_REQUIRE_NATIVE=1` makes the install fail instead of falling back
  to pure Python; `FLIPNOTE_LIBUGOMEMO` points at a specific library.
  `NATIVE_UNAVAILABLE_REASON` now reports an install-time build failure.
- Requires Python 3.9 or newer.

Decoding
- Pure Python KWZ: tile type 3 was drawn with the wrong second line (the
  shifted line table did not match libugomemo's). Frames using it now match
  the C decoder.
- Pure Python PPM: seeking far into a file with no keyframes raised
  `RecursionError`; a first frame stored as a diff frame was combined with
  whatever had been decoded before. Decoding is also several times faster.
- Timestamps were 6 hours late: the 2000 epoch constant was 946706400
  instead of 946684800.
- Frame decoding through libugomemo is now linear. It previously re-decoded
  from frame 0 for every frame, which made it slower than pure Python on
  longer files.
- Pull libugomemo 0.0.3: memory-safety fixes for malformed files, KWZ audio
  decoded from the correct offset (C and Python output now match). Older
  libugomemo builds are ignored.
- The pure Python KWZ decoder treats out-of-range line indices, data that
  runs out and the padded KTN section the same way libugomemo does.

API
- C acceleration no longer needs a path: `load()` with bytes or a file object
  is accelerated too, and the file is read only once.
- gzip-compressed files (including doubly compressed ones) open directly.
- Add `signature_valid` to both parsers (libugomemo, or hashlib + `pow` in
  pure Python).
- Malformed or truncated files raise `flipnote.FlipnoteFormatError` (a
  `ValueError`) instead of `struct.error` / `IndexError` / `UnicodeDecodeError`.
  Author names stop at the first NUL and tolerate invalid UTF-16.
- Emit `NativeFallbackWarning` when libugomemo rejects a file instead of
  falling back silently. Add `flipnote.NATIVE_AVAILABLE`,
  `NATIVE_LIBRARY_PATH`, `NATIVE_LIBRARY_VERSION`,
  `NATIVE_UNAVAILABLE_REASON`, `Parser.uses_native` and the
  `FLIPNOTE_NO_NATIVE` environment variable.
- Parsers are context managers and release native resources when garbage
  collected. They no longer keep the input file open (`ppm.Parser.stream` is
  gone).
- Fix `ValueError: seek of closed file` when decoding KWZ audio or reading
  the thumbnail in pure Python after `Parser.open()`.
- Fix the KWZ file buffer being leaked on the C side on `unload()`.
- `verifyPPMFSID`, `verifyKWZFSID`, `verifyKWZFilename`, `verifyPPMFilename` and
  `verifyPPMFilesystemFilename` match the whole string; they used to accept
  any string that started with a valid value.
- Add stricter variants: `isValidPPMFSID`, `isValidPPMFilename`,
  `isValidPPMFilesystemFilename` (no extension, non-strings return False).
- Add `hatenaEpochToUnix`, `unixToHatenaEpoch` helpers for 2000-epoch
  second counts.
- Add a test suite (synthetic files, C against pure Python) and CI.

## 0.2.1: KWZ video bug fix
- Pull libugomemo 0.0.2 to fix bug

## 0.2.0: Rewrite, feature expansion, libugomemo acceleration
- Complete rewrite
- C acceleration via libugomemo (ctypes)

## 0.1.3: Bug fix
- Fix unpackKWZFilename

## 0.1.2: Bug fix
- Fix unpackKWZFilename

## 0.1.1: Bug fixes
- Minor bug fixes

## 0.1.0: KWZ overhaul
- KWZ parser rewrite with new audio decoding method
- Additional metadata fields added

## 0.0.6: Schema improvements
- Bug fixes in schema validation
- Added KWZ filename unpacking

## 0.0.5: Schema and hierarchy
- Finalized package hierarchy
- Added more schema functionality

## 0.0.3: Package restructuring
- Hierarchy changes and setup.py improvements

## 0.0.2: Package restructuring
- Initial hierarchy changes

## 0.0.1: Initial release
- PPM and KWZ parsers
- Basic metadata extraction and frame decoding

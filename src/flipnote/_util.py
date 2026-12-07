"""Helpers shared by the PPM and KWZ parsers."""
import zlib

# Seconds from the Unix epoch to 2000-01-01 00:00:00. File timestamps count
# seconds from there, in the console's local time (no time zone is stored).
DSI_EPOCH = 946684800

# Same limits as libugomemo's file reader
MAX_FILE_SIZE = 256 * 1024 * 1024
_MAX_GZIP_ROUNDS = 10


class FlipnoteFormatError(ValueError):
    """The data is not a valid file of the expected format, or is cut short."""


def gunzip(data):
    """Return data with any gzip wrapping removed (files are sometimes gzipped twice)."""
    rounds = 0
    while data[:2] == b"\x1f\x8b":
        if rounds >= _MAX_GZIP_ROUNDS:
            raise FlipnoteFormatError("too many nested gzip layers")
        try:
            d = zlib.decompressobj(16 + zlib.MAX_WBITS)
            out = d.decompress(data, MAX_FILE_SIZE + 1)
        except zlib.error as e:
            raise FlipnoteFormatError("corrupt gzip data: %s" % e) from None
        if len(out) > MAX_FILE_SIZE:
            raise FlipnoteFormatError("decompressed data is larger than %d bytes" % MAX_FILE_SIZE)
        if not d.eof:
            raise FlipnoteFormatError("truncated gzip data")
        data = out
        rounds += 1
    return data


def read_stream(source):
    """Read a whole file from bytes or a binary file object, removing gzip wrapping."""
    if isinstance(source, (bytes, bytearray, memoryview)):
        data = bytes(source)
    else:
        try:
            source.seek(0)
        except (AttributeError, OSError, ValueError):
            pass
        data = source.read(MAX_FILE_SIZE + 1)
    if len(data) > MAX_FILE_SIZE:
        raise FlipnoteFormatError("file is larger than %d bytes" % MAX_FILE_SIZE)
    return gunzip(data)


def decode_username(raw):
    """UTF-16LE name field: stops at the first NUL, never raises on bad surrogates."""
    text = raw.decode("utf-16-le", errors="replace")
    end = text.find("\x00")
    return text if end < 0 else text[:end]

import struct
import warnings
import numpy as np
from datetime import datetime, timezone

from flipnote import _native, _signature
from flipnote._native import (
    native_ppm_open,
    native_ppm_close,
    native_ppm_frame_decoder,
    native_ppm_decode_track,
)
from flipnote._util import DSI_EPOCH, FlipnoteFormatError, decode_username, read_stream

# -- Constants ----------------------------------------------------------------

PPM_FRAME_WIDTH = 256
PPM_FRAME_HEIGHT = 192
PPM_THUMBNAIL_WIDTH = 64
PPM_THUMBNAIL_HEIGHT = 48

# Framerates indexed from 0; speed = 8 - raw_speed
FRAMERATES = [0, 0.5, 1, 2, 4, 6, 12, 20, 30]

# -- Color tables -------------------------------------------------------------

THUMBNAIL_PALETTE = [
    (0xFF, 0xFF, 0xFF),
    (0x52, 0x52, 0x52),
    (0xFF, 0xFF, 0xFF),
    (0x9C, 0x9C, 0x9C),
    (0xFF, 0x48, 0x44),
    (0xC8, 0x51, 0x4F),
    (0xFF, 0xAD, 0xAC),
    (0x00, 0xFF, 0x00),
    (0x48, 0x40, 0xFF),
    (0x51, 0x4F, 0xB8),
    (0xAD, 0xAB, 0xFF),
    (0x00, 0xFF, 0x00),
    (0xB6, 0x57, 0xB7),
    (0x00, 0xFF, 0x00),
    (0x00, 0xFF, 0x00),
    (0x00, 0xFF, 0x00),
]

# Paper color by index (0 = black, 1 = white)
PAPER_COLORS = [
    (0x0E, 0x0E, 0x0E),
    (0xFF, 0xFF, 0xFF),
]

# Layer color by index (0 and 1 are replaced by inverse-of-paper at render time)
LAYER_COLORS = [
    (0x0E, 0x0E, 0x0E),  # placeholder
    (0x0E, 0x0E, 0x0E),  # placeholder
    (0xFF, 0x2A, 0x2A),  # red
    (0x0A, 0x39, 0xFF),  # blue
]

# Convenience aliases used by get_frame_palette
BLACK = (0x0E, 0x0E, 0x0E)
WHITE = (0xFF, 0xFF, 0xFF)
RED = (0xFF, 0x2A, 0x2A)
BLUE = (0x0A, 0x39, 0xFF)

# -- ADPCM tables -------------------------------------------------------------

ADPCM_STEP_TABLE = np.array([
        7,     8,     9,    10,    11,    12,
       13,    14,    16,    17,    19,    21,
       23,    25,    28,    31,    34,    37,
       41,    45,    50,    55,    60,    66,
       73,    80,    88,    97,   107,   118,
      130,   143,   157,   173,   190,   209,
      230,   253,   279,   307,   337,   371,
      408,   449,   494,   544,   598,   658,
      724,   796,   876,   963,  1060,  1166,
     1282,  1411,  1552,  1707,  1878,  2066,
     2272,  2499,  2749,  3024,  3327,  3660,
     4026,  4428,  4871,  5358,  5894,  6484,
     7132,  7845,  8630,  9493, 10442, 11487,
    12635, 13899, 15289, 16818, 18500, 20350,
    22385, 24623, 27086, 29794, 32767,
], dtype=np.int16)

ADPCM_INDEX_TABLE_4BIT = np.array([
    -1, -1, -1, -1,  2,  4,  6,  8,
    -1, -1, -1, -1,  2,  4,  6,  8,
], dtype=np.int8)

# -- Helpers ------------------------------------------------------------------


def _round_up_mult_4(n):
    return (n + 3) & ~3


def _decode_fsid(data):
    """8 bytes LE u64, rendered as reversed-byte uppercase hex (16 chars)."""
    return "".join("%02X" % b for b in reversed(data))


def _decode_filename(data):
    """18-byte filename: 3 MAC bytes + 13-char string + u16 LE edit count."""
    mac = data[:3]
    ident = data[3:16]
    edits = struct.unpack_from("<H", data, 16)[0]
    mac_str = "".join("%02X" % b for b in mac)
    ident_str = ""
    for b in ident:
        c = chr(b)
        if ("0" <= c <= "9") or ("A" <= c <= "F"):
            ident_str += c
        else:
            ident_str += "#"
    if edits > 999:
        edits = 999
    return "%s_%s_%03d" % (mac_str, ident_str, edits)


def _decode_filename_fragment(data):
    """8-byte root filename fragment: MAC(3)_first-5-bytes-as-hex."""
    parts = []
    for i, b in enumerate(data):
        if i == 3:
            parts.append("_")
        parts.append("%02X" % b)
    return "".join(parts)


_LINE_ENCODING_SHIFTS = np.array([0, 2, 4, 6], dtype=np.uint8)


def _unpack_line_encodings(data_48):
    """Unpack 48 bytes into 192 2-bit line encoding values."""
    packed = np.frombuffer(data_48, dtype=np.uint8)
    return ((packed[:, None] >> _LINE_ENCODING_SHIFTS) & 3).reshape(-1)


# All 256 byte values unpacked to 8 pixels, least significant bit first
_BYTE_BITS = np.unpackbits(np.arange(256, dtype=np.uint8)[:, None], axis=1, bitorder="little")


def _decompress_layer(data, offset, line_encodings):
    """Decompress a single PPM layer from frame data. Returns (layer, new_offset)."""
    layer = np.zeros((PPM_FRAME_HEIGHT, PPM_FRAME_WIDTH), dtype=np.uint8)
    pos = offset
    size = len(data)

    for y in range(PPM_FRAME_HEIGHT):
        encoding = line_encodings[y]
        if encoding == 0:
            # Empty line -- already zero
            continue

        line = layer[y]
        if encoding == 3:
            # All 32 chunks present, no flags
            if pos + 32 > size:
                raise FlipnoteFormatError("PPM frame data is cut short")
            line[:] = _BYTE_BITS[np.frombuffer(data, dtype=np.uint8, count=32, offset=pos)].reshape(-1)
            pos += 32
            continue

        # Chunk-flagged compression; type 2 starts from a line of set pixels
        if encoding == 2:
            line[:] = 1
        if pos + 4 > size:
            raise FlipnoteFormatError("PPM frame data is cut short")
        chunk_flags = struct.unpack_from(">I", data, pos)[0]
        pos += 4
        for chunk in range(32):
            if chunk_flags & (0x80000000 >> chunk):
                if pos >= size:
                    raise FlipnoteFormatError("PPM frame data is cut short")
                line[chunk * 8:chunk * 8 + 8] = _BYTE_BITS[data[pos]]
                pos += 1

    return layer, pos


def _decode_adpcm(data, offset, length):
    """Decode IMA ADPCM audio with reversed nibbles. Returns numpy int16 array."""
    if length < 4:
        return np.array([], dtype=np.int16)
    if offset + length > len(data):
        raise FlipnoteFormatError("PPM audio track extends past the end of the file")

    # Header: i16 LE predictor, u8 step_index, u8 unknown
    predictor = struct.unpack_from("<h", data, offset)[0]
    step_index = data[offset + 2]
    # data[offset + 3] is unknown / unused

    step_index = max(0, min(88, step_index))
    predictor = int(predictor)

    buf_pos = offset + 4
    end_pos = offset + length
    samples = []
    low_nibble = True

    while buf_pos < end_pos:
        if low_nibble:
            sample = data[buf_pos] & 0xF
        else:
            sample = data[buf_pos] >> 4
            buf_pos += 1
        low_nibble = not low_nibble

        step = int(ADPCM_STEP_TABLE[step_index])
        diff = step >> 3

        if sample & 1:
            diff += step >> 2
        if sample & 2:
            diff += step >> 1
        if sample & 4:
            diff += step
        if sample & 8:
            diff = -diff

        predictor += diff
        if predictor < -32768:
            predictor = -32768
        elif predictor > 32767:
            predictor = 32767

        step_index += int(ADPCM_INDEX_TABLE_4BIT[sample])
        if step_index < 0:
            step_index = 0
        elif step_index > 88:
            step_index = 88

        samples.append(predictor)

    return np.array(samples, dtype=np.int16)


# -- Parser class -------------------------------------------------------------


class Parser:
    """PPM (Flipnote Studio DSi) file parser."""

    @classmethod
    def open(cls, path):
        """Open a .ppm file (optionally gzip-compressed) from a filesystem path."""
        instance = cls()
        instance._path = path
        with builtins_open(path, "rb") as f:
            data = read_stream(f)
        instance.load(data)
        return instance

    def __init__(self):
        self._path = None
        self._native_ctx = None
        self._native_frames = None
        self._data = b""
        self._signature_valid = None

        # Metadata fields
        self.lock = None
        self.thumb_index = None
        self.current_author_name = None
        self.parent_author_name = None
        self.root_author_name = None
        self.current_author_id = None
        self.parent_author_id = None
        self.root_author_id = None
        self.current_filename = None
        self.parent_filename = None
        self.root_filename_fragment = None
        self.timestamp = None

        # Header fields
        self.animation_data_size = 0
        self.sound_data_size = 0
        self.frame_count = 0
        self.format_version = 0

        # Animation header
        self.offset_table = None
        self._frame_offset_table_size = 0
        self._anim_data_start = 0
        self.layer_1_visible = True
        self.layer_2_visible = True
        self.loop = False

        # Sound header
        self.frame_speed = 0
        self.bgm_speed = 0
        self.framerate = 0.0
        self.bgm_framerate = 0.0
        self._track_sizes = [0, 0, 0, 0]
        self._track_offsets = [0, 0, 0, 0]

        # Signature
        self.signature = None
        self.signature_padding = None

        # Frame state
        self.layers = None
        self.prev_layers = None
        self.prev_frame_index = -1

    def load(self, source):
        """Load and parse a PPM file from bytes or an open binary stream.

        The whole file is read into memory; a stream passed in is not kept
        open by the parser. Raises FlipnoteFormatError (a ValueError) if the
        data is not a usable PPM file.
        """
        self.unload()
        self._data = read_stream(source)
        try:
            self._read_header()
            self._read_meta()
            self._read_animation_header()
            self._read_sound_header()
            self._read_signature()
        except (struct.error, IndexError) as e:
            raise FlipnoteFormatError("PPM file is cut short or malformed: %s" % e) from None

        # Allocate frame buffers
        self.layers = np.zeros((2, PPM_FRAME_HEIGHT, PPM_FRAME_WIDTH), dtype=np.uint8)
        self.prev_layers = np.zeros((2, PPM_FRAME_HEIGHT, PPM_FRAME_WIDTH), dtype=np.uint8)
        self.prev_frame_index = -1

        # Hand the same bytes to libugomemo for C acceleration
        if _native.NATIVE_AVAILABLE:
            self._native_ctx = native_ppm_open(self._data)
            if self._native_ctx is None:
                warnings.warn(
                    "libugomemo rejected %s, decoding it in pure Python (slower)"
                    % (repr(self._path) if self._path is not None else "this file",),
                    _native.NativeFallbackWarning, stacklevel=3)
            else:
                self._native_frames = native_ppm_frame_decoder(self._native_ctx)

    def unload(self):
        """Release native resources. Parsed metadata stays readable."""
        self._native_frames = None
        if self._native_ctx is not None:
            native_ppm_close(self._native_ctx)
            self._native_ctx = None

    @property
    def uses_native(self):
        """True if frames and audio of this file are decoded by libugomemo."""
        return self._native_ctx is not None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.unload()
        return False

    def __del__(self):
        # Release the C-side context if the caller never called unload()
        try:
            self.unload()
        except Exception:
            pass

    # -- Internal parsing -----------------------------------------------------

    def _read_header(self):
        """Parse the 16-byte file header."""
        d = self._data
        magic = d[0:4]
        if magic != b"PARA":
            raise FlipnoteFormatError("Invalid PPM magic: %r" % magic)
        self.animation_data_size = struct.unpack_from("<I", d, 4)[0]
        self.sound_data_size = struct.unpack_from("<I", d, 8)[0]
        fc = struct.unpack_from("<H", d, 12)[0]
        self.frame_count = fc + 1
        self.format_version = struct.unpack_from("<H", d, 14)[0]

    def _read_meta(self):
        """Parse the 0x90-byte metadata section at offset 0x10."""
        d = self._data
        off = 0x10

        self.lock = struct.unpack_from("<H", d, off)[0]
        off += 2
        self.thumb_index = struct.unpack_from("<H", d, off)[0]
        off += 2

        # Author names: 22 bytes each, UTF-16LE
        self.root_author_name = decode_username(d[off:off + 22])
        off += 22
        self.parent_author_name = decode_username(d[off:off + 22])
        off += 22
        self.current_author_name = decode_username(d[off:off + 22])
        off += 22

        # FSIDs: 8 bytes each, reversed hex
        self.parent_author_id = _decode_fsid(d[off:off + 8])
        off += 8
        self.current_author_id = _decode_fsid(d[off:off + 8])
        off += 8

        # Filenames: 18 bytes each
        self.parent_filename = _decode_filename(d[off:off + 18])
        off += 18
        self.current_filename = _decode_filename(d[off:off + 18])
        off += 18

        # Root FSID
        self.root_author_id = _decode_fsid(d[off:off + 8])
        off += 8

        # Root filename fragment (8 bytes)
        self.root_filename_fragment = _decode_filename_fragment(d[off:off + 8])
        off += 8

        # Timestamp: u32 LE seconds since Jan 1 2000 on the console's clock
        raw_ts = struct.unpack_from("<I", d, off)[0]
        off += 4
        self.timestamp = datetime.fromtimestamp(raw_ts + DSI_EPOCH, tz=timezone.utc)

        # u16 padding
        off += 2

    def _read_animation_header(self):
        """Parse the animation header, offset table, and compute frame data start."""
        d = self._data
        off = 0x06A0

        table_size = struct.unpack_from("<H", d, off)[0]
        off += 2
        _unknown = struct.unpack_from("<I", d, off)[0]
        off += 4
        flags = struct.unpack_from("<H", d, off)[0]
        off += 2

        self.layer_1_visible = bool((flags >> 11) & 1)
        self.layer_2_visible = bool((flags >> 10) & 1)
        self.loop = bool((flags >> 1) & 1)

        self._frame_offset_table_size = table_size

        # Read offset table (array of u32 LE)
        num_offsets = table_size // 4
        self.offset_table = list(struct.unpack_from("<%dI" % num_offsets, d, off))

        # Animation data starts after the 8-byte header + offset table rounded up to mult of 4
        self._anim_data_start = 0x06A0 + 8 + _round_up_mult_4(table_size)

    def _read_sound_header(self):
        """Parse the sound header (0x20 bytes) and compute track offsets."""
        d = self._data

        # Sound header offset: animation header start + animation_data_size + SFX flags + padding
        sfx_flags_offset = 0x06A0 + self.animation_data_size
        sfx_flags_end = sfx_flags_offset + self.frame_count
        sound_header_offset = _round_up_mult_4(sfx_flags_end)

        off = sound_header_offset
        bgm_size = struct.unpack_from("<I", d, off)[0]
        se1_size = struct.unpack_from("<I", d, off + 4)[0]
        se2_size = struct.unpack_from("<I", d, off + 8)[0]
        se3_size = struct.unpack_from("<I", d, off + 12)[0]
        raw_frame_speed = d[off + 16]
        raw_bgm_speed = d[off + 17]

        self.frame_speed = 8 - raw_frame_speed
        self.bgm_speed = 8 - raw_bgm_speed
        self.framerate = FRAMERATES[self.frame_speed] if 0 <= self.frame_speed < len(FRAMERATES) else 0
        self.bgm_framerate = FRAMERATES[self.bgm_speed] if 0 <= self.bgm_speed < len(FRAMERATES) else 0

        self._track_sizes = [bgm_size, se1_size, se2_size, se3_size]

        # Sound data starts after the 0x20-byte sound header
        sound_data_start = sound_header_offset + 0x20
        self._track_offsets[0] = sound_data_start
        self._track_offsets[1] = sound_data_start + bgm_size
        self._track_offsets[2] = sound_data_start + bgm_size + se1_size
        self._track_offsets[3] = sound_data_start + bgm_size + se1_size + se2_size

        self._sfx_flags = d[sfx_flags_offset:sfx_flags_offset + self.frame_count]

    def _read_signature(self):
        """Read the 128-byte signature and 16-byte padding at the end of the file."""
        d = self._data
        # Signature is at the very end: last 144 bytes (128 sig + 16 padding)
        if len(d) >= 144:
            self.signature = d[-144:-16]
            self.signature_padding = d[-16:]

    # -- Public properties ----------------------------------------------------

    @property
    def track_sizes(self):
        """Track sizes as [bgm, se1, se2, se3]."""
        return list(self._track_sizes)

    @property
    def track_offsets(self):
        """Track byte offsets as [bgm, se1, se2, se3]."""
        return list(self._track_offsets)

    @property
    def sfx_flags(self):
        """Per-frame SFX flags byte array."""
        return self._sfx_flags

    @property
    def frame_data_size(self):
        """Size of compressed frame data (excluding offset table and 8-byte header)."""
        return self.animation_data_size - self._frame_offset_table_size - 8

    @property
    def thumbnail_index(self):
        """Alias for thumb_index."""
        return self.thumb_index

    @property
    def signature_valid(self):
        """True if the file's RSA signature verifies against the app's public key."""
        if self._signature_valid is None:
            valid = _native.native_ppm_signature_valid(self._native_ctx)
            if valid is None:
                valid = _signature.verify_ppm(self._data)
            self._signature_valid = valid
        return self._signature_valid

    # -- Thumbnail ------------------------------------------------------------

    def decode_thumbnail(self):
        """Decode the 64x48 thumbnail to an RGB numpy array (48, 64, 3) uint8.

        The thumbnail is stored as 8x8 tiles of 4-bit palette-indexed pixels,
        with the Y axis flipped (bottom-to-top).
        """
        d = self._data
        off = 0xA0
        output = np.zeros((PPM_THUMBNAIL_HEIGHT, PPM_THUMBNAIL_WIDTH, 3), dtype=np.uint8)

        for tile_y in range(0, PPM_THUMBNAIL_HEIGHT, 8):
            for tile_x in range(0, PPM_THUMBNAIL_WIDTH, 8):
                for line in range(8):
                    for pixel in range(0, 8, 2):
                        byte = d[off]
                        off += 1
                        x = tile_x + pixel
                        y = 47 - (tile_y + line)
                        lo = byte & 0xF
                        hi = byte >> 4
                        output[y, x] = THUMBNAIL_PALETTE[lo]
                        output[y, x + 1] = THUMBNAIL_PALETTE[hi]

        return output

    # -- Frame palette --------------------------------------------------------

    def get_frame_palette(self, index):
        """Return [paper_rgb, layer1_rgb, layer2_rgb] for a given frame index."""
        header = self._frame_header(index)[1]
        paper_color = header & 1
        layer_1_color = (header >> 1) & 3
        layer_2_color = (header >> 3) & 3

        paper = PAPER_COLORS[paper_color]
        inverse_paper = PAPER_COLORS[paper_color ^ 1]

        pen = [inverse_paper, inverse_paper, RED, BLUE]
        return [paper, pen[layer_1_color], pen[layer_2_color]]

    # -- Frame decoding -------------------------------------------------------

    def _frame_header(self, index):
        if index >= len(self.offset_table):
            raise FlipnoteFormatError("PPM frame %d has no entry in the frame offset table" % index)
        pos = self._anim_data_start + self.offset_table[index]
        if pos >= len(self._data):
            raise FlipnoteFormatError("PPM frame %d starts past the end of the file" % index)
        return pos, self._data[pos]

    def _decode_frame_raw(self, index):
        """Decode a single frame's two layers, handling diffing. Updates internal state."""
        if index < 0 or index >= self.frame_count:
            raise IndexError("Frame index %d out of range [0, %d)" % (index, self.frame_count))

        # Walk back to the frame decoding has to start from: the frame after
        # the one currently held, the nearest keyframe, or frame 0.
        start = index
        while start > 0 and self.prev_frame_index != start - 1:
            if (self._frame_header(start)[1] >> 7) & 1:
                break
            start -= 1
        if self.prev_frame_index != start - 1 or start == 0:
            # Not continuing from the previous frame: a diff frame here (only
            # possible for frame 0) diffs against a blank frame.
            self.layers.fill(0)

        try:
            for i in range(start, index + 1):
                self._decode_one_frame(i)
        except (struct.error, IndexError) as e:
            self.prev_frame_index = -1
            raise FlipnoteFormatError("PPM frame data is cut short or malformed: %s" % e) from None
        except FlipnoteFormatError:
            self.prev_frame_index = -1
            raise

        return self.layers

    def _decode_one_frame(self, index):
        """Decode frame `index` on top of the layers currently held in self.layers."""
        d = self._data
        pos, header = self._frame_header(index)
        pos += 1

        # Current layers become the previous frame
        np.copyto(self.prev_layers, self.layers)

        frame_type = (header >> 7) & 1
        translate_flag = (header >> 5) & 3

        translate_x = 0
        translate_y = 0
        if frame_type == 0 and translate_flag != 0:
            translate_x, translate_y = struct.unpack_from("<bb", d, pos)
            pos += 2

        # Read line encodings (48 bytes per layer)
        if pos + 96 > len(d):
            raise FlipnoteFormatError("PPM frame %d header is cut short" % index)
        line_enc_1 = _unpack_line_encodings(d[pos:pos + 48])
        pos += 48
        line_enc_2 = _unpack_line_encodings(d[pos:pos + 48])
        pos += 48

        # Decompress layers
        layer_1, pos = _decompress_layer(d, pos, line_enc_1)
        layer_2, pos = _decompress_layer(d, pos, line_enc_2)

        self.layers[0] = layer_1
        self.layers[1] = layer_2

        # Frame diffing: XOR with the previous frame moved by (translate_x, translate_y)
        if frame_type == 0:
            y0, y1 = max(0, translate_y), min(PPM_FRAME_HEIGHT, PPM_FRAME_HEIGHT + translate_y)
            x0, x1 = max(0, translate_x), min(PPM_FRAME_WIDTH, PPM_FRAME_WIDTH + translate_x)
            if y0 < y1 and x0 < x1:
                self.layers[:, y0:y1, x0:x1] ^= self.prev_layers[
                    :, y0 - translate_y:y1 - translate_y, x0 - translate_x:x1 - translate_x]

        self.prev_frame_index = index

    def get_frame_pixels(self, index):
        """Decode a frame and return a (192, 256) uint8 array with palette indices.

        0 = paper, 1 = layer 1, 2 = layer 2.
        """
        layers = self._decode_frame_raw(index)
        pixels = np.zeros((PPM_FRAME_HEIGHT, PPM_FRAME_WIDTH), dtype=np.uint8)
        # Layer 2 drawn on top of layer 1
        pixels[layers[0] > 0] = 1
        pixels[layers[1] > 0] = 2
        return pixels

    def decode_frame(self, index):
        """Decode a frame to an RGB numpy array (192, 256, 3) uint8.

        Uses C acceleration when available.
        """
        # Try native C decode first
        if self._native_frames is not None and 0 <= index < self.frame_count:
            result = self._native_frames.decode(index)
            if result is not None:
                return result

        # Pure Python fallback
        layers = self._decode_frame_raw(index)

        header = self._frame_header(index)[1]
        paper_color = header & 1
        layer_1_color = (header >> 1) & 3
        layer_2_color = (header >> 3) & 3

        paper = PAPER_COLORS[paper_color]
        inverse_paper = PAPER_COLORS[paper_color ^ 1]

        output = np.zeros((PPM_FRAME_HEIGHT, PPM_FRAME_WIDTH, 3), dtype=np.uint8)

        # Fill with paper color
        output[:, :, 0] = paper[0]
        output[:, :, 1] = paper[1]
        output[:, :, 2] = paper[2]

        # Layer 1 drawn first
        mask1 = layers[0] > 0
        if layer_1_color <= 1:
            color = inverse_paper
        else:
            color = LAYER_COLORS[layer_1_color]
        output[mask1, 0] = color[0]
        output[mask1, 1] = color[1]
        output[mask1, 2] = color[2]

        # Layer 2 drawn on top
        mask2 = layers[1] > 0
        if layer_2_color <= 1:
            color = inverse_paper
        else:
            color = LAYER_COLORS[layer_2_color]
        output[mask2, 0] = color[0]
        output[mask2, 1] = color[1]
        output[mask2, 2] = color[2]

        return output

    # -- Audio decoding -------------------------------------------------------

    def decode_audio_track(self, track):
        """Decode an audio track (0=BGM, 1=SE1, 2=SE2, 3=SE3).

        Returns a numpy int16 array of PCM samples at 8192 Hz.
        Uses C acceleration when available.
        """
        if track < 0 or track > 3:
            raise ValueError("Track must be 0-3, got %d" % track)

        size = self._track_sizes[track]
        if size == 0:
            return np.array([], dtype=np.int16)

        # Try native C decode first
        if self._native_ctx is not None:
            result = native_ppm_decode_track(self._native_ctx, track)
            if result is not None:
                return result

        # Pure Python fallback
        offset = self._track_offsets[track]
        try:
            return _decode_adpcm(self._data, offset, size)
        except (struct.error, IndexError) as e:
            raise FlipnoteFormatError("PPM audio track is cut short: %s" % e) from None


# Keep Python's built-in open accessible for the classmethod
builtins_open = open

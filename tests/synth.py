"""Builders for synthetic PPM and KWZ files, so the tests need no real flipnotes."""
import random
import struct
import zlib


def _ppm_layer(rng, blank=False):
    """Random layer: returns (48 bytes of packed line encodings, layer data)."""
    encodings = []
    data = bytearray()
    for _ in range(192):
        enc = 0 if blank else rng.choice([0, 0, 1, 2, 3])
        encodings.append(enc)
        if enc in (1, 2):
            flags = rng.getrandbits(32) & rng.getrandbits(32)
            data += struct.pack(">I", flags)
            data += bytes(rng.getrandbits(8) for _ in range(bin(flags).count("1")))
        elif enc == 3:
            data += bytes(rng.getrandbits(8) for _ in range(32))
    packed = bytes(
        encodings[i] | (encodings[i + 1] << 2) | (encodings[i + 2] << 4) | (encodings[i + 3] << 6)
        for i in range(0, 192, 4))
    return packed, bytes(data)


def make_ppm(frame_count=4, seed=1, keyframes=None, blank=False, bgm_bytes=40, name="Tester"):
    """A structurally valid PPM. keyframes: set of frame indices (default: frame 0 only)."""
    rng = random.Random(seed)
    keyframes = {0} if keyframes is None else set(keyframes)

    frames = []
    for i in range(frame_count):
        header = rng.getrandbits(5)          # paper + layer colours
        body = b""
        if i in keyframes:
            header |= 0x80
        elif rng.random() < 0.5:
            header |= 0x20                   # translated diff frame
            body = struct.pack("<bb", rng.randint(-20, 20), rng.randint(-20, 20))
        e1, d1 = _ppm_layer(rng, blank)
        e2, d2 = _ppm_layer(rng, blank)
        frames.append(bytes([header]) + body + e1 + e2 + d1 + d2)

    table = b""
    offset = 0
    for f in frames:
        table += struct.pack("<I", offset)
        offset += len(f)
    frame_data = b"".join(frames)
    frame_data += b"\x00" * (-len(frame_data) % 4)
    anim = struct.pack("<HIH", len(table), 0, 0x43) + table + frame_data

    bgm = b""
    if bgm_bytes:
        bgm = struct.pack("<hBB", 0, 0, 0) + bytes(rng.getrandbits(8) for _ in range(bgm_bytes))
    sound_header = struct.pack("<IIIIBB", len(bgm), 0, 0, 0, 3, 3) + b"\x00" * 14

    def username(text):
        return text.encode("utf-16-le").ljust(22, b"\x00")

    filename = bytes([0x12, 0x34, 0x56]) + b"0123456789ABC" + struct.pack("<H", 7)
    meta = (struct.pack("<HH", 0, 0)
            + username("Root") + username("Parent") + username(name)
            + bytes(range(8)) + bytes(range(8, 16))
            + filename + filename
            + bytes(range(16, 24)) + bytes(8)
            + struct.pack("<IH", 86400, 0))
    assert len(meta) == 0x90

    header = b"PARA" + struct.pack("<IIHH", len(anim), len(bgm), frame_count - 1, 0x24)
    out = header + meta + bytes(0x600) + anim
    out += bytes(frame_count)                 # sound effect flags
    out += b"\x00" * (-len(out) % 4)
    out += sound_header + bgm
    out += bytes(128) + bytes(16)             # (invalid) signature + padding
    return out


def _section(magic, type_byte, body):
    return magic + bytes([type_byte]) + struct.pack("<I", len(body)) + body


def make_kwz(frame_count=4, seed=1, layer_bytes=600, bgm_bytes=200, name="Tester", thumbnail=b"\xff\xd8JPEG"):
    """A structurally valid KWZ with random (but decodable) tile streams."""
    rng = random.Random(seed)

    def username(text):
        return text.encode("utf-16-le").ljust(22, b"\x00")

    kfh = (struct.pack("<III", 86400, 172800, 3)
           + bytes(10) + bytes(10) + bytes([0, 1, 2, 3, 4, 5, 6, 7, 8, 0])
           + username("Root") + username("Parent") + username(name)
           + b"a" * 28 + b"b" * 28 + b"c" * 28
           + struct.pack("<HHHBB", frame_count, 0, 0, 6, 0))
    assert len(kfh) == 200
    kfh = struct.pack("<I", zlib.crc32(kfh)) + kfh

    kmi = b""
    kmc = b""
    for i in range(frame_count):
        sizes = [rng.choice([0, layer_bytes, layer_bytes // 2 * 2]) for _ in range(3)]
        if i == 0:
            sizes[0] = layer_bytes
        colours = sum(rng.randint(0, 6) << shift for shift in (8, 12, 16, 20, 24, 28))
        diff_bits = 0x70 if i == 0 else (rng.getrandbits(3) << 4)
        flags = rng.randint(0, 6) | diff_bits | colours
        kmi += struct.pack("<IHHH", flags, *sizes) + bytes(10) + bytes(4) + struct.pack("<HH", 0, 0)
        for size in sizes:
            kmc += bytes(rng.getrandbits(8) for _ in range(size))
    kmc += b"\x00" * (-len(kmc) % 4)
    kmc = struct.pack("<I", zlib.crc32(kmc)) + kmc

    audio = bytes(rng.getrandbits(8) for _ in range(bgm_bytes))
    audio += b"\x00" * (-len(audio) % 4)
    ksn = struct.pack("<IIIIII", 6, bgm_bytes, 0, 0, 0, 0) + struct.pack("<I", zlib.crc32(audio)) + audio

    out = _section(b"KFH", 0x14, kfh)
    if thumbnail is not None:
        thumb = thumbnail + b"\x00" * (-len(thumbnail) % 4)
        out += _section(b"KTN", 0x02, struct.pack("<I", zlib.crc32(thumb)) + thumb)
    out += _section(b"KSN", 0x01, ksn)
    out += _section(b"KMI", 0x05, kmi)
    out += _section(b"KMC", 0x02, kmc)
    return out + bytes(256)                   # (invalid) signature

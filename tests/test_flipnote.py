import gzip
import io
import os
import re
import warnings

import numpy as np
import pytest

import flipnote
from flipnote import FlipnoteFormatError, _native, kwz, ppm, schema, _signature
from synth import make_kwz, make_ppm

native = pytest.mark.skipif(not flipnote.NATIVE_AVAILABLE,
                            reason="libugomemo not available: %s" % flipnote.NATIVE_UNAVAILABLE_REASON)


def python_only(cls, data, monkeypatch):
    """A parser for data that is guaranteed not to use libugomemo."""
    with monkeypatch.context() as m:
        m.setattr(_native, "NATIVE_AVAILABLE", False)
        parser = cls()
        parser.load(data)
    assert not parser.uses_native
    return parser


def load(cls, data):
    parser = cls()
    with warnings.catch_warnings():
        warnings.simplefilter("error", flipnote.NativeFallbackWarning)
        parser.load(data)
    return parser


# -- package ------------------------------------------------------------------

def test_version_matches_pyproject():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    pyproject = os.path.join(root, "pyproject.toml")
    if not os.path.exists(pyproject):
        pytest.skip("not running from a source checkout")
    text = open(pyproject, encoding="utf-8").read()
    assert re.search(r'^version = "(.+)"$', text, re.M).group(1) == flipnote.__version__


def test_native_status_is_reported():
    if flipnote.NATIVE_AVAILABLE:
        assert flipnote.NATIVE_LIBRARY_PATH and flipnote.NATIVE_LIBRARY_VERSION
    else:
        assert flipnote.NATIVE_UNAVAILABLE_REASON


# -- PPM ----------------------------------------------------------------------

def test_ppm_metadata():
    p = load(ppm.Parser, make_ppm(frame_count=3, name="Tester"))
    assert p.frame_count == 3
    assert p.current_author_name == "Tester"
    assert p.root_author_name == "Root"
    assert p.current_author_id == "0F0E0D0C0B0A0908"
    assert p.current_filename == "123456_0123456789ABC_007"
    assert p.timestamp.isoformat() == "2000-01-02T00:00:00+00:00"
    assert p.track_sizes[0] == 44
    assert p.signature_valid is False
    assert p.decode_thumbnail().shape == (48, 64, 3)


def test_ppm_username_stops_at_first_nul_and_tolerates_bad_utf16():
    data = bytearray(make_ppm())
    data[0x40:0x40 + 22] = b"A\x00\x00\x00" + b"\x00\xd8" * 9      # NUL, then lone surrogates
    p = load(ppm.Parser, bytes(data))
    assert p.current_author_name == "A"
    data[0x40:0x40 + 22] = b"\x00\xd8" * 11
    assert len(load(ppm.Parser, bytes(data)).current_author_name) == 11


@native
def test_ppm_native_matches_python(monkeypatch):
    for seed in range(6):
        data = make_ppm(frame_count=8, seed=seed, keyframes={0, 5})
        a = load(ppm.Parser, data)
        b = python_only(ppm.Parser, data, monkeypatch)
        assert a.uses_native
        for i in list(range(8)) + [3, 0, 7, 7, 2]:               # forwards, then seeking
            assert np.array_equal(a.decode_frame(i), b.decode_frame(i)), (seed, i)
        assert np.array_equal(a.decode_audio_track(0), b.decode_audio_track(0))
        assert a.signature_valid == b.signature_valid


def test_ppm_python_seek_order_does_not_matter(monkeypatch):
    data = make_ppm(frame_count=6, seed=3, keyframes=set())      # frame 0 is a diff frame too
    forward = python_only(ppm.Parser, data, monkeypatch)
    frames = [forward.decode_frame(i).copy() for i in range(6)]
    other = python_only(ppm.Parser, data, monkeypatch)
    for i in (5, 0, 3, 3, 1, 4, 0):
        assert np.array_equal(other.decode_frame(i), frames[i]), i


def test_ppm_python_long_diff_chain_does_not_recurse(monkeypatch):
    data = make_ppm(frame_count=999, blank=True, bgm_bytes=0)
    p = python_only(ppm.Parser, data, monkeypatch)
    assert p.decode_frame(998).shape == (192, 256, 3)


def test_ppm_gzip_stream_and_path(tmp_path):
    data = make_ppm()
    reference = load(ppm.Parser, data).decode_frame(1)
    path = tmp_path / "test.ppm.gz"
    path.write_bytes(gzip.compress(gzip.compress(data)))
    with ppm.Parser.open(str(path)) as p:
        assert np.array_equal(p.decode_frame(1), reference)
    p = ppm.Parser()
    p.load(io.BytesIO(data))
    assert np.array_equal(p.decode_frame(1), reference)
    assert p.uses_native == flipnote.NATIVE_AVAILABLE


def test_ppm_rejects_garbage():
    for bad in (b"", b"PARA", b"KFH\x14" + bytes(100), make_ppm()[:0x300], b"\x1f\x8b" + bytes(20)):
        with pytest.raises(FlipnoteFormatError):
            ppm.Parser().load(bad)


def test_ppm_truncated_never_crashes(monkeypatch):
    data = make_ppm(frame_count=3)
    for use_native in (True, False):
        if not use_native:
            monkeypatch.setattr(_native, "NATIVE_AVAILABLE", False)
        for cut in range(0x6A0, len(data), 97):
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    p = ppm.Parser()
                    p.load(data[:cut])
                    for i in range(p.frame_count):
                        p.decode_frame(i)
                    p.decode_audio_track(0)
            except (FlipnoteFormatError, IndexError):
                pass


# -- KWZ ----------------------------------------------------------------------

def test_kwz_shifted_line_table_is_a_left_rotation():
    assert np.array_equal(kwz.LINE_TABLE_SHIFTED, np.roll(kwz.LINE_TABLE, -1, axis=1))
    # The type-2 tile tables encode the same relation independently
    for common, shifted in zip(kwz.KWZ_COMMON_LINE_INDEX, kwz.KWZ_LINE_INDEX_SHIFTED):
        assert np.array_equal(kwz.LINE_TABLE_SHIFTED[common], kwz.LINE_TABLE[shifted])


def test_kwz_metadata():
    k = load(kwz.Parser, make_kwz(frame_count=3, name="Tester"))
    assert k.frame_count == 3
    assert k.current_author_name == "Tester"
    assert k.current_filename == "c" * 28
    assert k.creation_timestamp == 946684800 + 86400
    assert k.track_sizes[0] == 200
    assert k.signature_valid is False
    assert k.get_thumbnail().startswith(b"\xff\xd8JPEG")


@native
def test_kwz_native_matches_python(monkeypatch):
    for seed in range(6):
        data = make_kwz(frame_count=6, seed=seed)
        a = load(kwz.Parser, data)
        b = python_only(kwz.Parser, data, monkeypatch)
        assert a.uses_native
        for i in list(range(6)) + [2, 0, 5, 5, 1]:
            assert np.array_equal(a.decode_frame(i), b.decode_frame(i)), (seed, i)
        for step_index in (0, 40):
            assert np.array_equal(a.decode_audio_track(0, step_index), b.decode_audio_track(0, step_index))


def test_kwz_gzip_and_bytes(tmp_path):
    data = make_kwz()
    reference = kwz.Parser(data).decode_frame(2)
    path = tmp_path / "test.kwz.gz"
    path.write_bytes(gzip.compress(data))
    with kwz.Parser.open(str(path)) as k:
        assert np.array_equal(k.decode_frame(2), reference)
    assert kwz.Parser(io.BytesIO(data)).uses_native == flipnote.NATIVE_AVAILABLE


def test_kwz_without_thumbnail():
    k = load(kwz.Parser, make_kwz(thumbnail=None))
    with pytest.raises(FlipnoteFormatError):
        k.get_thumbnail()


def test_kwz_rejects_garbage():
    for bad in (b"", bytes(300), b"PARA" + bytes(600), make_kwz()[:150]):
        with pytest.raises(FlipnoteFormatError):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                kwz.Parser().load(bad)


def test_kwz_truncated_never_crashes(monkeypatch):
    data = make_kwz(frame_count=3)
    for use_native in (True, False):
        if not use_native:
            monkeypatch.setattr(_native, "NATIVE_AVAILABLE", False)
        for cut in range(100, len(data), 53):
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    k = kwz.Parser(data[:cut])
                    for i in range(k.frame_count):
                        k.decode_frame(i)
                    k.decode_audio_track(0)
            except (FlipnoteFormatError, IndexError):
                pass


# -- resources ----------------------------------------------------------------

def test_unload_is_idempotent_and_context_manager_releases():
    with load(ppm.Parser, make_ppm()) as p:
        p.decode_frame(0)
    assert not p.uses_native
    p.unload()
    k = load(kwz.Parser, make_kwz())
    k.unload()
    k.unload()


# -- signatures ---------------------------------------------------------------

def test_python_signature_check_rejects_tampering_and_short_input():
    assert _signature.verify_ppm(make_ppm()) is False
    assert _signature.verify_kwz(make_kwz()) is False
    assert _signature.verify_ppm(b"short") is False
    assert _signature.verify_kwz(b"\xff" * 300) is False       # value above the modulus


# -- schema -------------------------------------------------------------------

def test_schema_validators():
    assert schema.isValidPPMFSID("5000000000000001")
    assert not schema.isValidPPMFSID("5000000000000001X")
    assert not schema.isValidPPMFSID("5000000000000001\n")
    assert not schema.isValidPPMFSID(None)
    assert schema.verifyPPMFSID("5000000000000001")
    assert not schema.verifyPPMFSID("5000000000000001X")
    assert schema.verifyPPMFilename("123456_0123456789ABC_007.ppm")
    assert not schema.verifyPPMFilename("123456_0123456789ABC_007.ppmx")
    assert schema.isValidPPMFilename("123456_0123456789ABC_007")
    assert not schema.isValidPPMFilename("123456_0123456789ABC_007.ppm")
    assert schema.isValidPPMFilesystemFilename("Z23456_0123456789ABC_007")


def test_schema_epoch_helpers():
    assert schema.hatenaEpochToUnix(0) == 946684800
    assert schema.unixToHatenaEpoch(schema.hatenaEpochToUnix(12345)) == 12345


# -- optional: real files -----------------------------------------------------

@native
def test_corpus_native_matches_python(monkeypatch):
    """Set FLIPNOTE_TEST_CORPUS to a directory of .ppm/.kwz files to compare both decoders on them."""
    corpus = os.environ.get("FLIPNOTE_TEST_CORPUS")
    if not corpus:
        pytest.skip("FLIPNOTE_TEST_CORPUS not set")
    limit = int(os.environ.get("FLIPNOTE_TEST_CORPUS_LIMIT", "50"))
    paths = []
    for root, _, files in os.walk(corpus):
        paths += [os.path.join(root, f) for f in sorted(files) if f.lower().endswith((".ppm", ".kwz"))]
    assert paths, "no .ppm/.kwz files under %s" % corpus
    for path in sorted(paths)[:limit]:
        cls = ppm.Parser if path.lower().endswith(".ppm") else kwz.Parser
        data = open(path, "rb").read()
        a = load(cls, data)
        b = python_only(cls, data, monkeypatch)
        for i in range(min(a.frame_count, 12)):
            assert np.array_equal(a.decode_frame(i), b.decode_frame(i)), (path, i)
        for track in range(len(a.track_sizes)):
            assert np.array_equal(a.decode_audio_track(track), b.decode_audio_track(track)), (path, track)
        assert a.signature_valid == b.signature_valid, path

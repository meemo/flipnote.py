from re import fullmatch, compile as re_compile
from textwrap import wrap
from base64 import b32decode

"""
This file contains functions relating to various schema within flipnotes.
"""

KWZ_FSID_trans = str.maketrans("CWMFJORDVEGBALKSNTHPYXQUIZ012345", "ABCDEFGHIJKLMNOPQRSTUVWXYZ234567")

# Stricter variants of the validation regexes. The `verify*` functions below
# match the whole string but allow a file extension and any FSID a console can
# show; the `isValid*` functions accept no extension, check the fixed zero in
# a PPM FSID and return False for non-strings.
_STRICT_PPM_FSID_RE       = re_compile(r"\A[0159][0-9A-F]{6}0[0-9A-F]{8}\Z")
_STRICT_PPM_FILENAME_RE   = re_compile(r"\A[A-F0-9]{6}_[A-F0-9]{13}_[0-9]{3}\Z")
_STRICT_PPM_FS_FILENAME_RE = re_compile(r"\A[0-9A-Z][0-9A-F]{5}_[0-9A-F]{13}_[0-9]{3}\Z")


def verifyPPMFSID(input_fsid):
    """
    Verifies that a PPM format FSID is valid via regex
    """
    return fullmatch("[0159][0-9A-F]{15}", input_fsid) is not None


def verifyKWZFSID(input_fsid):
    """
    Verifies that a KWZ format FSID is valid via regex
    """
    return fullmatch("(00|10|12|14)[0-9A-F]{14}[0159][0-9A-F](00)?", input_fsid) is not None


def verifyKWZFilename(file_name):
    """
    Verifies that a KWZ format file name is valid via regex
    """
    return fullmatch(r"[a-z0-5]{28}(\.kwz)?", file_name) is not None


def verifyPPMFilename(name):
    """
    Verifies that a PPM format file name is valid via regex
    """
    return fullmatch(r"[0-9A-F]{6}_[0-9A-F]{13}_[0-9]{3}(\.ppm)?", name) is not None


def verifyPPMFilesystemFilename(name):
    """
    Verifies that a PPM format filesystem file name is valid via regex
    Filenames in the filesystem (outside of file meta) have the first character used as a checksum
    """
    return fullmatch(r"[0-9A-Z][0-9A-F]{5}_[0-9A-F]{13}_[0-9]{3}(\.ppm)?", name) is not None


def convertKWZFSIDToPPM(input_fsid):
    """
    Converts KWZ format FSIDs to PPM format.
    KWZ format FSIDs must be 18 or 20 characters.
    Any invalid input will be returned without modification.
    - e.g. if a PPM format FSID is used as the input or the length is invalid
    """
    output_fsid = ""

    # Clean up input
    input_fsid = str(input_fsid).strip().upper()

    if verifyKWZFSID(input_fsid):
        # Trim the first byte of the FSID
        # FSIDs from KWZ files have an extra null(?) byte at the end, trim it if it exists
        if len(input_fsid) == 20:
            input_fsid = input_fsid[2:-2]
        else:
            input_fsid = input_fsid[2:]

        # Invert the FSID then split into byte sized chunks
        string_list = wrap(input_fsid[::-1], 2)

        # Invert each byte and append to the output string
        for i in range(len(string_list)):
            output_fsid += string_list[i][::-1]
    else:
        output_fsid = input_fsid

    return output_fsid


def convertPPMtoKWZ(input_fsid):
    """
    Converts PPM format FSIDs to KWZ format
    The first byte appears to be useless, as all versions (00, 10, 12, 14) refer to the same user
    This returns the FSID with 00 as the leading byte by default
    - Once/if the purpose of this byte is discovered, it will be modified
    The trailing null byte is also included
    Any invalid input will be returned without modification.
    - e.g. if a PPM format FSID is used as the input or the length is invalid
    """

    # Clean up input
    output_fsid = str(input_fsid).strip().upper()

    if verifyPPMFSID(input_fsid):
        # Invert the FSID then split into byte sized chunks
        string_list = wrap(input_fsid[::-1], 2)

        # Invert each byte and append to the output string
        for i in range(len(string_list)):
            output_fsid += string_list[i][::-1]

        output_fsid = "00" + output_fsid + "00"

    return output_fsid


def unpackKWZFilename(input_filename):
    """
    Decodes a KWZ format filename to a string of its decoded hex bytes.
    Any invalid input that doesn't match the filename regex will be returned without modification.
    """
    # Clean up input
    output_filename = str(input_filename).strip().upper()

    if verifyKWZFilename(output_filename):
        # Convert custom base-32 encoded string to the standard base-32 alphabet
        translated = output_filename.translate(KWZ_FSID_trans)

        # Add padding to allow for decoding
        output_filename = b32decode(translated + "====").hex().upper()
    else:
        # Return without modification if verification fails
        output_filename = input_filename

    return output_filename


# ---------------------------------------------------------------------------
# Strict validators
# ---------------------------------------------------------------------------


def isValidPPMFSID(input_fsid):
    """
    Strict PPM FSID validator: the whole string must be a 16-character FSID.
    """
    if not isinstance(input_fsid, str):
        return False
    return _STRICT_PPM_FSID_RE.match(input_fsid) is not None


def isValidPPMFilename(name):
    """
    Strict PPM filename validator (no extension), e.g. `XXXXXX_XXXXXXXXXXXXX_000`.
    """
    if not isinstance(name, str):
        return False
    return _STRICT_PPM_FILENAME_RE.match(name) is not None


def isValidPPMFilesystemFilename(name):
    """
    Strict variant of `verifyPPMFilesystemFilename`: the first character is a
    checksum (any 0-9 / A-Z), the remainder is hex.
    """
    if not isinstance(name, str):
        return False
    return _STRICT_PPM_FS_FILENAME_RE.match(name) is not None


# ---------------------------------------------------------------------------
# 2000-epoch timestamps
# ---------------------------------------------------------------------------
# Flipnote files and Flipnote Hatena count seconds from 2000-01-01 00:00:00.

# 2000-01-01T00:00:00 as Unix seconds (since 1970-01-01).
HATENA_EPOCH_UNIX = 946684800


def hatenaEpochToUnix(seconds):
    """Convert a 2000-epoch second count to Unix seconds."""
    return int(seconds) + HATENA_EPOCH_UNIX


def unixToHatenaEpoch(unix_seconds):
    """Convert Unix seconds to a 2000-epoch second count."""
    return int(unix_seconds) - HATENA_EPOCH_UNIX

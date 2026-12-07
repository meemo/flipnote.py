"""
Signature verification in pure Python (hashlib + pow), used when libugomemo
is not available. Same checks as rsa_verify_signature() in libugomemo:
strict PKCS#1 v1.5 padding with the public keys built into the apps.
"""
import hashlib

_PUBLIC_EXPONENT = 65537

# Public moduli (verification only), same values as libugomemo's keys.c
_PPM_MODULUS = int(
    "c23cbc132faa127e5bfe823cb08bfb0cd13501f74c6a3afb82a6376e1138cfa0"
    "dd85c0c79bc4d8dd288a875320eee00beb43a04325cea02946d9d44dbb046668"
    "08f1f8f734116fecc033a33d1231f043a04006bd2ed93705ef11a0dae43d3015"
    "b3f407db550f753637eb356a347fb50f99f7efd55be2c664e4d410ad6af67107", 16)
_KWZ_MODULUS = int(
    "baffb31c05d7bdb6ed46ac400c378902b5f66fd44cc63dd3faaa51837167204f"
    "e3794ded8fb7a80f3b0c76e63e0ff513f424a73fe407618fef7f49f996a5fdb3"
    "a963a19026c94babbb28f57b9060f9f90312eff23c43d08ea85bcb2c02c982f8"
    "4c400e26f7a8a54071f5f750c5427a278279a0213f226d6416b9465bea6e0118"
    "879adde6994c8dccef1b23f271ddc1927e8387246d5fa04690b08e5a68aa80a4"
    "1ab1b73bf0a8c86e75c66d0164b244c04c96776f9119d54c33537d35cb398747"
    "4a10888272942c24c7f3bb8b0483ff9ec9abe3f6e7433f2adaba7f1f254efb4c"
    "a347a995af4357e403c943eeab889986837b7754e95d84a3fb6931c3516fa191", 16)

# ASN.1 DigestInfo prefixes
_SHA1_PREFIX = bytes.fromhex("3021300906052b0e03021a05000414")
_SHA256_PREFIX = bytes.fromhex("3031300d060960864801650304020105000420")


def _verify(signed, signature, modulus, prefix, digest):
    size = len(signature)
    value = int.from_bytes(signature, "big")
    if value >= modulus:
        return False
    block = pow(value, _PUBLIC_EXPONENT, modulus).to_bytes(size, "big")
    tail = prefix + digest
    expected = b"\x00\x01" + b"\xff" * (size - len(tail) - 3) + b"\x00" + tail
    return block == expected


def verify_ppm(data):
    """True if the RSA-1024/SHA-1 signature at the end of a PPM file is valid."""
    if len(data) < 144:
        return False
    return _verify(data[:-144], data[-144:-16], _PPM_MODULUS, _SHA1_PREFIX,
                   hashlib.sha1(data[:-144]).digest())


def verify_kwz(data):
    """True if the RSA-2048/SHA-256 signature at the end of a KWZ file is valid."""
    if len(data) < 256:
        return False
    return _verify(data[:-256], data[-256:], _KWZ_MODULUS, _SHA256_PREFIX,
                   hashlib.sha256(data[:-256]).digest())

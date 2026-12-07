"""
Build script: metadata lives in pyproject.toml, this file only adds the
compilation of the bundled libugomemo C library.

The library is compiled from lib/libugomemo with the same C compiler
setuptools would use for an extension module, straight into the build
directory. It has no external dependencies in this configuration (gzip is
handled in Python), so a C compiler is all that is needed. If compiling
fails the package still installs and runs in pure Python.

Environment:
    FLIPNOTE_REQUIRE_NATIVE=1   fail the build instead of falling back to pure Python
"""
import glob
import os
import sys

from setuptools import setup
from setuptools.command.build_py import build_py
from setuptools.command.bdist_wheel import bdist_wheel

HERE = os.path.dirname(os.path.abspath(__file__))
LIBUGOMEMO_DIR = os.path.join(HERE, "lib", "libugomemo")

# Only what the Python bindings use: no encoders, no BMP/WAV/directory code
NATIVE_SOURCES = [
    "crypto.c", "errors.c", "io.c", "keys.c", "str.c",
    "kwz.c", "kwz_audio.c", "kwz_video.c",
    "ppm.c", "ppm_audio.c", "ppm_video.c",
]

# Functions flipnote/_native.py binds (needed as an export list on Windows)
NATIVE_EXPORTS = [
    "ugomemo_version", "ugomemo_free",
    "ppm_open_mem", "ppm_close", "ppm_decode_frame", "ppm_decode_track_alloc", "ppm_get_signature_valid",
    "kwz_open_mem", "kwz_close", "kwz_decode_frame", "kwz_decode_track_alloc", "kwz_get_signature_valid",
]

NATIVE_MACROS = [("UGOMEMO_NO_ZLIB", None), ("UGOMEMO_QUIET", None)]


def native_library_name():
    if sys.platform == "darwin":
        return "libugomemo.dylib"
    if sys.platform == "win32":
        return "ugomemo.dll"
    return "libugomemo.so"


class BuildWithNative(build_py):
    """build_py that also compiles libugomemo into the built package."""

    def run(self):
        super().run()

        package_dir = os.path.join(self.build_lib, "flipnote")
        if getattr(self, "editable_mode", False) or not os.path.isdir(package_dir):
            # Editable installs use the checkout: run `make shared` in lib/libugomemo instead
            return

        # Never let a library from an earlier build (possibly for another
        # machine) survive into this one.
        for stale in glob.glob(os.path.join(package_dir, "*ugomemo.*")):
            os.remove(stale)

        error = None
        try:
            self._compile_native(os.path.join(package_dir, native_library_name()))
        except Exception as e:  # compiler missing, compile error, link error...
            error = "%s: %s" % (type(e).__name__, e)
            for partial in glob.glob(os.path.join(package_dir, "*ugomemo.*")):
                os.remove(partial)
            if os.environ.get("FLIPNOTE_REQUIRE_NATIVE"):
                raise RuntimeError("libugomemo failed to build and FLIPNOTE_REQUIRE_NATIVE is set: " + error)
            print("WARNING: could not build libugomemo (%s). flipnote will run in pure Python, "
                  "which is much slower." % error, file=sys.stderr)

        # Lets flipnote.NATIVE_UNAVAILABLE_REASON say why there is no library
        with open(os.path.join(package_dir, "_build_info.py"), "w", encoding="utf-8") as f:
            f.write("# Written at build time by setup.py\n")
            f.write("NATIVE_BUILD_ERROR = %r\n" % (error,))

    def _compile_native(self, output_path):
        from setuptools._distutils.ccompiler import new_compiler
        from setuptools._distutils.sysconfig import customize_compiler

        source_dir = os.path.join(LIBUGOMEMO_DIR, "src")
        sources = [os.path.join(source_dir, name) for name in NATIVE_SOURCES]
        missing = [s for s in sources if not os.path.isfile(s)]
        if missing:
            raise FileNotFoundError(
                "libugomemo sources not found (%s). In a git checkout run "
                "'git submodule update --init'." % os.path.relpath(missing[0], HERE))

        compiler = new_compiler()
        customize_compiler(compiler)
        msvc = compiler.compiler_type == "msvc"

        build_temp = os.path.join(self.get_finalized_command("build").build_temp, "libugomemo")
        # Relative paths keep the object files under build_temp
        rel_sources = [os.path.relpath(s, HERE) for s in sources]
        objects = compiler.compile(
            rel_sources,
            output_dir=build_temp,
            include_dirs=[os.path.join(LIBUGOMEMO_DIR, "include")],
            macros=NATIVE_MACROS,
            extra_postargs=["/O2"] if msvc else ["-std=c99", "-O3"],
        )
        compiler.link_shared_object(
            objects,
            output_path,
            export_symbols=NATIVE_EXPORTS if msvc else None,
            build_temp=build_temp,
        )


class PlatformWheel(bdist_wheel):
    """Tag wheels for the platform they were built on.

    The wheel carries a compiled libugomemo, so it must never be tagged
    py3-none-any: pip would then install one machine's binary everywhere.
    The library is loaded with ctypes, so it does not depend on the Python
    version or ABI.
    """

    def finalize_options(self):
        super().finalize_options()
        self.root_is_pure = False

    def get_tag(self):
        _, _, plat = super().get_tag()
        return "py3", "none", plat


setup(cmdclass={"build_py": BuildWithNative, "bdist_wheel": PlatformWheel})

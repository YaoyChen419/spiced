"""Rebuild only Drive against the existing PPO dependencies; no installs/downloads."""
import argparse
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import sysconfig

import numpy

root = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--deps-root", type=Path, default=root,
                    help="Directory already containing raylib-5.5_linux_amd64 and inih-r62")
args = parser.parse_args()
if not sys.platform.startswith("linux"):
    parser.error("Use the existing Linux/WSL PPO Python environment")
deps = args.deps_root.resolve()
raylib = deps / "raylib-5.5_linux_amd64"
inih = deps / "inih-r62"
required = (raylib / "include/raylib.h", raylib / "lib/libraylib.a", inih / "ini.c", inih / "ini.h")
missing = [str(path) for path in required if not path.is_file()]
if missing:
    parser.error("Missing existing PPO build dependencies; use --deps-root. No downloads attempted: " + ", ".join(missing))
compiler = shlex.split(os.environ.get("CC", "gcc"))
if not compiler or shutil.which(compiler[0]) is None:
    parser.error("Use the existing PPO C compiler via CC")
source = root / "pufferlib/ocean/drive"
output = source / ("binding" + sysconfig.get_config_var("EXT_SUFFIX"))
temporary = output.with_suffix(output.suffix + ".tmp")
command = compiler + ["-shared", "-fPIC", "-O2", "-flto", "-fwrapv", "-D_GNU_SOURCE",
    "-DNPY_NO_DEPRECATED_API=NPY_1_7_API_VERSION", "-DPLATFORM_DESKTOP",
    '-DINI_START_COMMENT_PREFIXES="#"', '-DINI_INLINE_COMMENT_PREFIXES="#"']
for include in (sysconfig.get_path("include"), numpy.get_include(), raylib / "include", inih):
    command += ["-I", str(include)]
probe = subprocess.run(compiler + ["-E", "-x", "c", "-"], input=
    '#if defined(__has_include)\n#if __has_include(<EGL/egl.h>)\nDRIVE_BUILD_EGL\n#endif\n#endif\n',
    text=True, capture_output=True, check=True)
command += [str(source / "binding.c"), str(inih / "ini.c"), str(raylib / "lib/libraylib.a")]
if "DRIVE_BUILD_EGL" in probe.stdout:
    # Match main: only the EGL path directly references GL symbols.
    command += ["-lEGL", "-lGL"]
command += ["-lm", "-ldl", "-lpthread", "-o", str(temporary)]
subprocess.run(command, cwd=root, check=True)
temporary.replace(output)
print("Built only Drive:", output)

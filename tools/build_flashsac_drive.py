"""Rebuild only the Drive extension with the currently active Python/NumPy.

Run from the existing, working SPiCED installation. This does not rebuild Torch
extensions, install dependencies, change simulation sources or disable rendering.
"""
import os
from pathlib import Path
import shlex
import subprocess
import sys
import sysconfig

import numpy as np


def main():
    if sys.platform != 'linux':
        raise SystemExit('This build entry targets the Linux AutoDL/WSL installation')
    root = Path(__file__).resolve().parents[1]
    raylib = root / 'raylib-5.5_linux_amd64'
    inih = root / 'inih-r62'
    required = [raylib / 'include/raylib.h', raylib / 'lib/libraylib.a',
                inih / 'ini.c', inih / 'ini.h']
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise SystemExit('Missing existing build libraries; see docs/flashsac_autodl.md:\n'
                         + '\n'.join(missing))
    output = root / 'pufferlib/ocean/drive' / ('binding' + sysconfig.get_config_var('EXT_SUFFIX'))
    temporary = output.with_name(output.name + '.tmp')
    command = shlex.split(os.environ.get('CC', 'gcc')) + [
        '-shared', '-fPIC', '-O2', '-flto', '-fwrapv', '-D_GNU_SOURCE',
        '-DNPY_NO_DEPRECATED_API=NPY_1_7_API_VERSION', '-DPLATFORM_DESKTOP',
        '-DINI_START_COMMENT_PREFIXES="#"', '-DINI_INLINE_COMMENT_PREFIXES="#"',
        '-I', sysconfig.get_paths()['include'], '-I', np.get_include(),
        '-I', str(raylib / 'include'), '-I', str(inih),
        str(root / 'pufferlib/ocean/drive/binding.c'), str(inih / 'ini.c'),
        str(raylib / 'lib/libraylib.a'),
        '-lEGL', '-lGL', '-lX11', '-lm', '-ldl', '-lpthread', '-lrt',
        '-o', str(temporary),
    ]
    print('Building for:', sys.executable)
    print(shlex.join(command), flush=True)
    subprocess.run(command, cwd=root, check=True)
    temporary.replace(output)
    print('Built:', output)


if __name__ == '__main__':
    main()

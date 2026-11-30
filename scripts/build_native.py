"""Build the unmodified C/OpenMP kernels locally; no binaries are downloaded."""
import argparse
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cc', default=os.environ.get('CC', 'gcc'),
                        help='Linux C compiler executable (default: CC or gcc)')
    parser.add_argument('--visual-studio-root', help='Optional Windows Visual Studio installation')
    args = parser.parse_args()
    system = platform.system()
    if system == 'Windows':
        shell = shutil.which('powershell') or shutil.which('pwsh')
        if not shell:
            parser.error('PowerShell is required for the MSVC build adapter')
        command = [shell, '-NoProfile', '-ExecutionPolicy', 'Bypass', '-File',
                   str(ROOT / 'scripts/build_fast_kernels_windows.ps1')]
        if args.visual_studio_root:
            command += ['-VisualStudioRoot', args.visual_studio_root]
        destination = ROOT / 'models/libfast_kernels.dll'
    elif system == 'Linux':
        compiler = shutil.which(args.cc)
        if not compiler:
            parser.error('Install GCC with OpenMP support, or pass --cc /path/to/gcc')
        destination = ROOT / 'models/libfast_kernels.so'
        command = [compiler, '-O3', '-std=c99', '-fopenmp', '-shared', '-fPIC',
                   str(ROOT / 'models/fast_kernels.c'), '-o', str(destination), '-lm']
    elif system == 'Darwin':
        parser.error('macOS is not a validated build target. Use Linux/WSL or Windows; '
                     'Apple Clang does not include the required OpenMP runtime by default.')
    else:
        parser.error('Supported build targets are Windows (MSVC x64) and Linux (GCC/OpenMP)')
    subprocess.run(command, cwd=ROOT, check=True)
    # Loading in a separate process avoids retaining a Windows lock on the DLL.
    subprocess.run([sys.executable, '-c',
                    'import ctypes,sys; ctypes.CDLL(sys.argv[1])', str(destination)],
                   cwd=ROOT, check=True)
    print(json.dumps({'status': 'built_and_load_checked',
                      'platform': system, 'library': str(destination.relative_to(ROOT))}))


if __name__ == '__main__':
    main()

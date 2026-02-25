from distutils.command.build import build
import os
from torch.utils.cpp_extension import load
from pathlib import Path
import shutil
import subprocess
import sys

_src_path = os.path.dirname(os.path.abspath(__file__))
_build_dir = Path(_src_path) / 'tmp_build'
_build_dir.mkdir(parents=True, exist_ok=True)

def _ensure_msvc_env_on_windows() -> None:
    if os.name != 'nt':
        return

    if shutil.which('cl'):
        return

    vcvars = r"C:\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
    if not os.path.exists(vcvars):
        raise RuntimeError(f"MSVC environment not found. Expected vcvars64.bat at: {vcvars}")

    out = subprocess.check_output(
        ['cmd', '/d', '/s', '/c', f'call {vcvars} >nul && set'],
        text=True,
        encoding='utf-8',
        errors='ignore',
    )
    for line in out.splitlines():
        if '=' not in line:
            continue
        k, v = line.split('=', 1)
        if k and v is not None:
            os.environ[k] = v

    if not shutil.which('cl'):
        raise RuntimeError("Failed to initialize MSVC environment: cl.exe still not found on PATH")


def _ensure_cuda_env_on_windows() -> None:
    if os.name != 'nt':
        return

    preferred = r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.4"
    cuda_home = preferred if os.path.isdir(preferred) else os.environ.get('CUDA_HOME')
    if cuda_home:
        os.environ['CUDA_HOME'] = cuda_home

    if cuda_home:
        nvcc = os.path.join(cuda_home, 'bin', 'nvcc.exe')
        if os.path.isfile(nvcc):
            os.environ['PATH'] = os.path.join(cuda_home, 'bin') + os.pathsep + os.environ.get('PATH', '')


def _ensure_ninja_on_windows() -> None:
    if os.name != 'nt':
        return

    if shutil.which('ninja'):
        return

    env_root = Path(sys.executable).parent
    scripts = env_root / 'Scripts'
    if scripts.is_dir():
        os.environ['PATH'] = str(scripts) + os.pathsep + os.environ.get('PATH', '')


_ensure_cuda_env_on_windows()

_ensure_ninja_on_windows()

_ensure_msvc_env_on_windows()

if os.name == 'nt':
    _extra_cflags = ['/O2']
    _extra_cuda_cflags = [
        '-O3',
        '-allow-unsupported-compiler',
        '-U__CUDA_NO_HALF_OPERATORS__',
        '-U__CUDA_NO_HALF_CONVERSIONS__',
        '-U__CUDA_NO_HALF2_OPERATORS__',
    ]
else:
    _extra_cflags = ['-O3', '-std=c++14', '-std=c++17']
    _extra_cuda_cflags = [
        '-O3', '-std=c++14', '-std=c++17', '-allow-unsupported-compiler',
        '-U__CUDA_NO_HALF_OPERATORS__', '-U__CUDA_NO_HALF_CONVERSIONS__', '-U__CUDA_NO_HALF2_OPERATORS__',
    ]

_backend = load(name='_hash_encoder',
                extra_cflags=_extra_cflags,
                extra_cuda_cflags=_extra_cuda_cflags,
                sources=[os.path.join(_src_path, 'src', f) for f in [
                    'hashencoder.cu',
                    'bindings.cpp',
                ]],
                build_directory=str(_build_dir),
                verbose=True,
                )

__all__ = ['_backend']
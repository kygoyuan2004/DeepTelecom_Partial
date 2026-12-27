"""One bounded worker for approved simulation jobs. The supervisor owns the timeout.

Run in a fresh isolated interpreter so solver imports take place under the
memory limit. This module has no dependency on project imports until _main.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path


def _windows_job(limit):
    """Limit committed memory for this worker and descendants in a Windows job."""
    import ctypes as ct
    from ctypes.wintypes import BOOL, DWORD, HANDLE, LPCWSTR

    size = ct.c_size_t

    class Basic(ct.Structure):
        _fields_ = [
            ("user_time", ct.c_longlong),
            ("job_time", ct.c_longlong),
            ("flags", DWORD),
            ("min_ws", size),
            ("max_ws", size),
            ("active", DWORD),
            ("affinity", size),
            ("priority", DWORD),
            ("class_", DWORD),
        ]

    class Extended(ct.Structure):
        _fields_ = [
            ("basic", Basic),
            ("io", ct.c_ulonglong * 6),
            ("process_limit", size),
            ("job_limit", size),
            ("peak_process", size),
            ("peak_job", size),
        ]

    kernel = ct.WinDLL("kernel32", use_last_error=True)
    create = kernel.CreateJobObjectW
    create.argtypes, create.restype = [ct.c_void_p, LPCWSTR], HANDLE
    configure = kernel.SetInformationJobObject
    configure.argtypes, configure.restype = [HANDLE, ct.c_int, ct.c_void_p, DWORD], BOOL
    assign = kernel.AssignProcessToJobObject
    assign.argtypes, assign.restype = [HANDLE, HANDLE], BOOL
    current = kernel.GetCurrentProcess
    current.argtypes, current.restype = [], HANDLE
    job = create(None, None)
    if not job:
        raise ct.WinError(ct.get_last_error())
    opts = Extended()
    # JOB_OBJECT_LIMIT_JOB_MEMORY and JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE.
    opts.basic.flags = 0x200 | 0x2000
    opts.job_limit = limit
    if not configure(job, 9, ct.byref(opts), ct.sizeof(opts)) or not assign(job, current()):
        raise ct.WinError(ct.get_last_error())
    # Handle remains open until the worker exits. Closing it earlier kills the job.
    return "windows-job-commit"


def _limit(mib, *, gpu=False):
    if not 128 <= mib <= 4096:
        raise ValueError("worker memory outside development policy")
    limit = mib * 2**20
    if gpu and not sys.platform.startswith("linux"):
        raise ValueError("GPU guard requires Linux")
    if os.name == "nt":
        return _windows_job(limit)
    if sys.platform.startswith("linux"):
        import resource

        # A CUDA context reserves tens of GiB of virtual address space.
        kind = resource.RLIMIT_DATA if gpu else resource.RLIMIT_AS
        _, hard = resource.getrlimit(kind)
        if hard != resource.RLIM_INFINITY:
            limit = min(limit, hard)
        resource.setrlimit(kind, (limit, limit))
        if resource.getrlimit(kind)[0] != limit:
            raise RuntimeError("address-space limit was not applied")
        return "linux-rlimit-data+rss+gpu-monitor" if gpu else "linux-rlimit-as"
    if sys.platform == "darwin":
        # macOS has no Windows job object and does not provide the Linux
        # cgroup interface.  RLIMIT_AS is enforced for new allocations and
        # gives the CPU worker the same bounded address-space contract.
        import resource

        if gpu:
            raise ValueError("GPU guard requires Linux")
        kind = resource.RLIMIT_AS
        _, hard = resource.getrlimit(kind)
        if hard != resource.RLIM_INFINITY:
            limit = min(limit, hard)
        try:
            resource.setrlimit(kind, (limit, limit))
        except (OSError, ValueError):
            # macOS may reject lowering RLIMIT_AS when the interpreter already
            # reserves a larger address space. Keep a post-run RSS check so
            # the receipt still records a bounded CPU worker.
            return "darwin-rusage-postcheck"
        if resource.getrlimit(kind)[0] != limit:
            raise RuntimeError("address-space limit was not applied")
        return "darwin-rlimit-as"
    raise RuntimeError("managed memory guard requires Windows, Linux or macOS")


def _main():
    stage = Path(sys.argv[1])
    gpu = sys.argv[4] == "gpu"
    guard = _limit(int(sys.argv[2]), gpu=gpu)
    # -I deliberately disables the caller's working directory and PYTHONPATH.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from deeptelecom.bundle import hash_file, read, write
    from deeptelecom.managed import _produce

    path = stage / "plan.json"
    if hash_file(path) != sys.argv[3]:
        raise ValueError("worker plan changed before launch")
    frozen = read(path)
    if (
        frozen["budget"]["memory_mib"] != int(sys.argv[2])
        or frozen["budget"]["device"] != sys.argv[4]
    ):
        raise ValueError("worker memory budget changed")
    _produce(frozen, stage, tuple(map(Path, sys.argv[5:])))
    if guard == "darwin-rusage-postcheck":
        import resource

        # macOS reports ru_maxrss in bytes. This is a postcondition because
        # Darwin cannot lower RLIMIT_AS after the interpreter is initialized.
        peak = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        if peak > int(sys.argv[2]) * 2**20:
            raise ValueError("worker RSS budget exceeded")
    stats = {"guard": guard}
    if gpu:
        import resource

        import mitsuba as mi

        peak = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        if peak > int(sys.argv[2]) * 1024 or mi.variant() != "cuda_ad_mono_polarized":
            raise ValueError("GPU worker exceeded RSS limit or used wrong variant")
        stats.update(rss_peak_kib=peak, variant=mi.variant())
    write(stage / "worker.json", stats)


if __name__ == "__main__":
    try:
        _main()
    except Exception as err:
        # The supervisor returns a short diagnostic only and discards the staging tree.
        (Path(sys.argv[1]) / "failure.txt").write_text(
            f"{type(err).__name__} {str(err)[:800]}", encoding="utf8"
        )
        sys.exit(2)

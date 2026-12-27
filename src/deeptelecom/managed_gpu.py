"""Single visible NVIDIA device. Only the gateway's own worker may be terminated."""

from __future__ import annotations

import csv
import os
import re
import subprocess
import sys
import time

from .bundle import read, write
from .scenes import digest


def _smi(device, query):
    result = subprocess.run(
        ["nvidia-smi", "-i", device, "--query-" + query, "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        timeout=5,
        check=False,
    )
    if result.returncode:
        raise ValueError("NVIDIA monitoring is unavailable for the selected device")
    return list(csv.reader(result.stdout.splitlines(), skipinitialspace=True))


def _samples(uuid):
    rows = _smi(uuid, "compute-apps=pid,used_memory")
    if any(len(row) != 2 or not all(value.isdigit() for value in row) for row in rows):
        raise ValueError("per-process GPU usage unavailable")
    return {int(pid): int(mib) for pid, mib in rows}


def authorize():
    if not sys.platform.startswith("linux"):
        raise ValueError("managed GPU jobs require a Linux NVIDIA host")
    if os.environ.get("DEEPTELECOM_GPU") != "1":
        raise ValueError("host must authorize GPU execution with DEEPTELECOM_GPU=1")
    selected = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not re.fullmatch(r"[0-9]{1,3}|GPU-[0-9a-fA-F-]{36}", selected):
        raise ValueError("operator must select one GPU in CUDA_VISIBLE_DEVICES")
    return selected


def account(before, current):
    # In PID namespaces the driver can report host PIDs. Count every new
    # compute context, rather than charging a fall in another process' VRAM as a credit.
    return sum(mib for pid, mib in current.items() if pid not in before)


def inspect(limit):
    rows = _smi(authorize(), "gpu=uuid,name,driver_version,memory.free,memory.total")
    if len(rows) != 1 or len(rows[0]) != 5:
        raise ValueError("expected exactly one NVIDIA device")
    uuid, model, driver, free, total = rows[0]
    if (
        not re.fullmatch("GPU-[a-fA-F0-9-]{36}", uuid)
        or not free.isdigit()
        or not total.isdigit()
        or int(free) < limit + 512
    ):
        raise ValueError("GPU free-memory reserve not met")
    return uuid, dict(
        model=model,
        driver=driver,
        uuid_sha256=digest(uuid.encode()),
        free_mib=int(free),
        total_mib=int(total),
        budget_mib=limit,
    )


def run_bounded(cmd, env, stage, budget):
    limit = budget["gpu_memory_mib"]
    uuid, info = inspect(limit)
    env["CUDA_VISIBLE_DEVICES"] = uuid
    initial = _samples(uuid)
    peak = samples = 0
    begin = time.monotonic()
    with subprocess.Popen(
        cmd,
        cwd=stage,
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    ) as child:
        try:
            while child.poll() is None:
                charge = account(initial, _samples(uuid))
                peak = max(peak, charge)
                samples += 1
                if charge > limit:
                    raise ValueError("GPU memory budget exceeded")
                if time.monotonic() - begin > budget["wall_s"]:
                    raise ValueError("worker wall clock budget exceeded")
                try:
                    child.wait(timeout=0.04)
                except subprocess.TimeoutExpired:
                    pass
        finally:
            if child.poll() is None:
                child.kill()
                child.wait()
    elapsed = time.monotonic() - begin
    if child.returncode == 0:
        if not samples or not peak:
            raise ValueError("no observed CUDA allocation for GPU request")
        file = stage / "worker.json"
        worker = read(file)
        worker["gpu"] = dict(
            **info,
            samples=samples,
            sampled_peak_mib=peak,
            method="new-compute-contexts-on-selected-device",
        )
        write(file, worker)
    return child.returncode, elapsed


def validate_worker(worker, budget):
    if set(worker) != {"guard", "rss_peak_kib", "gpu", "variant"}:
        raise ValueError("GPU guard record incomplete")
    gpu = worker["gpu"]
    fields = {
        "model",
        "driver",
        "uuid_sha256",
        "free_mib",
        "total_mib",
        "samples",
        "sampled_peak_mib",
        "budget_mib",
        "method",
    }
    if (
        worker["guard"] != "linux-rlimit-data+rss+gpu-monitor"
        or worker["variant"] != "cuda_ad_mono_polarized"
        or type(worker["rss_peak_kib"]) is not int
        or not 0 < worker["rss_peak_kib"] <= budget["memory_mib"] * 1024
        or not isinstance(gpu, dict)
        or set(gpu) != fields
        or not all(
            type(gpu[k]) is int
            for k in ("budget_mib", "samples", "total_mib", "free_mib", "sampled_peak_mib")
        )
        or not re.fullmatch("[0-9a-f]{64}", gpu["uuid_sha256"])
        or not gpu["model"]
        or not gpu["driver"]
        or gpu["method"] != "new-compute-contexts-on-selected-device"
        or gpu["samples"] < 1
        or gpu["budget_mib"] != budget["gpu_memory_mib"]
        or not 0 < gpu["sampled_peak_mib"] <= gpu["budget_mib"]
        or not gpu["budget_mib"] + 512 <= gpu["free_mib"] <= gpu["total_mib"]
    ):
        raise ValueError("GPU worker outside approved resource policy")

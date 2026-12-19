"""Performance measures of one step, taken from the database container.

- time: client clock (perf_counter) around the step only;
- CPU time: the db container's cgroup counter (cpu.stat usage_usec, the one `podman stats` shows), summed over
  all cores; the client shares the db container's PID namespace and the host cgroup namespace to reach it;
- RAM peak: maximum of the cgroup's memory.current minus inactive_file (private memory plus active page cache,
  the `podman stats` definition), sampled every 5 ms during the step plus at its start and end.

If the cgroup files cannot be read, the ClickHouse server process is measured with psutil instead (CPU time and
RSS); the source is recorded with every measurement.
"""
import os
import threading
import time

import psutil

CGROUP_ROOT = "/sys/fs/cgroup"
SAMPLE_S = 0.005


def _server_process():
    for p in psutil.process_iter(["name", "cmdline"]):
        try:
            name = p.info["name"] or ""
            cmd = " ".join(p.info["cmdline"] or [])
            if name.startswith("clickhouse") and "server" in (name + cmd) and "client" not in name:
                return p
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    return None


def _read_kv(path):
    out = {}
    with open(path) as f:
        for line in f:
            parts = line.split()
            if len(parts) == 2:
                out[parts[0]] = int(parts[1])
    return out


class CgroupV2:
    source = "cgroup"

    def __init__(self, path):
        self.path = path
        self.cpu_usec()
        self.mem_bytes()

    def cpu_usec(self):
        return _read_kv(os.path.join(self.path, "cpu.stat"))["usage_usec"]

    def mem_bytes(self):
        with open(os.path.join(self.path, "memory.current")) as f:
            current = int(f.read())
        inactive = _read_kv(os.path.join(self.path, "memory.stat")).get("inactive_file", 0)
        return max(current - inactive, 0)


class CgroupV1:
    source = "cgroup-v1"

    def __init__(self, cpu_path, mem_path):
        self.cpu_path, self.mem_path = cpu_path, mem_path
        self.cpu_usec()
        self.mem_bytes()

    def cpu_usec(self):
        with open(os.path.join(self.cpu_path, "cpuacct.usage")) as f:
            return int(f.read()) // 1000

    def mem_bytes(self):
        with open(os.path.join(self.mem_path, "memory.usage_in_bytes")) as f:
            usage = int(f.read())
        inactive = _read_kv(os.path.join(self.mem_path, "memory.stat")).get("total_inactive_file", 0)
        return max(usage - inactive, 0)


class ProcessMeter:
    source = "psutil"

    def __init__(self, proc):
        self.proc = proc

    def _procs(self):
        try:
            return [self.proc] + self.proc.children(recursive=True)
        except psutil.NoSuchProcess:
            return []

    def cpu_usec(self):
        total = 0.0
        for p in self._procs():
            try:
                t = p.cpu_times()
                total += t.user + t.system
            except psutil.NoSuchProcess:
                pass
        return int(total * 1e6)

    def mem_bytes(self):
        total = 0
        for p in self._procs():
            try:
                total += p.memory_info().rss
            except psutil.NoSuchProcess:
                pass
        return total


def _cgroup_meter(pid):
    v2, v1 = None, {}
    with open(f"/proc/{pid}/cgroup") as f:
        for line in f:
            hid, controllers, path = line.rstrip("\n").split(":", 2)
            if hid == "0" and controllers == "":
                v2 = path
            for c in controllers.split(","):
                v1[c] = path
    if v2 is not None and ".." not in v2 and v2 != "/":
        return CgroupV2(CGROUP_ROOT + v2)
    if "cpuacct" in v1 and "memory" in v1:
        cpu = next(os.path.join(CGROUP_ROOT, d) for d in ("cpuacct", "cpu,cpuacct")
                   if os.path.isdir(os.path.join(CGROUP_ROOT, d)))
        return CgroupV1(cpu + v1["cpuacct"], os.path.join(CGROUP_ROOT, "memory") + v1["memory"])
    raise OSError("database cgroup not visible")


class Measurement:
    def __init__(self, time_ms, cpu_ms, ram_peak_mb, source):
        self.time_ms = time_ms
        self.cpu_ms = cpu_ms
        self.ram_peak_mb = ram_peak_mb
        self.source = source

    @property
    def cores(self):
        return self.cpu_ms / self.time_ms if self.time_ms > 0 and self.cpu_ms is not None else None


class DbMeter:
    def __init__(self):
        self.meter = None
        proc = _server_process()
        if proc is None:
            return
        try:
            self.meter = _cgroup_meter(proc.pid)
        except (OSError, KeyError, ValueError, StopIteration):
            self.meter = ProcessMeter(proc)

    @property
    def source(self):
        return self.meter.source if self.meter else "none"

    def measure(self, fn):
        """Run fn() and return (its result, Measurement)."""
        if self.meter is None:
            start = time.perf_counter()
            result = fn()
            return result, Measurement((time.perf_counter() - start) * 1000, None, None, "none")

        peak = [self.meter.mem_bytes()]
        stop = threading.Event()

        def sample():
            while not stop.wait(SAMPLE_S):
                try:
                    peak[0] = max(peak[0], self.meter.mem_bytes())
                except OSError:
                    pass

        sampler = threading.Thread(target=sample, daemon=True)
        sampler.start()
        cpu0 = self.meter.cpu_usec()
        start = time.perf_counter()
        try:
            result = fn()
        finally:
            elapsed = time.perf_counter() - start
            cpu1 = self.meter.cpu_usec()
            stop.set()
            sampler.join()
        peak[0] = max(peak[0], self.meter.mem_bytes())
        return result, Measurement(elapsed * 1000, (cpu1 - cpu0) / 1000, peak[0] / 2**20, self.meter.source)

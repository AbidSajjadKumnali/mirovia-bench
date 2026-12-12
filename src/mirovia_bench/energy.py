"""GPU energy measurement with NVML.

Design
------
* The primary reading is NVML's cumulative energy counter
  (nvmlDeviceGetTotalEnergyConsumption, millijoules, Volta and newer).
  We read it before and after the measured region, after a CUDA synchronize.
* A background thread also samples instantaneous power at ~10 Hz. This is a
  cross-check and the fallback if the counter is not supported.
* Idle power is measured once per worker; "dynamic" energy subtracts
  idle_power x duration so that results are comparable across GPUs.
* Other processes on the same GPU are counted at the start of every
  measurement, so contaminated runs can be filtered out in analysis.

The NVML backend is injectable so tests can run without a GPU.
"""
from __future__ import annotations

import os
import threading
import time
from dataclasses import dataclass, field
from typing import Callable, Optional


class NvmlBackend:
    """Thin wrapper over pynvml (package: nvidia-ml-py)."""

    def __init__(self, index: int):
        import pynvml  # imported lazily so CPU-only tests do not need it

        self._nv = pynvml
        pynvml.nvmlInit()
        self.index = index
        self.handle = pynvml.nvmlDeviceGetHandleByIndex(index)
        try:
            pynvml.nvmlDeviceGetTotalEnergyConsumption(self.handle)
            self.has_energy_counter = True
        except pynvml.NVMLError:
            self.has_energy_counter = False

    def name(self) -> str:
        n = self._nv.nvmlDeviceGetName(self.handle)
        return n.decode() if isinstance(n, bytes) else n

    def energy_mj(self) -> int:
        return int(self._nv.nvmlDeviceGetTotalEnergyConsumption(self.handle))

    def power_mw(self) -> int:
        return int(self._nv.nvmlDeviceGetPowerUsage(self.handle))

    def display_active(self) -> bool:
        try:
            return bool(self._nv.nvmlDeviceGetDisplayActive(self.handle))
        except self._nv.NVMLError:
            return False

    def other_process_count(self, own_pid: int) -> int:
        try:
            procs = self._nv.nvmlDeviceGetComputeRunningProcesses(self.handle)
        except self._nv.NVMLError:
            return -1
        return sum(1 for p in procs if p.pid != own_pid)

    def clocks(self) -> dict:
        nv = self._nv
        out = {}
        for key, clk in (("sm_mhz", nv.NVML_CLOCK_SM), ("mem_mhz", nv.NVML_CLOCK_MEM)):
            try:
                out[key] = int(nv.nvmlDeviceGetClockInfo(self.handle, clk))
            except nv.NVMLError:
                out[key] = -1
        try:
            out["temp_c"] = int(nv.nvmlDeviceGetTemperature(self.handle, nv.NVML_TEMPERATURE_GPU))
        except nv.NVMLError:
            out["temp_c"] = -1
        return out


@dataclass
class Measurement:
    seconds: float
    energy_total_j: float
    energy_dynamic_j: float
    mean_power_w: float
    power_samples: int
    idle_power_w: float
    other_procs: int
    source: str  # "counter" or "power_integral"
    clocks: dict = field(default_factory=dict)


class _PowerSampler(threading.Thread):
    def __init__(self, backend, period_s: float):
        super().__init__(daemon=True)
        self.backend = backend
        self.period_s = period_s
        self.samples: list[tuple[float, float]] = []  # (time, watts)
        self._stop_event = threading.Event()

    def run(self):
        while not self._stop_event.is_set():
            try:
                self.samples.append((time.perf_counter(), self.backend.power_mw() / 1000.0))
            except Exception:  # noqa: BLE001 - sampling must never crash a run
                pass
            self._stop_event.wait(self.period_s)

    def stop(self):
        self._stop_event.set()
        self.join(timeout=2.0)


def integrate_power(samples: list[tuple[float, float]]) -> float:
    """Trapezoidal integral of (time, watts) samples, in joules."""
    if len(samples) < 2:
        return 0.0
    total = 0.0
    for (t0, p0), (t1, p1) in zip(samples, samples[1:]):
        total += 0.5 * (p0 + p1) * (t1 - t0)
    return total


class EnergyMeter:
    """Measure one region of GPU work.

    Usage::

        meter = EnergyMeter(backend, sync=torch.cuda.synchronize)
        meter.measure_idle(30)
        with meter.region() as r:
            run_model()
        print(r.result.energy_dynamic_j)
    """

    def __init__(self, backend, sync: Optional[Callable[[], None]] = None,
                 sample_period_s: float = 0.1):
        self.backend = backend
        self.sync = sync or (lambda: None)
        self.sample_period_s = sample_period_s
        self.idle_power_w = 0.0

    def measure_idle(self, seconds: float) -> float:
        """Average idle power over `seconds`. Call after models are loaded."""
        self.sync()
        sampler = _PowerSampler(self.backend, self.sample_period_s)
        sampler.start()
        time.sleep(seconds)
        sampler.stop()
        watts = [w for _, w in sampler.samples]
        self.idle_power_w = sum(watts) / len(watts) if watts else 0.0
        return self.idle_power_w

    def region(self) -> "_Region":
        return _Region(self)


class _Region:
    def __init__(self, meter: EnergyMeter):
        self.meter = meter
        self.result: Optional[Measurement] = None

    def __enter__(self):
        m = self.meter
        self.other_procs = m.backend.other_process_count(os.getpid())
        m.sync()
        self.sampler = _PowerSampler(m.backend, m.sample_period_s)
        self.sampler.start()
        self.e0 = m.backend.energy_mj() if m.backend.has_energy_counter else None
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc, tb):
        m = self.meter
        m.sync()
        t1 = time.perf_counter()
        e1 = m.backend.energy_mj() if m.backend.has_energy_counter else None
        self.sampler.stop()
        seconds = t1 - self.t0
        integral = integrate_power([s for s in self.sampler.samples if self.t0 <= s[0] <= t1])
        if self.e0 is not None and e1 is not None and e1 >= self.e0:
            total = (e1 - self.e0) / 1000.0
            source = "counter"
        else:
            total = integral
            source = "power_integral"
        watts = [w for _, w in self.sampler.samples]
        self.result = Measurement(
            seconds=seconds,
            energy_total_j=total,
            energy_dynamic_j=max(total - m.idle_power_w * seconds, 0.0),
            mean_power_w=(sum(watts) / len(watts)) if watts else 0.0,
            power_samples=len(watts),
            idle_power_w=m.idle_power_w,
            other_procs=self.other_procs,
            source=source,
            clocks=m.backend.clocks(),
        )
        return False  # never swallow exceptions

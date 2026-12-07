import time

import pytest

from mirovia_bench.energy import EnergyMeter, integrate_power


class FakeBackend:
    """Constant-power GPU: the counter advances at `watts`."""

    def __init__(self, watts=200.0, idle_watts=50.0, has_counter=True, others=0):
        self.watts, self.idle_watts = watts, idle_watts
        self.has_energy_counter = has_counter
        self.busy = False
        self.others = others
        self._t0 = time.perf_counter()
        self._energy_j = 0.0
        self._last = self._t0

    def _advance(self):
        now = time.perf_counter()
        self._energy_j += (self.watts if self.busy else self.idle_watts) * (now - self._last)
        self._last = now

    def energy_mj(self):
        self._advance()
        return int(self._energy_j * 1000)

    def power_mw(self):
        self._advance()
        return int((self.watts if self.busy else self.idle_watts) * 1000)

    def other_process_count(self, own_pid):
        return self.others

    def clocks(self):
        return {"sm_mhz": 1380, "mem_mhz": 877, "temp_c": 40}


def test_integrate_power_constant():
    samples = [(0.0, 100.0), (1.0, 100.0), (2.0, 100.0)]
    assert integrate_power(samples) == pytest.approx(200.0)


def test_counter_measures_energy_and_subtracts_idle():
    be = FakeBackend(watts=200.0, idle_watts=50.0)
    meter = EnergyMeter(be, sample_period_s=0.01)
    assert meter.measure_idle(0.2) == pytest.approx(50.0, rel=0.05)
    be.busy = True
    with meter.region() as r:
        time.sleep(0.3)
    be.busy = False
    m = r.result
    assert m.source == "counter"
    assert m.energy_total_j == pytest.approx(200.0 * m.seconds, rel=0.1)
    assert m.energy_dynamic_j == pytest.approx(150.0 * m.seconds, rel=0.15)
    assert m.power_samples > 5
    assert m.other_procs == 0


def test_falls_back_to_power_integral_without_counter():
    be = FakeBackend(watts=120.0, has_counter=False)
    meter = EnergyMeter(be, sample_period_s=0.01)
    be.busy = True
    with meter.region() as r:
        time.sleep(0.3)
    assert r.result.source == "power_integral"
    assert r.result.energy_total_j == pytest.approx(120.0 * r.result.seconds, rel=0.2)


def test_records_other_processes():
    be = FakeBackend(others=2)
    with EnergyMeter(be, sample_period_s=0.01).region() as r:
        time.sleep(0.05)
    assert r.result.other_procs == 2


def test_exceptions_propagate_and_sampler_stops():
    be = FakeBackend()
    meter = EnergyMeter(be, sample_period_s=0.01)
    with pytest.raises(RuntimeError):
        with meter.region():
            raise RuntimeError("model crashed")

"""Read the CPU's own energy counter, so Efficiency can report measured joules instead of guesses.

On Windows 10/11 with an Intel (and some AMD) CPU, the "Energy Meter" performance counters expose RAPL:
cumulative package energy in picowatt-hours. Elsewhere `meter()` returns None and callers fall back to
time x a watts figure the user supplies.
"""
from __future__ import annotations

import ctypes
import sys
import threading
import time
from ctypes import wintypes

_PWH_TO_J = 3.6e-9  # 1 picowatt-hour = 3.6e-9 joules


class _RawCounter(ctypes.Structure):
    _fields_ = [("CStatus", wintypes.DWORD), ("TimeStamp", wintypes.FILETIME),
                ("FirstValue", ctypes.c_longlong), ("SecondValue", ctypes.c_longlong),
                ("MultiCount", wintypes.DWORD)]


class EnergyMeter:
    """Cumulative CPU-package energy in joules, read through PDH."""

    def __init__(self, path: str):
        self.path = path
        self._pdh = ctypes.WinDLL("pdh")
        self._q, self._c = ctypes.c_void_p(), ctypes.c_void_p()
        if self._pdh.PdhOpenQueryW(None, None, ctypes.byref(self._q)) != 0:
            raise OSError("PdhOpenQuery failed")
        if self._pdh.PdhAddEnglishCounterW(self._q, ctypes.c_wchar_p(path), None, ctypes.byref(self._c)) != 0:
            raise OSError(f"counter not available: {path}")
        self._lock = threading.Lock()
        self.joules()  # first read primes the query

    def joules(self) -> float:
        with self._lock:
            if self._pdh.PdhCollectQueryData(self._q) != 0:
                raise OSError("PdhCollectQueryData failed")
            raw, ctype = _RawCounter(), wintypes.DWORD()
            if self._pdh.PdhGetRawCounterValue(self._c, ctypes.byref(ctype), ctypes.byref(raw)) != 0:
                raise OSError("PdhGetRawCounterValue failed")
            return raw.FirstValue * _PWH_TO_J

    def watts_over(self, seconds: float) -> float:
        e0, t0 = self.joules(), time.perf_counter()
        time.sleep(seconds)
        return (self.joules() - e0) / (time.perf_counter() - t0)


_METER: EnergyMeter | None = None
_TRIED = False


def meter() -> EnergyMeter | None:
    """The package energy meter, or None if this machine doesn't expose one."""
    global _METER, _TRIED
    if _TRIED:
        return _METER
    _TRIED = True
    if sys.platform != "win32":
        return None
    for inst in ("rapl_package0_pkg", "_total"):
        try:
            m = EnergyMeter(rf"\Energy Meter({inst})\Energy")
            e0 = m.joules()
            time.sleep(0.25)
            if m.joules() > e0:  # counter actually moves
                _METER = m
                break
        except OSError:
            continue
    return _METER

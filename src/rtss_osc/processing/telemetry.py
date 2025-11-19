"""Periodic CPU and memory telemetry reporting."""

import psutil
import threading
import time


class TelemetryMonitor:
    """Lightweight periodic logging of CPU/memory (process and system)."""

    def __init__(self, interval_sec=5.0, label="telemetry"):
        self.interval = interval_sec
        self.label = label
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._proc = psutil.Process()

    def start(self):
        self._thread.start()

    def stop(self):
        self._stop.set()
        self._thread.join(timeout=1.0)

    def _run(self):
        while not self._stop.is_set():
            try:
                cpu_proc = self._proc.cpu_percent(interval=None)
                mem_proc = self._proc.memory_info().rss / (1024 * 1024)
                cpu_sys = psutil.cpu_percent(interval=None)
                mem_sys = psutil.virtual_memory().percent
                print(
                    f"[{self.label}] cpu_proc={cpu_proc:.1f}% mem_proc={mem_proc:.1f}MB "
                    f"cpu_sys={cpu_sys:.1f}% mem_sys={mem_sys:.1f}%"
                )
            except Exception as e:
                print(f"[{self.label}] telemetry error: {e}")
            self._stop.wait(self.interval)


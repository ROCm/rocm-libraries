import os,time,threading
from pathlib import Path
class Monitor:
    def __init__(self, bus):
        self.root = Path('/sys/bus/pci/devices') / f'0000:{bus}:00.0'; self.samples = []; self.stop = threading.Event()
    def sample(self):
        hw = next((self.root / 'hwmon').glob('hwmon*')); row = {'t': time.time()}
        for k, f in (('power_uw', hw / 'power1_input'), ('cap_uw', hw / 'power1_cap'), ('sclk_hz', hw / 'freq1_input'),
                     ('mclk_hz', hw / 'freq2_input'), ('busy', self.root / 'gpu_busy_percent'), ('temp_mc', hw / 'temp1_input')):
            try: row[k] = int(f.read_text())
            except (OSError, ValueError): row[k] = None
        self.samples.append(row)
    def run(self):
        while not self.stop.is_set(): self.sample(); self.stop.wait(float(os.environ.get('RT_MON_DT', 0.2)))
    def __enter__(self): self.th = threading.Thread(target=self.run, daemon=True); self.th.start(); return self
    def __exit__(self, *x): self.stop.set(); self.th.join()
    def summary(self):
        def st(k, s=1.0):
            v = sorted(r[k] / s for r in self.samples if r.get(k) is not None)
            return {'n': len(v), 'min': v[0], 'median': v[len(v) // 2], 'max': v[-1]} if v else None
        return {'power_w': st('power_uw', 1e6), 'cap_w': st('cap_uw', 1e6), 'sclk_mhz': st('sclk_hz', 1e6),
                'mclk_mhz': st('mclk_hz', 1e6), 'busy_pct': st('busy'), 'temp_c': st('temp_mc', 1e3)}

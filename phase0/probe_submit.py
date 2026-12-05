"""#126: the per-call submission probe. Random unbuffered reads on one thread through phase0.winio's reader, on a temporary
store (deleted after), at each read size and Q: reads/s, MB/s, and the microseconds per read spent inside the ReadFile call
(the per-call submission cost on one thread, mostly the kernel I/O stack) against the total per read. A long stream of
reads keeps Q full, unlike a replay's layer-step batch.

    uv run python -m phase0.probe_submit --path C:/Strata-exp/dkv-p0/nvme-126/probe.store"""
import argparse
import random
import sys
import time
from pathlib import Path

from phase0 import winio


class _Timed:
    """kernel32 with ReadFile timed; every other call passed through."""

    def __init__(self, k):
        self._k, self.spent = k, 0.0

    def __getattr__(self, name):
        return getattr(self._k, name)

    def ReadFile(self, *a):
        t = time.perf_counter()
        v = self._k.ReadFile(*a)
        self.spent += time.perf_counter() - t
        return v


def probe(path, size=2 ** 30, sizes=(4096, 12_288, 131_072), qs=(1, 32), n=4000, seed=0):
    """[{bytes, q, reads, iops, mb_s, submit_us, total_us}] in the order of sizes then qs."""
    io, rng, rows = winio.WinIO(), random.Random(seed), []
    try:
        io.write_store(path, size)
        k = _Timed(io.k)
        r = winio.Reader(k, path, max(sizes), max(qs))
        try:
            for nb in sizes:
                for q in qs:
                    offs = [rng.randrange(size // nb) * nb for _ in range(n)]
                    k.spent = 0.0
                    s = r.read_batch(offs, nb, q)
                    rows.append(dict(bytes=nb, q=q, reads=n, iops=n / s, mb_s=n * nb / s / 1e6,
                                     submit_us=k.spent / n * 1e6, total_us=s / n * 1e6))
        finally:
            r.close()
    finally:
        io.remove(path)
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(prog='phase0.probe_submit', description=__doc__.splitlines()[0])
    ap.add_argument('--path', required=True, help='the temporary store (deleted after)')
    ap.add_argument('--size-gib', type=float, default=1.0)
    ap.add_argument('--n', type=int, default=4000)
    a = ap.parse_args(argv)
    size = int(a.size_gib * 2 ** 30) // winio.SECTOR * winio.SECTOR
    for x in probe(Path(a.path), size=size, n=a.n):
        print(f"{x['bytes']:>7} B Q{x['q']:>2}: {x['iops']:>9,.0f} reads/s {x['mb_s']:>7,.0f} MB/s; in ReadFile "
              f"{x['submit_us']:.1f} us/read, total {x['total_us']:.1f} us/read")
    return 0


if __name__ == '__main__':
    sys.exit(main())

"""#126: unbuffered Windows file I/O through ctypes (no new dependency). The store is written with unbuffered sequential
writes (FILE_FLAG_NO_BUFFERING, FlushFileBuffers inside the timing), and read with FILE_FLAG_NO_BUFFERING |
FILE_FLAG_OVERLAPPED into VirtualAlloc'd (page-aligned) buffers, up to Q reads in flight: a free slot is refilled as soon
as any read completes (WaitForMultipleObjects), and a batch returns when all its reads are done.

Every offset and length must be a multiple of SECTOR (4,096 B, a multiple of the drive's logical sector). Each read is
issued from Python, so a few microseconds of interpreter time per read are inside every measured time."""
import ctypes
import os
import time
from ctypes import wintypes

SECTOR = 4096
GENERIC_READ, GENERIC_WRITE = 0x80000000, 0x40000000
CREATE_ALWAYS, OPEN_EXISTING = 2, 3
FILE_FLAG_NO_BUFFERING, FILE_FLAG_OVERLAPPED = 0x20000000, 0x40000000
ERROR_IO_PENDING = 997
MEM_COMMIT, MEM_RESERVE, MEM_RELEASE, PAGE_READWRITE = 0x1000, 0x2000, 0x8000, 0x04
INFINITE, WAIT_OBJECT_0, WAIT_FAILED = 0xFFFFFFFF, 0, 0xFFFFFFFF
INVALID_HANDLE = ctypes.c_void_p(-1).value


class OVERLAPPED(ctypes.Structure):
    _fields_ = [('Internal', ctypes.c_size_t), ('InternalHigh', ctypes.c_size_t), ('Offset', wintypes.DWORD),
                ('OffsetHigh', wintypes.DWORD), ('hEvent', wintypes.HANDLE)]


def _k32():
    k = ctypes.WinDLL('kernel32', use_last_error=True)
    k.CreateFileW.restype = wintypes.HANDLE
    k.CreateFileW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, ctypes.c_void_p, wintypes.DWORD,
                              wintypes.DWORD, wintypes.HANDLE]
    k.ReadFile.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD, ctypes.POINTER(wintypes.DWORD),
                           ctypes.POINTER(OVERLAPPED)]
    k.WriteFile.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD, ctypes.POINTER(wintypes.DWORD), ctypes.c_void_p]
    k.GetOverlappedResult.argtypes = [wintypes.HANDLE, ctypes.POINTER(OVERLAPPED), ctypes.POINTER(wintypes.DWORD),
                                      wintypes.BOOL]
    k.CreateEventW.restype = wintypes.HANDLE
    k.CreateEventW.argtypes = [ctypes.c_void_p, wintypes.BOOL, wintypes.BOOL, wintypes.LPCWSTR]
    k.ResetEvent.argtypes = [wintypes.HANDLE]
    k.WaitForMultipleObjects.restype = wintypes.DWORD
    k.WaitForMultipleObjects.argtypes = [wintypes.DWORD, ctypes.POINTER(wintypes.HANDLE), wintypes.BOOL, wintypes.DWORD]
    k.CloseHandle.argtypes = [wintypes.HANDLE]
    k.FlushFileBuffers.argtypes = [wintypes.HANDLE]
    k.VirtualAlloc.restype = ctypes.c_void_p
    k.VirtualAlloc.argtypes = [ctypes.c_void_p, ctypes.c_size_t, wintypes.DWORD, wintypes.DWORD]
    k.VirtualFree.argtypes = [ctypes.c_void_p, ctypes.c_size_t, wintypes.DWORD]
    return k


def _fail(what):
    raise OSError(ctypes.get_last_error(), f'{what}: {ctypes.FormatError(ctypes.get_last_error())}')


def pattern(offset, n):
    """The bytes the store holds at [offset, offset + n): each 4,096-B sector filled with its sector index (uint32 LE),
    so a read can be checked against its offset. Not all-zero, so nothing in the path can elide it."""
    import numpy as np
    first = offset // SECTOR
    return np.repeat(np.arange(first, first + n // SECTOR, dtype='<u4'), SECTOR // 4).tobytes()


def _aligned(*xs):
    if any(x % SECTOR for x in xs):
        raise ValueError(f'unbuffered I/O needs offsets and lengths aligned to {SECTOR} B: {[x for x in xs if x % SECTOR][:3]}')


class WinIO:
    """The real backend: write_store, open (a Reader), remove."""

    def __init__(self):
        self.k = _k32()

    def write_store(self, path, size, chunk=8 * 2 ** 20):
        """Write `size` bytes (pattern) with unbuffered sequential writes of `chunk`; returns the seconds spent in WriteFile
        and FlushFileBuffers (filling the buffer between writes is not timed)."""
        _aligned(size, chunk)
        k = self.k
        buf = k.VirtualAlloc(None, chunk, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE) or _fail('VirtualAlloc')
        try:
            done, spent = wintypes.DWORD(), 0.0
            h = k.CreateFileW(str(path), GENERIC_WRITE, 0, None, CREATE_ALWAYS, FILE_FLAG_NO_BUFFERING, None)
            if h == INVALID_HANDLE:
                _fail(f'CreateFileW {path}')
            try:
                off = 0
                while off < size:
                    n = min(chunk, size - off)
                    ctypes.memmove(buf, pattern(off, n), n)
                    t0 = time.perf_counter()
                    if not k.WriteFile(h, buf, n, ctypes.byref(done), None) or done.value != n:
                        _fail('WriteFile')
                    spent += time.perf_counter() - t0
                    off += n
                t0 = time.perf_counter()
                k.FlushFileBuffers(h) or _fail('FlushFileBuffers')
                spent += time.perf_counter() - t0
            finally:
                k.CloseHandle(h)
            return spent
        finally:
            k.VirtualFree(buf, 0, MEM_RELEASE)

    def open(self, path, max_bytes, q):
        return Reader(self.k, path, max_bytes, q)

    def remove(self, path):
        try:
            os.remove(path)
        except FileNotFoundError:
            pass                                             # a store whose write failed before it existed


class Reader:
    """An unbuffered, overlapped handle with `q` slots of `max_bytes` aligned buffers."""

    def __init__(self, k, path, max_bytes, q):
        _aligned(max_bytes)
        self.k, self.q, self.max_bytes = k, q, max_bytes
        self.h = k.CreateFileW(str(path), GENERIC_READ, 0, None, OPEN_EXISTING,
                               FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED, None)
        if self.h == INVALID_HANDLE:
            _fail(f'CreateFileW {path}')
        self.buf = k.VirtualAlloc(None, max_bytes * q, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE) or _fail('VirtualAlloc')
        self.ov = [OVERLAPPED() for _ in range(q)]
        self.ev = []
        for o in self.ov:
            e = k.CreateEventW(None, True, False, None) or _fail('CreateEventW')
            o.hEvent = e
            self.ev.append(e)

    def _issue(self, slot, offset, n):
        o = self.ov[slot]
        o.Internal = o.InternalHigh = 0
        o.Offset, o.OffsetHigh = offset & 0xFFFFFFFF, offset >> 32
        ok = self.k.ReadFile(self.h, self.buf + slot * self.max_bytes, n, None, ctypes.byref(o))
        if not ok and ctypes.get_last_error() != ERROR_IO_PENDING:
            _fail('ReadFile')

    def _finish(self, slot, n):
        done = wintypes.DWORD()
        if not self.k.GetOverlappedResult(self.h, ctypes.byref(self.ov[slot]), ctypes.byref(done), True) or done.value != n:
            _fail(f'GetOverlappedResult ({done.value} of {n} B)')
        self.k.ResetEvent(self.ev[slot])

    def read_batch(self, offsets, nbytes, q):
        """Read `nbytes` at each offset with up to `q` in flight; returns the seconds until the last one completed."""
        if q > self.q:
            raise ValueError(f'Q {q} is more than the {self.q} slots this reader was opened with')
        if nbytes > self.max_bytes:
            raise ValueError(f'{nbytes} B is more than the slot size {self.max_bytes}')
        _aligned(nbytes, *offsets)
        todo = list(offsets)
        free, busy = list(range(q)), []
        t0 = time.perf_counter()
        while todo or busy:
            while todo and free:
                s = free.pop()
                self._issue(s, todo.pop(0), nbytes)
                busy.append(s)
            arr = (wintypes.HANDLE * len(busy))(*[self.ev[s] for s in busy])
            w = self.k.WaitForMultipleObjects(len(busy), arr, False, INFINITE)
            if w == WAIT_FAILED or not WAIT_OBJECT_0 <= w < WAIT_OBJECT_0 + len(busy):
                _fail('WaitForMultipleObjects')
            s = busy.pop(w - WAIT_OBJECT_0)
            self._finish(s, nbytes)
            free.append(s)
        return time.perf_counter() - t0

    def read_one(self, offset, nbytes):
        """One read's bytes (the tests check the store's content with it)."""
        self.read_batch([offset], nbytes, 1)                  # Q 1: slot 0
        return ctypes.string_at(self.buf, nbytes)

    def close(self):
        for e in self.ev:
            self.k.CloseHandle(e)
        self.k.VirtualFree(self.buf, 0, MEM_RELEASE)
        self.k.CloseHandle(self.h)

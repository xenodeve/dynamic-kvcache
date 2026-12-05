"""#126: unbuffered Windows file I/O through ctypes (no new dependency). The store is written with unbuffered sequential
writes (FILE_FLAG_NO_BUFFERING, FlushFileBuffers inside the timing), and read with FILE_FLAG_NO_BUFFERING |
FILE_FLAG_OVERLAPPED into VirtualAlloc'd (page-aligned) buffers, up to Q reads in flight. Completions are reaped in
batches from an I/O completion port (GetQueuedCompletionStatusEx); each freed slot is refilled at once, and a batch returns
when all its reads are done. (#126 smoke: an event per slot and one WaitForMultipleObjects per completion held Q 32 near
17k reads/s.)

Every offset and length must be a multiple of SECTOR (4,096 B, a multiple of the drive's logical sector). Every read pays a
per-call submission cost on one thread (mostly the kernel I/O stack, plus ctypes): about 15 us a small read at Q 32
(phase0/probe_submit.py), inside every measured time. A batch that cannot fill Q also waits on its last read.

On a raise mid-batch the reader cancels its in-flight reads (CancelIoEx) and reaps every one before it raises, so no read
lands in a buffer after close frees it; a reader whose setup fails closes what it had opened."""
import ctypes
import os
import time
from ctypes import wintypes

SECTOR = 4096
GENERIC_READ, GENERIC_WRITE = 0x80000000, 0x40000000
CREATE_ALWAYS, OPEN_EXISTING = 2, 3
FILE_SHARE_READ = 0x1                      # #127: a background reader opens the same store
FILE_FLAG_NO_BUFFERING, FILE_FLAG_OVERLAPPED = 0x20000000, 0x40000000
ERROR_IO_PENDING = 997
MEM_COMMIT, MEM_RESERVE, MEM_RELEASE, PAGE_READWRITE = 0x1000, 0x2000, 0x8000, 0x04
INFINITE = 0xFFFFFFFF
INVALID_HANDLE = ctypes.c_void_p(-1).value


class OVERLAPPED(ctypes.Structure):
    _fields_ = [('Internal', ctypes.c_size_t), ('InternalHigh', ctypes.c_size_t), ('Offset', wintypes.DWORD),
                ('OffsetHigh', wintypes.DWORD), ('hEvent', wintypes.HANDLE)]


class OVERLAPPED_ENTRY(ctypes.Structure):
    _fields_ = [('lpCompletionKey', ctypes.c_size_t), ('lpOverlapped', ctypes.c_void_p), ('Internal', ctypes.c_size_t),
                ('dwNumberOfBytesTransferred', wintypes.DWORD)]


def _k32():
    k = ctypes.WinDLL('kernel32', use_last_error=True)
    k.CreateFileW.restype = wintypes.HANDLE
    k.CreateFileW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, ctypes.c_void_p, wintypes.DWORD,
                              wintypes.DWORD, wintypes.HANDLE]
    k.ReadFile.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD, ctypes.POINTER(wintypes.DWORD),
                           ctypes.POINTER(OVERLAPPED)]
    k.WriteFile.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD, ctypes.POINTER(wintypes.DWORD), ctypes.c_void_p]
    k.CreateIoCompletionPort.restype = wintypes.HANDLE
    k.CreateIoCompletionPort.argtypes = [wintypes.HANDLE, wintypes.HANDLE, ctypes.c_size_t, wintypes.DWORD]
    k.GetQueuedCompletionStatusEx.argtypes = [wintypes.HANDLE, ctypes.POINTER(OVERLAPPED_ENTRY), wintypes.ULONG,
                                              ctypes.POINTER(wintypes.ULONG), wintypes.DWORD, wintypes.BOOL]
    k.CancelIoEx.argtypes = [wintypes.HANDLE, ctypes.c_void_p]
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
    """An unbuffered, overlapped handle on an I/O completion port, with `q` slots of `max_bytes` aligned buffers."""

    def __init__(self, k, path, max_bytes, q):
        _aligned(max_bytes)
        self.k, self.q, self.max_bytes = k, q, max_bytes
        self.h = self.port = self.buf = None
        try:
            h = k.CreateFileW(str(path), GENERIC_READ, FILE_SHARE_READ, None, OPEN_EXISTING,
                              FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED, None)
            if h == INVALID_HANDLE:
                _fail(f'CreateFileW {path}')
            self.h = h
            self.port = k.CreateIoCompletionPort(self.h, None, 1, 1) or _fail('CreateIoCompletionPort')
            self.buf = k.VirtualAlloc(None, max_bytes * q, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE) or _fail('VirtualAlloc')
        except BaseException:
            self.close()
            raise
        self.ov = [OVERLAPPED() for _ in range(q)]
        self.slot_of = {ctypes.addressof(o): i for i, o in enumerate(self.ov)}
        self.entries = (OVERLAPPED_ENTRY * q)()
        self.got = wintypes.ULONG()

    def read_batch(self, offsets, nbytes, q, check=False):
        """Read `nbytes` at each offset with up to `q` in flight; returns the seconds until the last one completed.
        check: compare every read with the bytes written there (pattern); the check runs inside the timing (tests only)."""
        return self.read_reqs([(o, nbytes) for o in offsets], q, check=check)

    def read_reqs(self, reqs, q, check=False):
        """#127: read_batch for (offset, nbytes) requests of their own lengths (A16's coalesced head-units)."""
        if q > self.q:
            raise ValueError(f'Q {q} is more than the {self.q} slots this reader was opened with')
        big = [n for _, n in reqs if n > self.max_bytes]
        if big:
            raise ValueError(f'{big[0]} B is more than the slot size {self.max_bytes}')
        _aligned(*(x for r in reqs for x in r))
        k, h, ov, buf, mb = self.k, self.h, self.ov, self.buf, self.max_bytes
        nxt, n, busy, free, at = 0, len(reqs), 0, list(range(q)), {}
        t0 = time.perf_counter()
        try:
            while nxt < n or busy:
                while nxt < n and free:
                    s = free.pop()
                    o, (off, nbytes) = ov[s], reqs[nxt]
                    o.Internal = o.InternalHigh = 0
                    o.Offset, o.OffsetHigh = off & 0xFFFFFFFF, off >> 32
                    if not k.ReadFile(h, buf + s * mb, nbytes, None, ctypes.byref(o)) \
                            and ctypes.get_last_error() != ERROR_IO_PENDING:
                        _fail('ReadFile')
                    at[s] = (off, nbytes)
                    nxt += 1
                    busy += 1
                if not k.GetQueuedCompletionStatusEx(self.port, self.entries, busy, ctypes.byref(self.got), INFINITE,
                                                     False):
                    _fail('GetQueuedCompletionStatusEx')
                got = self.got.value
                busy -= got                                      # reaped: none of these is in flight any more
                for e in self.entries[:got]:
                    s = self.slot_of[e.lpOverlapped]
                    off, nbytes = at[s]
                    if e.dwNumberOfBytesTransferred != nbytes:
                        raise OSError(f'a read at {off} returned {e.dwNumberOfBytesTransferred} of {nbytes} B '
                                      f'(status {e.Internal:#x})')
                    if check and ctypes.string_at(buf + s * mb, nbytes) != pattern(off, nbytes):
                        raise OSError(f'the read at {off} does not hold the bytes written there')
                    free.append(s)
        except BaseException:
            self._drain(busy)
            raise
        return time.perf_counter() - t0

    def _drain(self, busy):
        """Cancel the reads still in flight and reap every one (cancelled or done), so none lands in a freed buffer."""
        if not busy:
            return
        self.k.CancelIoEx(self.h, None)
        while busy > 0:
            if not self.k.GetQueuedCompletionStatusEx(self.port, self.entries, busy, ctypes.byref(self.got), INFINITE, False):
                break                                            # the port failed: nothing more can be reaped
            busy -= self.got.value

    def read_one(self, offset, nbytes):
        """One read's bytes (the tests check the store's content with it)."""
        self.read_batch([offset], nbytes, 1)                  # Q 1: slot 0
        return ctypes.string_at(self.buf, nbytes)

    def close(self):
        if self.port:
            self.k.CloseHandle(self.port)
        if self.buf:
            self.k.VirtualFree(self.buf, 0, MEM_RELEASE)
        if self.h is not None:
            self.k.CloseHandle(self.h)
        self.h = self.port = self.buf = None

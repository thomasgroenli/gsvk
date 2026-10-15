"""gsvk capture: gsvk calls recorded into one command buffer, run when the
block exits, and replayed in one submission.

    with dev.capture() as cg:                  # one CG solve
        for _ in range(24):
            tangent(tpbs, x, p, [y], ins=[S, pay])     # gsvk.Gather
            gn(tpbs, x, Ap, ins=[S, y, pay], accumulate=False)   # gsvk.Scatter
            cg_update([r, z], [r, Ap, d], k=K, at=slots)         # gsvk.Map
            ...
    ...                                        # next Gauss-Newton step
    cg.replay()                                # the same calls, one submit

Inside the block every call is issued as usual: validated, its host state
updated (versions), its commands recorded. They go into the capture's
command buffer instead of a submission of their own, with a barrier between
calls, and that buffer is submitted when the block exits. Calls already
return once queued, so code in the block cannot tell, except that a host
transfer there would run out of order: ``Tensor.write`` and ``numpy``
raise. ``Tensor.zero`` and ``copy_`` are recorded.

``replay()`` acts as issuing the same calls, with the same arguments, again:
it redoes their cheap host-side work and runs the recorded commands.
- A basis whose pieces changed is copied into the concat buffer again.
- Every write is counted again (versions).
- A client's own state follows through two hooks: ``cap.before_replay(fn)``
  runs ``fn()`` before each replay is queued (it may issue gsvk calls,
  which the replay then follows), ``cap.after_replay(fn)`` after it. A
  least-squares library relinearises in the first and records its
  linearisation in the second (rowsolve's Fit).
- Scalars, payloads and every tensor's contents are read when the commands
  run, as always. A replay raises only where re-issuing would record
  something else: a tensor the capture uses was freed, the kernel was
  released (``gsvk.release``, ``Device.close``), or a table changed which
  taps of a sample can share a coefficient (a nonlinear tap's merge, so
  another scatter pipeline).

A capture belongs to the thread that records it: other threads' calls on the
device run as usual meanwhile. Captures do not nest, and a replay inside a
block raises.
"""

from __future__ import annotations

import weakref

import numpy as np
import volkano as vk

from . import knobs
from ._ring import (
    _MB_FULL,
    _SIMULTANEOUS,
    _ST_COMPUTE,
    _ST_TRANSFER,
    _Writes,
    _barrier,
    _begin,
    _end,
    _vkCmdCopyBuffer,
    _vkCmdFillBuffer,
)
from .device import Device, Tensor
from .errors import InvalidError, UnsupportedError

__all__ = ['Capture']

_ARENA_CHUNK = 64 * 1024
_STAGES = _ST_COMPUTE | _ST_TRANSFER


class _Arena:
    """Host-visible UBO memory for the metas of a capture's calls, in chunks
    that never move (recorded descriptors point into them)."""

    def __init__(self, dev: Device):
        self.dev = dev
        self.align = max(16, int(dev.props.limits.minUniformBufferOffsetAlignment))
        self.chunks: list = []                 # (buffer, memory, mapped bytes, size)
        self.used = 0

    def alloc(self, nbytes: int):
        """(buffer, offset, int32 view) of nbytes."""
        size = -(-nbytes // self.align) * self.align
        if not self.chunks or self.used + size > self.chunks[-1][3]:
            n = max(_ARENA_CHUNK, size)
            buf, mem, raw, _ = self.dev._create_host_visible(
                n, vk.VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT)
            self.chunks.append((buf, mem, raw, n))
            self.used = 0
        buf, _, raw, _ = self.chunks[-1]
        off = self.used
        self.used += size
        return buf, off, raw[off:off + nbytes].view(np.int32)

    def release(self) -> None:
        if not self.dev.closed:
            for buf, mem, _, _ in self.chunks:
                self.dev._retire_buffer(buf, mem)
        self.chunks = []


class _Slot(_Writes):
    """A ring slot's stand-in inside a capture: the same bindings and meta
    layout, its meta in the capture's arena (never rewritten), its commands
    in the capture's command buffer, no submission of its own."""
    captured = True
    key = None
    simultaneous = True
    signal_value = 0
    ts_pending = None
    last_use = 0
    index = -1

    def __init__(self, cap: 'Capture', like):
        self.cap = cap
        self.cmd = cap.cmd
        n = len(like.writes)
        self._init_writes(n)
        self.meta_bytes = like.meta_bytes
        self.meta_ubo, self.meta_offset, self.meta_view = cap._arena.alloc(like.meta_bytes)
        self.preset([like.writes[i].descriptorType for i in range(n)], like.meta_binding)

    def begin(self, op: str) -> int:
        self.cap._barrier()
        return _SIMULTANEOUS

    def end(self, op: str, host: bool = False) -> None:
        pass

    def submit(self, op: str, wait: bool) -> int:
        return 0

    def wait(self, op: str) -> None:
        pass


class _Resources:
    """What a capture owns, released when it is dropped (from a finalizer: no
    lock, no waiting)."""

    def __init__(self, dev: Device):
        self.dev = dev
        self.k = None
        self.cmds: list = []                   # every segment's command buffer
        self.signal = 0
        self.arena = _Arena(dev)
        self.concats: list = []                # pinned concat entries
        self.scratch: list = []                # pinned kernel scratch

    def release(self) -> None:
        k = self.k
        for c in self.concats:
            c.pins -= 1
        for s in self.scratch:
            s.unpin()
        self.concats, self.scratch = [], []
        self.arena.release()
        if k is not None and not k.released:
            k._capture_spares.extend((cmd, self.signal) for cmd in self.cmds)
        self.cmds = []


class Capture:
    """A recorded block of gsvk calls (module docstring). Made by
    :meth:`gsvk.Device.capture`."""

    def __init__(self, dev: Device):
        self.dev = dev
        self.state = 'new'          # recording, ready, failed (the block raised), dead
        self.k = None
        self.cmd = None             # the segment being recorded
        self._segments: list = []    # raw command buffers, in order
        self.n_ops = 0              # calls recorded
        self._seg_ops = 0           # in the current segment
        self.signal_value = 0       # of the last run
        self._effects: list = []     # in call order: the tensors written
        self._written: set = set()   # uids of the tensors written in the block
        self._tensors: dict = {}     # uid -> every tensor the commands bind
        self._hooks: list = []       # before each replay's submission, under the device lock
        self._after: list = []       # after it, under the device lock
        self._checks: list = []      # (prepare outside the lock, verify under it: False = again)
        self._check_keys: set = set()
        self._res = _Resources(dev)
        self._arena = self._res.arena
        self._epoch = -1
        self._finalizer = weakref.finalize(self, self._res.release)

    def __repr__(self):
        return f'<gsvk.Capture {self.state}: {self.n_ops} commands on device {self.dev.index}>'

    # ---- the block ---------------------------------------------------------------------------
    def __enter__(self) -> 'Capture':
        from ._kernel import kernel_for
        dev = self.dev
        if self.state != 'new':
            raise InvalidError('capture: a Capture records one block; make another')
        if getattr(dev._tls, 'capture', None) is not None:
            raise InvalidError('capture: this thread is already capturing (captures do not nest)')
        with dev._lock:
            if dev.closed:
                raise InvalidError(f'capture: device {dev.index} is closed')
            k = kernel_for(dev)
            if k.push_descriptor is None:
                raise UnsupportedError(f'capture needs VK_KHR_push_descriptor on {dev.name}')
            self.k = self._res.k = k
            self._open_segment()
            k._captures.add(self)
            self.state = 'recording'
            dev._tls.capture = self
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        """Run the recorded calls, even when the block raised: those calls were
        issued, and the host state already says so. Such a capture runs once
        and is not replayed."""
        dev = self.dev
        dev._tls.capture = None
        with dev._lock:
            if self.state == 'dead':
                return False
            self._close_segment()
            self.state = 'ready' if exc_type is None else 'failed'
            self._submit('capture', True)
            self._epoch = dev._free_epoch
        return False

    def replay(self) -> None:
        """Issue the captured calls again (module docstring); returns once
        queued, like the calls themselves."""
        dev = self.dev
        if self.state != 'ready':
            raise InvalidError({
                'new': 'capture: nothing recorded yet',
                'recording': 'capture: replay inside its own block',
                'failed': 'capture: the block raised; its calls ran once and it cannot '
                          'be replayed',
                'dead': 'capture: the kernel was released since (gsvk.release or '
                        'Device.close); capture again'}[self.state])
        if getattr(dev._tls, 'capture', None) is not None:
            raise InvalidError('capture: replay inside a capture block')
        while True:
            for prepare, _ in self._checks:
                prepare()                      # may transfer: outside the device lock
            with dev._lock:
                if self.state == 'dead' or dev._kernel is not self.k:
                    self.state = 'dead'
                    raise InvalidError('capture: the kernel was released since (gsvk.release '
                                       'or Device.close); capture again')
                if dev._free_epoch != self._epoch:
                    for t in self._tensors.values():
                        if not t._finalizer.alive:
                            raise InvalidError('capture: a tensor it uses has been freed')
                    self._epoch = dev._free_epoch
                if not all(verify() for _, verify in self._checks):
                    continue                   # changed meanwhile: prepare again
                for h in self._hooks:
                    h()
                self._submit('capture.replay', False)
                for t in self._effects:
                    t._ver[0] += 1
                for h in self._after:
                    h()
                return

    def before_replay(self, fn) -> None:
        """Run ``fn()`` before each replay is queued, under the device lock,
        after the replay's checks: a client's host work that re-issuing its
        calls would redo. It may issue gsvk calls (not captured: they run
        ahead of the replay, which follows them on the queue). Hooks run in
        the order they were added; add them during the block or after it."""
        if not callable(fn):
            raise InvalidError(f'capture: before_replay takes a callable, not a '
                               f'{type(fn).__name__}')
        self._hooks.append(fn)

    def after_replay(self, fn) -> None:
        """Run ``fn()`` after each replay is queued, under the device lock: a
        client's state that the captured calls change (a linearisation point,
        say), set again as re-issuing them would set it."""
        if not callable(fn):
            raise InvalidError(f'capture: after_replay takes a callable, not a '
                               f'{type(fn).__name__}')
        self._after.append(fn)

    def _submit(self, op: str, first: bool) -> None:
        """Queue the recorded commands (one submission)."""
        dev = self.dev
        wait = not knobs.async_dispatch()
        s = self.signal_value
        for handle in self._segments:
            s = dev._enqueue(handle, op, undo=(self, self.signal_value), check_idle=not wait)
            self.signal_value = self._res.signal = s
        if wait:
            dev._wait_value(s, op)

    def _kernel_released(self) -> None:
        """Kernel.release: the command buffers and everything they bind are gone."""
        self.state = 'dead'
        self._res.cmds = []

    def _open_segment(self) -> None:
        self.cmd = self.k._capture_cmd()
        self._res.cmds.append(self.cmd)
        _begin(self.cmd, 'capture', _SIMULTANEOUS)
        self._seg_ops = 0

    def _close_segment(self) -> None:
        _end(self.cmd, 'capture', self.dev._uma)
        if self._seg_ops:
            self._segments.append(self.cmd.value)

    # ---- recording, for the ops ----------------------------------------------------------------
    def _barrier(self) -> None:
        """Before each recorded call: everything recorded so far completes
        and its writes are visible (as between two submissions)."""
        if self._seg_ops:                  # segments are submissions of their own
            _barrier(self.cmd, _STAGES, _STAGES, _MB_FULL)
        self._seg_ops += 1
        self.n_ops += 1

    def _slot_like(self, ring_slot) -> _Slot:
        return _Slot(self, ring_slot)

    def _uses(self, *tensors) -> None:
        for t in tensors:
            self._tensors[t.uid] = t

    def _wrote(self, t: Tensor) -> None:
        self._effects.append(t)
        self._written.add(t.uid)
        self._tensors[t.uid] = t

    def _fill(self, t: Tensor, word: int = 0) -> None:
        self._barrier()
        _vkCmdFillBuffer(self.cmd, t.buffer, 0, t.nbytes, word)
        self._uses(t)

    def _copy(self, src: Tensor, dst: Tensor) -> None:
        self._barrier()
        region = vk.VkBufferCopy(srcOffset=0, dstOffset=0, size=src.nbytes)
        _vkCmdCopyBuffer(self.cmd, src.buffer, dst.buffer, 1, region.ref)
        self._uses(src, dst)

    def _use_concat(self, c, k, key, parts, nbytes: int) -> None:
        """A concat entry the commands bind: pinned (never evicted while the
        capture lives) and refreshed before each replay."""
        res = self._res
        if any(e is c for e in res.concats):
            return
        c.pins += 1
        res.concats.append(c)
        self._uses(*[t for t, _ in parts])

        def refresh():
            if k._concat_for(key, parts, nbytes, 'capture.replay') is not c:
                raise AssertionError('a pinned concat entry was replaced')
        self._hooks.append(refresh)

    def _concat_fill(self, c, parts) -> None:
        """A concat refill the block's own writes made necessary: recorded in
        place, so it runs after them on every replay."""
        self._barrier()
        region = vk.VkBufferCopy(srcOffset=0)
        for t, off in parts:
            region.dstOffset, region.size = off, t.nbytes
            _vkCmdCopyBuffer(self.cmd, t.buffer, c.buf, 1, region.ref)

    def _check(self, key, prepare, verify) -> None:
        """Once per key: ``prepare()`` before each replay, outside the device
        lock (it may transfer), then ``verify()`` under it: False to prepare
        again, or it raises when the recording no longer fits."""
        if key not in self._check_keys:
            self._check_keys.add(key)
            self._checks.append((prepare, verify))

    def _use_scratch(self, *scratch) -> None:
        res = self._res
        for s in scratch:
            if not any(e is s for e in res.scratch):
                s.pin()
                res.scratch.append(s)

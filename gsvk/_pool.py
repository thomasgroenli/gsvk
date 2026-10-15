"""Caching device-local allocator for tensors.

``vkAllocateMemory`` / ``vkFreeMemory`` cost 0.4-1 ms of host time each on
NVIDIA (kernel-mode ioctls), so a Tensor per call dominated short loops.
The pool keeps memory across tensors:

* tensors up to SUB_MAX bytes are carved from BLOCK-sized allocations by a
  buddy allocator (power-of-two ranges, naturally aligned, merged on free),
  which also keeps the allocation count far below maxMemoryAllocationCount;
* larger tensors get a dedicated allocation rounded up to a size class
  (eight per power of two), cached for reuse after the tensor is gone, up to
  ``cache_cap`` bytes, oldest first out.

Every tensor still has its own VkBuffer, bound at its range. A range comes
back to the pool when the graveyard reaps the tensor, i.e. after the GPU has
passed every submission that could use it, so recycling never races queued
work. Recycled memory is not cleared: ``Device.empty`` may return an earlier
tensor's contents.

Thread safety: every method takes the pool's own lock; callers may hold the
device's graveyard lock (never the other way round).
"""

from __future__ import annotations

import collections
import threading

import volkano as vk

from ._vk import VOID_P, check

SUB_MAX = 1 << 20          # largest sub-allocated request (1 MiB)
BLOCK_ORDER = 25           # sub-allocation blocks of 32 MiB
MIN_ORDER = 8              # smallest buddy range: 256 B
DEFAULT_CACHE_CAP = 256 << 20


class PoolAlloc:
    """One tensor's memory: a buddy range of a block, or a dedicated
    allocation. ``ptr``: host address of the range when the pool maps its
    memory (UMA), else 0."""

    __slots__ = ('mem', 'offset', 'block', 'order', 'size', 'ptr')

    def __init__(self, mem, offset, block, order, size, ptr=0):
        self.mem, self.offset, self.block, self.order, self.size = mem, offset, block, order, size
        self.ptr = ptr


def _size_class(n: int) -> int:
    """Round up to one of eight steps per power of two (<= 12.5% slack)."""
    if n <= 1 << 16:
        return 1 << 16
    step = 1 << max(16, n.bit_length() - 4)
    return (n + step - 1) // step * step


class DevicePool:
    def __init__(self, dev, usage: int, cache_cap: int = DEFAULT_CACHE_CAP, mapped: bool = False):
        self.dev = dev
        self.usage = usage
        self.mapped = mapped                        # persistently map every allocation (UMA)
        self._block_ptr: list = []                  # block index -> host address (mapped)
        self.cache_cap = cache_cap
        self._lock = threading.Lock()
        self._blocks: list = []                     # block index -> VkDeviceMemory (None if freed)
        self._block_type: int | None = None
        self._free = [set() for _ in range(BLOCK_ORDER + 1)]   # order -> {(block, offset)}
        self._cache: collections.OrderedDict = collections.OrderedDict()  # alloc id -> PoolAlloc
        self._cached_bytes = 0
        self.allocations = 0                        # VkDeviceMemory objects alive (stats)

    # ---- public ----------------------------------------------------------------

    def create(self, nbytes: int):
        """(VkBuffer, PoolAlloc) for a tensor of ``nbytes`` bytes."""
        d = self.dev.device
        bci = self.dev._buffer_info(nbytes, self.usage, shared=True)
        buf = vk.VkBuffer()
        check(vk.vkCreateBuffer(d, bci.ref, None, buf.ref), 'vkCreateBuffer')
        try:
            mr = vk.VkMemoryRequirements()
            vk.vkGetBufferMemoryRequirements(d, buf, mr.ref)
            size, align, bits = int(mr.size), int(mr.alignment), int(mr.memoryTypeBits)
            with self._lock:
                if max(size, align) <= SUB_MAX:
                    alloc = self._sub_alloc(max(size, align), bits)
                else:
                    alloc = self._dedicated(size, bits)
            check(vk.vkBindBufferMemory(d, buf, alloc.mem, alloc.offset), 'vkBindBufferMemory')
        except BaseException:
            vk.vkDestroyBuffer(d, buf, None)
            raise
        return buf, alloc

    def release(self, buf, alloc: PoolAlloc) -> None:
        """Destroy the tensor's buffer and take its range back (the GPU is done with it)."""
        if buf:
            vk.vkDestroyBuffer(self.dev.device, buf, None)
        with self._lock:
            if alloc.block is not None:
                self._sub_free(alloc)
            else:
                self._cache[id(alloc)] = alloc
                self._cached_bytes += alloc.size
                while self._cached_bytes > self.cache_cap and self._cache:
                    _, old = self._cache.popitem(last=False)
                    self._cached_bytes -= old.size
                    self._free_memory(old.mem)

    def trim(self) -> None:
        """Return cached dedicated allocations and empty blocks to the driver."""
        with self._lock:
            while self._cache:
                _, a = self._cache.popitem(last=False)
                self._free_memory(a.mem)
            self._cached_bytes = 0
            top = self._free[BLOCK_ORDER]
            for b, off in list(top):
                top.discard((b, off))
                self._free_memory(self._blocks[b])
                self._blocks[b] = None

    def destroy(self) -> None:
        """Free every block and cached allocation (device teardown; no tensor is alive)."""
        self.trim()
        with self._lock:
            for mem in self._blocks:
                if mem is not None:
                    self._free_memory(mem)
            self._blocks.clear()
            self._free = [set() for _ in range(BLOCK_ORDER + 1)]

    # ---- sub-allocation (buddy) -------------------------------------------------

    def _sub_alloc(self, need: int, bits: int) -> PoolAlloc:
        order = max(MIN_ORDER, (need - 1).bit_length())
        if self._block_type is not None and not (bits >> self._block_type) & 1:
            return self._dedicated(need, bits)      # type the blocks cannot serve
        o = order
        while o <= BLOCK_ORDER and not self._free[o]:
            o += 1
        if o > BLOCK_ORDER:
            self._new_block(bits)
            o = BLOCK_ORDER
        b, off = self._free[o].pop()
        while o > order:                            # split, keep the upper halves free
            o -= 1
            self._free[o].add((b, off + (1 << o)))
        ptr = self._block_ptr[b] + off if self.mapped else 0
        return PoolAlloc(self._blocks[b], off, b, order, 1 << order, ptr)

    def _sub_free(self, a: PoolAlloc) -> None:
        b, off, o = a.block, a.offset, a.order
        while o < BLOCK_ORDER:
            buddy = (b, off ^ (1 << o))
            if buddy not in self._free[o]:
                break
            self._free[o].discard(buddy)
            off = min(off, buddy[1])
            o += 1
        self._free[o].add((b, off))
        if o == BLOCK_ORDER and len(self._free[BLOCK_ORDER]) > 1:
            self._free[o].discard((b, off))          # keep one empty block, free the rest
            self._free_memory(self._blocks[b])
            self._blocks[b] = None

    def _new_block(self, bits: int) -> None:
        mem, t = self._allocate(1 << BLOCK_ORDER, bits)
        self._block_type = t
        ptr = self._map(mem)
        try:
            b = self._blocks.index(None)
            self._blocks[b] = mem
            self._block_ptr[b] = ptr
        except ValueError:
            b = len(self._blocks)
            self._blocks.append(mem)
            self._block_ptr.append(ptr)
        self._free[BLOCK_ORDER].add((b, 0))

    # ---- dedicated allocations --------------------------------------------------

    def _dedicated(self, size: int, bits: int) -> PoolAlloc:
        cls = _size_class(size)
        for k, a in self._cache.items():
            if a.size == cls:
                del self._cache[k]
                self._cached_bytes -= cls
                return a
        mem, _ = self._allocate(cls, bits)
        return PoolAlloc(mem, 0, None, None, cls, self._map(mem))

    # ---- driver calls -----------------------------------------------------------

    def _allocate(self, size: int, bits: int):
        t = self.dev._find_memory_type(bits, vk.VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)
        mai = vk.VkMemoryAllocateInfo(sType=vk.VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
                                      allocationSize=size, memoryTypeIndex=t)
        mem = vk.VkDeviceMemory()
        check(vk.vkAllocateMemory(self.dev.device, mai.ref, None, mem.ref), 'vkAllocateMemory')
        self.allocations += 1
        return mem, t

    def _map(self, mem) -> int:
        """Host address of a whole allocation, mapped for its lifetime
        (vkFreeMemory unmaps), or 0 when the pool does not map."""
        if not self.mapped:
            return 0
        p = VOID_P()
        check(vk.vkMapMemory(self.dev.device, mem, 0, vk.VK_WHOLE_SIZE, 0, p.ref), 'vkMapMemory')
        return int(p.value)

    def _free_memory(self, mem) -> None:
        vk.vkFreeMemory(self.dev.device, mem, None)
        self.allocations -= 1

class BlockAllocator:
    def __init__(self, size: int) -> None:
        self.free = set(range(size))
        self.refs = [0] * size
        self._reclaimable_refs = [0] * size
        self.reclaimable_blocks = 0
        self.intervals = [(0, size)] if size else []

    def _claim(self, blocks):
        for block in blocks:
            assert self.refs[block] == 0
            self.refs[block] = 1
            self.free.remove(block)
        return tuple(blocks)

    def allocate(self, count: int) -> tuple[int, ...]:
        if count < 0 or count > len(self.free):
            raise RuntimeError(f"Need {count} blocks, only {len(self.free)} free")
        blocks = []
        while count:
            begin, end = self.intervals[0]
            take = min(count, end - begin)
            blocks.extend(range(begin, begin + take))
            if begin + take == end:
                self.intervals.pop(0)
            else:
                self.intervals[0] = (begin + take, end)
            count -= take
        return self._claim(blocks)

    def can_allocate_groups(self, count: int, width: int) -> bool:
        if count == 0:
            return True
        return sum((end - begin) // width for begin, end in self.intervals) >= count

    def allocate_groups(self, count: int, width: int) -> tuple[int, ...]:
        if not self.can_allocate_groups(count, width):
            raise RuntimeError(f"Need {count} contiguous groups of {width} blocks")
        blocks = []
        for i in range(len(self.intervals) - 1, -1, -1):
            begin, end = self.intervals[i]
            take = min(count, (end - begin) // width)
            if not take:
                continue
            blocks.extend(range(end - take * width, end))
            end -= take * width
            if begin == end:
                self.intervals.pop(i)
            else:
                self.intervals[i] = (begin, end)
            count -= take
            if not count:
                break
        return self._claim(blocks)

    def _change_refs(self, blocks, refs_delta, reclaimable_delta):
        refs = self.refs
        reclaimable_refs = self._reclaimable_refs
        count = self.reclaimable_blocks
        released = []
        for block in blocks:
            before = refs[block]
            eligible = reclaimable_refs[block]
            after = before + refs_delta
            new_eligible = eligible + reclaimable_delta
            assert before > 0 and 0 <= new_eligible <= after
            count -= before == eligible
            count += after > 0 and after == new_eligible
            refs[block] = after
            reclaimable_refs[block] = new_eligible
            if after == 0:
                self.free.add(block)
                released.append((block, block + 1))
        self.reclaimable_blocks = count
        return released

    def retain(self, blocks, *, reclaimable=False) -> None:
        self._change_refs(blocks, 1, int(reclaimable))

    def set_reclaimable(self, blocks, reclaimable) -> None:
        self._change_refs(blocks, 0, 1 if reclaimable else -1)

    def release(self, blocks, *, reclaimable=False) -> None:
        released = self._change_refs(blocks, -1, -int(reclaimable))
        if not released:
            return
        intervals = []
        for begin, end in sorted(self.intervals + released):
            if intervals and intervals[-1][1] == begin:
                intervals[-1] = (intervals[-1][0], end)
            else:
                intervals.append((begin, end))
        self.intervals = intervals

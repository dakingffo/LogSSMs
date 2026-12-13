"""Closed-loop request release shared by CPU cache replays."""

from bisect import bisect_right
from collections import Counter, deque
from math import isfinite


class ReplayClient:
    def __init__(
        self, records, max_running_requests, batch_size, tree_concurrency, dependencies, trace_overlap
    ):
        self.records = records
        self.finished = set()
        self._outgoing_completions, self._incoming_completions = [], []
        self.active_trees = set()
        self.open_trees = set()
        self.peak_tree_concurrency = 0
        self.dependencies = dependencies
        self.trace_overlap = trace_overlap
        self.arrival_batch_size = batch_size

        sessions = {}
        indices = {record["uid"]: i for i, record in enumerate(records)}
        self.children = [[] for _ in records]
        for uid, record in enumerate(records):
            sessions.setdefault(record["tree_id"], []).append(uid)
            if record["parent"] is not None:
                self.children[indices[record["parent"]]].append(uid)
        self.remaining = Counter(record["tree_id"] for record in records)
        self.unopened = deque(sessions.items())
        self.ready = []
        self.peak_session_inflight = 0
        if trace_overlap:
            self.session_inflight = Counter()
            self.trace_end_order = {}
            self.trace_completed_prefix = dict.fromkeys(sessions, 0)
            self.trace_required_prefix = [0] * len(records)
            for tree_id, uids in sessions.items():
                ends = []
                for uid in uids:
                    start = records[uid].get("t")
                    duration = records[uid].get("api_time")
                    if (
                        start is None
                        or duration is None
                        or not isfinite(start)
                        or not isfinite(duration)
                        or duration <= 0
                    ):
                        raise ValueError(
                            "Trace overlap requires finite arrival times and positive API durations"
                        )
                    ends.append((start + duration, uid))
                ends.sort()
                end_times, order = zip(*ends)
                self.trace_end_order[tree_id] = order
                for uid in uids:
                    self.trace_required_prefix[uid] = bisect_right(end_times, records[uid]["t"])
        self.tree_concurrency = tree_concurrency or (len(sessions) if dependencies else max_running_requests)

    def _open_sessions(self):
        while self.unopened and len(self.open_trees) < self.tree_concurrency:
            tree_id, uids = self.unopened.popleft()
            self.open_trees.add(tree_id)
            self.ready.extend(uid for uid in uids if self.records[uid]["parent"] is None)
        self.peak_tree_concurrency = max(self.peak_tree_concurrency, len(self.open_trees))

    @property
    def client_has_pending_completions(self):
        return bool(self._outgoing_completions or self._incoming_completions)

    def ready_requests(self):
        # Model one receive interval for detokenization, streaming, and
        # client submission before the response can trigger a new request.
        visible, self._incoming_completions = (
            self._incoming_completions,
            self._outgoing_completions,
        )
        self._outgoing_completions = []
        release_changed = bool(visible) or (
            bool(self.unopened) and len(self.open_trees) < self.tree_concurrency
        )
        for uid in visible:
            tree_id = self.records[uid]["tree_id"]
            self.active_trees.discard(tree_id)
            if self.trace_overlap:
                self.session_inflight[tree_id] -= 1
                order = self.trace_end_order[tree_id]
                prefix = self.trace_completed_prefix[tree_id]
                while prefix < len(order) and order[prefix] in self.finished:
                    prefix += 1
                self.trace_completed_prefix[tree_id] = prefix
            self.remaining[tree_id] -= 1
            if self.remaining[tree_id] == 0:
                self.open_trees.remove(tree_id)
            self.ready.extend(self.children[uid])
        self._open_sessions()
        if self.trace_overlap:
            if not release_changed:
                return
            ready, self.ready = self.ready, []
            ready.sort(key=lambda uid: (self.records[uid]["t"], self.records[uid]["dispatch_index"]))
            for uid in ready:
                tree_id = self.records[uid]["tree_id"]
                if self.trace_required_prefix[uid] > self.trace_completed_prefix[tree_id]:
                    self.ready.append(uid)
                    continue
                self.session_inflight[tree_id] += 1
                self.peak_session_inflight = max(self.peak_session_inflight, self.session_inflight[tree_id])
                yield uid
            return
        if self.dependencies:
            ready, self.ready = self.ready, []
            ready.sort(key=lambda uid: (self.records[uid].get("t", 0), self.records[uid]["dispatch_index"]))
            yield from ready
            return

        blocked = []
        sent = 0
        for uid in sorted(self.ready, key=lambda uid: self.records[uid]["dispatch_index"]):
            tree_id = self.records[uid]["tree_id"]
            if tree_id in self.active_trees or sent == self.arrival_batch_size:
                blocked.append(uid)
                continue
            self.active_trees.add(tree_id)
            sent += 1
            yield uid
        self.ready = blocked

    def complete(self, uid):
        self.finished.add(uid)
        self._outgoing_completions.append(uid)

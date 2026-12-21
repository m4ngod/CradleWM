"""Optional storage layer for Stage 15. No device labels or evaluation imports.

Create Memory(*learn(observe, budget=192)). Call accept(world, report) on
each adaptation of memory.source. Use parts() for assemblies or recall()
for the six-query selection. memory.library contains only promoted numeric
functions. The complete source predictor is always preserved, even if a
local operation in it was ineligible for the cross-device function library.
Snapshots use JSON, not executable serialization. Checksums detect accidental
changes. Only load records produced by a trusted learner.
"""
from pathlib import Path
import json

import cwm15
from language15 import digest


def _json(v):
    return json.dumps(v, allow_nan=False, separators=(",", ":"), sort_keys=True)


def _record(world, info, parent=None):
    """Validate module identity and preserve only the review metadata needed."""
    before = parent.keys() if parent is not None else {}
    after = world.keys()
    changed = sorted(k for k in after if after[k] != before.get(k))
    tag = info["diagnosis"]
    choice = info["choice"]
    if (info["before"] != before or info["after"] != after
            or sorted(info["changed"]) != changed or cwm15.category(choice) != tag):
        raise ValueError("Mismatched model, source or decision")
    if parent is not None:
        if (tag not in after or changed != [tag] or parent.sensor.redundancy() < .18
                or info["losses"][choice] >= info["losses"]["keep"]):
            raise ValueError("Expected a reviewed single-component change")
    elif tag != "law":
        raise ValueError("A source must be a newly learned world")
    if info["promote"] is True:
        # Recheck the original quantitative admission gate. An operation
        # present in a fitted model need not qualify for the separate library.
        loss = info["losses"]
        plain = [k for k in loss if k not in ("law-new", "law-reuse")]
        simple = cwm15.select(dict.fromkeys(plain), loss, parent)[0]
        if (choice != "law-new" or world.law.op is None
                or not loss[choice] < .90*loss[simple]
                or not loss[simple]-loss[choice] > .025):
            raise ValueError("Unsupported promotion")
    fields = ("choice", "diagnosis", "changed", "before", "after", "losses", "promote")
    return _json(dict(model=world.export(), review={k: info[k] for k in fields}))


def _restore(record):
    entry = json.loads(record)
    return cwm15.World.restore(entry["model"]), entry["review"]


class Memory:
    """One immutable source, accepted alternatives and approved operations."""

    def __init__(self, source, report):
        self._source = _record(source, report)
        self._updates = []

    @property
    def source(self):
        return _restore(self._source)[0]

    @property
    def library(self):
        ops = {}
        for record in [self._source, *self._updates]:
            world, info = _restore(record)
            if info["promote"] is True and world.law.op is not None:
                ops[world.law.op.key] = world.law.op
        return tuple(ops.values())

    def accept(self, world, report):
        """Return False without writing if unconfirmed, unchanged or repeated."""
        if report["diagnosis"] in ("undecided", "keep"):
            return False
        record = _record(world, report, self.source)
        if record in self._updates:
            return False
        self._updates.append(record)
        return True

    def parts(self):
        return cwm15.combine(self.source, [_restore(s) for s in self._updates])

    def recall(self, observe, seed=15, budget=6):
        return cwm15.recall(observe, self.parts(), seed=seed, budget=budget)

    def dumps(self):
        data = dict(version=1, source=json.loads(self._source),
                    updates=[json.loads(r) for r in self._updates],
                    approved=[dict(key=op.key, values=op.values) for op in self.library])
        return _json(dict(data=data, checksum=digest(data)))

    @classmethod
    def loads(cls, payload):
        envelope = json.loads(payload)
        data = envelope["data"]
        if data["version"] != 1 or digest(data) != envelope["checksum"]:
            raise ValueError("Unsupported or inconsistent memory")
        mem = cls(*_restore(_json(data["source"])))
        for item in data["updates"]:
            if not mem.accept(*_restore(_json(item))):
                raise ValueError("Nonpersistent entry in snapshot")
        if mem.dumps() != _json(envelope):
            raise ValueError("Snapshot disagrees with reviewed records")
        return mem

    def save(self, path):
        Path(path).write_text(self.dumps(), encoding="utf8")

    @classmethod
    def load(cls, path):
        return cls.loads(Path(path).read_text(encoding="utf8"))

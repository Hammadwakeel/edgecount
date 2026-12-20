"""Body+head identity fusion and appearance-gated online relinking.

``FusedIdentity`` runs on the outputs of two trackers (person boxes and head boxes). Head tracks are
associated with body tracks every frame (head centre inside the upper body, see
:func:`edgecount.heads.associate_heads`); after ``bind_votes`` consistent frames the two tracks are
bound into one identity. A person whose body is occluded keeps the identity through the head track
and vice versa, and a body track that restarts after occlusion is re-joined through the head.
Identities never absorb two tracks of the same kind that are visible at the same time.

``Relinker`` hands the identity of a recently lost track to a new track that starts close to where it
vanished *and* looks the same (cosine similarity of the appearance embeddings). It runs online, before
the counters, so the rearm rule of :class:`edgecount.counter.LineCounter` also holds across identity
churn: a person whose id changes near the line is not counted twice.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .heads import associate_heads, virtual_foot

Point = tuple[float, float]


class FusedIdentity:
    def __init__(self, bind_votes: int = 3, body_heads: float = 6.5, anchor: str = "foot"):
        self.bind_votes = bind_votes
        self.body_heads = body_heads
        self.anchor = anchor  # "foot": body bottom, else virtual foot | "head": head centre, else body head
        self._fid: dict[tuple[str, int], int] = {}  # track key -> its own id (assigned at birth)
        self._parent: dict[int, int] = {}  # union-find over ids; the root is the oldest id
        self._members: dict[int, set] = {}  # root id -> track keys
        self._votes: dict[tuple[int, int], int] = {}
        self._next = 1
        self.binds = 0

    def _id(self, key: tuple[str, int]) -> int:
        if key not in self._fid:
            self._fid[key] = self._next
            self._members[self._next] = {key}
            self._next += 1
        return self._fid[key]

    def root(self, i: int) -> int:
        while i in self._parent:
            i = self._parent[i]
        return i

    def _union(self, a: int, b: int, active: set) -> None:
        ra, rb = self.root(a), self.root(b)
        if ra == rb:
            return
        ma, mb = self._members[ra], self._members[rb]
        for kind in ("b", "h"):  # never merge two tracks of one kind that are visible now
            if any(k in active for k in ma if k[0] == kind) and any(k in active for k in mb if k[0] == kind):
                return
        keep, drop = (ra, rb) if ra < rb else (rb, ra)
        self._parent[drop] = keep
        self._members[keep] |= self._members.pop(drop)
        self.binds += 1

    def update(self, bodies: np.ndarray, heads: np.ndarray, body_emb=None) -> list:
        """``bodies`` / ``heads``: tracker rows (M, >=5: x1 y1 x2 y2 id ...). ``body_emb``: list per body row.

        Returns ``[(identity, point, height, embedding)]``, one item per visible identity.
        """
        bkeys = [("b", int(r[4])) for r in bodies]
        hkeys = [("h", int(r[4])) for r in heads]
        active = set(bkeys) | set(hkeys)
        for k in active:
            self._id(k)
        match = associate_heads(heads[:, :4], bodies[:, :4]) if len(heads) and len(bodies) else np.full(len(heads), -1)
        for hi, bi in enumerate(match):
            if bi < 0:
                continue
            ih, ib = self._fid[hkeys[hi]], self._fid[bkeys[bi]]
            v = self._votes.get((ih, ib), 0) + 1
            self._votes[(ih, ib)] = v
            if v >= self.bind_votes:
                self._union(ih, ib, active)

        # until a pair is bound, show it under the older identity anyway (no duplicate for a few frames)
        show: dict[tuple[str, int], int] = {k: self.root(self._fid[k]) for k in active}
        for hi, bi in enumerate(match):
            if bi < 0:
                continue
            hk, bk = hkeys[hi], bkeys[bi]
            rh, rb = show[hk], show[bk]
            if rh == rb:
                continue
            old, moved = (rh, bk) if rh < rb else (rb, hk)
            if not any(show[k] == old for k in active if k[0] == moved[0] and k != moved):
                show[moved] = old

        groups: dict[int, dict] = {}
        for i, (k, r) in enumerate(zip(bkeys, bodies)):
            g = groups.setdefault(show[k], {})
            g.setdefault("body", (r, None if body_emb is None else body_emb[i]))
        for k, r in zip(hkeys, heads):
            groups.setdefault(show[k], {}).setdefault("head", r)
        items = []
        self.body_boxes = {}  # identity -> body tracker row (for MOT-format output)
        for gid, g in groups.items():
            body, emb = g.get("body", (None, None))
            head = g.get("head")
            if self.anchor == "head":
                if head is not None:
                    pt = ((head[0] + head[2]) / 2, (head[1] + head[3]) / 2)
                else:
                    pt = ((body[0] + body[2]) / 2, body[1] + (body[3] - body[1]) / 15.0)
            elif body is not None:
                pt = ((body[0] + body[2]) / 2, body[3])
            else:
                pt = virtual_foot(head[:4], None, self.body_heads)
            h = float(body[3] - body[1]) if body is not None else float(head[3] - head[1]) * (self.body_heads + 1)
            if body is not None:
                self.body_boxes[gid] = body
            items.append((gid, (float(pt[0]), float(pt[1])), h, emb))
        return items


@dataclass(frozen=True)
class RelinkConfig:
    radius: float = 0.5  # max distance between the lost track's last point and the new one, in heights
    max_gap_frames: int = 30
    min_similarity: float = 0.8  # cosine similarity of appearance embeddings (required)


class Relinker:
    def __init__(self, cfg: RelinkConfig):
        self.cfg = cfg
        self._last: dict[int, tuple[int, Point, float, np.ndarray | None]] = {}  # canonical id -> state
        self._alias: dict[int, int] = {}
        self._seen: set[int] = set()
        self.links = 0
        self.dropped = 0

    def canon(self, i: int) -> int:
        return self._canon(i)

    def _canon(self, i: int) -> int:
        while i in self._alias:
            i = self._alias[i]
        return i

    def process(self, frame: int, items: list) -> list:
        c = self.cfg
        raw_now = {it[0] for it in items}
        # an alias whose target track is itself visible again joined two different people: undo it
        for src in [s for s in self._alias if s in raw_now and self._canon(s) in raw_now]:
            del self._alias[src]
            self.dropped += 1
        canon_now = {self._canon(i) for i in raw_now}
        out, used = [], set()
        for tid, pt, h, emb in items:
            if tid not in self._seen and emb is not None:
                best, best_sim = None, c.min_similarity
                for cid, (f, lp, lh, le) in self._last.items():
                    if cid in canon_now or le is None or not (0 < frame - f <= c.max_gap_frames):
                        continue
                    if ((lp[0] - pt[0]) ** 2 + (lp[1] - pt[1]) ** 2) ** 0.5 > c.radius * max(lh, h):
                        continue
                    na, nb = float(np.linalg.norm(le)), float(np.linalg.norm(emb))
                    sim = float(np.dot(le, emb)) / (na * nb) if na > 0 and nb > 0 else 0.0
                    if sim >= best_sim:
                        best, best_sim = cid, sim
                if best is not None:
                    self._alias[tid] = best
                    canon_now.add(best)
                    self.links += 1
            self._seen.add(tid)
            cid = self._canon(tid)
            if cid in used:  # never emit one identity twice in a frame
                self._alias.pop(tid, None)
                cid = tid
            used.add(cid)
            old = self._last.get(cid)
            e = emb if emb is None or old is None or old[3] is None else 0.8 * old[3] + 0.2 * np.asarray(emb)
            self._last[cid] = (frame, pt, h, e)
            out.append((cid, pt, h, emb))
        if len(self._last) > 4096:  # forget stale identities
            for cid in [k for k, v in self._last.items() if frame - v[0] > c.max_gap_frames]:
                del self._last[cid]
        return out

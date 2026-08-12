"""Per-session touch → move → alert state machine for theft detection.

When a hand covers the object, YOLO often drops the box. We (1) coast a
locked grab by following the palm, and (2) remember recent YOLO boxes so a
second pickup that covers the object can still re-acquire via the hand.
"""

import logging
import math
import threading
import time
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)

TOUCH_FRAMES = 2
MOVE_FRAMES = 2
MOVE_FRAC = 0.025
COOLDOWN_SEC = 5.0
IOU_MATCH_MIN = 0.2
CENTER_MATCH_MAX = 0.12
TRACK_TTL_FRAMES = 8
COAST_TTL_FRAMES = 24
# Palm must be inside/near the object box itself (no "nearby in frame" shortcut)
COAST_BOX_PAD = 0.04
MAX_COAST_SHIFT = 0.035
RECENT_MEMORY_SEC = 6.0
RECENT_BOX_PAD = 0.03

_lock = threading.Lock()
_sessions: dict[str, "SessionTracker"] = {}


def _iou(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def _center(box):
    return ((box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0)


def _dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _palm_center(landmarks):
    idxs = (0, 5, 9, 13, 17)
    pts = [landmarks[i] for i in idxs if i < len(landmarks)]
    if not pts:
        return None
    return (
        sum(p[0] for p in pts) / len(pts),
        sum(p[1] for p in pts) / len(pts),
    )


def _shift_box_to(box, new_center):
    cx, cy = _center(box)
    dx = new_center[0] - cx
    dy = new_center[1] - cy
    return [box[0] + dx, box[1] + dy, box[2] + dx, box[3] + dy]


def _clamp_box(box):
    x1, y1, x2, y2 = box
    x1 = min(max(x1, 0.0), 1.0)
    y1 = min(max(y1, 0.0), 1.0)
    x2 = min(max(x2, 0.0), 1.0)
    y2 = min(max(y2, 0.0), 1.0)
    if x2 < x1:
        x1, x2 = x2, x1
    if y2 < y1:
        y1, y2 = y2, y1
    return [x1, y1, x2, y2]


def _point_near_box(point, box, pad=0.06):
    x1, y1, x2, y2 = box
    return (x1 - pad) <= point[0] <= (x2 + pad) and (y1 - pad) <= point[1] <= (y2 + pad)


def _nudge_box_toward(box, target, max_shift):
    """Move box center toward target by at most max_shift (normalized)."""
    cx, cy = _center(box)
    dx, dy = target[0] - cx, target[1] - cy
    dist = math.hypot(dx, dy)
    if dist < 1e-6:
        return list(box)
    if dist <= max_shift:
        return _clamp_box(_shift_box_to(box, target))
    scale = max_shift / dist
    return _clamp_box(_shift_box_to(box, (cx + dx * scale, cy + dy * scale)))


def _nearest_palm_on_box(palms, box, pad=COAST_BOX_PAD):
    """Return a palm only if it lies on/inside the object box — never by distance alone."""
    best = None
    best_d = float("inf")
    bc = _center(box)
    for palm in palms:
        if not _point_near_box(palm, box, pad=pad):
            continue
        d = _dist(palm, bc)
        if d < best_d:
            best_d = d
            best = palm
    return best


@dataclass
class RecentObject:
    label: str
    box: list
    confidence: float
    seen_at: float


@dataclass
class TrackedObject:
    track_id: int
    label: str
    box: list
    confidence: float = 0.0
    touch_streak: int = 0
    move_streak: int = 0
    locked_center: tuple | None = None
    locked_palm: tuple | None = None
    state: str = "idle"
    missed: int = 0
    last_alert_at: float = 0.0
    last_yolo_at: float = 0.0
    coasting: bool = False
    from_memory: bool = False


@dataclass
class SessionTracker:
    next_id: int = 1
    tracks: dict[int, TrackedObject] = field(default_factory=dict)
    recent: list[RecentObject] = field(default_factory=list)
    label_cooldown_until: dict[str, float] = field(default_factory=dict)

    def update(self, detections, hands=None):
        if hands is None:
            hands = []
        now = time.monotonic()
        palms = []
        for hand in hands:
            palm = _palm_center(hand.get("landmarks") or [])
            if palm is not None:
                palms.append(palm)

        self._prune_recent(now)

        pairs = []
        for tid, track in self.tracks.items():
            for j, det in enumerate(detections):
                if det["label"] != track.label:
                    continue
                score = _iou(track.box, det["box"])
                if score >= IOU_MATCH_MIN:
                    pairs.append((score, tid, j))

        pairs.sort(reverse=True)
        used_tracks = set()
        used_dets = set()
        matched = []
        for score, tid, j in pairs:
            if tid in used_tracks or j in used_dets:
                continue
            used_tracks.add(tid)
            used_dets.add(j)
            matched.append((tid, j))

        center_pairs = []
        for tid, track in self.tracks.items():
            if tid in used_tracks:
                continue
            tc = _center(track.box)
            for j, det in enumerate(detections):
                if j in used_dets or det["label"] != track.label:
                    continue
                dist = _dist(tc, _center(det["box"]))
                if dist <= CENTER_MATCH_MAX:
                    center_pairs.append((dist, tid, j))
        center_pairs.sort()
        for dist, tid, j in center_pairs:
            if tid in used_tracks or j in used_dets:
                continue
            used_tracks.add(tid)
            used_dets.add(j)
            matched.append((tid, j))

        coasted = []
        for tid, track in list(self.tracks.items()):
            if tid in used_tracks:
                continue
            ghost = self._coast_from_track(track, palms, now)
            if ghost is None:
                track.missed += 1
                track.coasting = False
                # Putting the object down: break grab if hand left
                if track.missed >= 2:
                    track.touch_streak = 0
                    track.move_streak = 0
                    track.locked_center = None
                    track.locked_palm = None
                    if track.state not in ("cooldown",):
                        track.state = "idle"
                # Drop idle tracks quickly so a re-grab can use object memory
                if (
                    track.state == "idle"
                    and track.locked_center is None
                    and track.touch_streak == 0
                    and track.missed >= 1
                ):
                    del self.tracks[tid]
                    continue
                ttl = (
                    COAST_TTL_FRAMES
                    if track.last_yolo_at and (now - track.last_yolo_at) < 2.0
                    else TRACK_TTL_FRAMES
                )
                if track.missed > ttl:
                    del self.tracks[tid]
                continue
            used_tracks.add(tid)
            coasted.append((tid, ghost))

        # Second pickup under occlusion: hand must be ON a *previous* remembered box
        # (current-frame YOLO boxes are recorded after this, so we don't double-create)
        memory_labels_used = set()
        for palm in palms:
            mem = self._nearest_memory(palm, now)
            if mem is None:
                continue
            if mem.label in memory_labels_used:
                continue
            if self._label_cooling(mem.label, now):
                continue
            # Skip if YOLO already sees this object this frame
            if any(
                d["label"] == mem.label
                and (
                    _iou(d["box"], mem.box) >= 0.2
                    or _dist(_center(d["box"]), _center(mem.box)) < 0.15
                )
                for d in detections
            ):
                continue
            if any(
                t.label == mem.label
                and t.state in ("touching", "moving", "alerting")
                and _nearest_palm_on_box([palm], t.box) is not None
                for t in self.tracks.values()
            ):
                continue
            memory_labels_used.add(mem.label)
            tid = self.next_id
            self.next_id += 1
            # Keep the box where the object actually was — do not teleport to the hand
            track = TrackedObject(
                track_id=tid,
                label=mem.label,
                box=list(mem.box),
                confidence=mem.confidence,
                last_yolo_at=mem.seen_at,
                from_memory=True,
            )
            self.tracks[tid] = track
            ghost = {
                "label": mem.label,
                "confidence": mem.confidence,
                "box": list(mem.box),
                "touched": True,
                "coasting": True,
            }
            used_tracks.add(tid)
            coasted.append((tid, ghost))

        alert_label = None
        out = []

        for tid, j in matched:
            track = self.tracks[tid]
            det = detections[j]
            track.coasting = False
            track.from_memory = False
            track.last_yolo_at = now
            just_alerted = self._update_track(track, det, now, palms)
            if just_alerted and alert_label is None:
                alert_label = track.label
                self.label_cooldown_until[track.label] = now + COOLDOWN_SEC
            out.append(self._object_payload(track, det, just_alerted))

        for tid, ghost in coasted:
            track = self.tracks.get(tid)
            if track is None:
                continue
            track.coasting = True
            just_alerted = self._update_track(track, ghost, now, palms)
            if just_alerted and alert_label is None:
                alert_label = track.label
                self.label_cooldown_until[track.label] = now + COOLDOWN_SEC
            out.append(self._object_payload(track, ghost, just_alerted))

        for j, det in enumerate(detections):
            if j in used_dets:
                continue
            if self._label_cooling(det["label"], now) and not det.get("touched"):
                pass
            tid = self.next_id
            self.next_id += 1
            track = TrackedObject(
                track_id=tid,
                label=det["label"],
                box=list(det["box"]),
                confidence=float(det.get("confidence") or 0),
                last_yolo_at=now,
            )
            self.tracks[tid] = track
            just_alerted = self._update_track(track, det, now, palms)
            if just_alerted and alert_label is None:
                alert_label = track.label
                self.label_cooldown_until[track.label] = now + COOLDOWN_SEC
            out.append(self._object_payload(track, det, just_alerted))

        # Remember after matching so memory re-acquire only uses prior frames
        self._remember_detections(detections, now)
        self._prune_recent(now)

        return out, alert_label

    def _remember_detections(self, detections, now):
        for det in detections:
            self.recent.append(
                RecentObject(
                    label=det["label"],
                    box=list(det["box"]),
                    confidence=float(det.get("confidence") or 0),
                    seen_at=now,
                )
            )
        # Keep list bounded
        if len(self.recent) > 40:
            self.recent = self.recent[-40:]

    def _prune_recent(self, now):
        self.recent = [
            r for r in self.recent if (now - r.seen_at) <= RECENT_MEMORY_SEC
        ]

    def _nearest_memory(self, palm, now):
        """Only match if the palm is actually on the remembered object box."""
        best = None
        best_d = float("inf")
        for r in self.recent:
            if self._label_cooling(r.label, now):
                continue
            if not _point_near_box(palm, r.box, pad=RECENT_BOX_PAD):
                continue
            d = _dist(palm, _center(r.box))
            if d < best_d:
                best_d = d
                best = r
        return best

    def _label_cooling(self, label, now):
        until = self.label_cooldown_until.get(label, 0.0)
        return now < until

    def _coast_from_track(self, track: TrackedObject, palms, now):
        if not palms:
            return None
        if self._label_cooling(track.label, now):
            return None
        if (now - track.last_alert_at) < COOLDOWN_SEC:
            return None
        if track.locked_center is None and track.touch_streak < 1 and not track.from_memory:
            return None
        if track.last_yolo_at and (now - track.last_yolo_at) > 2.5:
            return None

        # Palm must stay on the object — prevents foreground mime of background items
        palm = _nearest_palm_on_box(palms, track.box)
        if palm is None:
            return None

        # Nudge only — never jump the box across the frame onto a distant hand
        box = _nudge_box_toward(track.box, palm, MAX_COAST_SHIFT)
        return {
            "label": track.label,
            "confidence": track.confidence,
            "box": box,
            "touched": True,
            "coasting": True,
        }

    def _object_payload(self, track, det, just_alerted):
        if just_alerted:
            state = "alerting"
        elif track.state == "cooldown":
            state = "idle"
        else:
            state = track.state
        return {
            "label": det["label"],
            "confidence": det.get("confidence", track.confidence),
            "box": list(det["box"]),
            "state": state,
            "track_id": track.track_id,
            "coasting": bool(det.get("coasting") or track.coasting),
        }

    def _update_track(self, track: TrackedObject, det, now: float, palms=None) -> bool:
        if palms is None:
            palms = []
        track.box = list(det["box"])
        track.label = det["label"]
        track.confidence = float(det.get("confidence") or track.confidence)
        track.missed = 0
        center = _center(track.box)
        palm_on_obj = _nearest_palm_on_box(palms, track.box)

        if self._label_cooling(track.label, now) or (now - track.last_alert_at) < COOLDOWN_SEC:
            track.state = "cooldown"
            track.touch_streak = 0
            track.move_streak = 0
            track.locked_center = None
            track.locked_palm = None
            track.coasting = False
            return False

        touched = bool(det.get("touched"))
        if not touched:
            track.touch_streak = 0
            track.move_streak = 0
            track.locked_center = None
            track.locked_palm = None
            track.state = "idle"
            track.coasting = False
            track.from_memory = False
            return False

        # Lock grab origin on first touch so later lift counts as movement
        if track.locked_center is None:
            track.locked_center = center
            track.locked_palm = palm_on_obj

        track.touch_streak += 1
        if track.touch_streak < TOUCH_FRAMES:
            track.state = "touching"
            track.move_streak = 0
            return False

        # Movement = object box moved. Palm motion only counts for small objects
        # (large boxes like laptops are easy to "mime" in 2D).
        box_area = max(0.0, track.box[2] - track.box[0]) * max(
            0.0, track.box[3] - track.box[1]
        )
        moved = _dist(center, track.locked_center) >= MOVE_FRAC
        if (
            not moved
            and box_area < 0.08
            and track.locked_palm is not None
            and palm_on_obj is not None
        ):
            if _dist(palm_on_obj, track.locked_palm) >= MOVE_FRAC:
                moved = True

        if moved:
            track.move_streak += 1
            track.state = "moving"
            if track.move_streak >= MOVE_FRAMES:
                track.state = "alerting"
                track.last_alert_at = now
                track.move_streak = 0
                track.touch_streak = 0
                track.locked_center = None
                track.locked_palm = None
                track.coasting = False
                track.from_memory = False
                return True
            return False

        track.move_streak = 0
        track.state = "touching"
        return False


def update_session(session_key: str, detections, hands=None):
    """Thread-safe session update. Returns (objects, alert_label)."""
    if not session_key:
        session_key = "_anon"
    with _lock:
        tracker = _sessions.get(session_key)
        if tracker is None:
            tracker = SessionTracker()
            _sessions[session_key] = tracker
        return tracker.update(detections, hands=hands)

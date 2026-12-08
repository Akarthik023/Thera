"""Reference live-feedback engine for parent-assisted home sessions.

Pure Python (stdlib only) so it can be ported line-for-line to the mobile app's TypeScript layer and used on
the server to replay sessions and test templates. It consumes landmarks for one frame at a time and returns
the session state, at most one cue, and events to sync.

Design rules (from the planning baseline and the architecture review):
* Deterministic joint-angle rules with tolerance bands and hysteresis; no learned scoring.
* Reps and holds are driven by explicit movement phases, never by raw per-frame threshold crossings.
* A correction fires only after the error persists (~1.2 s); the same cue repeats at most every ~4.5 s; only
  one cue plays at a time; praise is preferred to continuous negative feedback.
* Low visibility means "uncertain", not "wrong": corrections are suppressed, hold timers pause, and the
  only cue is a camera/setup prompt.
* When the parent marks that they are physically assisting, reps are counted and tagged as assisted but
  corrections are suppressed.
* Pain / fatigue / distress reported by the parent pauses or stops the session per the therapist's
  safety settings.
"""

from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from typing import Any

from tbcv.geometry import compute_feature, feature_joints

PRIMARY_TYPES = ("rep_rom", "hold")
FORCED_TRIGGERS = {"safety_stop", "safety_pause", "exercise_complete", "set_done"}
PRIORITY = {
    "safety_stop": 100,
    "safety_pause": 100,
    "setup_visibility": 60,
    "exercise_complete": 55,
    "set_done": 50,
    "correction_not_reached": 40,
    "correction_overshoot": 40,
    "correction_below_target": 40,
    "correction_above_target": 40,
    "correction_hold_longer": 40,
    "correction_compensation": 35,
    "hold_done": 30,
    "praise": 20,
}


@dataclass
class EngineConfig:
    correction_persist_ms: int = 1200
    same_cue_interval_ms: int = 4500
    any_cue_gap_ms: int = 2500
    tracking_lost_after_ms: int = 500
    setup_cue_after_ms: int = 3000
    setup_cue_interval_ms: int = 8000
    queued_cue_ttl_ms: int = 3000
    partial_drop_deg: float = 8.0
    # A movement becomes a rep attempt (and can be a partial rep) only after covering this share of the way from
    # rest to target. Smaller drifts near rest are ignored: with a rest band at the edge of where the child
    # actually rests, 2-3 degrees of pose-model noise would otherwise count as "did not reach the target".
    min_attempt_fraction: float = 0.3
    max_frame_gap_ms: int = 500
    min_partial_hold_ms: int = 1000


@dataclass
class FrameInput:
    t_ms: int
    joints: Mapping[str, tuple[float, float, float]]  # canonical joint -> (x, y, visibility/score)
    assisted: bool = False  # parent indicates they are physically helping


@dataclass
class FiredCue:
    key: str
    trigger: str
    rule_id: str | None
    text: dict[str, str]


@dataclass
class EngineEvent:
    client_event_id: str
    event_type: str
    t_ms: int
    rule_id: str | None = None
    cue_key: str | None = None
    cue_fired: bool = False
    quality_flag: str | None = None
    payload: dict[str, Any] = field(default_factory=dict)


@dataclass
class RepRecord:
    set_index: int
    rep_index: int
    rule_id: str
    outcome: str  # completed | partial
    started_t_ms: int
    duration_ms: int
    hold_ms: int
    peak_value: float | None
    assisted: bool
    uncertain_ms: int


@dataclass
class EngineOutput:
    t_ms: int
    status: str  # tracking | uncertain | resting | paused_safety | stopped | complete
    phase: str
    value: float | None
    reps_completed_in_set: int
    rep_target: int
    set_index: int
    sets: int
    hold_ms: int
    hold_target_ms: int
    cue: FiredCue | None
    events: list[EngineEvent]

    @property
    def complete(self) -> bool:
        return self.status == "complete"


class SessionEngine:
    def __init__(self, template: Mapping[str, Any], config: EngineConfig | None = None):
        self.cfg = config or EngineConfig()
        self.template = template
        rules = list(template["rules"])
        primary = [r for r in rules if r["type"] in PRIMARY_TYPES]
        if len(primary) != 1:
            raise ValueError("template must have exactly one primary rule (rep_rom or hold)")
        self.primary: dict[str, Any] = primary[0]
        self.comp_rules = [r for r in rules if r["type"] == "compensation_limit"]
        joints = set(template.get("required_joints", []))
        for r in rules:
            joints.update(feature_joints(r["feature"]))
        self.required_joints = sorted(joints)
        self.visibility_min = float(template.get("visibility_min", 0.5))
        self.rep_target = int(template.get("rep_target") or 1)
        self.sets = int(template.get("sets") or 1)
        self.rest_between_sets_ms = int(float(template.get("rest_between_sets_seconds", 30)) * 1000)
        self.hold_target_ms = int(float(self.primary.get("hold_seconds") or 0) * 1000)
        self.safety = template.get("safety") or {}
        self._cues: dict[tuple[str, str | None], dict[str, Any]] = {}
        for c in template.get("cues", []):
            self._cues.setdefault((c["trigger"], c.get("rule_id")), c)

        self.status = "tracking"
        self.phase = "waiting_for_rest" if self.primary["type"] == "rep_rom" else "positioning"
        self.set_index = 0
        self.completed_in_set = 0
        self.attempt_in_set = 0
        self.reps: list[RepRecord] = []
        self.events: list[EngineEvent] = []
        self._seq = 0
        self._last_t: int | None = None
        self._last_value: float | None = None
        self._uncertain_since: int | None = None
        self._uncertain_reported = False
        self._pending: dict[str, int] = {}
        self._queue: list[tuple[str, str | None, int]] = []
        self._last_cue_t: int | None = None
        self._last_cue_by_key: dict[str, int] = {}
        self._rest_until: int | None = None
        self._assisted_prev = False
        self._comp_episode: dict[str, bool] = {}
        self._forced: FiredCue | None = None
        self._reset_attempt(None)
        self.tracked_ms = 0
        self.uncertain_ms = 0
        self.assisted_ms = 0
        self.cue_counts: dict[str, int] = {}
        self.compensation_episodes = 0
        self.safety_reports: list[dict[str, Any]] = []

    # ------------------------------------------------------------------ public API
    def update(self, frame: FrameInput) -> EngineOutput:
        t = int(frame.t_ms)
        dt = 0 if self._last_t is None else max(0, min(t - self._last_t, self.cfg.max_frame_gap_ms))
        self._last_t = t
        events: list[EngineEvent] = []
        candidates: list[tuple[str, str | None]] = []

        if self.status in ("stopped", "complete", "paused_safety"):
            return self._output(t, None, None, events)
        if self.status == "resting":
            if self._rest_until is not None and t >= self._rest_until:
                self.status = "tracking"
                self._reset_attempt(None)
                self.phase = "waiting_for_rest" if self.primary["type"] == "rep_rom" else "positioning"
                self._emit(events, "set_started", t, payload={"set_index": self.set_index})
            else:
                return self._output(t, None, None, events)

        if frame.assisted != self._assisted_prev:
            self._emit(events, "assist_started" if frame.assisted else "assist_ended", t)
            self._assisted_prev = frame.assisted

        missing = [
            j for j in self.required_joints
            if j not in frame.joints or float(frame.joints[j][2]) < self.visibility_min
        ]
        value, _ = compute_feature(self.primary["feature"], frame.joints, self.visibility_min)
        if missing or value is None:
            self.uncertain_ms += dt
            if self.phase not in ("rest", "positioning"):
                self._attempt_uncertain_ms += dt
            if self._uncertain_since is None:
                self._uncertain_since = t
            if not self._uncertain_reported and t - self._uncertain_since >= self.cfg.tracking_lost_after_ms:
                self._uncertain_reported = True
                self.status = "uncertain"
                self._emit(events, "tracking_lost", t, quality_flag="low_visibility",
                           payload={"missing_joints": missing})
            self._pending.clear()
            if t - self._uncertain_since >= self.cfg.setup_cue_after_ms:
                candidates.append(("setup_visibility", None))
            cue = self._select_cue(t, candidates, events)
            return self._output(t, cue, None, events)

        if self._uncertain_since is not None:
            if self._uncertain_reported:
                self._emit(events, "tracking_restored", t,
                           payload={"uncertain_ms": t - self._uncertain_since})
            self._uncertain_since = None
            self._uncertain_reported = False
            self.status = "tracking"
        self.tracked_ms += dt
        if frame.assisted:
            self.assisted_ms += dt
        self._last_value = value

        if self.primary["type"] == "rep_rom":
            self._step_rep_rom(value, t, dt, frame.assisted, events, candidates)
        else:
            self._step_hold(value, t, dt, frame.assisted, events, candidates)

        if self.status == "tracking":
            for r in self.comp_rules:
                cv, _ = compute_feature(r["feature"], frame.joints, self.visibility_min)
                if cv is not None:
                    self._step_compensation(r, cv, t, events, candidates)

        if frame.assisted:
            candidates = [c for c in candidates if not c[0].startswith("correction")]
            self._queue = [q for q in self._queue if not q[0].startswith("correction")]
        cue = self._forced or self._select_cue(t, candidates, events)
        self._forced = None
        return self._output(t, cue, value, events)

    def report_safety(self, kind: str, t_ms: int) -> EngineOutput:
        """Parent reports pain, fatigue or distress. Stops or pauses per the template's safety settings."""
        events: list[EngineEvent] = []
        stop_on = self.safety.get("stop_on", ["pain", "distress"])
        pause_on = self.safety.get("pause_on", ["fatigue"])
        action = "stop" if kind in stop_on else "pause" if kind in pause_on else "log"
        self.safety_reports.append({"kind": kind, "t_ms": t_ms, "action": action})
        self._emit(events, "safety_reported", t_ms, quality_flag="safety", payload={"kind": kind, "action": action})
        cue = None
        if action == "stop":
            self.status = "stopped"
            self._emit(events, "session_stopped", t_ms, payload={"reason": kind})
            cue = self._force_cue(t_ms, "safety_stop", self.safety.get("stop_instruction", {}), events)
        elif action == "pause":
            self.status = "paused_safety"
            cue = self._force_cue(t_ms, "safety_pause", self.safety.get("pause_instruction", {}), events)
        self._forced = None
        return self._output(t_ms, cue, self._last_value, events)

    def resume(self, t_ms: int) -> EngineOutput:
        events: list[EngineEvent] = []
        if self.status == "paused_safety":
            self.status = "tracking"
            self._reset_attempt(None)
            self.phase = "waiting_for_rest" if self.primary["type"] == "rep_rom" else "positioning"
            self._pending.clear()
            self._queue.clear()
            self._emit(events, "session_resumed", t_ms)
        return self._output(t_ms, None, self._last_value, events)

    def summary(self) -> dict[str, Any]:
        done = [r for r in self.reps if r.outcome == "completed"]
        peaks = [r.peak_value for r in done if r.peak_value is not None]
        total = self.tracked_ms + self.uncertain_ms
        return {
            "status": self.status,
            "completed": self.status == "complete",
            "rule_id": self.primary["id"],
            "feature": self.primary["feature"],
            "sets_target": self.sets,
            "sets_completed": self.set_index + (1 if self.status == "complete" else 0),
            "rep_target_per_set": self.rep_target,
            "reps_completed": len(done),
            "reps_partial": sum(1 for r in self.reps if r.outcome == "partial"),
            "reps_assisted": sum(1 for r in done if r.assisted),
            "peak_value_mean": round(sum(peaks) / len(peaks), 1) if peaks else None,
            "peak_value_min": round(min(peaks), 1) if peaks else None,
            "peak_value_max": round(max(peaks), 1) if peaks else None,
            "hold_ms_mean": int(sum(r.hold_ms for r in done) / len(done)) if done else None,
            "tracked_ms": self.tracked_ms,
            "uncertain_ms": self.uncertain_ms,
            "uncertain_ratio": round(self.uncertain_ms / total, 3) if total else None,
            "assisted_ms": self.assisted_ms,
            "cues_fired": dict(self.cue_counts),
            "compensation_episodes": self.compensation_episodes,
            "safety_reports": list(self.safety_reports),
            "measurement_note": "2D single-camera estimates for exercise guidance; not clinical measurements",
        }

    def reps_as_dicts(self) -> list[dict[str, Any]]:
        return [asdict(r) for r in self.reps]

    # ------------------------------------------------------------------ rule steps
    def _step_rep_rom(self, v: float, t: int, dt: int, assisted: bool,
                      events: list[EngineEvent], cands: list[tuple[str, str | None]]) -> None:
        r = self.primary
        target, tol, rest = float(r["target"]), float(r["tolerance"]), float(r["rest_value"])
        rest_tol = float(r.get("rest_tolerance") or tol)
        margin = float(r.get("hysteresis_margin", 5.0))
        overshoot_ok = bool(r.get("allow_overshoot", True))
        sgn = 1.0 if target >= rest else -1.0
        d = (v - rest) * sgn
        span = abs(target - rest)
        beyond = (v - target) * sgn  # > 0 means past the target, away from rest

        def enters_target() -> bool:
            return abs(v - target) <= tol or (overshoot_ok and d >= span - tol)

        def leaves_target_toward_rest() -> bool:
            return d < span - tol - margin

        overshooting = not overshoot_ok and beyond > tol + margin
        self._persist("overshoot", overshooting, t, cands, "correction_overshoot", r["id"])

        if self.phase == "waiting_for_rest":
            # Start, after a set break, or after a safety pause: the child may be mid-movement. Nothing counts
            # until they have been seen in the rest position.
            if d <= rest_tol:
                self.phase = "rest"
        elif self.phase == "rest":
            if d > rest_tol + margin:
                self._reset_attempt(t)
                self.phase = "moving"
                self._attempt_peak_d = d
                self._attempt_peak_value = v
        elif self.phase == "moving":
            self._attempt_assisted |= assisted
            self._track_peak(d, v)
            if enters_target() and not overshooting:
                self.phase = "at_target"
            elif (self._attempt_peak_d - d > self.cfg.partial_drop_deg and d < span - tol
                  and self._attempt_peak_d >= self.cfg.min_attempt_fraction * span):
                self.phase = "returning"
                self._attempt_outcome = "partial"
                self._emit(events, "rep_partial", t, rule_id=r["id"],
                           payload={"peak_value": round(self._attempt_peak_value, 1), "target": target})
                self._queue_cue("correction_not_reached", r["id"], t)
            elif d <= rest_tol:
                self.phase = "rest"  # small movement that never became an attempt
        elif self.phase == "at_target":
            self._attempt_assisted |= assisted
            self._track_peak(d, v)
            self._attempt_hold_ms += dt
            if self.hold_target_ms and self._attempt_hold_ms >= self.hold_target_ms and not self._hold_done:
                self._hold_done = True
                self._emit(events, "hold_completed", t, rule_id=r["id"], payload={"hold_ms": self._attempt_hold_ms})
                self._queue_cue("hold_done", r["id"], t)
            if overshooting:
                self.phase = "moving"
            elif leaves_target_toward_rest():
                self.phase = "returning"
                if self.hold_target_ms and self._attempt_hold_ms < self.hold_target_ms:
                    self._attempt_outcome = "partial"
                    self._emit(events, "hold_too_short", t, rule_id=r["id"],
                               payload={"hold_ms": self._attempt_hold_ms, "required_ms": self.hold_target_ms})
                    self._queue_cue("correction_hold_longer", r["id"], t)
                else:
                    self._attempt_outcome = "completed"
        elif self.phase == "returning":
            if d <= rest_tol:
                self.phase = "rest"
                self._finish_attempt(t, events)

    def _step_hold(self, v: float, t: int, dt: int, assisted: bool,
                   events: list[EngineEvent], cands: list[tuple[str, str | None]]) -> None:
        r = self.primary
        target, tol = float(r["target"]), float(r["tolerance"])
        margin = float(r.get("hysteresis_margin", 5.0))
        inside = abs(v - target) <= tol
        outside = abs(v - target) > tol + margin

        if self.phase == "positioning":
            if self._attempt_start is None:
                self._reset_attempt(t)
            below = outside and v < target
            above = outside and v > target
            self._persist("hold_below", below, t, cands, "correction_below_target", r["id"])
            self._persist("hold_above", above, t, cands, "correction_above_target", r["id"])
            if inside:
                self.phase = "holding"
                self._attempt_hold_ms = 0
                self._attempt_value_sum = 0.0
                self._attempt_value_n = 0
        elif self.phase == "holding":
            self._attempt_assisted |= assisted
            self._attempt_hold_ms += dt
            self._attempt_value_sum += v
            self._attempt_value_n += 1
            if self._attempt_hold_ms >= self.hold_target_ms:
                self._attempt_outcome = "completed"
                self._attempt_peak_value = self._attempt_value_sum / max(1, self._attempt_value_n)
                self._emit(events, "hold_completed", t, rule_id=r["id"], payload={"hold_ms": self._attempt_hold_ms})
                self.phase = "release_wait"
                self._finish_attempt(t, events)
            elif outside:
                self._emit(events, "hold_broken", t, rule_id=r["id"], payload={"hold_ms": self._attempt_hold_ms})
                if self._attempt_hold_ms >= self.cfg.min_partial_hold_ms:
                    self._attempt_outcome = "partial"
                    self._attempt_peak_value = self._attempt_value_sum / max(1, self._attempt_value_n)
                    self._queue_cue("correction_hold_longer", r["id"], t)
                    self._finish_attempt(t, events)
                self._reset_attempt(t)
                self.phase = "positioning"
        elif self.phase == "release_wait":
            if outside:
                self._reset_attempt(t)
                self.phase = "positioning"

    def _step_compensation(self, r: Mapping[str, Any], v: float, t: int,
                           events: list[EngineEvent], cands: list[tuple[str, str | None]]) -> None:
        max_value = float(r["max_value"])
        margin = float(r.get("hysteresis_margin", 5.0))
        rid = r["id"]
        if v > max_value:
            self._persist(f"comp:{rid}", True, t, cands, "correction_compensation", rid)
            if f"comp:{rid}" in self._pending and t - self._pending[f"comp:{rid}"] >= self.cfg.correction_persist_ms:
                if not self._comp_episode.get(rid):
                    self._comp_episode[rid] = True
                    self.compensation_episodes += 1
                    self._emit(events, "compensation_detected", t, rule_id=rid, quality_flag="compensation",
                               payload={"value": round(v, 1), "max_value": max_value})
        elif v < max_value - margin:
            self._pending.pop(f"comp:{rid}", None)
            self._comp_episode[rid] = False

    # ------------------------------------------------------------------ helpers
    def _reset_attempt(self, t: int | None) -> None:
        self._attempt_start = t
        self._attempt_peak_d = float("-inf")
        self._attempt_peak_value: float | None = None
        self._attempt_hold_ms = 0
        self._attempt_uncertain_ms = 0
        self._attempt_assisted = False
        self._attempt_outcome: str | None = None
        self._attempt_value_sum = 0.0
        self._attempt_value_n = 0
        self._hold_done = False

    def _track_peak(self, d: float, v: float) -> None:
        if d > self._attempt_peak_d:
            self._attempt_peak_d = d
            self._attempt_peak_value = v

    def _finish_attempt(self, t: int, events: list[EngineEvent]) -> None:
        outcome = self._attempt_outcome or "partial"
        start = self._attempt_start if self._attempt_start is not None else t
        rec = RepRecord(
            set_index=self.set_index,
            rep_index=self.attempt_in_set,
            rule_id=self.primary["id"],
            outcome=outcome,
            started_t_ms=start,
            duration_ms=t - start,
            hold_ms=self._attempt_hold_ms,
            peak_value=round(self._attempt_peak_value, 1) if self._attempt_peak_value is not None else None,
            assisted=self._attempt_assisted,
            uncertain_ms=self._attempt_uncertain_ms,
        )
        self.reps.append(rec)
        self.attempt_in_set += 1
        self._reset_attempt(None)
        if outcome != "completed":
            return
        self.completed_in_set += 1
        self._emit(events, "rep_completed", t, rule_id=rec.rule_id,
                   payload={"rep": self.completed_in_set, "assisted": rec.assisted, "peak_value": rec.peak_value})
        if self.completed_in_set < self.rep_target:
            self._queue_cue("praise", None, t)
            return
        self._emit(events, "set_completed", t, payload={"set_index": self.set_index})
        if self.set_index + 1 < self.sets:
            self.set_index += 1
            self.completed_in_set = 0
            self.attempt_in_set = 0
            self.status = "resting"
            self._rest_until = t + self.rest_between_sets_ms
            self._queue.clear()
            self._pending.clear()
            self._force_cue(t, "set_done", None, events)
        else:
            self.status = "complete"
            self._queue.clear()
            self._pending.clear()
            self._emit(events, "exercise_completed", t, payload={"reps": len([r for r in self.reps if r.outcome == "completed"])})
            self._force_cue(t, "exercise_complete", None, events)

    def _persist(self, key: str, active: bool, t: int, cands: list[tuple[str, str | None]],
                 trigger: str, rule_id: str | None) -> None:
        if not active:
            self._pending.pop(key, None)
            return
        start = self._pending.setdefault(key, t)
        if t - start >= self.cfg.correction_persist_ms:
            cands.append((trigger, rule_id))

    def _queue_cue(self, trigger: str, rule_id: str | None, t: int) -> None:
        self._queue.append((trigger, rule_id, t))

    def _lookup(self, trigger: str, rule_id: str | None) -> dict[str, Any] | None:
        return self._cues.get((trigger, rule_id)) or self._cues.get((trigger, None))

    def _select_cue(self, t: int, persistent: list[tuple[str, str | None]],
                    events: list[EngineEvent]) -> FiredCue | None:
        self._queue = [q for q in self._queue if t - q[2] <= self.cfg.queued_cue_ttl_ms]
        cands = [(trig, rid, True) for trig, rid, _ in self._queue] + [(trig, rid, False) for trig, rid in persistent]
        cands.sort(key=lambda c: PRIORITY.get(c[0], 0), reverse=True)
        if self._last_cue_t is not None and t - self._last_cue_t < self.cfg.any_cue_gap_ms:
            return None
        for trig, rid, queued in cands:
            cue = self._lookup(trig, rid)
            if cue is None:
                if queued:
                    self._queue = [q for q in self._queue if not (q[0] == trig and q[1] == rid)]
                continue
            key = cue["key"]
            interval = self.cfg.setup_cue_interval_ms if trig == "setup_visibility" else self.cfg.same_cue_interval_ms
            last = self._last_cue_by_key.get(key)
            if last is not None and t - last < interval:
                continue
            if queued:
                self._queue = [q for q in self._queue if not (q[0] == trig and q[1] == rid)]
            return self._fire(t, cue["key"], trig, rid, cue["text"], events)
        return None

    def _force_cue(self, t: int, trigger: str, fallback_text: dict[str, str] | None,
                   events: list[EngineEvent]) -> FiredCue | None:
        cue = self._lookup(trigger, None)
        fired = None
        if cue is not None:
            fired = self._fire(t, cue["key"], trigger, None, cue["text"], events)
        elif fallback_text:
            fired = self._fire(t, trigger, trigger, None, dict(fallback_text), events)
        self._forced = fired
        return fired

    def _fire(self, t: int, key: str, trigger: str, rule_id: str | None, text: dict[str, str],
              events: list[EngineEvent]) -> FiredCue:
        self._last_cue_t = t
        self._last_cue_by_key[key] = t
        self.cue_counts[trigger] = self.cue_counts.get(trigger, 0) + 1
        self._emit(events, "cue", t, rule_id=rule_id, cue_key=key, cue_fired=True, payload={"trigger": trigger})
        return FiredCue(key=key, trigger=trigger, rule_id=rule_id, text=dict(text))

    def _emit(self, events: list[EngineEvent], event_type: str, t: int, **kw: Any) -> None:
        self._seq += 1
        ev = EngineEvent(client_event_id=f"ev{self._seq:06d}", event_type=event_type, t_ms=t, **kw)
        events.append(ev)
        self.events.append(ev)

    def _output(self, t: int, cue: FiredCue | None, value: float | None, events: list[EngineEvent]) -> EngineOutput:
        return EngineOutput(
            t_ms=t,
            status=self.status,
            phase=self.phase,
            value=round(value, 1) if value is not None else None,
            reps_completed_in_set=self.completed_in_set,
            rep_target=self.rep_target,
            set_index=self.set_index,
            sets=self.sets,
            hold_ms=self._attempt_hold_ms,
            hold_target_ms=self.hold_target_ms,
            cue=cue,
            events=events,
        )

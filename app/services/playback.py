"""Per-user playback sessions for recorded or uploaded range-Doppler data."""

from __future__ import annotations

import random
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field

import numpy as np

from app.core.config import get_settings
from app.services.mixed_flow import (
    DEFAULT_TARGET_FRAMES,
    assemble_mixed_stream,
)
from app.services.radar_data import (
    CLASSES,
    LoadedRecording,
    Recording,
    load_recording,
)

settings = get_settings()


@dataclass
class PlaybackSession:
    key: str
    source: str
    frames: np.ndarray
    filename: str | None = None
    class_name: str | None = None
    recording_id: str | None = None
    session_group: str | None = None
    offsets: np.ndarray | None = None
    labels: tuple[str, ...] | None = None
    segment_count: int = 0
    loop: bool = True
    eval_mode: bool = False
    blind: bool = False
    cursor: int = 0
    created_at: float = field(default_factory=time.time)
    last_access: float = field(default_factory=time.time)
    last_log_at: float = 0.0

    @property
    def total_frames(self) -> int:
        return int(self.frames.shape[0])

    def advance(self) -> tuple[np.ndarray, int] | None:
        if self.total_frames == 0:
            return None
        if self.cursor >= self.total_frames:
            if not self.loop:
                return None
            self.cursor = 0
        index = self.cursor
        frame = self.frames[index]
        if index + 1 >= self.total_frames:
            self.cursor = 0 if self.loop else self.total_frames
        else:
            self.cursor = index + 1
        self.last_access = time.time()
        return frame, index

    def sequence(self, frame_index: int, length: int) -> np.ndarray:
        start = max(0, frame_index - length + 1)
        if self.labels is not None and 0 <= frame_index < len(self.labels):
            label = self.labels[frame_index]
            # Never let a sequence window mix frames from two mixed-flow segments.
            while start < frame_index and self.labels[start] != label:
                start += 1
        sequence = self.frames[start : frame_index + 1]
        if sequence.shape[0] < length:
            pad = np.repeat(sequence[:1], length - sequence.shape[0], axis=0)
            sequence = np.concatenate([pad, sequence], axis=0)
        return sequence.astype(np.float32, copy=False)

    def reset(self) -> None:
        self.cursor = 0
        self.last_access = time.time()

    def range_offset(self, index: int) -> float:
        if self.offsets is None or index < 0 or index >= len(self.offsets):
            return 0.0
        return float(self.offsets[index])

    def ground_truth(self, index: int) -> str | None:
        """Return the labelled class for this frame when one exists."""

        if self.labels is not None:
            if 0 <= index < len(self.labels):
                return self.labels[index]
            return None
        return self.class_name

    def snapshot(self) -> dict:
        index = min(self.cursor, max(self.total_frames - 1, 0))
        return {
            "active": True,
            "source": self.source,
            "scenario_class": (
                None if self.blind and not self.eval_mode else self.class_name
            ),
            "recording_id": self.recording_id,
            "frame_count": self.total_frames,
            "cursor": self.cursor,
            "complete": not self.loop and self.cursor >= self.total_frames,
            "range_offset_m": self.range_offset(index),
            "eval_mode": self.eval_mode,
            "segment_count": self.segment_count,
            "loop": self.loop,
            "filename": self.filename,
        }


class SessionStore:
    def __init__(self, max_sessions: int = 32, ttl_seconds: int = 3600) -> None:
        self.max_sessions = max_sessions
        self.ttl_seconds = ttl_seconds
        self._sessions: dict[str, PlaybackSession] = {}
        self._recordings: OrderedDict[str, LoadedRecording] = OrderedDict()
        self._lock = threading.RLock()

    def _cleanup_locked(self) -> None:
        now = time.time()
        expired = [
            key
            for key, session in self._sessions.items()
            if now - session.last_access > self.ttl_seconds
        ]
        for key in expired:
            self._sessions.pop(key, None)
        while len(self._sessions) > self.max_sessions:
            oldest = min(
                self._sessions.items(), key=lambda item: item[1].last_access
            )[0]
            self._sessions.pop(oldest, None)

    def _loaded_locked(self, recording: Recording) -> LoadedRecording:
        if recording.key in self._recordings:
            self._recordings.move_to_end(recording.key)
            return self._recordings[recording.key]
        loaded = load_recording(recording)
        self._recordings[recording.key] = loaded
        while len(self._recordings) > 12:
            self._recordings.popitem(last=False)
        return loaded

    def load_recording(
        self,
        key: str,
        recording: Recording,
        *,
        loop: bool = True,
        eval_mode: bool = False,
        blind: bool = False,
    ) -> PlaybackSession:
        with self._lock:
            loaded = self._loaded_locked(recording)
            session = PlaybackSession(
                key=key,
                source="dataset",
                frames=loaded.frames,
                filename=f"{recording.class_name}/{recording.recording_id}",
                class_name=recording.class_name,
                recording_id=recording.recording_id,
                session_group=recording.session_group,
                offsets=loaded.offsets,
                loop=loop,
                eval_mode=eval_mode,
                blind=blind,
            )
            self._sessions[key] = session
            self._cleanup_locked()
            return session

    def load_mixed(
        self,
        key: str,
        recordings: dict[str, Recording],
        *,
        target_frames: int = DEFAULT_TARGET_FRAMES,
    ) -> PlaybackSession:
        """Stitch a random six-class stream, reusing cached recordings."""

        if target_frames <= 0:
            raise ValueError("Mixed flow target frames must be positive")

        groups: dict[str, list[Recording]] = {name: [] for name in CLASSES}
        for recording in recordings.values():
            if recording.class_name in groups and recording.frame_count >= 3:
                groups[recording.class_name].append(recording)
        missing = [name for name in CLASSES if not groups[name]]
        if missing:
            raise ValueError(
                f"No recordings with enough frames for: {', '.join(missing)}"
            )

        picked = {name: random.choice(groups[name]) for name in CLASSES}

        # Parsing CSV recordings is slow; never hold the global store lock for it.
        with self._lock:
            cached: dict[str, LoadedRecording] = {}
            for name in CLASSES:
                key_name = picked[name].key
                if key_name in self._recordings:
                    self._recordings.move_to_end(key_name)
                    cached[name] = self._recordings[key_name]
        missing_loads = {
            name: picked[name] for name in CLASSES if name not in cached
        }
        freshly_loaded = {
            name: load_recording(recording)
            for name, recording in missing_loads.items()
        }

        with self._lock:
            for name, loaded in freshly_loaded.items():
                self._recordings[picked[name].key] = loaded
            while len(self._recordings) > 12:
                self._recordings.popitem(last=False)
            loaded = {**cached, **freshly_loaded}
            stream = assemble_mixed_stream(loaded, target_frames=target_frames)
            current = self._sessions.get(key)
            session = PlaybackSession(
                key=key,
                source="mixed",
                frames=stream.frames,
                filename=f"mixed/{stream.stream_id}",
                class_name="mixed",
                recording_id=stream.stream_id,
                session_group=stream.stream_id,
                offsets=stream.offsets,
                labels=stream.labels,
                segment_count=len(stream.segments),
                loop=False,
                eval_mode=bool(current.eval_mode) if current else False,
            )
            self._sessions[key] = session
            self._cleanup_locked()
            return session

    def load_upload(
        self,
        key: str,
        frame: np.ndarray,
        filename: str,
        *,
        loop: bool = True,
    ) -> PlaybackSession:
        with self._lock:
            session = PlaybackSession(
                key=key,
                source="upload",
                frames=np.asarray(frame, dtype=np.float32)[None, ...],
                filename=filename,
                class_name=None,
                recording_id=None,
                session_group=None,
                loop=loop,
                eval_mode=False,
            )
            self._sessions[key] = session
            self._cleanup_locked()
            return session

    def get(self, key: str) -> PlaybackSession | None:
        with self._lock:
            self._cleanup_locked()
            return self._sessions.get(key)

    def advance(
        self, key: str, sequence_length: int
    ) -> tuple[PlaybackSession, np.ndarray, int, np.ndarray] | None:
        with self._lock:
            session = self._sessions.get(key)
            if session is None:
                return None
            result = session.advance()
            if result is None:
                return None
            frame, index = result
            sequence = session.sequence(index, sequence_length)
            return session, frame, index, sequence

    def should_log(self, key: str, interval_seconds: float) -> bool:
        with self._lock:
            session = self._sessions.get(key)
            if session is None:
                return False
            now = time.time()
            if now - session.last_log_at >= interval_seconds:
                session.last_log_at = now
                return True
            return False

    def set_eval_mode(self, key: str, enabled: bool) -> PlaybackSession | None:
        with self._lock:
            session = self._sessions.get(key)
            if session is not None:
                session.eval_mode = enabled
                session.last_access = time.time()
            return session

    def reset(self, key: str) -> PlaybackSession | None:
        with self._lock:
            session = self._sessions.get(key)
            if session is not None:
                session.reset()
            return session

    def delete(self, key: str) -> None:
        with self._lock:
            self._sessions.pop(key, None)

    def snapshot(self, key: str) -> dict:
        with self._lock:
            session = self._sessions.get(key)
            if session is None:
                return {"active": False, "status": "idle"}
            return {"status": "active", **session.snapshot()}


session_store = SessionStore(
    max_sessions=settings.max_sessions,
    ttl_seconds=settings.session_ttl_seconds,
)

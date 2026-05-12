"""
maneuver_segmenter.py
=====================
Attitude-signature-based auto-labeling of flight data.

Each maneuver has a characteristic signature in the state space:

    hover           : |pitch| > 75°, airspeed < 5 m/s, throttle > 0.5
    inverted_hover  : pitch < -75°, airspeed < 5 m/s, throttle > 0.5
    torque_roll     : hover + |roll_rate| > 2 rad/s
    tic_toc         : alternating pitch sign, |pitch| > 60°, airspeed < 8 m/s
    waterfall       : |pitch_rate| > 3 rad/s (continuous pitch rotation)
    harrier         : |pitch| 30–75°, airspeed < 15 m/s, wings level
    knife_edge_spin : |roll| > 75°, |yaw_rate| > 1 rad/s
    rolling_harrier : harrier + |roll_rate| > 1.5 rad/s
    transition      : between maneuvers (short duration)
    unknown         : none of the above

CLI usage::

    python -m aero3d.maneuver_segmenter \\
        --input data/raw/ \\
        --output data/labeled/ \\
        --min-duration 2.0
"""

from __future__ import annotations

import argparse
import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import csv

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Maneuver class definitions
# ---------------------------------------------------------------------------

MANEUVER_CLASSES = {
    "hover": 0,
    "inverted_hover": 1,
    "torque_roll": 2,
    "tic_toc": 3,
    "waterfall": 4,
    "harrier": 5,
    "knife_edge_spin": 6,
    "rolling_harrier": 7,
    "transition": 8,
    "unknown": 9,
}

MANEUVER_NAMES = {v: k for k, v in MANEUVER_CLASSES.items()}


@dataclass
class StateRow:
    """Single timestep from CSV."""
    timestamp: float
    maneuver_label: str   # original label from collector (may be 'unknown')
    cycle_idx: int

    roll_rad: float
    pitch_rad: float
    yaw_rad: float
    roll_rate_rads: float
    pitch_rate_rads: float
    yaw_rate_rads: float
    airspeed_ms: float
    altitude_m: float
    accel_x_ms2: float
    accel_y_ms2: float
    accel_z_ms2: float
    throttle_pct: float

    cmd_throttle: float
    cmd_aileron: float
    cmd_elevator: float
    cmd_rudder: float

    # Assigned by segmenter
    auto_label: str = "unknown"
    auto_label_id: int = 9
    confidence: float = 0.0


# ---------------------------------------------------------------------------
# Signature classifiers
# ---------------------------------------------------------------------------

def _deg(rad: float) -> float:
    return math.degrees(rad)


class ManeuverClassifier:
    """
    Rule-based classifier using attitude signatures.
    Returns (label, confidence) for a single timestep.
    """

    def classify(self, row: StateRow) -> tuple[str, float]:
        """Classify a single state row. Returns (label, confidence ∈ [0,1])."""
        pitch_deg = _deg(row.pitch_rad)
        roll_deg  = _deg(row.roll_rad)
        abs_pitch = abs(pitch_deg)
        abs_roll  = abs(roll_deg)
        abs_roll_rate  = abs(row.roll_rate_rads)
        abs_pitch_rate = abs(row.pitch_rate_rads)
        abs_yaw_rate   = abs(row.yaw_rate_rads)
        spd = row.airspeed_ms
        thr = row.throttle_pct

        # ---- torque_roll: hover + high roll rate ----
        if (abs_pitch > 70 and spd < 8 and thr > 0.45
                and abs_roll_rate > 2.0):
            conf = min(1.0, (abs_roll_rate - 2.0) / 3.0 + 0.6)
            return "torque_roll", conf

        # ---- inverted_hover: nose-down hover ----
        if pitch_deg < -70 and spd < 8 and thr > 0.40:
            conf = min(1.0, (abs_pitch - 70) / 20.0 * 0.4 + 0.6)
            return "inverted_hover", conf

        # ---- hover: nose-up hover ----
        if abs_pitch > 70 and pitch_deg > 0 and spd < 8 and thr > 0.40:
            conf = min(1.0, (abs_pitch - 70) / 20.0 * 0.4 + 0.6)
            return "hover", conf

        # ---- waterfall: continuous pitch rotation ----
        if abs_pitch_rate > 3.0 and spd < 20:
            conf = min(1.0, (abs_pitch_rate - 3.0) / 4.0 * 0.5 + 0.5)
            return "waterfall", conf

        # ---- knife_edge_spin: 90° bank + yaw driven ----
        if abs_roll > 70 and abs_yaw_rate > 1.0 and spd < 20:
            conf = min(1.0, abs_yaw_rate / 4.0 * 0.5 + 0.5)
            return "knife_edge_spin", conf

        # ---- rolling_harrier: high AoA + roll ----
        if (30 < abs_pitch < 75 and spd < 18
                and abs_roll_rate > 1.5 and abs_roll < 45):
            conf = 0.65
            return "rolling_harrier", conf

        # ---- harrier: high AoA, slow, wings level ----
        if (30 < abs_pitch < 75 and spd < 18
                and abs_roll < 30 and abs_roll_rate < 1.0):
            conf = min(1.0, (abs_pitch - 30) / 45.0 * 0.4 + 0.55)
            return "harrier", conf

        # ---- tic_toc: alternating pitch, low speed ----
        # Detected at segment level (sign changes), not single timestep.
        # Mark as candidate here.
        if abs_pitch > 50 and spd < 10 and abs_pitch_rate > 1.0:
            return "tic_toc", 0.55

        return "unknown", 0.0


# ---------------------------------------------------------------------------
# Segment-level tic-toc detection
# ---------------------------------------------------------------------------

def _detect_tic_toc_segments(rows: list[StateRow],
                              window: int = 50) -> list[int]:
    """
    Return indices where tic-toc is detected via pitch sign alternation.
    Looks for ≥2 sign changes in pitch within a sliding window.
    """
    tic_toc_indices: set[int] = set()
    n = len(rows)
    for i in range(n - window):
    # Count pitch sign changes in window
        pitches = [rows[i + j].pitch_rad for j in range(window)]
        sign_changes = sum(
            1 for k in range(1, len(pitches))
            if pitches[k] * pitches[k - 1] < 0
        )
        if sign_changes >= 3:
            for j in range(window):
                tic_toc_indices.add(i + j)
    return sorted(tic_toc_indices)


# ---------------------------------------------------------------------------
# CSV I/O
# ---------------------------------------------------------------------------

def _read_csv(path: Path) -> list[StateRow]:
    rows: list[StateRow] = []
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        for r in reader:
            try:
                rows.append(StateRow(
                    timestamp=float(r["timestamp"]),
                    maneuver_label=r["maneuver_label"],
                    cycle_idx=int(r["cycle_idx"]),
                    roll_rad=float(r["roll_rad"]),
                    pitch_rad=float(r["pitch_rad"]),
                    yaw_rad=float(r["yaw_rad"]),
                    roll_rate_rads=float(r["roll_rate_rads"]),
                    pitch_rate_rads=float(r["pitch_rate_rads"]),
                    yaw_rate_rads=float(r["yaw_rate_rads"]),
                    airspeed_ms=float(r["airspeed_ms"]),
                    altitude_m=float(r["altitude_m"]),
                    accel_x_ms2=float(r["accel_x_ms2"]),
                    accel_y_ms2=float(r["accel_y_ms2"]),
                    accel_z_ms2=float(r["accel_z_ms2"]),
                    throttle_pct=float(r["throttle_pct"]),
                    cmd_throttle=float(r["cmd_throttle"]),
                    cmd_aileron=float(r["cmd_aileron"]),
                    cmd_elevator=float(r["cmd_elevator"]),
                    cmd_rudder=float(r["cmd_rudder"]),
                ))
            except (KeyError, ValueError) as e:
                logger.debug("Skipping malformed row: %s", e)
    return rows


LABELED_HEADER = [
    "timestamp", "maneuver_label", "auto_label", "auto_label_id",
    "confidence", "cycle_idx",
    "roll_rad", "pitch_rad", "yaw_rad",
    "roll_rate_rads", "pitch_rate_rads", "yaw_rate_rads",
    "airspeed_ms", "altitude_m",
    "accel_x_ms2", "accel_y_ms2", "accel_z_ms2",
    "throttle_pct",
    "cmd_throttle", "cmd_aileron", "cmd_elevator", "cmd_rudder",
]


def _write_csv(rows: list[StateRow], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(LABELED_HEADER)
        for r in rows:
            writer.writerow([
                f"{r.timestamp:.6f}", r.maneuver_label,
                r.auto_label, r.auto_label_id,
                f"{r.confidence:.3f}", r.cycle_idx,
                r.roll_rad, r.pitch_rad, r.yaw_rad,
                r.roll_rate_rads, r.pitch_rate_rads, r.yaw_rate_rads,
                r.airspeed_ms, r.altitude_m,
                r.accel_x_ms2, r.accel_y_ms2, r.accel_z_ms2,
                r.throttle_pct,
                r.cmd_throttle, r.cmd_aileron, r.cmd_elevator, r.cmd_rudder,
            ])


# ---------------------------------------------------------------------------
# Segmenter
# ---------------------------------------------------------------------------

class ManeuverSegmenter:
    """
    Processes raw CSV files → labeled CSV files.

    Steps:
        1. Classify each row with ManeuverClassifier
        2. Apply tic-toc segment detection
        3. Smooth labels with majority vote over short windows
        4. Discard segments shorter than min_duration_s
        5. Write labeled CSV
    """

    def __init__(
        self,
        min_confidence: float = 0.55,
        min_duration_s: float = 2.0,
        smoothing_window: int = 10,
        rate_hz: float = 100.0,
    ):
        self.min_confidence = min_confidence
        self.min_duration_s = min_duration_s
        self.smoothing_window = smoothing_window
        self.rate_hz = rate_hz
        self._classifier = ManeuverClassifier()

    def process_file(self, input_path: Path, output_path: Path) -> dict:
        """Process one CSV file. Returns stats dict."""
        logger.info("Processing %s", input_path)
        rows = _read_csv(input_path)
        if not rows:
            logger.warning("Empty file: %s", input_path)
            return {}

        # Step 1: per-row classification
        for row in rows:
            label, conf = self._classifier.classify(row)
            row.auto_label = label
            row.auto_label_id = MANEUVER_CLASSES.get(label, 9)
            row.confidence = conf

        # Step 2: tic-toc segment override
        tic_toc_idx = set(_detect_tic_toc_segments(rows))
        for i in tic_toc_idx:
            if rows[i].auto_label in ("unknown", "hover", "inverted_hover"):
                rows[i].auto_label = "tic_toc"
                rows[i].auto_label_id = MANEUVER_CLASSES["tic_toc"]
                rows[i].confidence = max(rows[i].confidence, 0.60)

        # Step 3: majority-vote smoothing
        rows = self._smooth_labels(rows)

        # Step 4: filter short segments
        rows = self._filter_short_segments(rows)

        # Step 5: write output
        _write_csv(rows, output_path)

        # Stats
        from collections import Counter
        label_counts = Counter(r.auto_label for r in rows)
        stats = {
            "input_file": str(input_path),
            "output_file": str(output_path),
            "total_rows": len(rows),
            "label_distribution": dict(label_counts),
        }
        logger.info("Labeled %d rows: %s", len(rows), label_counts)
        return stats

    def process_directory(self, input_dir: Path, output_dir: Path) -> list[dict]:
        """Process all CSV files in a directory."""
        csv_files = sorted(input_dir.glob("*.csv"))
        if not csv_files:
            logger.warning("No CSV files found in %s", input_dir)
            return []

        all_stats = []
        for f in csv_files:
            out = output_dir / f.name
            stats = self.process_file(f, out)
            all_stats.append(stats)
        return all_stats

    def _smooth_labels(self, rows: list[StateRow]) -> list[StateRow]:
        """Replace each label with majority vote over a sliding window."""
        from collections import Counter
        n = len(rows)
        hw = self.smoothing_window // 2
        smoothed_labels = []
        for i in range(n):
            lo = max(0, i - hw)
            hi = min(n, i + hw + 1)
            window_labels = [rows[j].auto_label for j in range(lo, hi)]
            majority = Counter(window_labels).most_common(1)[0][0]
            smoothed_labels.append(majority)
        for i, row in enumerate(rows):
            row.auto_label = smoothed_labels[i]
            row.auto_label_id = MANEUVER_CLASSES.get(smoothed_labels[i], 9)
        return rows

    def _filter_short_segments(self, rows: list[StateRow]) -> list[StateRow]:
        """
        Mark segments shorter than min_duration_s as 'transition'.
        A segment is a contiguous run of the same auto_label.
        """
        min_len = int(self.min_duration_s * self.rate_hz)
        if not rows:
            return rows

        # Find segment boundaries
        segments: list[tuple[int, int, str]] = []  # (start, end, label)
        seg_start = 0
        cur_label = rows[0].auto_label
        for i in range(1, len(rows)):
            if rows[i].auto_label != cur_label:
                segments.append((seg_start, i, cur_label))
                seg_start = i
                cur_label = rows[i].auto_label
        segments.append((seg_start, len(rows), cur_label))

        # Relabel short segments
        for start, end, label in segments:
            if label == "unknown":
                continue
            if (end - start) < min_len:
                for i in range(start, end):
                    rows[i].auto_label = "transition"
                    rows[i].auto_label_id = MANEUVER_CLASSES["transition"]
                    rows[i].confidence = 0.0

        return rows


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Auto-label raw flight CSV files by maneuver signature."
    )
    p.add_argument("--input", required=True,
                   help="Input directory or single CSV file")
    p.add_argument("--output", required=True,
                   help="Output directory for labeled CSVs")
    p.add_argument("--min-confidence", type=float, default=0.55)
    p.add_argument("--min-duration", type=float, default=2.0,
                   help="Minimum segment duration in seconds")
    p.add_argument("--smoothing-window", type=int, default=10)
    p.add_argument("--log-level", default="INFO",
                   choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return p


def main(argv: list[str] | None = None) -> None:
    args = _build_parser().parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    segmenter = ManeuverSegmenter(
        min_confidence=args.min_confidence,
        min_duration_s=args.min_duration,
        smoothing_window=args.smoothing_window,
    )

    input_path = Path(args.input)
    output_path = Path(args.output)

    if input_path.is_file():
        segmenter.process_file(input_path, output_path / input_path.name)
    else:
        segmenter.process_directory(input_path, output_path)


if __name__ == "__main__":
    main()

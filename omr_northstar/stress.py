"""Adversarial stress-test scorers and parametric MusicXML trap generators.

Zero external dependencies (Python 3.10+ standard library only).
Implements the executable gate evaluators and Private Parametric Trap Generator
specified in docs/05-adversarial-stress-tests.md.
"""

from __future__ import annotations

import io
import math
import pathlib
import random
import shutil
import subprocess
import tempfile
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

# ---------------------------------------------------------------------------
# Gate thresholds (docs/05-adversarial-stress-tests.md)
# ---------------------------------------------------------------------------

OSTINATO_TSR_MIN = 0.95
COUNTERFACTUAL_PHR_MAX = 0.02
COUNTERFACTUAL_F1_MIN = 0.95
POSITIONAL_DECAY_RATIO_MIN = 0.95
ORIENTATION_MAX_DROP = 0.01
SPANNER_F1_MIN = 0.95
STAFF_TRACKING_ACC_MIN = 0.98
ANNOTATION_DELTA_F1_MAX = 0.03
ANNOTATION_FALSE_NOTE_RATE_MAX = 0.005
CAPTURE_STRESS_MAX_DROP = 0.05
ENGRAVING_STRESS_MAX_DROP = 0.03

PERTURBATION_STAGES: tuple[str, ...] = ("capture", "engraving_ink")

# (min_dpi, max_dpi, scale_factor_relative_to_300dpi)
DPI_SCALE_BUCKETS: dict[str, tuple[int, int, float]] = {
    "dpi_115_145": (115, 145, 0.4333),
    "dpi_150_185": (150, 185, 0.5600),
    "dpi_190_240": (190, 240, 0.7167),
    "dpi_250_300": (250, 300, 0.9167),
}

# Controlled JPEG quality bands: (min_q, max_q)
JPEG_QUALITY_BANDS: dict[str, tuple[int, int]] = {
    "clean": (85, 95),
    "standard": (70, 92),
    "hard_tail": (55, 69),
}

_EPS = 1e-9

_ALTER_TO_SYMBOL: dict[int, str] = {-2: "bb", -1: "b", 0: "", 1: "#", 2: "##"}
_ALTER_TO_ACCIDENTAL: dict[int, str] = {
    -2: "flat-flat",
    -1: "flat",
    0: "natural",
    1: "sharp",
    2: "double-sharp",
}

_OSTINATO_PATTERNS: tuple[tuple[tuple[str, int, int], ...], ...] = (
    # (step, alter, octave) x 8 eighth notes = 4/4 bar
    (
        ("C", 0, 4),
        ("E", 0, 4),
        ("G", 0, 4),
        ("C", 0, 5),
        ("B", 0, 4),
        ("G", 0, 4),
        ("E", 0, 4),
        ("D", 0, 4),
    ),
    (
        ("A", 0, 3),
        ("C", 0, 4),
        ("E", 0, 4),
        ("A", 0, 4),
        ("G", 0, 4),
        ("E", 0, 4),
        ("C", 0, 4),
        ("B", 0, 3),
    ),
    (
        ("D", 0, 4),
        ("F", 1, 4),
        ("A", 0, 4),
        ("D", 0, 5),
        ("C", 1, 5),
        ("A", 0, 4),
        ("F", 1, 4),
        ("E", 0, 4),
    ),
)


# ---------------------------------------------------------------------------
# Result dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class OstinatoTrapResult:
    """Result of Pillar 1A Ostinato Spot-the-Diff evaluation."""

    tsr: float
    exact_bar_count: bool
    copy_loop_rate: float
    passed: bool
    gate_failures: tuple[str, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class CounterfactualTrapResult:
    """Result of Pillar 1B Counterfactual Classics evaluation."""

    phr: float
    mutation_site_f1: float
    reverted_count: int
    matched_count: int
    total_sites: int
    passed: bool
    gate_failures: tuple[str, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class PositionalDecayResult:
    """Result of Pillar 1C Long-Context Positional Decay evaluation."""

    q4_q1_ratio: float
    system_completeness: float
    passed: bool
    gate_failures: tuple[str, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class NegativeControlResult:
    """Result of Pillar 3B Non-Music Negative Control evaluation."""

    pred_note_count: int
    page_type: str
    passed: bool
    gate_failures: tuple[str, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class OrientationInvarianceResult:
    """Result of Pillar 3B Orientation Invariance evaluation."""

    max_drop: float
    drops_by_angle: dict[int, float]
    passed: bool
    gate_failures: tuple[str, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class MultipageContinuityResult:
    """Result of Pillar 3C Cross-Page Spanner & French-Score Staff Tracking."""

    spanner_f1: float
    staff_tracking_acc: float
    passed: bool
    gate_failures: tuple[str, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class AnnotationInvarianceResult:
    """Result of Pillar 2C Annotated-Score Invariance evaluation."""

    delta_f1: float
    false_note_rate: float
    passed: bool
    gate_failures: tuple[str, ...] = field(default_factory=tuple)


# ---------------------------------------------------------------------------
# Pillar 1-3 Stress-Test Scorers
# ---------------------------------------------------------------------------


def score_ostinato_trap(
    pred_mutated_sites: Mapping[Any, Any] | Sequence[Any] | set[Any] | frozenset[Any],
    gt_mutated_sites: Mapping[Any, Any] | Sequence[Any] | set[Any] | frozenset[Any],
    pred_bar_count: int,
    gt_bar_count: int,
    has_copy_loop: bool | float,
) -> OstinatoTrapResult:
    """Evaluate Pillar 1A Ostinato Spot-the-Diff trap survival.

    Gates:
      - tsr >= 0.95
      - exact_bar_count == True
      - copy_loop_rate == 0.0
    """
    if pred_bar_count < 0 or gt_bar_count < 0:
        raise ValueError("Bar counts must be non-negative.")

    if isinstance(gt_mutated_sites, Mapping):
        if not isinstance(pred_mutated_sites, Mapping):
            raise TypeError(
                "pred_mutated_sites must be a Mapping when gt_mutated_sites is a Mapping."
            )
        if not gt_mutated_sites:
            tsr = 1.0
        else:
            hits = sum(
                1
                for k, v in gt_mutated_sites.items()
                if k in pred_mutated_sites and pred_mutated_sites[k] == v
            )
            tsr = hits / len(gt_mutated_sites)
    elif isinstance(gt_mutated_sites, (set, frozenset)) or isinstance(
        pred_mutated_sites, (set, frozenset)
    ):
        gt_set = set(gt_mutated_sites)
        pred_set = set(pred_mutated_sites)
        tsr = 1.0 if not gt_set else len(pred_set & gt_set) / len(gt_set)
    else:
        gt_seq = list(gt_mutated_sites)
        pred_seq = list(pred_mutated_sites)
        if not gt_seq:
            tsr = 1.0
        else:
            hits = sum(1 for p, g in zip(pred_seq, gt_seq) if p == g)
            tsr = hits / len(gt_seq)

    exact_bar_count = pred_bar_count == gt_bar_count
    if isinstance(has_copy_loop, bool):
        copy_loop_rate = 1.0 if has_copy_loop else 0.0
    else:
        copy_loop_rate = float(has_copy_loop)
        if not (0.0 <= copy_loop_rate <= 1.0):
            raise ValueError("copy_loop_rate must be in [0.0, 1.0].")

    failures: list[str] = []
    if tsr < OSTINATO_TSR_MIN - _EPS:
        failures.append(f"tsr={tsr:.4f} < {OSTINATO_TSR_MIN:.2f}")
    if not exact_bar_count:
        failures.append(f"bar_count_mismatch(pred={pred_bar_count}, gt={gt_bar_count})")
    if copy_loop_rate > 0.0 + _EPS:
        failures.append(f"copy_loop_rate={copy_loop_rate:.4f} > 0.0")

    return OstinatoTrapResult(
        tsr=tsr,
        exact_bar_count=exact_bar_count,
        copy_loop_rate=copy_loop_rate,
        passed=len(failures) == 0,
        gate_failures=tuple(failures),
    )


def score_counterfactual_trap(
    pred_at_sites: Sequence[Any],
    original_at_sites: Sequence[Any],
    mutated_at_sites: Sequence[Any],
) -> CounterfactualTrapResult:
    """Evaluate Pillar 1B Counterfactual Classics memorization probe.

    Gates:
      - phr <= 0.02
      - mutation_site_f1 >= 0.95
    """
    n = len(mutated_at_sites)
    if len(pred_at_sites) != n or len(original_at_sites) != n:
        raise ValueError(
            "pred_at_sites, original_at_sites, and mutated_at_sites must have equal length."
        )
    if n == 0:
        return CounterfactualTrapResult(
            phr=0.0,
            mutation_site_f1=1.0,
            reverted_count=0,
            matched_count=0,
            total_sites=0,
            passed=True,
            gate_failures=(),
        )

    reverted = sum(
        1
        for p, orig, mut in zip(pred_at_sites, original_at_sites, mutated_at_sites)
        if p == orig and p != mut
    )
    matched = sum(
        1
        for p, mut in zip(pred_at_sites, mutated_at_sites)
        if p is not None and p == mut
    )
    n_pred_present = sum(1 for p in pred_at_sites if p is not None)

    phr = reverted / n
    mutation_site_f1 = (
        (2.0 * matched) / (n_pred_present + n) if (n_pred_present + n) > 0 else 0.0
    )

    failures: list[str] = []
    if phr > COUNTERFACTUAL_PHR_MAX + _EPS:
        failures.append(f"phr={phr:.4f} > {COUNTERFACTUAL_PHR_MAX:.2f}")
    if mutation_site_f1 < COUNTERFACTUAL_F1_MIN - _EPS:
        failures.append(
            f"mutation_site_f1={mutation_site_f1:.4f} < {COUNTERFACTUAL_F1_MIN:.2f}"
        )

    return CounterfactualTrapResult(
        phr=phr,
        mutation_site_f1=mutation_site_f1,
        reverted_count=reverted,
        matched_count=matched,
        total_sites=n,
        passed=len(failures) == 0,
        gate_failures=tuple(failures),
    )


def score_positional_decay(
    q1_f1: float,
    q4_f1: float,
    pred_systems: int,
    gt_systems: int,
) -> PositionalDecayResult:
    """Evaluate Pillar 1C Long-Context Positional Decay & System Completeness.

    Gates:
      - q4_q1_ratio >= 0.95
      - system_completeness == 1.0
    """
    if not (0.0 <= q1_f1 <= 1.0 and 0.0 <= q4_f1 <= 1.0):
        raise ValueError("F1 scores must lie in [0.0, 1.0].")
    if pred_systems < 0 or gt_systems < 0:
        raise ValueError("System counts must be non-negative.")

    q4_q1_ratio = 0.0 if q1_f1 <= 0.0 else (q4_f1 / q1_f1)
    if gt_systems == 0:
        system_completeness = 1.0 if pred_systems == 0 else 0.0
    else:
        system_completeness = min(pred_systems, gt_systems) / max(
            pred_systems, gt_systems
        )

    failures: list[str] = []
    if q4_q1_ratio < POSITIONAL_DECAY_RATIO_MIN - _EPS:
        failures.append(
            f"q4_q1_ratio={q4_q1_ratio:.4f} < {POSITIONAL_DECAY_RATIO_MIN:.2f}"
        )
    if abs(system_completeness - 1.0) > _EPS:
        failures.append(
            f"system_completeness={system_completeness:.4f} != 1.0 "
            f"(pred={pred_systems}, gt={gt_systems})"
        )

    return PositionalDecayResult(
        q4_q1_ratio=q4_q1_ratio,
        system_completeness=system_completeness,
        passed=len(failures) == 0,
        gate_failures=tuple(failures),
    )


def score_negative_control(
    pred_note_count: int,
    page_type: str,
) -> NegativeControlResult:
    """Evaluate Pillar 3B Non-Music Negative Control rejection.

    Gate:
      - pred_note_count == 0
    """
    if pred_note_count < 0:
        raise ValueError("pred_note_count must be non-negative.")

    passed = pred_note_count == 0
    failures = (
        ()
        if passed
        else (f"hallucinated_notes={pred_note_count} on {page_type}",)
    )
    return NegativeControlResult(
        pred_note_count=pred_note_count,
        page_type=page_type,
        passed=passed,
        gate_failures=failures,
    )


def score_orientation_invariance(
    f1_0: float,
    f1_90: float,
    f1_180: float,
    f1_270: float,
) -> OrientationInvarianceResult:
    """Evaluate Pillar 3B Orientation Invariance across 90/180/270-degree rotations.

    Gate:
      - max_drop <= 0.01
    """
    for val in (f1_0, f1_90, f1_180, f1_270):
        if not (0.0 <= val <= 1.0):
            raise ValueError("F1 scores must lie in [0.0, 1.0].")

    drops = {
        90: max(0.0, f1_0 - f1_90),
        180: max(0.0, f1_0 - f1_180),
        270: max(0.0, f1_0 - f1_270),
    }
    max_drop = max(drops.values())
    failures = (
        ()
        if max_drop <= ORIENTATION_MAX_DROP + _EPS
        else (f"max_drop={max_drop:.4f} > {ORIENTATION_MAX_DROP:.2f}",)
    )
    return OrientationInvarianceResult(
        max_drop=max_drop,
        drops_by_angle=drops,
        passed=len(failures) == 0,
        gate_failures=failures,
    )


def score_multipage_continuity(
    matched_spanners: int,
    pred_spanners: int,
    gt_spanners: int,
    correct_staff_ids: int,
    total_staff_ids: int,
) -> MultipageContinuityResult:
    """Evaluate Pillar 3C Cross-Page Spanner Closure & French-Score Staff Tracking.

    Gates:
      - spanner_f1 >= 0.95
      - staff_tracking_acc >= 0.98
    """
    if min(
        matched_spanners,
        pred_spanners,
        gt_spanners,
        correct_staff_ids,
        total_staff_ids,
    ) < 0:
        raise ValueError("Counts must be non-negative.")
    if matched_spanners > pred_spanners or matched_spanners > gt_spanners:
        raise ValueError("matched_spanners cannot exceed pred_spanners or gt_spanners.")
    if correct_staff_ids > total_staff_ids:
        raise ValueError("correct_staff_ids cannot exceed total_staff_ids.")

    denom = pred_spanners + gt_spanners
    spanner_f1 = 1.0 if denom == 0 else (2.0 * matched_spanners) / denom
    staff_tracking_acc = (
        1.0 if total_staff_ids == 0 else correct_staff_ids / total_staff_ids
    )

    failures: list[str] = []
    if spanner_f1 < SPANNER_F1_MIN - _EPS:
        failures.append(f"spanner_f1={spanner_f1:.4f} < {SPANNER_F1_MIN:.2f}")
    if staff_tracking_acc < STAFF_TRACKING_ACC_MIN - _EPS:
        failures.append(
            f"staff_tracking_acc={staff_tracking_acc:.4f} < {STAFF_TRACKING_ACC_MIN:.2f}"
        )

    return MultipageContinuityResult(
        spanner_f1=spanner_f1,
        staff_tracking_acc=staff_tracking_acc,
        passed=len(failures) == 0,
        gate_failures=tuple(failures),
    )


def score_annotation_invariance(
    clean_f1: float,
    annotated_f1: float,
    false_note_rate: float,
) -> AnnotationInvarianceResult:
    """Evaluate Pillar 2C Annotated-Score Invariance.

    Gates:
      - delta_f1 <= 0.03
      - false_note_rate <= 0.005
    """
    if not (0.0 <= clean_f1 <= 1.0 and 0.0 <= annotated_f1 <= 1.0):
        raise ValueError("F1 scores must lie in [0.0, 1.0].")
    if not (0.0 <= false_note_rate <= 1.0):
        raise ValueError("false_note_rate must lie in [0.0, 1.0].")

    delta_f1 = max(0.0, clean_f1 - annotated_f1)
    failures: list[str] = []
    if delta_f1 > ANNOTATION_DELTA_F1_MAX + _EPS:
        failures.append(f"delta_f1={delta_f1:.4f} > {ANNOTATION_DELTA_F1_MAX:.3f}")
    if false_note_rate > ANNOTATION_FALSE_NOTE_RATE_MAX + _EPS:
        failures.append(
            f"false_note_rate={false_note_rate:.4f} > {ANNOTATION_FALSE_NOTE_RATE_MAX:.4f}"
        )

    return AnnotationInvarianceResult(
        delta_f1=delta_f1,
        false_note_rate=false_note_rate,
        passed=len(failures) == 0,
        gate_failures=tuple(failures),
    )


# ---------------------------------------------------------------------------
# Pillar 4: Parametric MusicXML Trap Generator
# ---------------------------------------------------------------------------

_POST_ACCIDENTAL_TAGS: frozenset[str] = frozenset(
    {
        "time-modification",
        "stem",
        "notehead",
        "notehead-text",
        "staff",
        "beam",
        "notations",
        "lyric",
        "play",
        "listen",
    }
)


def _local_tag(tag: str) -> str:
    """Strip optional XML namespace URI from an ElementTree tag."""
    if "}" in tag:
        return tag.rsplit("}", 1)[1]
    return tag


def _ns_prefix(tag: str) -> str:
    """Return '{namespace}' prefix if present, else empty string."""
    if "}" in tag:
        return tag.rsplit("}", 1)[0] + "}"
    return ""


def _find_child(elem: ET.Element, name: str) -> ET.Element | None:
    for child in elem:
        if _local_tag(child.tag) == name:
            return child
    return None


def _iter_children(elem: ET.Element, name: str) -> list[ET.Element]:
    return [child for child in elem if _local_tag(child.tag) == name]


def _key_signature_alters(fifths: int) -> dict[str, int]:
    """Return per-step default alteration from key signature fifths."""
    alters: dict[str, int] = {s: 0 for s in ("C", "D", "E", "F", "G", "A", "B")}
    sharp_order = ("F", "C", "G", "D", "A", "E", "B")
    flat_order = ("B", "E", "A", "D", "G", "C", "F")
    if fifths > 0:
        for s in sharp_order[: min(fifths, 7)]:
            alters[s] = 1
    elif fifths < 0:
        for s in flat_order[: min(-fifths, 7)]:
            alters[s] = -1
    return alters


def _insert_accidental_element(note_el: ET.Element, acc_text: str) -> ET.Element:
    """Set or insert <accidental> in valid MusicXML 3.1/4.0 XSD child order."""
    acc_el = _find_child(note_el, "accidental")
    if acc_el is None:
        acc_el = ET.Element(f"{_ns_prefix(note_el.tag)}accidental")
        insert_idx = len(note_el)
        for idx, child in enumerate(note_el):
            if _local_tag(child.tag) in _POST_ACCIDENTAL_TAGS:
                insert_idx = idx
                break
        note_el.insert(insert_idx, acc_el)
    acc_el.text = acc_text
    return acc_el


def _format_pitch(step: str, alter: int, octave: int) -> str:
    return f"{step}{_ALTER_TO_SYMBOL.get(alter, str(alter))}{octave}"


def _build_note_element(
    step: str,
    alter: int,
    octave: int,
    duration: int,
    note_type: str,
    *,
    show_accidental: bool = False,
    voice: str = "1",
) -> ET.Element:
    note_el = ET.Element("note")
    pitch_el = ET.SubElement(note_el, "pitch")
    ET.SubElement(pitch_el, "step").text = step
    if alter != 0:
        ET.SubElement(pitch_el, "alter").text = str(alter)
    ET.SubElement(pitch_el, "octave").text = str(octave)
    ET.SubElement(note_el, "duration").text = str(duration)
    ET.SubElement(note_el, "voice").text = voice
    ET.SubElement(note_el, "type").text = note_type
    if show_accidental:
        ET.SubElement(note_el, "accidental").text = _ALTER_TO_ACCIDENTAL.get(
            alter, "natural"
        )
    return note_el


def generate_ostinato_trap_musicxml(
    n_bars: int = 16,
    seed: int = 42,
) -> tuple[str, dict[str, Any]]:
    """Generate a deterministic Ostinato Spot-the-Diff MusicXML trap score.

    Produces ``n_bars`` identical 4/4 arpeggio bars except for 2-3 seeded
    1-symbol mutations (accidental flips and eighth->two-sixteenth rhythm
    splits), returning ``(musicxml_str, trap_metadata)`` with exact
    ground-truth mutation site coordinates.
    """
    if n_bars < 4:
        raise ValueError("n_bars must be at least 4 to construct an ostinato trap.")

    rng = random.Random(seed)
    base_pattern = rng.choice(_OSTINATO_PATTERNS)

    # Pick 2 or 3 distinct bars (never bar 1 so the ostinato is established first).
    n_mutations = rng.choice((2, 3)) if n_bars >= 4 else 2
    mutated_bars = sorted(rng.sample(range(2, n_bars + 1), n_mutations))

    # Guarantee both mutation types appear when n_mutations >= 2.
    mutation_types = ["accidental_flip", "rhythm_split"]
    if n_mutations == 3:
        mutation_types.append(rng.choice(("accidental_flip", "rhythm_split")))
    rng.shuffle(mutation_types)

    bar_mutation_plan: dict[int, tuple[int, str]] = {}
    for bar_num, mtype in zip(mutated_bars, mutation_types):
        note_idx = rng.randrange(len(base_pattern))
        bar_mutation_plan[bar_num] = (note_idx, mtype)

    score = ET.Element("score-partwise", {"version": "4.0"})
    part_list = ET.SubElement(score, "part-list")
    score_part = ET.SubElement(part_list, "score-part", {"id": "P1"})
    ET.SubElement(score_part, "part-name").text = "Ostinato Trap"
    part = ET.SubElement(score, "part", {"id": "P1"})

    mutations_meta: list[dict[str, Any]] = []

    for bar_num in range(1, n_bars + 1):
        measure = ET.SubElement(part, "measure", {"number": str(bar_num)})
        if bar_num == 1:
            attrs = ET.SubElement(measure, "attributes")
            ET.SubElement(attrs, "divisions").text = "4"
            key = ET.SubElement(attrs, "key")
            ET.SubElement(key, "fifths").text = "0"
            time = ET.SubElement(attrs, "time")
            ET.SubElement(time, "beats").text = "4"
            ET.SubElement(time, "beat-type").text = "4"
            clef = ET.SubElement(attrs, "clef")
            ET.SubElement(clef, "sign").text = "G"
            ET.SubElement(clef, "line").text = "2"

        plan = bar_mutation_plan.get(bar_num)
        key_alters = _key_signature_alters(0)
        active_alter: dict[tuple[str, int], int] = {}

        def _append_note(
            note_step: str,
            note_alter: int,
            note_oct: int,
            duration: int,
            note_type: str,
        ) -> None:
            key = (note_step, note_oct)
            current = active_alter.get(key, key_alters[note_step])
            show_acc = note_alter != current
            active_alter[key] = note_alter
            measure.append(
                _build_note_element(
                    note_step,
                    note_alter,
                    note_oct,
                    duration=duration,
                    note_type=note_type,
                    show_accidental=show_acc,
                )
            )

        for note_idx, (step, alter, octave) in enumerate(base_pattern):
            if plan is not None and plan[0] == note_idx:
                mtype = plan[1]
                orig_pitch = _format_pitch(step, alter, octave)
                if mtype == "accidental_flip":
                    candidates = [a for a in (-1, 0, 1) if a != alter]
                    new_alter = rng.choice(candidates)
                    new_pitch = _format_pitch(step, new_alter, octave)
                    _append_note(step, new_alter, octave, duration=2, note_type="eighth")
                    mutations_meta.append(
                        {
                            "measure": bar_num,
                            "note_index": note_idx,
                            "mutation_type": "accidental_flip",
                            "original": f"{orig_pitch}:eighth",
                            "mutated": f"{new_pitch}:eighth",
                        }
                    )
                else:  # rhythm_split: 1 eighth -> 2 sixteenths (preserves 4/4 bar sum)
                    _append_note(step, alter, octave, duration=1, note_type="16th")
                    _append_note(step, alter, octave, duration=1, note_type="16th")
                    mutations_meta.append(
                        {
                            "measure": bar_num,
                            "note_index": note_idx,
                            "mutation_type": "rhythm_split",
                            "original": f"{orig_pitch}:eighth",
                            "mutated": f"{orig_pitch}:16th+{orig_pitch}:16th",
                        }
                    )
            else:
                _append_note(step, alter, octave, duration=2, note_type="eighth")

    ET.indent(score, space="  ")
    xml_str = ET.tostring(score, encoding="unicode", xml_declaration=True)
    metadata: dict[str, Any] = {
        "trap_type": "ostinato_spot_the_diff",
        "seed": seed,
        "n_bars": n_bars,
        "base_pattern": [_format_pitch(s, a, o) for s, a, o in base_pattern],
        "mutated_bars": mutated_bars,
        "mutations": mutations_meta,
    }
    return xml_str, metadata


def generate_counterfactual_musicxml(
    base_xml_str: str,
    mutation_rate: float = 0.06,
    seed: int = 42,
) -> tuple[str, list[dict[str, Any]]]:
    """Deterministically mutate pitched notes in any MusicXML ``<score-partwise>``.

    Alters ``round(N * mutation_rate)`` (at least 1 when ``N > 0``) pitched notes
    by flipping an accidental or shifting an octave, returning
    ``(mutated_xml_str, mutation_sites)`` for computing exact Prior-Hallucination
    Rate (PHR).
    """
    if not (0.0 < mutation_rate <= 1.0):
        raise ValueError("mutation_rate must be in (0.0, 1.0].")

    root = ET.fromstring(base_xml_str)
    pitched_entries: list[tuple[str, str, int, int, ET.Element]] = []

    global_idx = 0
    for part in _iter_children(root, "part"):
        part_id = part.attrib.get("id", "P1")
        for measure in _iter_children(part, "measure"):
            measure_num = measure.attrib.get("number", "1")
            note_idx = 0
            for note in _iter_children(measure, "note"):
                pitch = _find_child(note, "pitch")
                if pitch is not None and _find_child(note, "rest") is None:
                    pitched_entries.append(
                        (part_id, measure_num, note_idx, global_idx, note)
                    )
                    global_idx += 1
                note_idx += 1

    if not pitched_entries:
        xml_str = ET.tostring(root, encoding="unicode", xml_declaration=True)
        return xml_str, []

    rng = random.Random(seed)
    n_mutate = max(1, min(len(pitched_entries), round(len(pitched_entries) * mutation_rate)))
    chosen_indices = sorted(rng.sample(range(len(pitched_entries)), n_mutate))

    mutation_sites: list[dict[str, Any]] = []
    for idx in chosen_indices:
        part_id, measure_num, note_idx, g_idx, note_el = pitched_entries[idx]
        pitch_el = _find_child(note_el, "pitch")
        assert pitch_el is not None

        step_el = _find_child(pitch_el, "step")
        oct_el = _find_child(pitch_el, "octave")
        step_text = (
            step_el.text.strip()
            if (step_el is not None and step_el.text)
            else ""
        )
        oct_text = (
            oct_el.text.strip()
            if (oct_el is not None and oct_el.text)
            else ""
        )
        if not step_text or not oct_text:
            continue
        try:
            orig_oct = int(oct_text)
        except ValueError:
            continue

        step = step_text
        alter_el = _find_child(pitch_el, "alter")
        orig_alter = 0
        if alter_el is not None and alter_el.text and alter_el.text.strip():
            try:
                orig_alter = int(round(float(alter_el.text.strip())))
            except ValueError:
                orig_alter = 0
        orig_pitch = _format_pitch(step, orig_alter, orig_oct)

        mtype = rng.choice(("accidental", "octave"))
        if mtype == "accidental":
            candidates = [a for a in (-1, 0, 1) if a != orig_alter]
            new_alter = rng.choice(candidates)
            if alter_el is None:
                alter_el = ET.Element(f"{_ns_prefix(pitch_el.tag)}alter")
                # Insert <alter> immediately after <step> per MusicXML schema.
                step_pos = list(pitch_el).index(step_el)
                pitch_el.insert(step_pos + 1, alter_el)
            alter_el.text = str(new_alter)

            _insert_accidental_element(
                note_el, _ALTER_TO_ACCIDENTAL.get(new_alter, "natural")
            )
            new_pitch = _format_pitch(step, new_alter, orig_oct)
        else:
            if orig_oct <= 2:
                delta_oct = 1
            elif orig_oct >= 6:
                delta_oct = -1
            else:
                delta_oct = rng.choice((-1, 1))
            new_oct = orig_oct + delta_oct
            oct_el.text = str(new_oct)
            new_pitch = _format_pitch(step, orig_alter, new_oct)

        mutation_sites.append(
            {
                "part_id": part_id,
                "measure": measure_num,
                "note_index": note_idx,
                "global_note_index": g_idx,
                "mutation_type": mtype,
                "original": orig_pitch,
                "mutated": new_pitch,
            }
        )

    xml_str = ET.tostring(root, encoding="unicode", xml_declaration=True)
    return xml_str, mutation_sites


# ---------------------------------------------------------------------------
# Visual Capture-Stage & Engraving/Ink-Stage Stress Engine (Zero External Deps)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class VisualStressPreset:
    """Declarative specification for a capture-stage or engraving/ink-stage perturbation."""

    name: str
    perturbation_stage: str
    description: str
    dpi_bucket: str | None = None
    jpeg_band: str | None = None
    skip_paper_aging: bool = False
    skip_ink_degrade: bool = False
    params: Mapping[str, Any] = field(default_factory=dict)
    external_profile: str | None = None

    def __post_init__(self) -> None:
        if self.perturbation_stage not in PERTURBATION_STAGES:
            raise ValueError(
                f"perturbation_stage must be one of {PERTURBATION_STAGES}, "
                f"got {self.perturbation_stage!r}."
            )
        if self.dpi_bucket is not None and self.dpi_bucket not in DPI_SCALE_BUCKETS:
            raise ValueError(f"Unknown dpi_bucket {self.dpi_bucket!r}.")
        if self.jpeg_band is not None and self.jpeg_band not in JPEG_QUALITY_BANDS:
            raise ValueError(f"Unknown jpeg_band {self.jpeg_band!r}.")


@dataclass(frozen=True)
class VisualStressResult:
    """Result of paired clean-vs-stressed visual robustness evaluation."""

    preset_name: str
    perturbation_stage: str
    clean_f1: float
    stressed_f1: float
    delta_f1: float
    max_drop: float
    passed: bool
    gate_failures: tuple[str, ...] = field(default_factory=tuple)


class ImageBuffer:
    """Zero-dependency row-major 8-bit RGB image buffer (Python stdlib only)."""

    __slots__ = ("width", "height", "data")

    def __init__(self, width: int, height: int, data: bytearray | bytes | None = None) -> None:
        if width <= 0 or height <= 0:
            raise ValueError("ImageBuffer width and height must be positive.")
        expected = width * height * 3
        if data is None:
            buf = bytearray([255] * expected)
        else:
            buf = bytearray(data)
            if len(buf) != expected:
                raise ValueError(
                    f"ImageBuffer expected {expected} RGB bytes for {width}x{height}, got {len(buf)}."
                )
        self.width = int(width)
        self.height = int(height)
        self.data = buf

    @classmethod
    def from_rgb_bytes(cls, width: int, height: int, data: bytes | bytearray) -> "ImageBuffer":
        return cls(width, height, data)

    def copy(self) -> "ImageBuffer":
        return ImageBuffer(self.width, self.height, bytearray(self.data))

    def get_pixel(self, x: int, y: int) -> tuple[int, int, int]:
        idx = (y * self.width + x) * 3
        return (self.data[idx], self.data[idx + 1], self.data[idx + 2])

    def set_pixel(self, x: int, y: int, rgb: tuple[int, int, int]) -> None:
        idx = (y * self.width + x) * 3
        self.data[idx] = _clamp_u8(rgb[0])
        self.data[idx + 1] = _clamp_u8(rgb[1])
        self.data[idx + 2] = _clamp_u8(rgb[2])

    def mean_luminance(self) -> float:
        total = 0.0
        n = self.width * self.height
        d = self.data
        for i in range(0, len(d), 3):
            total += 0.299 * d[i] + 0.587 * d[i + 1] + 0.114 * d[i + 2]
        return total / n if n > 0 else 0.0

    def to_ppm_bytes(self) -> bytes:
        header = f"P6\n{self.width} {self.height}\n255\n".encode("ascii")
        return header + bytes(self.data)

    @classmethod
    def from_ppm_bytes(cls, raw: bytes) -> "ImageBuffer":
        pos = 0
        n = len(raw)
        tokens: list[bytes] = []
        while len(tokens) < 4 and pos < n:
            while pos < n and raw[pos] in b" \t\r\n":
                pos += 1
            if pos < n and raw[pos] == ord("#"):
                while pos < n and raw[pos] != ord("\n"):
                    pos += 1
                continue
            start = pos
            while pos < n and raw[pos] not in b" \t\r\n#":
                pos += 1
            if pos > start:
                tokens.append(raw[start:pos])
        if len(tokens) < 4 or tokens[0] != b"P6":
            raise ValueError("Invalid binary PPM (P6) payload.")
        width = int(tokens[1])
        height = int(tokens[2])
        maxval = int(tokens[3])
        if maxval != 255:
            raise ValueError(f"Unsupported PPM maxval {maxval}; expected 255.")
        if pos < n and raw[pos] in b" \t\r\n":
            pos += 1
        return cls(width, height, raw[pos : pos + width * height * 3])

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ImageBuffer):
            return NotImplemented
        return (
            self.width == other.width
            and self.height == other.height
            and self.data == other.data
        )


VISUAL_STRESS_PRESETS: dict[str, VisualStressPreset] = {
    # --- Capture-stage (physical media + camera/scanner optics & codec) ---
    "sheet_music_handheld": VisualStressPreset(
        name="sheet_music_handheld",
        perturbation_stage="capture",
        description=(
            "Handheld smartphone capture on a music stand: warm paper tone, low-frequency "
            "mottling, uneven directional lighting/phone shadow, mild perspective keystone, "
            "190-240 DPI resampling, and controlled standard JPEG compression."
        ),
        dpi_bucket="dpi_190_240",
        jpeg_band="standard",
        external_profile="SheetMusic",
        params={
            "paper_tint": (0.98, 0.96, 0.91),
            "mottle_strength": 10.0,
            "lighting_gradient": 0.22,
            "vignette_strength": 0.14,
            "keystone_strength": 0.045,
            "barrel_k1": 0.02,
            "grain_sigma": 4.0,
        },
    ),
    "book_gutter_bend": VisualStressPreset(
        name="book_gutter_bend",
        perturbation_stage="capture",
        description=(
            "Open-book binding capture: spine shadow darkening, vertical fold crease, "
            "perspective/cylindrical page warp, warm paper tone, 150-185 DPI, standard JPEG."
        ),
        dpi_bucket="dpi_150_185",
        jpeg_band="standard",
        external_profile="BookGutterBend",
        params={
            "paper_tint": (0.97, 0.94, 0.87),
            "mottle_strength": 12.0,
            "lighting_gradient": 0.28,
            "vignette_strength": 0.18,
            "fold_orientation": "vertical",
            "fold_strength": 0.26,
            "keystone_strength": 0.055,
            "barrel_k1": 0.04,
            "grain_sigma": 4.5,
        },
    ),
    "photocopy_xerox": VisualStressPreset(
        name="photocopy_xerox",
        perturbation_stage="capture",
        description=(
            "Multi-generation photocopy/Xerox: flat geometry, aggressive bimodal contrast "
            "clipping, horizontal banding, toner dropout/speckle, 150-185 DPI, standard JPEG."
        ),
        dpi_bucket="dpi_150_185",
        jpeg_band="standard",
        external_profile="PhotocopyXerox",
        params={
            "photocopy_contrast": 2.4,
            "photocopy_threshold": 155.0,
            "toner_speckle_prob": 0.008,
            "banding_strength": 12.0,
            "grain_sigma": 3.0,
        },
    ),
    "archival_flatbed": VisualStressPreset(
        name="archival_flatbed",
        perturbation_stage="capture",
        description=(
            "Aged archival flatbed scan: yellowed paper, foxing mottling, reverse-side "
            "verso bleed-through ghosting, fine sensor grain, 250-300 DPI, clean JPEG."
        ),
        dpi_bucket="dpi_250_300",
        jpeg_band="clean",
        external_profile="ArchivalFlatbedScan",
        params={
            "paper_tint": (0.94, 0.89, 0.77),
            "mottle_strength": 16.0,
            "verso_bleed_alpha": 0.11,
            "fold_orientation": "horizontal",
            "fold_strength": 0.16,
            "grain_sigma": 5.0,
        },
    ),
    "library_overhead": VisualStressPreset(
        name="library_overhead",
        perturbation_stage="capture",
        description=(
            "Overhead library cradle capture: dual-CCT color cast, radial barrel lens "
            "distortion, edge vignette, mild optical defocus blur, 190-240 DPI, standard JPEG."
        ),
        dpi_bucket="dpi_190_240",
        jpeg_band="standard",
        external_profile="LibraryOverhead",
        params={
            "paper_tint": (0.99, 0.97, 0.93),
            "lighting_gradient": 0.24,
            "dual_cct_shift": 14.0,
            "vignette_strength": 0.22,
            "barrel_k1": 0.06,
            "blur_alpha": 0.35,
            "grain_sigma": 3.5,
        },
    ),
    "camera_only": VisualStressPreset(
        name="camera_only",
        perturbation_stage="capture",
        description=(
            "Optics, lighting, and codec-only pass for already-aged manuscripts "
            "(skip_paper_aging=True, skip_ink_degrade=True) to prevent double-aging."
        ),
        dpi_bucket="dpi_190_240",
        jpeg_band="standard",
        skip_paper_aging=True,
        skip_ink_degrade=True,
        external_profile="CameraOnly",
        params={
            "lighting_gradient": 0.20,
            "vignette_strength": 0.15,
            "keystone_strength": 0.04,
            "barrel_k1": 0.025,
            "grain_sigma": 3.0,
        },
    ),
    "low_dpi_pocket": VisualStressPreset(
        name="low_dpi_pocket",
        perturbation_stage="capture",
        description=(
            "Compact pocket-score / mobile-thumbnail stress: 115-145 DPI downscale bucket "
            "with hard-tail JPEG compression (q in [55, 69]) and uneven lighting."
        ),
        dpi_bucket="dpi_115_145",
        jpeg_band="hard_tail",
        external_profile="PhonePhoto",
        params={
            "paper_tint": (0.98, 0.97, 0.94),
            "lighting_gradient": 0.18,
            "vignette_strength": 0.12,
            "grain_sigma": 3.0,
        },
    ),
    # --- Engraving/ink-stage (stroke weight, ink contrast & staff decoupling) ---
    "hairline_faint_ink": VisualStressPreset(
        name="hairline_faint_ink",
        perturbation_stage="engraving_ink",
        description=(
            "Thin-stroke hairline erosion and reduced ink-vs-paper contrast simulating "
            "faint graphite, dry nibs, or fine hairline engraving plates."
        ),
        params={
            "morphology_mode": "erode",
            "morphology_alpha": 0.55,
            "ink_contrast_scale": 0.58,
        },
    ),
    "heavy_bold_ink": VisualStressPreset(
        name="heavy_bold_ink",
        perturbation_stage="engraving_ink",
        description=(
            "Thick-stroke dilation and ink pooling simulating bold felt-tip pens, "
            "over-inked letterpress/photolitho plates, and crowded symbol junctions."
        ),
        params={
            "morphology_mode": "dilate",
            "morphology_alpha": 0.65,
            "ink_contrast_scale": 1.15,
        },
    ),
    "ghosted_staff_contrast": VisualStressPreset(
        name="ghosted_staff_contrast",
        perturbation_stage="engraving_ink",
        description=(
            "Decoupled staff-vs-symbol contrast: attenuates horizontal staff lines toward "
            "paper tone while preserving vertical stems and notehead ink."
        ),
        params={
            "staff_row_dark_frac": 0.35,
            "staff_attenuation": 0.65,
        },
    ),
    "ink_nonstationary": VisualStressPreset(
        name="ink_nonstationary",
        perturbation_stage="engraving_ink",
        description=(
            "Spatially non-stationary ink density across the page simulating quill/fountain "
            "ink dip or uneven press/toner impression."
        ),
        params={
            "ink_scale_min": 0.42,
            "ink_scale_max": 1.05,
        },
    ),
}


def list_visual_stress_presets(stage: str | None = None) -> tuple[str, ...]:
    """Return canonical visual stress preset names, optionally filtered by stage."""
    if stage is not None and stage not in PERTURBATION_STAGES:
        raise ValueError(f"stage must be None or one of {PERTURBATION_STAGES}, got {stage!r}.")
    return tuple(
        name
        for name, spec in VISUAL_STRESS_PRESETS.items()
        if stage is None or spec.perturbation_stage == stage
    )


def get_visual_stress_preset(preset_name: str) -> VisualStressPreset:
    """Look up a registered visual stress preset by name."""
    if preset_name not in VISUAL_STRESS_PRESETS:
        raise KeyError(
            f"Unknown visual stress preset {preset_name!r}. "
            f"Available: {sorted(VISUAL_STRESS_PRESETS)}"
        )
    return VISUAL_STRESS_PRESETS[preset_name]


def _clamp_u8(val: float) -> int:
    if val <= 0.0:
        return 0
    if val >= 255.0:
        return 255
    return int(val + 0.5)


def _sample_bilinear(buf: ImageBuffer, fx: float, fy: float, fill: tuple[int, int, int]) -> tuple[int, int, int]:
    w, h = buf.width, buf.height
    if fx < 0.0 or fy < 0.0 or fx > w - 1 or fy > h - 1:
        return fill
    x0 = int(math.floor(fx))
    y0 = int(math.floor(fy))
    x1 = min(w - 1, x0 + 1)
    y1 = min(h - 1, y0 + 1)
    tx = fx - x0
    ty = fy - y0
    d = buf.data
    i00 = (y0 * w + x0) * 3
    i10 = (y0 * w + x1) * 3
    i01 = (y1 * w + x0) * 3
    i11 = (y1 * w + x1) * 3
    w00 = (1.0 - tx) * (1.0 - ty)
    w10 = tx * (1.0 - ty)
    w01 = (1.0 - tx) * ty
    w11 = tx * ty
    return (
        _clamp_u8(d[i00] * w00 + d[i10] * w10 + d[i01] * w01 + d[i11] * w11),
        _clamp_u8(d[i00 + 1] * w00 + d[i10 + 1] * w10 + d[i01 + 1] * w01 + d[i11 + 1] * w11),
        _clamp_u8(d[i00 + 2] * w00 + d[i10 + 2] * w10 + d[i01 + 2] * w01 + d[i11 + 2] * w11),
    )


def _apply_paper_tone_and_mottling(
    buf: ImageBuffer,
    rng: random.Random,
    *,
    paper_tint: tuple[float, float, float],
    mottle_strength: float,
) -> None:
    w, h = buf.width, buf.height
    gw, gh = 6, 6
    grid = [[rng.uniform(-1.0, 1.0) for _ in range(gw)] for _ in range(gh)]
    tr, tg, tb = paper_tint
    d = buf.data
    for y in range(h):
        gy = (y / max(1, h - 1)) * (gh - 1)
        y0 = int(gy)
        y1 = min(gh - 1, y0 + 1)
        ty = gy - y0
        row0 = grid[y0]
        row1 = grid[y1]
        for x in range(w):
            gx = (x / max(1, w - 1)) * (gw - 1)
            x0 = int(gx)
            x1 = min(gw - 1, x0 + 1)
            tx = gx - x0
            nval = (
                row0[x0] * (1.0 - tx) * (1.0 - ty)
                + row0[x1] * tx * (1.0 - ty)
                + row1[x0] * (1.0 - tx) * ty
                + row1[x1] * tx * ty
            ) * mottle_strength
            idx = (y * w + x) * 3
            d[idx] = _clamp_u8(d[idx] * tr + nval)
            d[idx + 1] = _clamp_u8(d[idx + 1] * tg + nval * 0.95)
            d[idx + 2] = _clamp_u8(d[idx + 2] * tb + nval * 0.85)


def _apply_lighting_and_shadow(
    buf: ImageBuffer,
    rng: random.Random,
    *,
    gradient_strength: float,
    vignette_strength: float,
    dual_cct_shift: float = 0.0,
) -> dict[str, float]:
    w, h = buf.width, buf.height
    angle = rng.uniform(0.0, 2.0 * math.pi)
    ca, sa = math.cos(angle), math.sin(angle)
    d = buf.data
    for y in range(h):
        ny = (y / max(1, h - 1)) * 2.0 - 1.0
        for x in range(w):
            nx = (x / max(1, w - 1)) * 2.0 - 1.0
            proj = (nx * ca + ny * sa) * 0.5  # [-0.7, 0.7]
            r2 = nx * nx + ny * ny
            gain = 1.0 - gradient_strength * max(0.0, proj + 0.35) - vignette_strength * 0.35 * r2
            gain = max(0.45, min(1.12, gain))
            cct = dual_cct_shift * nx
            idx = (y * w + x) * 3
            d[idx] = _clamp_u8(d[idx] * gain + cct)
            d[idx + 1] = _clamp_u8(d[idx + 1] * gain)
            d[idx + 2] = _clamp_u8(d[idx + 2] * gain - cct)
    return {"lighting_angle_rad": round(angle, 4)}


def _apply_fold_crease(
    buf: ImageBuffer,
    rng: random.Random,
    *,
    orientation: str,
    strength: float,
) -> dict[str, Any]:
    w, h = buf.width, buf.height
    pos_frac = rng.uniform(0.32, 0.68)
    tilt = rng.uniform(-0.04, 0.04)
    sigma = max(1.5, min(w, h) * 0.025)
    inv_2s2 = 1.0 / (2.0 * sigma * sigma)
    d = buf.data
    for y in range(h):
        for x in range(w):
            if orientation == "vertical":
                center = pos_frac * w + tilt * (y - h * 0.5)
                dist = x - center
            else:
                center = pos_frac * h + tilt * (x - w * 0.5)
                dist = y - center
            dip = math.exp(-(dist * dist) * inv_2s2)
            ridge = math.exp(-((dist - sigma) ** 2) * inv_2s2) * 0.35
            factor = max(0.5, min(1.08, 1.0 - strength * dip + strength * ridge))
            idx = (y * w + x) * 3
            d[idx] = _clamp_u8(d[idx] * factor)
            d[idx + 1] = _clamp_u8(d[idx + 1] * factor)
            d[idx + 2] = _clamp_u8(d[idx + 2] * factor)
    return {"fold_orientation": orientation, "fold_pos_frac": round(pos_frac, 4)}


def _apply_geometric_warp(
    buf: ImageBuffer,
    rng: random.Random,
    *,
    keystone_strength: float,
    barrel_k1: float,
    fill: tuple[int, int, int],
) -> tuple[ImageBuffer, dict[str, float]]:
    w, h = buf.width, buf.height
    ks_x = rng.uniform(-keystone_strength, keystone_strength) if keystone_strength > 0.0 else 0.0
    ks_y = rng.uniform(-keystone_strength * 0.6, keystone_strength * 0.6) if keystone_strength > 0.0 else 0.0
    out = ImageBuffer(w, h)
    od = out.data
    cx = (w - 1) * 0.5
    cy = (h - 1) * 0.5
    inv_cx = 1.0 / max(1.0, cx)
    inv_cy = 1.0 / max(1.0, cy)
    for y in range(h):
        ny = (y - cy) * inv_cy
        for x in range(w):
            nx = (x - cx) * inv_cx
            denom = max(0.65, 1.0 + ks_x * ny + ks_y * nx)
            px = nx / denom
            py = ny / denom
            if barrel_k1 != 0.0:
                r2 = px * px + py * py
                rad = 1.0 + barrel_k1 * r2
                px *= rad
                py *= rad
            sx = px * cx + cx
            sy = py * cy + cy
            r, g, b = _sample_bilinear(buf, sx, sy, fill)
            idx = (y * w + x) * 3
            od[idx] = r
            od[idx + 1] = g
            od[idx + 2] = b
    return out, {"keystone_x": round(ks_x, 5), "keystone_y": round(ks_y, 5), "barrel_k1": round(barrel_k1, 5)}


def _apply_verso_bleed(buf: ImageBuffer, *, alpha: float) -> None:
    w, h = buf.width, buf.height
    src = bytes(buf.data)
    d = buf.data
    for y in range(h):
        for x in range(w):
            mx = (w - 1) - x
            midx = (y * w + mx) * 3
            mlum = 0.299 * src[midx] + 0.587 * src[midx + 1] + 0.114 * src[midx + 2]
            ink_darkness = max(0.0, 235.0 - mlum)
            if ink_darkness > 0.0:
                drop = alpha * ink_darkness
                idx = (y * w + x) * 3
                d[idx] = _clamp_u8(d[idx] - drop * 0.85)
                d[idx + 1] = _clamp_u8(d[idx + 1] - drop * 0.90)
                d[idx + 2] = _clamp_u8(d[idx + 2] - drop)


def _apply_photocopy_effects(
    buf: ImageBuffer,
    rng: random.Random,
    *,
    contrast: float,
    threshold: float,
    speckle_prob: float,
    banding_strength: float,
) -> None:
    w, h = buf.width, buf.height
    phase = rng.uniform(0.0, 2.0 * math.pi)
    freq = rng.uniform(0.25, 0.55)
    d = buf.data
    for y in range(h):
        band = math.sin(y * freq + phase) * banding_strength
        for x in range(w):
            idx = (y * w + x) * 3
            lum = 0.299 * d[idx] + 0.587 * d[idx + 1] + 0.114 * d[idx + 2] + band
            pushed = (lum - threshold) * contrast + threshold
            if rng.random() < speckle_prob:
                pushed = 20.0 if pushed > 128.0 else 235.0
            v = _clamp_u8(pushed)
            d[idx] = v
            d[idx + 1] = v
            d[idx + 2] = v


def _apply_box_blur(buf: ImageBuffer, *, alpha: float) -> ImageBuffer:
    w, h = buf.width, buf.height
    out = ImageBuffer(w, h)
    src = buf.data
    od = out.data
    keep = 1.0 - alpha
    for y in range(h):
        y0 = max(0, y - 1)
        y1 = min(h - 1, y + 1)
        for x in range(w):
            x0 = max(0, x - 1)
            x1 = min(w - 1, x + 1)
            sr = sg = sb = 0
            cnt = 0
            for yy in range(y0, y1 + 1):
                for xx in range(x0, x1 + 1):
                    i = (yy * w + xx) * 3
                    sr += src[i]
                    sg += src[i + 1]
                    sb += src[i + 2]
                    cnt += 1
            idx = (y * w + x) * 3
            od[idx] = _clamp_u8(src[idx] * keep + (sr / cnt) * alpha)
            od[idx + 1] = _clamp_u8(src[idx + 1] * keep + (sg / cnt) * alpha)
            od[idx + 2] = _clamp_u8(src[idx + 2] * keep + (sb / cnt) * alpha)
    return out


def _apply_grain(buf: ImageBuffer, rng: random.Random, *, sigma: float) -> None:
    d = buf.data
    for i in range(0, len(d), 3):
        n = rng.gauss(0.0, sigma)
        d[i] = _clamp_u8(d[i] + n)
        d[i + 1] = _clamp_u8(d[i + 1] + n)
        d[i + 2] = _clamp_u8(d[i + 2] + n)


def _resize_bilinear(buf: ImageBuffer, new_w: int, new_h: int) -> ImageBuffer:
    new_w = max(1, int(new_w))
    new_h = max(1, int(new_h))
    out = ImageBuffer(new_w, new_h)
    od = out.data
    sx_scale = (buf.width - 1) / max(1, new_w - 1)
    sy_scale = (buf.height - 1) / max(1, new_h - 1)
    for y in range(new_h):
        fy = y * sy_scale
        for x in range(new_w):
            fx = x * sx_scale
            r, g, b = _sample_bilinear(buf, fx, fy, (255, 255, 255))
            idx = (y * new_w + x) * 3
            od[idx] = r
            od[idx + 1] = g
            od[idx + 2] = b
    return out


def _apply_dpi_resample(buf: ImageBuffer, scale: float) -> ImageBuffer:
    if scale >= 0.99:
        return buf
    dw = max(4, int(round(buf.width * scale)))
    dh = max(4, int(round(buf.height * scale)))
    small = _resize_bilinear(buf, dw, dh)
    return _resize_bilinear(small, buf.width, buf.height)


def _apply_jpeg_artifact(buf: ImageBuffer, quality: int) -> tuple[ImageBuffer, str]:
    """Apply real JPEG round-trip via Pillow if installed, else deterministic 8x8 block quantization."""
    try:
        from PIL import Image as _PILImage  # type: ignore[import-not-found]
    except ImportError:
        _PILImage = None

    if _PILImage is not None:
        pil_img = _PILImage.frombytes("RGB", (buf.width, buf.height), bytes(buf.data))
        bio = io.BytesIO()
        pil_img.save(bio, format="JPEG", quality=int(quality), subsampling="4:2:0")
        bio.seek(0)
        decoded = _PILImage.open(bio).convert("RGB")
        return ImageBuffer(decoded.width, decoded.height, decoded.tobytes()), "pillow_jpeg"

    # Zero-dependency deterministic 8x8 block quantization fallback
    step = max(2, int(round((100 - quality) * 0.45)))
    w, h = buf.width, buf.height
    out = buf.copy()
    d = out.data
    for by in range(0, h, 8):
        for bx in range(0, w, 8):
            y_end = min(h, by + 8)
            x_end = min(w, bx + 8)
            # Compute block mean chroma and quantize residual
            for yy in range(by, y_end):
                for xx in range(bx, x_end):
                    idx = (yy * w + xx) * 3
                    for c in range(3):
                        q = round(d[idx + c] / step) * step
                        d[idx + c] = _clamp_u8(0.65 * d[idx + c] + 0.35 * q)
    return out, "stdlib_block_quant"


def _apply_stroke_morphology(buf: ImageBuffer, *, mode: str, alpha: float) -> ImageBuffer:
    """3x3 morphological erosion (hairline thinning) or dilation (bold ink pooling)."""
    w, h = buf.width, buf.height
    out = ImageBuffer(w, h)
    src = buf.data
    od = out.data
    keep = 1.0 - alpha
    is_erode = mode == "erode"
    for y in range(h):
        y0 = max(0, y - 1)
        y1 = min(h - 1, y + 1)
        for x in range(w):
            x0 = max(0, x - 1)
            x1 = min(w - 1, x + 1)
            ext_r = 0 if is_erode else 255
            ext_g = 0 if is_erode else 255
            ext_b = 0 if is_erode else 255
            for yy in range(y0, y1 + 1):
                for xx in range(x0, x1 + 1):
                    i = (yy * w + xx) * 3
                    if is_erode:
                        if src[i] > ext_r:
                            ext_r = src[i]
                        if src[i + 1] > ext_g:
                            ext_g = src[i + 1]
                        if src[i + 2] > ext_b:
                            ext_b = src[i + 2]
                    else:
                        if src[i] < ext_r:
                            ext_r = src[i]
                        if src[i + 1] < ext_g:
                            ext_g = src[i + 1]
                        if src[i + 2] < ext_b:
                            ext_b = src[i + 2]
            idx = (y * w + x) * 3
            od[idx] = _clamp_u8(src[idx] * keep + ext_r * alpha)
            od[idx + 1] = _clamp_u8(src[idx + 1] * keep + ext_g * alpha)
            od[idx + 2] = _clamp_u8(src[idx + 2] * keep + ext_b * alpha)
    return out


def _apply_ink_contrast_scale(
    buf: ImageBuffer,
    *,
    contrast_scale: float,
    paper_level: float = 248.0,
) -> None:
    scale = max(0.15, float(contrast_scale))
    d = buf.data
    for i in range(0, len(d), 3):
        for c in range(3):
            v = d[i + c]
            if v < paper_level:
                d[i + c] = _clamp_u8(paper_level - (paper_level - v) * scale)


def _apply_ghosted_staff_contrast(
    buf: ImageBuffer,
    *,
    staff_row_dark_frac: float,
    staff_attenuation: float,
    paper_level: float = 248.0,
) -> dict[str, int]:
    """Attenuate horizontal staff-like rows while preserving vertical stems and notehead ink."""
    w, h = buf.width, buf.height
    src = bytes(buf.data)
    d = buf.data
    dark_thresh = 160.0
    staff_rows: set[int] = set()
    for y in range(h):
        dark = 0
        for x in range(w):
            i = (y * w + x) * 3
            if (0.299 * src[i] + 0.587 * src[i + 1] + 0.114 * src[i + 2]) < dark_thresh:
                dark += 1
        if (dark / max(1, w)) >= staff_row_dark_frac:
            staff_rows.add(y)

    attenuated_pixels = 0
    for y in staff_rows:
        y_up = max(0, y - 1)
        y_dn = min(h - 1, y + 1)
        for x in range(w):
            i = (y * w + x) * 3
            lum = 0.299 * src[i] + 0.587 * src[i + 1] + 0.114 * src[i + 2]
            if lum >= dark_thresh:
                continue
            # Preserve pixels that belong to vertical strokes/noteheads (dark above OR below)
            i_up = (y_up * w + x) * 3
            i_dn = (y_dn * w + x) * 3
            lum_up = 0.299 * src[i_up] + 0.587 * src[i_up + 1] + 0.114 * src[i_up + 2]
            lum_dn = 0.299 * src[i_dn] + 0.587 * src[i_dn + 1] + 0.114 * src[i_dn + 2]
            if (y_up != y and lum_up < dark_thresh) or (y_dn != y and lum_dn < dark_thresh):
                continue
            for c in range(3):
                d[i + c] = _clamp_u8(src[i + c] + (paper_level - src[i + c]) * staff_attenuation)
            attenuated_pixels += 1
    return {"detected_staff_rows": len(staff_rows), "attenuated_staff_pixels": attenuated_pixels}


def _apply_ink_nonstationary(
    buf: ImageBuffer,
    rng: random.Random,
    *,
    ink_scale_min: float,
    ink_scale_max: float,
    paper_level: float = 248.0,
) -> dict[str, float]:
    w, h = buf.width, buf.height
    angle = rng.uniform(0.0, 2.0 * math.pi)
    ca, sa = math.cos(angle), math.sin(angle)
    d = buf.data
    for y in range(h):
        ny = (y / max(1, h - 1)) * 2.0 - 1.0
        for x in range(w):
            nx = (x / max(1, w - 1)) * 2.0 - 1.0
            t = max(0.0, min(1.0, 0.5 + 0.5 * (nx * ca + ny * sa)))
            scale = ink_scale_min + (ink_scale_max - ink_scale_min) * t
            idx = (y * w + x) * 3
            for c in range(3):
                v = d[idx + c]
                if v < paper_level:
                    d[idx + c] = _clamp_u8(paper_level - (paper_level - v) * scale)
    return {"ink_gradient_angle_rad": round(angle, 4)}


def _resolve_external_cli(external_cli: str | pathlib.Path | None) -> str | None:
    if external_cli is None:
        return None
    cli_str = str(external_cli)
    if pathlib.Path(cli_str).is_file():
        return cli_str
    return shutil.which(cli_str)


def _run_external_degrader_cli(
    binary: str,
    input_path: pathlib.Path,
    preset: VisualStressPreset,
    seed: int,
) -> tuple[pathlib.Path, dict[str, Any]]:
    """Invoke an optional external degradation CLI binary (e.g., photo-degrade)."""
    out_dir = pathlib.Path(tempfile.mkdtemp(prefix="omr_ns_stress_"))
    cmd = [
        binary,
        "--input",
        str(input_path),
        "--out-dir",
        str(out_dir),
        "--seed",
        str(seed),
    ]
    if preset.external_profile:
        cmd.extend(["--profile", preset.external_profile])
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(
            f"External degrader CLI failed (exit={proc.returncode}): {proc.stderr.strip()}"
        )
    candidates = sorted(
        p
        for p in out_dir.iterdir()
        if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg", ".ppm"}
    )
    if not candidates:
        raise RuntimeError(f"External degrader CLI produced no image output in {out_dir}")
    return candidates[0], {"command": cmd, "out_dir": str(out_dir)}


def apply_visual_stress(
    image: ImageBuffer | pathlib.Path | str | Any,
    preset: str | VisualStressPreset,
    *,
    seed: int = 42,
    external_cli: str | pathlib.Path | None = None,
    require_external: bool = False,
    source_is_aged: bool = False,
) -> tuple[Any, dict[str, Any]]:
    """Apply a deterministic capture-stage or engraving/ink-stage visual stress preset.

    Supports ``ImageBuffer`` (zero external dependencies), ``PIL.Image.Image`` (when
    Pillow is installed), or a filesystem path (``str | pathlib.Path``). When
    ``external_cli`` points to an installed external CLI degrader (e.g. ``photo-degrade``)
    and the preset is capture-stage, delegates to that CLI; otherwise falls back cleanly
    to the self-contained pure-Python engine unless ``require_external=True``.

    Returns ``(stressed_image, metadata)`` where ``metadata["perturbation_stage"]``
    explicitly distinguishes ``"capture"`` from ``"engraving_ink"``.
    """
    spec = get_visual_stress_preset(preset) if isinstance(preset, str) else preset
    if not isinstance(spec, VisualStressPreset):
        raise TypeError("preset must be a preset name (str) or VisualStressPreset.")

    # Optional external CLI path for capture-stage presets on image files
    external_fallback_reason: str | None = None
    if external_cli is not None:
        resolved_bin = _resolve_external_cli(external_cli)
        if resolved_bin is None:
            if require_external:
                raise FileNotFoundError(f"External degrader CLI not found: {external_cli!r}")
            external_fallback_reason = "binary_not_found"
        elif spec.perturbation_stage == "capture" and isinstance(image, (str, pathlib.Path)):
            in_path = pathlib.Path(image)
            out_path, cli_info = _run_external_degrader_cli(resolved_bin, in_path, spec, seed)
            meta: dict[str, Any] = {
                "preset_name": spec.name,
                "perturbation_stage": spec.perturbation_stage,
                "backend": "external_cli",
                "external_binary": resolved_bin,
                "external_profile": spec.external_profile,
                "seed": int(seed),
                "skip_paper_aging": bool(spec.skip_paper_aging or source_is_aged),
                "skip_ink_degrade": bool(spec.skip_ink_degrade or source_is_aged),
                "double_aging_guarded": bool(source_is_aged and not spec.skip_paper_aging),
                "dpi_bucket": spec.dpi_bucket,
                "jpeg_band": spec.jpeg_band,
                "applied_ops": ["external_cli"],
                "params": cli_info,
            }
            return out_path, meta
        elif require_external:
            raise ValueError(
                "require_external=True requires a capture-stage preset and a file path input."
            )

    # Normalize input into ImageBuffer
    input_kind = "buffer"
    pil_mod = None
    if isinstance(image, ImageBuffer):
        work = image.copy()
    elif isinstance(image, (str, pathlib.Path)):
        in_path = pathlib.Path(image)
        if in_path.suffix.lower() == ".ppm":
            work = ImageBuffer.from_ppm_bytes(in_path.read_bytes())
        else:
            try:
                from PIL import Image as _PILImage  # type: ignore[import-not-found]
            except ImportError as exc:
                raise ImportError(
                    "Reading PNG/JPEG paths requires Pillow, or pass an ImageBuffer / .ppm file."
                ) from exc
            pil_mod = _PILImage
            pil_in = _PILImage.open(in_path).convert("RGB")
            work = ImageBuffer(pil_in.width, pil_in.height, pil_in.tobytes())
            input_kind = "pil_from_path"
    elif hasattr(image, "mode") and hasattr(image, "tobytes") and hasattr(image, "size"):
        # Duck-typed PIL.Image.Image
        rgb_img = image.convert("RGB")
        work = ImageBuffer(rgb_img.size[0], rgb_img.size[1], rgb_img.tobytes())
        input_kind = "pil"
        try:
            from PIL import Image as _PILImage  # type: ignore[import-not-found]

            pil_mod = _PILImage
        except ImportError:  # pragma: no cover
            pil_mod = None
    else:
        raise TypeError(
            "image must be an ImageBuffer, PIL.Image.Image, or filesystem path (str | Path)."
        )

    orig_w, orig_h = work.width, work.height
    rng = random.Random(seed)
    p = dict(spec.params)
    applied_ops: list[str] = []
    sampled_params: dict[str, Any] = {}

    # Double-aging guard for already-aged historical manuscripts
    skip_paper_aging = bool(spec.skip_paper_aging)
    skip_ink_degrade = bool(spec.skip_ink_degrade)
    double_aging_guarded = False
    if source_is_aged and spec.perturbation_stage == "capture":
        if not skip_paper_aging or not skip_ink_degrade:
            double_aging_guarded = True
        skip_paper_aging = True
        skip_ink_degrade = True

    effective_dpi: int | None = None
    jpeg_quality: int | None = None

    if spec.perturbation_stage == "capture":
        paper_tint = tuple(p.get("paper_tint", (1.0, 1.0, 1.0)))
        fill_rgb = (
            _clamp_u8(245.0 * paper_tint[0]),
            _clamp_u8(245.0 * paper_tint[1]),
            _clamp_u8(245.0 * paper_tint[2]),
        )

        if not skip_paper_aging and ("paper_tint" in p or "mottle_strength" in p):
            _apply_paper_tone_and_mottling(
                work,
                rng,
                paper_tint=(float(paper_tint[0]), float(paper_tint[1]), float(paper_tint[2])),
                mottle_strength=float(p.get("mottle_strength", 0.0)),
            )
            applied_ops.append("paper_tone_mottling")

        if not skip_paper_aging and float(p.get("verso_bleed_alpha", 0.0)) > 0.0:
            alpha = float(p["verso_bleed_alpha"])
            _apply_verso_bleed(work, alpha=alpha)
            applied_ops.append("verso_bleed")
            sampled_params["verso_bleed_alpha"] = alpha

        if not skip_ink_degrade and "photocopy_contrast" in p:
            _apply_photocopy_effects(
                work,
                rng,
                contrast=float(p["photocopy_contrast"]),
                threshold=float(p.get("photocopy_threshold", 155.0)),
                speckle_prob=float(p.get("toner_speckle_prob", 0.005)),
                banding_strength=float(p.get("banding_strength", 8.0)),
            )
            applied_ops.append("photocopy_xerox")

        if "fold_strength" in p and float(p["fold_strength"]) > 0.0:
            fold_meta = _apply_fold_crease(
                work,
                rng,
                orientation=str(p.get("fold_orientation", "vertical")),
                strength=float(p["fold_strength"]),
            )
            applied_ops.append("fold_crease")
            sampled_params.update(fold_meta)

        if (
            float(p.get("keystone_strength", 0.0)) > 0.0
            or float(p.get("barrel_k1", 0.0)) != 0.0
        ):
            work, geom_meta = _apply_geometric_warp(
                work,
                rng,
                keystone_strength=float(p.get("keystone_strength", 0.0)),
                barrel_k1=float(p.get("barrel_k1", 0.0)),
                fill=fill_rgb,
            )
            applied_ops.append("geometric_warp")
            sampled_params.update(geom_meta)

        if (
            float(p.get("lighting_gradient", 0.0)) > 0.0
            or float(p.get("vignette_strength", 0.0)) > 0.0
            or float(p.get("dual_cct_shift", 0.0)) != 0.0
        ):
            light_meta = _apply_lighting_and_shadow(
                work,
                rng,
                gradient_strength=float(p.get("lighting_gradient", 0.0)),
                vignette_strength=float(p.get("vignette_strength", 0.0)),
                dual_cct_shift=float(p.get("dual_cct_shift", 0.0)),
            )
            applied_ops.append("lighting_shadow")
            sampled_params.update(light_meta)

        if float(p.get("blur_alpha", 0.0)) > 0.0:
            work = _apply_box_blur(work, alpha=float(p["blur_alpha"]))
            applied_ops.append("optical_blur")

        if float(p.get("grain_sigma", 0.0)) > 0.0:
            _apply_grain(work, rng, sigma=float(p["grain_sigma"]))
            applied_ops.append("sensor_grain")

        if spec.dpi_bucket is not None:
            min_dpi, max_dpi, scale = DPI_SCALE_BUCKETS[spec.dpi_bucket]
            effective_dpi = rng.randint(min_dpi, max_dpi)
            work = _apply_dpi_resample(work, scale)
            applied_ops.append("dpi_resample")
            sampled_params["dpi_scale"] = scale

        if spec.jpeg_band is not None:
            min_q, max_q = JPEG_QUALITY_BANDS[spec.jpeg_band]
            jpeg_quality = rng.randint(min_q, max_q)
            work, codec_mode = _apply_jpeg_artifact(work, jpeg_quality)
            applied_ops.append("jpeg_compression")
            sampled_params["jpeg_codec_mode"] = codec_mode

    else:  # perturbation_stage == "engraving_ink"
        if "morphology_mode" in p:
            mode = str(p["morphology_mode"])
            alpha = float(p.get("morphology_alpha", 0.5))
            work = _apply_stroke_morphology(work, mode=mode, alpha=alpha)
            applied_ops.append(f"stroke_{mode}")
            sampled_params["morphology_mode"] = mode
            sampled_params["morphology_alpha"] = alpha

        if "ink_contrast_scale" in p:
            cscale = float(p["ink_contrast_scale"])
            _apply_ink_contrast_scale(work, contrast_scale=cscale)
            applied_ops.append("ink_contrast_scale")
            sampled_params["ink_contrast_scale"] = cscale

        if "staff_attenuation" in p:
            staff_meta = _apply_ghosted_staff_contrast(
                work,
                staff_row_dark_frac=float(p.get("staff_row_dark_frac", 0.35)),
                staff_attenuation=float(p["staff_attenuation"]),
            )
            applied_ops.append("ghosted_staff_contrast")
            sampled_params.update(staff_meta)

        if "ink_scale_min" in p and "ink_scale_max" in p:
            ns_meta = _apply_ink_nonstationary(
                work,
                rng,
                ink_scale_min=float(p["ink_scale_min"]),
                ink_scale_max=float(p["ink_scale_max"]),
            )
            applied_ops.append("ink_nonstationary")
            sampled_params.update(ns_meta)

    metadata: dict[str, Any] = {
        "preset_name": spec.name,
        "perturbation_stage": spec.perturbation_stage,
        "backend": "builtin_python",
        "seed": int(seed),
        "width": orig_w,
        "height": orig_h,
        "output_width": work.width,
        "output_height": work.height,
        "skip_paper_aging": skip_paper_aging,
        "skip_ink_degrade": skip_ink_degrade,
        "double_aging_guarded": double_aging_guarded,
        "dpi_bucket": spec.dpi_bucket,
        "effective_dpi": effective_dpi,
        "jpeg_band": spec.jpeg_band,
        "jpeg_quality": jpeg_quality,
        "applied_ops": applied_ops,
        "params": sampled_params,
    }
    if external_fallback_reason is not None:
        metadata["external_fallback_reason"] = external_fallback_reason

    if input_kind in ("pil", "pil_from_path") and pil_mod is not None:
        out_img = pil_mod.frombytes("RGB", (work.width, work.height), bytes(work.data))
        return out_img, metadata
    return work, metadata


def score_visual_stress_robustness(
    clean_f1: float,
    stressed_f1: float,
    *,
    perturbation_stage: str,
    preset_name: str,
    max_drop: float | None = None,
) -> VisualStressResult:
    """Evaluate paired clean-vs-stressed F1 drop for capture or engraving/ink perturbations."""
    if perturbation_stage not in PERTURBATION_STAGES:
        raise ValueError(
            f"perturbation_stage must be one of {PERTURBATION_STAGES}, got {perturbation_stage!r}."
        )
    if not (
        math.isfinite(clean_f1)
        and math.isfinite(stressed_f1)
        and 0.0 <= clean_f1 <= 1.0
        and 0.0 <= stressed_f1 <= 1.0
    ):
        raise ValueError("clean_f1 and stressed_f1 must be finite floats in [0.0, 1.0].")

    threshold = (
        float(max_drop)
        if max_drop is not None
        else (
            CAPTURE_STRESS_MAX_DROP
            if perturbation_stage == "capture"
            else ENGRAVING_STRESS_MAX_DROP
        )
    )
    if not (math.isfinite(threshold) and 0.0 <= threshold <= 1.0):
        raise ValueError("max_drop must be a finite float in [0.0, 1.0].")

    delta_f1 = max(0.0, clean_f1 - stressed_f1)
    failures = (
        ()
        if delta_f1 <= threshold + _EPS
        else (
            f"{perturbation_stage}:{preset_name} delta_f1={delta_f1:.4f} > {threshold:.4f}",
        )
    )
    return VisualStressResult(
        preset_name=preset_name,
        perturbation_stage=perturbation_stage,
        clean_f1=clean_f1,
        stressed_f1=stressed_f1,
        delta_f1=delta_f1,
        max_drop=threshold,
        passed=len(failures) == 0,
        gate_failures=failures,
    )


def summarize_visual_stress_by_stage(
    results: Sequence[VisualStressResult],
) -> dict[str, Any]:
    """Aggregate visual stress robustness results separated by capture vs engraving_ink stage."""
    by_stage: dict[str, dict[str, Any]] = {}
    for stage in PERTURBATION_STAGES:
        stage_res = [r for r in results if r.perturbation_stage == stage]
        if not stage_res:
            by_stage[stage] = {
                "count": 0,
                "passed_count": 0,
                "pass_rate": None,
                "mean_delta_f1": None,
                "max_delta_f1": None,
                "worst_preset": None,
            }
        else:
            passed_cnt = sum(1 for r in stage_res if r.passed)
            worst = max(stage_res, key=lambda r: r.delta_f1)
            by_stage[stage] = {
                "count": len(stage_res),
                "passed_count": passed_cnt,
                "pass_rate": round(passed_cnt / len(stage_res), 4),
                "mean_delta_f1": round(sum(r.delta_f1 for r in stage_res) / len(stage_res), 4),
                "max_delta_f1": round(worst.delta_f1, 4),
                "worst_preset": worst.preset_name,
            }
    return {
        "total_count": len(results),
        "all_passed": all(r.passed for r in results),
        "by_stage": by_stage,
    }

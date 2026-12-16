"""End-to-end pilot fixture runner and reference baselines for OMR-NorthStar.

Zero external dependencies (Python 3.10+ standard library only).
Provides:
  - ``load_pilot_manifest(pilot_dir)``: load and resolve pilot manifest + GT XML paths.
  - ``parse_musicxml_summary(xml_path)``: lightweight stdlib MusicXML 3.1/4.0 summary.
  - ``run_oracle_baseline(pilot_dir)``: exact ground-truth identity baseline (NS == 100.0).
  - ``run_degraded_baseline(pilot_dir, seed=42)``: realistic clean-strong, HW-weak
    baseline demonstrating geometric-mean collapse and paired robustness deltas.
"""

from __future__ import annotations

import hashlib
import json
import pathlib
import random
import xml.etree.ElementTree as ET
from typing import Any, Mapping, Sequence

from .scoring import PageMetrics, build_report
from .stress import (
    ImageBuffer,
    apply_visual_stress,
    list_visual_stress_presets,
)

CANARY_STRING = "OMR_NS_V1_CANARY_DO_NOT_TRAIN"

try:
    from .cer import (
        _measure_transcribe_cost as _cer_measure_transcribe_cost,
        parse_musicxml as _cer_parse_musicxml,
        score_musicxml_pair as _cer_score_musicxml_pair,
    )
except ImportError:  # pragma: no cover - cer.py is optional for standalone pilot smoke runs
    _cer_measure_transcribe_cost = None
    _cer_parse_musicxml = None
    _cer_score_musicxml_pair = None


def _local_tag(tag: str) -> str:
    """Strip XML namespace URI if present."""
    return tag.rsplit("}", 1)[-1]


def _find_child(elem: ET.Element, name: str) -> ET.Element | None:
    for child in elem:
        if _local_tag(child.tag) == name:
            return child
    return None


def _iter_children(elem: ET.Element, name: str) -> list[ET.Element]:
    return [child for child in elem if _local_tag(child.tag) == name]


def _child_text(elem: ET.Element, name: str, default: str = "") -> str:
    child = _find_child(elem, name)
    if child is None or child.text is None:
        return default
    return child.text.strip()


def _safe_int(value: str, default: int = 0) -> int:
    try:
        return int(value.strip())
    except (TypeError, ValueError, AttributeError):
        return default


def load_pilot_manifest(pilot_dir: str | pathlib.Path) -> dict[str, Any]:
    """Load ``manifest.json`` from a pilot fixture directory."""
    root = pathlib.Path(pilot_dir)
    manifest_path = root / "manifest.json"
    return json.loads(manifest_path.read_text(encoding="utf-8"))


def resolve_gt_path(
    pilot_dir: str | pathlib.Path,
    manifest: Mapping[str, Any],
    page_id: str,
) -> pathlib.Path:
    """Resolve the ground-truth MusicXML path for ``page_id``."""
    root = pathlib.Path(pilot_dir)
    gt_map = manifest.get("ground_truth_files")
    if isinstance(gt_map, Mapping) and page_id in gt_map:
        return root / str(gt_map[page_id])
    return root / "gt" / f"{page_id}.musicxml"


def parse_musicxml_summary(xml_path: str | pathlib.Path) -> dict[str, Any]:
    """Parse a MusicXML ``<score-partwise>`` file and extract structural counts."""
    path = pathlib.Path(xml_path)
    try:
        xml_text = path.read_text(encoding="utf-8")
        root = ET.fromstring(xml_text)
    except (ET.ParseError, OSError):
        return {
            "parseable": False,
            "n_parts": 0,
            "n_staves": 0,
            "m_gt": 0,
            "n_notes": 0,
            "n_rests": 0,
            "n_dynamics": 0,
            "n_lyrics": 0,
            "transcribe_cost": 0.0,
            "events": [],
        }

    parseable = _local_tag(root.tag) == "score-partwise"
    parts = _iter_children(root, "part")
    n_parts = len(parts)
    n_notes = 0
    n_rests = 0
    n_dynamics = 0
    n_lyrics = 0
    n_staves = 0
    m_gt = 0
    fallback_tc = 0.0
    events: list[tuple[str, str, int, str, str, str]] = []

    for part_idx, part in enumerate(parts):
        part_id = part.attrib.get("id", f"P{part_idx + 1}")
        measures = _iter_children(part, "measure")
        part_staves = 1
        for measure in measures:
            m_num = measure.attrib.get("number", "0")
            for attr in _iter_children(measure, "attributes"):
                staves_txt = _child_text(attr, "staves")
                if staves_txt:
                    part_staves = max(part_staves, max(1, _safe_int(staves_txt, 1)))
            m_dyn = sum(1 for el in measure.iter() if _local_tag(el.tag) == "dynamics")
            n_dynamics += m_dyn
            m_notes = 0
            m_rests = 0
            m_lyrics = 0
            for note in _iter_children(measure, "note"):
                staff_txt = _child_text(note, "staff")
                if staff_txt:
                    part_staves = max(part_staves, max(1, _safe_int(staff_txt, 1)))
                if _find_child(note, "rest") is not None:
                    n_rests += 1
                    m_rests += 1
                    continue
                pitch_el = _find_child(note, "pitch")
                if pitch_el is None:
                    continue
                n_notes += 1
                m_notes += 1
                note_lyrics = len(_iter_children(note, "lyric"))
                n_lyrics += note_lyrics
                m_lyrics += note_lyrics
                step = _child_text(pitch_el, "step", "")
                alter = _child_text(pitch_el, "alter", "0")
                octave = _child_text(pitch_el, "octave", "0")
                dur = _safe_int(_child_text(note, "duration", "0"), 0)
                voice = _child_text(note, "voice", "1")
                note_type = _child_text(note, "type", "")
                events.append((part_id, m_num, dur, f"{step}{alter}:{octave}", voice, note_type))
            m_expr = m_dyn + m_lyrics
            if m_notes > 0 or m_rests > 0 or m_expr > 0:
                fallback_tc += 2.5 * m_notes + 1.0 * m_rests + 0.5 * m_expr
        n_staves += part_staves
        m_gt += len(measures) * part_staves

    transcribe_cost = float(fallback_tc)
    if parseable and _cer_parse_musicxml is not None and _cer_measure_transcribe_cost is not None:
        try:
            cer_score = _cer_parse_musicxml(xml_text)
            n_notes = cer_score.total_notes
            m_gt = cer_score.total_measures
            n_staves = cer_score.num_staves
            transcribe_cost = float(sum(_cer_measure_transcribe_cost(m) for m in cer_score.measures))
        except (ET.ParseError, ValueError):
            pass

    return {
        "parseable": parseable,
        "n_parts": n_parts,
        "n_staves": max(1, n_staves) if parseable else n_staves,
        "m_gt": m_gt,
        "n_notes": n_notes,
        "n_rests": n_rests,
        "n_dynamics": n_dynamics,
        "n_lyrics": n_lyrics,
        "transcribe_cost": transcribe_cost,
        "events": events,
    }


def _extract_engraver(rec: Mapping[str, Any]) -> str | None:
    prov = rec.get("provenance")
    if isinstance(prov, Mapping):
        val = prov.get("engraver_or_publisher")
        if val is not None:
            return str(val)
    return None


def _compare_identity_xml(
    gt_path: pathlib.Path,
    pred_path: pathlib.Path,
    *,
    page_id: str = "pilot-page",
    work_id: str = "pilot-work",
    domain: str = "CDR",
    tier: str = "T1",
) -> tuple[bool, float, float, float, float, float]:
    """Compare two MusicXML files; uses ``cer.score_musicxml_pair`` if available, else stdlib exact-event check."""
    if _cer_score_musicxml_pair is not None:
        pred_xml = pathlib.Path(pred_path).read_text(encoding="utf-8")
        gt_xml = pathlib.Path(gt_path).read_text(encoding="utf-8")
        pm = _cer_score_musicxml_pair(
            pred_xml,
            gt_xml,
            page_id=page_id,
            work_id=work_id,
            domain=domain,
            tier=tier,
        )
        return (
            bool(pm.parseable),
            float(pm.s_note),
            float(pm.s_struct),
            float(pm.s_expr),
            float(pm.s_play),
            float(pm.wfpp),
        )

    gt_info = parse_musicxml_summary(gt_path)
    pred_info = parse_musicxml_summary(pred_path)
    identical = (
        gt_info["parseable"]
        and pred_info["parseable"]
        and gt_info["events"] == pred_info["events"]
        and gt_info["m_gt"] == pred_info["m_gt"]
        and gt_info["n_rests"] == pred_info["n_rests"]
    )
    if identical:
        return (True, 1.0, 1.0, 1.0, 1.0, 0.0)
    return (bool(pred_info["parseable"]), 0.0, 0.0, 0.0, 0.0, gt_info["transcribe_cost"])


def run_oracle_baseline(pilot_dir: str | pathlib.Path) -> dict[str, Any]:
    """Feed exact ground-truth MusicXML as predictions; proves NS == 100.0, CFR_max == 0.0, NTSR == 1.0."""
    manifest = load_pilot_manifest(pilot_dir)
    records = manifest.get("pages", [])
    page_metrics: list[PageMetrics] = []

    for rec in records:
        page_id = str(rec["page_id"])
        work_id = str(rec["work_id"])
        domain = str(rec["domain"])
        tier = str(rec["complexity_tier"])
        gt_path = resolve_gt_path(pilot_dir, manifest, page_id)
        summary = parse_musicxml_summary(gt_path)
        parseable, s_note, s_struct, s_expr, s_play, wfpp = _compare_identity_xml(
            gt_path,
            gt_path,
            page_id=page_id,
            work_id=work_id,
            domain=domain,
            tier=tier,
        )

        is_nc = bool(rec.get("is_negative_control", False))
        page_metrics.append(
            PageMetrics(
                page_id=page_id,
                work_id=str(rec["work_id"]),
                domain=str(rec["domain"]),
                tier=str(rec["complexity_tier"]),
                s_note=s_note,
                s_struct=s_struct,
                s_expr=s_expr,
                s_play=s_play,
                wfpp=wfpp,
                transcribe_cost=summary["transcribe_cost"],
                parseable=parseable,
                n_gt=summary["n_notes"],
                n_pred=0 if is_nc else summary["n_notes"],
                k_dropped_systems=0,
                has_repetition_loop=False,
                bsvr=1.0,
                m_gt=summary["m_gt"],
                m_pred=0 if is_nc else summary["m_gt"],
                paired_anchor_id=rec.get("paired_anchor_id"),
                engraver=_extract_engraver(rec),
                error_buckets={
                    "layout_segmentation_pct": 0.0,
                    "global_context_drift_pct": 0.0,
                    "pitch_accidental_pct": 0.0,
                    "rhythm_meter_pct": 0.0,
                    "polyphony_routing_pct": 0.0,
                    "engraving_expressive_pct": 0.0,
                    "hallucination_truncation_pct": 0.0,
                    "annotation_contamination_pct": 0.0,
                },
                latency_s=0.05,
                is_negative_control=is_nc,
            )
        )

    return build_report(
        page_metrics,
        system_name="pilot-oracle-baseline",
        split=str(manifest.get("split", "dev-v1")),
        benchmark_version=str(manifest.get("benchmark_version", "1.0.0")),
        adversarial={
            "phr": 0.0,
            "ostinato_tsr": 1.0,
            "q4_q1_ratio": 1.0,
            "non_music_fp_count": 0,
            "cross_page_spanner_f1": 1.0,
            "french_score_staff_acc": 1.0,
        },
        telemetry={
            "peak_memory_gb": 0.1,
            "parameter_count": 0,
        },
    )


def run_degraded_baseline(
    pilot_dir: str | pathlib.Path,
    seed: int = 42,
) -> dict[str, Any]:
    """Simulate a realistic clean-strong, HW-weak OMR system on the pilot fixture pack.

    Demonstrates:
      - High CDR accuracy, moderate ALS accuracy, noticeable RWP photo drop (delta_photo < 0),
        and severe HWM degradation + repetition-loop CF (delta_handwriting < 0).
      - Anti-gaming geometric mean collapse in the North Star Score (0 < NS < 70).
    """
    rng = random.Random(seed)
    manifest = load_pilot_manifest(pilot_dir)
    records = manifest.get("pages", [])
    page_metrics: list[PageMetrics] = []

    # Domain baseline accuracy profiles (s_note, s_struct, s_expr, wfpp_frac)
    domain_profiles: dict[str, tuple[float, float, float, float]] = {
        "CDR": (0.96, 0.96, 0.92, 0.05),
        "ALS": (0.88, 0.87, 0.81, 0.16),
        "RWP": (0.78, 0.77, 0.68, 0.30),
        "HWM": (0.48, 0.50, 0.38, 0.68),
    }
    tier_difficulty_pen: dict[str, float] = {
        "T0": 0.00,
        "T1": 0.015,
        "T2": 0.030,
        "T3": 0.045,
        "T4": 0.060,
        "T5": 0.080,
    }

    for rec in records:
        page_id = str(rec["page_id"])
        domain = str(rec["domain"])
        tier = str(rec["complexity_tier"])
        gt_path = resolve_gt_path(pilot_dir, manifest, page_id)
        summary = parse_musicxml_summary(gt_path)
        n_gt = summary["n_notes"]
        m_gt = summary["m_gt"]
        t_cost = summary["transcribe_cost"]

        base_note, base_struct, base_expr, base_wfpp_frac = domain_profiles[domain]
        t_pen = tier_difficulty_pen.get(tier, 0.02)
        jitter = rng.uniform(-0.012, 0.012)

        # Introduce realistic engraver sensitivity on Protocol B (Verovio slightly lower than Dorico)
        engraver = _extract_engraver(rec)
        eng_pen = 0.025 if (domain == "CDR" and engraver and "Verovio" in engraver) else 0.0

        s_note = max(0.05, min(0.99, base_note - t_pen - eng_pen + jitter))
        s_struct = max(0.05, min(0.99, base_struct - t_pen - eng_pen + rng.uniform(-0.01, 0.01)))
        s_expr = max(0.05, min(0.99, base_expr - t_pen - eng_pen + rng.uniform(-0.015, 0.015)))
        s_play = max(0.05, min(0.99, 0.7 * s_note + 0.3 * s_struct))
        wfpp = max(0.0, t_cost * min(1.15, base_wfpp_frac + t_pen + eng_pen + rng.uniform(-0.01, 0.02)))

        n_pred = n_gt
        m_pred = m_gt
        k_dropped = 0
        has_loop = False
        bsvr = max(0.55, min(1.0, s_struct + 0.06))

        is_nc = bool(rec.get("is_negative_control", False))
        # Negative-control blank staff: clean-strong system avoids hallucinating notes on ALS
        if is_nc or (n_gt == 0 and n_pred == 0):
            s_note, s_struct, s_expr, s_play = 1.0, 0.95, 0.94, 1.0
            wfpp = 0.0
            n_pred = 0
            if is_nc:
                m_pred = 0

        # Simulate realistic catastrophic repetition loop on brutal T5 HWM page
        if domain == "HWM" and tier == "T5":
            has_loop = True
            n_pred = max(n_gt + 1, int(round(1.85 * max(n_gt, 1))))
            bsvr = 0.48

        # Realistic per-domain error taxonomy breakdown (sums to 100%)
        if domain == "CDR":
            buckets = {
                "layout_segmentation_pct": 5.0,
                "global_context_drift_pct": 5.0,
                "pitch_accidental_pct": 25.0,
                "rhythm_meter_pct": 20.0,
                "polyphony_routing_pct": 15.0,
                "engraving_expressive_pct": 25.0,
                "hallucination_truncation_pct": 5.0,
                "annotation_contamination_pct": 0.0,
            }
        elif domain == "ALS":
            buckets = {
                "layout_segmentation_pct": 12.0,
                "global_context_drift_pct": 10.0,
                "pitch_accidental_pct": 28.0,
                "rhythm_meter_pct": 18.0,
                "polyphony_routing_pct": 12.0,
                "engraving_expressive_pct": 14.0,
                "hallucination_truncation_pct": 4.0,
                "annotation_contamination_pct": 2.0,
            }
        elif domain == "RWP":
            buckets = {
                "layout_segmentation_pct": 24.0,
                "global_context_drift_pct": 14.0,
                "pitch_accidental_pct": 24.0,
                "rhythm_meter_pct": 14.0,
                "polyphony_routing_pct": 8.0,
                "engraving_expressive_pct": 8.0,
                "hallucination_truncation_pct": 5.0,
                "annotation_contamination_pct": 3.0,
            }
        else:  # HWM
            buckets = {
                "layout_segmentation_pct": 16.0,
                "global_context_drift_pct": 14.0,
                "pitch_accidental_pct": 32.0,
                "rhythm_meter_pct": 12.0,
                "polyphony_routing_pct": 6.0,
                "engraving_expressive_pct": 4.0,
                "hallucination_truncation_pct": 12.0,
                "annotation_contamination_pct": 4.0,
            }

        page_metrics.append(
            PageMetrics(
                page_id=page_id,
                work_id=str(rec["work_id"]),
                domain=domain,
                tier=tier,
                s_note=s_note,
                s_struct=s_struct,
                s_expr=s_expr,
                s_play=s_play,
                wfpp=wfpp,
                transcribe_cost=t_cost,
                parseable=True,
                n_gt=n_gt,
                n_pred=n_pred,
                k_dropped_systems=k_dropped,
                has_repetition_loop=has_loop,
                bsvr=bsvr,
                m_gt=m_gt,
                m_pred=m_pred,
                paired_anchor_id=rec.get("paired_anchor_id"),
                engraver=engraver,
                error_buckets=buckets,
                latency_s=round(rng.uniform(0.85, 2.40), 3),
                is_negative_control=is_nc,
            )
        )

    return build_report(
        page_metrics,
        system_name="pilot-degraded-baseline",
        split=str(manifest.get("split", "dev-v1")),
        benchmark_version=str(manifest.get("benchmark_version", "1.0.0")),
        adversarial={
            "phr": 0.35,
            "ostinato_tsr": 0.40,
            "q4_q1_ratio": 0.62,
            "non_music_fp_count": 0,
            "cross_page_spanner_f1": 0.72,
            "french_score_staff_acc": 0.78,
        },
        telemetry={
            "peak_memory_gb": 4.2,
            "parameter_count": 85_000_000,
        },
    )


def _make_synthetic_staff_canvas(width: int = 64, height: int = 48) -> ImageBuffer:
    """Create a deterministic clean synthetic 5-line staff + notehead test canvas."""
    buf = ImageBuffer(width, height)
    # Draw 5 horizontal staff lines
    for staff_y in (12, 17, 22, 27, 32):
        for x in range(4, width - 4):
            buf.set_pixel(x, staff_y, (20, 20, 20))
    # Draw 3 noteheads + vertical stems
    for cx, cy in ((16, 22), (32, 17), (48, 27)):
        for dy in range(-2, 3):
            for dx in range(-2, 3):
                if dx * dx + dy * dy <= 5:
                    buf.set_pixel(cx + dx, cy + dy, (15, 15, 15))
        for sy in range(max(2, cy - 12), cy + 1):
            buf.set_pixel(cx + 2, sy, (15, 15, 15))
    return buf


def run_visual_stress_pilot_probe(
    pilot_dir: str | pathlib.Path,
    *,
    presets: Sequence[str] | None = None,
    seed: int = 42,
    external_cli: str | pathlib.Path | None = None,
) -> dict[str, Any]:
    """Run deterministic capture-stage and engraving/ink-stage visual stress probes on the pilot pack.

    Automatically enables the double-aging guard (``source_is_aged=True``) for already-aged
    archival/handwritten domains (``ALS``, ``HWM``) so capture perturbations never double-age
    historical manuscripts.
    """
    manifest = load_pilot_manifest(pilot_dir)
    records = manifest.get("pages", [])
    chosen_presets = (
        tuple(presets)
        if presets is not None
        else (
            "sheet_music_handheld",
            "camera_only",
            "low_dpi_pocket",
            "hairline_faint_ink",
            "ghosted_staff_contrast",
        )
    )
    canvas = _make_synthetic_staff_canvas()
    entries: list[dict[str, Any]] = []
    stage_counts: dict[str, int] = {"capture": 0, "engraving_ink": 0}
    double_aging_guarded_count = 0

    for idx, rec in enumerate(records):
        page_id = str(rec["page_id"])
        domain = str(rec["domain"])
        source_is_aged = domain in {"ALS", "HWM"}
        for p_idx, preset_name in enumerate(chosen_presets):
            item_seed = seed + idx * 101 + p_idx * 17
            out_buf, meta = apply_visual_stress(
                canvas,
                preset_name,
                seed=item_seed,
                external_cli=external_cli,
                source_is_aged=source_is_aged,
            )
            stage = str(meta["perturbation_stage"])
            stage_counts[stage] = stage_counts.get(stage, 0) + 1
            if meta.get("double_aging_guarded"):
                double_aging_guarded_count += 1
            digest = hashlib.sha256(bytes(out_buf.data)).hexdigest()[:16]
            entries.append(
                {
                    "page_id": page_id,
                    "domain": domain,
                    "source_is_aged": source_is_aged,
                    "preset_name": meta["preset_name"],
                    "perturbation_stage": stage,
                    "backend": meta["backend"],
                    "double_aging_guarded": bool(meta["double_aging_guarded"]),
                    "dpi_bucket": meta["dpi_bucket"],
                    "jpeg_quality": meta["jpeg_quality"],
                    "applied_ops": list(meta["applied_ops"]),
                    "mean_luminance": round(out_buf.mean_luminance(), 3),
                    "sha256_prefix": digest,
                }
            )

    return {
        "split": str(manifest.get("split", "dev-v1")),
        "seed": int(seed),
        "presets": list(chosen_presets),
        "available_presets": list(list_visual_stress_presets()),
        "total_probes": len(entries),
        "stage_counts": stage_counts,
        "double_aging_guarded_count": double_aging_guarded_count,
        "entries": entries,
    }

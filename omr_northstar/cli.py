"""Command-line interface for OMR-NorthStar (OMR-NS)."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
import pathlib
import sys
from typing import Any, Mapping, Sequence
import xml.etree.ElementTree as ET

from . import __version__
from .cer import (
    _collect_score_metadata_buckets,
    _count_gt_text_direction_counts,
    _measure_transcribe_cost,
    _prune_empty_gt_parts,
    parse_musicxml,
    read_musicxml_text,
    score_musicxml_pair,
)
from .compare import compare_reports, format_comparison
from .decontam import (
    DEFAULT_SCRUB_SALT,
    build_scrubbing_index,
    check_corpus_overlap,
)
from .scoring import (
    DOMAINS,
    ERROR_BUCKET_KEYS,
    PageMetrics,
    build_report,
    compute_page_quality,
    is_negative_control_page,
)
from .validate import (
    PERMISSIVE_LICENSES,
    REQUIRED_PAGE_FIELDS,
    VALID_VISUAL_TIERS,
    _is_valid_split,
    validate_disjoint_splits,
    validate_manifest,
    validate_page_records,
    validate_report,
)

# Backward-compatible aliases
REQUIRED_MANIFEST_FIELDS = REQUIRED_PAGE_FIELDS
VALID_SPLITS = {"dev-v1", "test-v1", "fresh"}
VALID_LICENSES = set(PERMISSIVE_LICENSES) | {"Public-Domain"}


def validate_manifest_records(records: Sequence[dict[str, Any]]) -> list[str]:
    """Validate a list of page metadata records against OMR-NS schema rules."""
    return validate_page_records(records, allow_legacy_pd=True)


def format_scorecard(report: dict[str, Any]) -> str:
    """Render a clean human-readable 4-layer leaderboard scorecard."""
    l1 = report["layer1_headline"]
    l2 = report["layer2_matrix_and_deltas"]
    l4 = report["layer4_forensic_pack"]

    lines = [
        f"=== OMR-NorthStar ({report['benchmark_version']} / {report['split']}) ===",
        f"System: {report['system_name']}",
        "",
        "--- Layer 1: Headline North Star Score ---",
        f"NS Score        : {l1['ns_score']:.2f} / 100.00",
        f"M_geom          : {l1['m_geom']:.2f}",
        f"Worst Stratum Q : {l1['worst_stratum_q']:.2f}",
        f"CFR_max         : {l1['cfr_max'] * 100:.2f}%",
    ]
    if l1.get("tier_weighted_ns") is not None:
        lines.append(f"Tier-Weighted NS: {l1['tier_weighted_ns']:.2f} / 100.00")
    if l1.get("ns_ci95") is not None:
        lo, hi = l1["ns_ci95"]
        lines.append(f"NS 95% CI       : [{lo:.2f}, {hi:.2f}]")

    lines.extend(["", "Domain Strata (Q / CFR):"])
    for d in DOMAINS:
        q = l1["stratum_scores"][d]
        cfr = l1["stratum_cfr"][d] * 100.0
        lines.append(f"  {d:4s} : Q={q:6.2f} | CFR={cfr:5.2f}%")

    ax = l1["axes_macro"]
    hu = l1["human_utility"]
    lines.extend(
        [
            "",
            f"Axes Macro      : S_note={ax['s_note']:.4f} | S_struct={ax['s_struct']:.4f} "
            f"| S_expr={ax['s_expr']:.4f} | S_play={ax['s_play']:.4f}",
        ]
    )
    tt = report.get("text_telemetry") or {}
    text_parts: list[str] = []
    for label, tt_key, ax_key in (
        ("lyric", "lyric_f1", "text_lyric_f1"),
        ("words", "words_f1", "text_words_f1"),
        ("tempo", "tempo_f1", "text_tempo_f1"),
        ("reh", "rehearsal_f1", "text_rehearsal_f1"),
        ("harm_bar", "harm_bar_f1", "harm_bar_f1"),
        ("fb", "figured_bass_f1", "figured_bass_f1"),
        ("meta", "meta_f1", "meta_f1"),
    ):
        val = tt.get(tt_key)
        if val is None:
            val = ax.get(ax_key)
        if val is not None:
            text_parts.append(f"{label}={float(val):.4f}")
    if text_parts:
        lines.append(f"Text: {' | '.join(text_parts)}")
    ht = report.get("harmony_telemetry") or {}
    if ht.get("harm_f1") is not None or (ht.get("harm_pages_gt") or 0) > 0:
        def _fmt_h(v: Any) -> str:
            return f"{float(v):.4f}" if v is not None else "N/A"
        lines.append(
            f"Harmony Align   : harm_f1={_fmt_h(ht.get('harm_f1'))} "
            f"| harm_bar_f1={_fmt_h(ht.get('harm_bar_f1'))} "
            f"| harm_bag_f1={_fmt_h(ht.get('harm_bag_f1'))} "
            f"| gt_pages={int(ht.get('harm_pages_gt') or 0)}"
        )
    lines.extend(
        [
            f"Human Utility   : median_wFPP={hu['median_wfpp']:.2f} | P90={hu['p90_wfpp']:.2f} "
            f"| P99={hu['p99_wfpp']:.2f} | mean_NTSR={hu['mean_ntsr']:.3f} | NUPR={hu['nupr']*100:.1f}%",
            "",
            "--- Layer 2: Paired Robustness Deltas ---",
        ]
    )
    pd = l2["paired_deltas"]
    for key in ("delta_engraver", "delta_photo", "delta_handwriting"):
        val = pd.get(key)
        sval = f"{val:+.2f}" if val is not None else "N/A"
        lines.append(f"  {key:18s}: {sval}")
    if pd.get("delta_hwm_photo") is not None:
        lines.append(f"  {'delta_hwm_photo':18s}: {pd['delta_hwm_photo']:+.2f}")

    lines.append("")
    lines.append("--- Layer 4: Worst Pages (Top 5) ---")
    for wp in l4["worst_pages"][:5]:
        cf_tag = " [CF]" if wp["catastrophic_failure"] else ""
        lines.append(
            f"  {wp['page_id']} ({wp['domain']}): Q={wp['q_score']:.2f}, wFPP={wp['wfpp']:.2f}{cf_tag}"
        )
    return "\n".join(lines)


def _write_json_atomic(out_path: pathlib.Path, data: Any) -> None:
    """Write JSON atomically via a sibling .tmp file and os.replace."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(out_path.name + ".tmp")
    tmp_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_path, out_path)


def _cmd_score(args: argparse.Namespace) -> int:
    src = pathlib.Path(args.results_json)
    payload = json.loads(src.read_text(encoding="utf-8-sig"))
    if isinstance(payload, list):
        raw_pages = payload
        system_name = args.system_name or src.stem
        split = args.split if args.split is not None else "dev-v1"
        adversarial = None
        telemetry = None
    elif isinstance(payload, dict) and "pages" in payload:
        raw_pages = payload["pages"]
        system_name = args.system_name or str(payload.get("system_name", src.stem))
        split = (
            args.split
            if args.split is not None
            else str(payload.get("split", "dev-v1"))
        )
        adversarial = payload.get("adversarial_scorecard")
        telemetry = payload.get("efficiency_telemetry")
    else:
        print(
            "Error: input JSON must be a list of page objects or an object with a 'pages' key.",
            file=sys.stderr,
        )
        return 1

    if not _is_valid_split(split):
        print(
            f"Error: invalid split {split!r}. Expected 'dev-v1', 'test-v1', 'fresh', or 'fresh-YYYY'.",
            file=sys.stderr,
        )
        return 1

    pages = [PageMetrics.from_dict(item) for item in raw_pages]
    strict_missing_tiers = split.startswith("test") and not getattr(
        args, "allow_missing_tiers", False
    )
    report = build_report(
        pages,
        system_name=system_name,
        split=split,
        adversarial=adversarial,
        telemetry=telemetry,
        strict_missing_tiers=strict_missing_tiers,
    )
    if args.include_per_page:
        per_page = []
        for p in pages:
            if is_negative_control_page(p):
                continue
            r = compute_page_quality(p)
            per_page.append(
                {
                    "page_id": p.page_id,
                    "work_id": p.work_id,
                    "domain": p.domain,
                    "tier": p.tier,
                    "q_score": round(r.q_score, 4),
                    "wfpp": round(r.effective_wfpp, 4),
                    "ntsr": round(r.ntsr, 4),
                    "catastrophic_failure": r.catastrophic_failure,
                }
            )
        report["layer4_forensic_pack"]["per_page_scores"] = per_page

    print(format_scorecard(report))

    if args.json_out:
        _write_json_atomic(pathlib.Path(args.json_out), report)
    return 0


def _resolve_manifest_gt_path(
    manifest_dir: pathlib.Path,
    manifest: Mapping[str, Any],
    rec: Mapping[str, Any],
    page_id: str,
) -> pathlib.Path:
    raw_gt = rec.get("gt_musicxml")
    if isinstance(raw_gt, str) and raw_gt.strip():
        gt_p = pathlib.Path(raw_gt)
        return gt_p if gt_p.is_absolute() else (manifest_dir / gt_p)
    gt_map = manifest.get("ground_truth_files")
    if isinstance(gt_map, Mapping) and page_id in gt_map:
        gt_p = pathlib.Path(str(gt_map[page_id]))
        return gt_p if gt_p.is_absolute() else (manifest_dir / gt_p)
    return manifest_dir / "gt" / f"{page_id}.musicxml"


def _find_prediction_file(
    pred_dir: pathlib.Path,
    page_id: str,
) -> tuple[str, pathlib.Path] | None:
    """Locate a prediction artifact for page_id in priority order."""
    candidates = (
        ("xml", pred_dir / f"{page_id}.musicxml"),
        ("xml", pred_dir / f"{page_id}.xml"),
        ("xml", pred_dir / f"{page_id}.mxl"),
        ("empty_json", pred_dir / f"{page_id}.empty.json"),
        ("abstain", pred_dir / f"{page_id}.abstain"),
    )
    for kind, path in candidates:
        if path.is_file():
            return (kind, path)
    return None


def _gt_zero_subtype_metrics(gt_score: Any) -> dict[str, Any]:
    """Compute zero-credit subtype metrics from GT presence for empty/unparseable pages."""
    g_titles, g_authors, g_rights, g_part_names = _collect_score_metadata_buckets(gt_score)
    gt_n_meta = len(g_titles) + len(g_authors) + len(g_rights) + len(g_part_names)
    gt_tc = float(sum(_measure_transcribe_cost(m) for m in gt_score.measures) + 0.5 * gt_n_meta)
    gt_has_tuplets = any(n.tuplet is not None for m in gt_score.measures for n in m.notes)
    gt_n_harm, gt_n_words, gt_n_tempo, gt_n_rehearsal = _count_gt_text_direction_counts(
        gt_score.measures
    )
    gt_n_lyrics = sum(len(n.lyrics) for m in gt_score.measures for n in m.notes)
    gt_n_text = gt_n_lyrics + gt_n_harm + gt_n_words + gt_n_tempo + gt_n_rehearsal + gt_n_meta
    gt_has_fb = any(bool(m.figured_bass) for m in gt_score.measures)
    gt_has_pedal = any(bool(m.pedals) for m in gt_score.measures)
    gt_has_volta = any(m.volta is not None for m in gt_score.measures)
    return {
        "gt_tc": gt_tc,
        "n_gt_text": gt_n_text,
        "tuplet_f1": 0.0 if gt_has_tuplets else None,
        "harm_f1": 0.0 if gt_n_harm > 0 else None,
        "harm_bar_f1": 0.0 if gt_n_harm > 0 else None,
        "harm_bag_f1": 0.0 if gt_n_harm > 0 else None,
        "n_gt_harm": gt_n_harm,
        "text_lyric_f1": 0.0 if gt_n_lyrics > 0 else None,
        "text_words_f1": 0.0 if gt_n_words > 0 else None,
        "text_tempo_f1": 0.0 if gt_n_tempo > 0 else None,
        "text_rehearsal_f1": 0.0 if gt_n_rehearsal > 0 else None,
        "figured_bass_f1": 0.0 if gt_has_fb else None,
        "pedal_f1": 0.0 if gt_has_pedal else None,
        "volta_f1": 0.0 if gt_has_volta else None,
        "part_name_f1": 0.0 if g_part_names else None,
        "meta_title_f1": 0.0 if g_titles else None,
        "meta_author_f1": 0.0 if g_authors else None,
        "meta_copyright_f1": 0.0 if g_rights else None,
        "meta_f1": 0.0 if gt_n_meta > 0 else None,
    }


def _make_unparseable_page(
    *,
    page_id: str,
    work_id: str,
    domain: str,
    tier: str,
    gt_tc: float,
    n_gt: int,
    m_gt: int,
    paired_anchor_id: str | None,
    engraver: str | None,
    source_type: str | None,
    visual_severity: str | None,
    is_negative_control: bool,
    engraving_variance: Mapping[str, Any] | None = None,
    dpi_bucket: str | None = None,
    n_gt_text: int | None = None,
    tuplet_f1: float | None = None,
    harm_f1: float | None = None,
    harm_bar_f1: float | None = None,
    harm_bag_f1: float | None = None,
    n_gt_harm: int | None = None,
    text_lyric_f1: float | None = None,
    text_words_f1: float | None = None,
    text_tempo_f1: float | None = None,
    text_rehearsal_f1: float | None = None,
    figured_bass_f1: float | None = None,
    pedal_f1: float | None = None,
    volta_f1: float | None = None,
    part_name_f1: float | None = None,
    meta_title_f1: float | None = None,
    meta_author_f1: float | None = None,
    meta_copyright_f1: float | None = None,
    meta_f1: float | None = None,
) -> PageMetrics:
    unparseable_buckets = {
        k: (100.0 if k == "hallucination_truncation_pct" else 0.0)
        for k in ERROR_BUCKET_KEYS
    }
    return PageMetrics(
        page_id=page_id,
        work_id=work_id,
        domain=domain,
        tier=tier,
        s_note=0.0,
        s_struct=0.0,
        s_expr=0.0,
        s_play=0.0,
        wfpp=max(1.2 * gt_tc, 1.5 if gt_tc == 0.0 else 0.0),
        transcribe_cost=gt_tc,
        parseable=False,
        n_gt=n_gt,
        n_pred=0,
        k_dropped_systems=0,
        has_repetition_loop=False,
        bsvr=0.0,
        m_gt=m_gt,
        m_pred=0,
        paired_anchor_id=paired_anchor_id,
        engraver=engraver,
        error_buckets=unparseable_buckets,
        s_expr_music=0.0,
        s_expr_text=0.0 if (n_gt_text is not None and n_gt_text > 0) else 1.0,
        n_gt_text=n_gt_text,
        source_type=source_type,
        visual_severity=visual_severity,
        is_negative_control=is_negative_control,
        engraving_variance=dict(engraving_variance) if isinstance(engraving_variance, Mapping) else None,
        dpi_bucket=dpi_bucket,
        tuplet_f1=tuplet_f1,
        harm_f1=harm_f1,
        harm_bar_f1=harm_bar_f1,
        harm_bag_f1=harm_bag_f1,
        n_gt_harm=n_gt_harm,
        text_lyric_f1=text_lyric_f1,
        text_words_f1=text_words_f1,
        text_tempo_f1=text_tempo_f1,
        text_rehearsal_f1=text_rehearsal_f1,
        figured_bass_f1=figured_bass_f1,
        pedal_f1=pedal_f1,
        volta_f1=volta_f1,
        part_name_f1=part_name_f1,
        meta_title_f1=meta_title_f1,
        meta_author_f1=meta_author_f1,
        meta_copyright_f1=meta_copyright_f1,
        meta_f1=meta_f1,
    )


def _eval_single_page_task(
    task: tuple[
        str,
        str,
        str,
        str,
        bool,
        str | None,
        str | None,
        str | None,
        str | None,
        dict[str, Any] | None,
        str | None,
        pathlib.Path,
        pathlib.Path,
    ],
) -> PageMetrics:
    """Top-level picklable worker for evaluating a single manifest page (Windows spawn-safe)."""
    (
        page_id,
        work_id,
        domain,
        tier,
        is_nc,
        paired_anchor_id,
        engraver,
        source_type,
        visual_severity,
        engraving_variance,
        dpi_bucket,
        gt_path,
        pred_dir,
    ) = task

    gt_xml = read_musicxml_text(gt_path)
    raw_gt = parse_musicxml(gt_xml)
    effective_nc = is_nc or (raw_gt.total_notes == 0 and raw_gt.total_measures == 0)

    found = _find_prediction_file(pred_dir, page_id)
    if found is None:
        gt_score = _prune_empty_gt_parts(raw_gt)
        gt_defaults = _gt_zero_subtype_metrics(gt_score)
        return _make_unparseable_page(
            page_id=page_id,
            work_id=work_id,
            domain=domain,
            tier=tier,
            gt_tc=gt_defaults["gt_tc"],
            n_gt=gt_score.total_notes,
            m_gt=gt_score.total_measures,
            paired_anchor_id=paired_anchor_id,
            engraver=engraver,
            source_type=source_type,
            visual_severity=visual_severity,
            is_negative_control=effective_nc,
            engraving_variance=engraving_variance,
            dpi_bucket=dpi_bucket,
            n_gt_text=gt_defaults["n_gt_text"],
            tuplet_f1=gt_defaults["tuplet_f1"],
            harm_f1=gt_defaults["harm_f1"],
            harm_bar_f1=gt_defaults["harm_bar_f1"],
            harm_bag_f1=gt_defaults["harm_bag_f1"],
            n_gt_harm=gt_defaults["n_gt_harm"],
            text_lyric_f1=gt_defaults["text_lyric_f1"],
            text_words_f1=gt_defaults["text_words_f1"],
            text_tempo_f1=gt_defaults["text_tempo_f1"],
            text_rehearsal_f1=gt_defaults["text_rehearsal_f1"],
            figured_bass_f1=gt_defaults["figured_bass_f1"],
            pedal_f1=gt_defaults["pedal_f1"],
            volta_f1=gt_defaults["volta_f1"],
            part_name_f1=gt_defaults["part_name_f1"],
            meta_title_f1=gt_defaults["meta_title_f1"],
            meta_author_f1=gt_defaults["meta_author_f1"],
            meta_copyright_f1=gt_defaults["meta_copyright_f1"],
            meta_f1=gt_defaults["meta_f1"],
        )

    pred_kind, pred_path = found
    try:
        if pred_kind in ("empty_json", "abstain"):
            gt_score = _prune_empty_gt_parts(raw_gt)
            gt_defaults = _gt_zero_subtype_metrics(gt_score)
            gt_tc = gt_defaults["gt_tc"]
            if pred_kind == "empty_json":
                sentinel = json.loads(pred_path.read_text(encoding="utf-8-sig"))
                if not isinstance(sentinel, Mapping) or sentinel.get("has_music") is not False:
                    raise ValueError(f"Invalid .empty.json sentinel: {pred_path}")
            if effective_nc:
                return PageMetrics(
                    page_id=page_id,
                    work_id=work_id,
                    domain=domain,
                    tier=tier,
                    s_note=1.0,
                    s_struct=1.0,
                    s_expr=1.0,
                    s_play=1.0,
                    wfpp=0.0,
                    transcribe_cost=0.0,
                    parseable=True,
                    n_gt=gt_score.total_notes,
                    n_pred=0,
                    k_dropped_systems=0,
                    has_repetition_loop=False,
                    bsvr=1.0,
                    m_gt=gt_score.total_measures,
                    m_pred=0,
                    paired_anchor_id=paired_anchor_id,
                    engraver=engraver,
                    source_type=source_type,
                    visual_severity=visual_severity,
                    is_negative_control=True,
                    engraving_variance=engraving_variance,
                    dpi_bucket=dpi_bucket,
                    n_gt_text=gt_defaults["n_gt_text"],
                    n_gt_harm=gt_defaults["n_gt_harm"],
                )
            return PageMetrics(
                page_id=page_id,
                work_id=work_id,
                domain=domain,
                tier=tier,
                s_note=0.0,
                s_struct=0.0,
                s_expr=0.0,
                s_play=0.0,
                wfpp=gt_tc,
                transcribe_cost=gt_tc,
                parseable=True,
                n_gt=gt_score.total_notes,
                n_pred=0,
                k_dropped_systems=0,
                has_repetition_loop=False,
                bsvr=0.0,
                m_gt=gt_score.total_measures,
                m_pred=0,
                paired_anchor_id=paired_anchor_id,
                engraver=engraver,
                s_expr_music=0.0,
                s_expr_text=0.0 if gt_defaults["n_gt_text"] > 0 else 1.0,
                source_type=source_type,
                visual_severity=visual_severity,
                is_negative_control=False,
                engraving_variance=engraving_variance,
                dpi_bucket=dpi_bucket,
                n_gt_text=gt_defaults["n_gt_text"],
                tuplet_f1=gt_defaults["tuplet_f1"],
                harm_f1=gt_defaults["harm_f1"],
                harm_bar_f1=gt_defaults["harm_bar_f1"],
                harm_bag_f1=gt_defaults["harm_bag_f1"],
                n_gt_harm=gt_defaults["n_gt_harm"],
                text_lyric_f1=gt_defaults["text_lyric_f1"],
                text_words_f1=gt_defaults["text_words_f1"],
                text_tempo_f1=gt_defaults["text_tempo_f1"],
                text_rehearsal_f1=gt_defaults["text_rehearsal_f1"],
                figured_bass_f1=gt_defaults["figured_bass_f1"],
                pedal_f1=gt_defaults["pedal_f1"],
                volta_f1=gt_defaults["volta_f1"],
                part_name_f1=gt_defaults["part_name_f1"],
                meta_title_f1=gt_defaults["meta_title_f1"],
                meta_author_f1=gt_defaults["meta_author_f1"],
                meta_copyright_f1=gt_defaults["meta_copyright_f1"],
                meta_f1=gt_defaults["meta_f1"],
            )
        pred_xml = read_musicxml_text(pred_path)
        return score_musicxml_pair(
            pred_xml,
            gt_xml,
            page_id=page_id,
            work_id=work_id,
            domain=domain,
            tier=tier,
            paired_anchor_id=paired_anchor_id,
            engraver=engraver,
            source_type=source_type,
            visual_severity=visual_severity,
            is_negative_control=effective_nc,
            gt_score=raw_gt,
            engraving_variance=engraving_variance,
            dpi_bucket=dpi_bucket,
        )
    except Exception:
        gt_score = _prune_empty_gt_parts(raw_gt)
        gt_defaults = _gt_zero_subtype_metrics(gt_score)
        return _make_unparseable_page(
            page_id=page_id,
            work_id=work_id,
            domain=domain,
            tier=tier,
            gt_tc=gt_defaults["gt_tc"],
            n_gt=gt_score.total_notes,
            m_gt=gt_score.total_measures,
            paired_anchor_id=paired_anchor_id,
            engraver=engraver,
            source_type=source_type,
            visual_severity=visual_severity,
            is_negative_control=effective_nc,
            engraving_variance=engraving_variance,
            dpi_bucket=dpi_bucket,
            n_gt_text=gt_defaults["n_gt_text"],
            tuplet_f1=gt_defaults["tuplet_f1"],
            harm_f1=gt_defaults["harm_f1"],
            harm_bar_f1=gt_defaults["harm_bar_f1"],
            harm_bag_f1=gt_defaults["harm_bag_f1"],
            n_gt_harm=gt_defaults["n_gt_harm"],
            text_lyric_f1=gt_defaults["text_lyric_f1"],
            text_words_f1=gt_defaults["text_words_f1"],
            text_tempo_f1=gt_defaults["text_tempo_f1"],
            text_rehearsal_f1=gt_defaults["text_rehearsal_f1"],
            figured_bass_f1=gt_defaults["figured_bass_f1"],
            pedal_f1=gt_defaults["pedal_f1"],
            volta_f1=gt_defaults["volta_f1"],
            part_name_f1=gt_defaults["part_name_f1"],
            meta_title_f1=gt_defaults["meta_title_f1"],
            meta_author_f1=gt_defaults["meta_author_f1"],
            meta_copyright_f1=gt_defaults["meta_copyright_f1"],
            meta_f1=gt_defaults["meta_f1"],
        )


def _cmd_eval_dir(args: argparse.Namespace) -> int:
    manifest_path = pathlib.Path(args.manifest).resolve()
    pred_dir = pathlib.Path(args.pred_dir)
    if not manifest_path.is_file():
        print(f"Error: manifest file not found: {manifest_path}", file=sys.stderr)
        return 1
    if not pred_dir.is_dir():
        print(f"Error: prediction directory not found: {pred_dir}", file=sys.stderr)
        return 1

    manifest_bytes = manifest_path.read_bytes()
    manifest_sha256 = hashlib.sha256(manifest_bytes).hexdigest()
    manifest = json.loads(manifest_bytes.decode("utf-8-sig"))
    if not isinstance(manifest, Mapping) or "pages" not in manifest:
        print("Error: manifest JSON must be an object containing a 'pages' list.", file=sys.stderr)
        return 1

    split = args.split if args.split is not None else str(manifest.get("split", "dev-v1"))
    if not _is_valid_split(split):
        print(
            f"Error: invalid split {split!r}. Expected 'dev-v1', 'test-v1', 'fresh', or 'fresh-YYYY'.",
            file=sys.stderr,
        )
        return 1

    system_name = args.system_name or pred_dir.name
    benchmark_version = str(manifest.get("benchmark_version", "1.0.0"))
    manifest_dir = manifest_path.parent
    records = manifest.get("pages", [])

    tasks = []
    for rec in records:
        page_id = str(rec["page_id"])
        work_id = str(rec.get("work_id", page_id))
        domain = str(rec["domain"])
        tier = str(rec.get("complexity_tier", rec.get("tier", "T1")))
        is_nc = bool(rec.get("is_negative_control", False))
        paired_anchor_id = rec.get("paired_anchor_id")
        prov_meta = rec.get("provenance")
        engraver = (
            prov_meta.get("engraver_or_publisher")
            if isinstance(prov_meta, Mapping)
            else rec.get("engraver")
        )
        source_type = (
            str(prov_meta["source_type"])
            if isinstance(prov_meta, Mapping) and prov_meta.get("source_type") is not None
            else None
        )
        visual_severity = (
            str(rec["visual_severity"])
            if rec.get("visual_severity") is not None
            else None
        )
        engraving_variance = (
            dict(rec["engraving_variance"])
            if isinstance(rec.get("engraving_variance"), Mapping)
            else None
        )
        dpi_bucket = (
            str(rec["dpi_bucket"])
            if rec.get("dpi_bucket") is not None
            else None
        )
        gt_path = _resolve_manifest_gt_path(manifest_dir, manifest, rec, page_id)
        tasks.append(
            (
                page_id,
                work_id,
                domain,
                tier,
                is_nc,
                paired_anchor_id,
                engraver,
                source_type,
                visual_severity,
                engraving_variance,
                dpi_bucket,
                gt_path,
                pred_dir,
            )
        )

    req_workers = getattr(args, "workers", 0)
    if req_workers < 0:
        print(f"Error: --workers must be >= 0, got {req_workers}", file=sys.stderr)
        return 1
    if req_workers == 0:
        n_workers = 1 if len(tasks) < 32 else min(os.cpu_count() or 1, 8)
    else:
        n_workers = min(req_workers, max(1, len(tasks)))

    if n_workers <= 1 or len(tasks) <= 1:
        page_metrics: list[PageMetrics] = [_eval_single_page_task(t) for t in tasks]
    else:
        chunksize = max(1, len(tasks) // (n_workers * 4))
        with ProcessPoolExecutor(max_workers=n_workers) as pool:
            page_metrics = list(pool.map(_eval_single_page_task, tasks, chunksize=chunksize))

    strict_missing_tiers = split.startswith("test") and not args.allow_missing_tiers
    report = build_report(
        page_metrics,
        system_name=system_name,
        split=split,
        benchmark_version=benchmark_version,
        n_boot=args.n_boot,
        bootstrap_seed=args.seed,
        strict_missing_tiers=strict_missing_tiers,
        allow_empty_nc=args.allow_empty_nc,
        provenance={
            "manifest_sha256": manifest_sha256,
            "scorer_version": __version__,
            "seed": args.seed,
        },
    )
    per_page = []
    for p in page_metrics:
        if is_negative_control_page(p):
            continue
        r = compute_page_quality(p)
        per_page.append(
            {
                "page_id": p.page_id,
                "work_id": p.work_id,
                "domain": p.domain,
                "tier": p.tier,
                "q_score": round(r.q_score, 4),
                "wfpp": round(r.effective_wfpp, 4),
                "ntsr": round(r.ntsr, 4),
                "catastrophic_failure": r.catastrophic_failure,
            }
        )
    report["layer4_forensic_pack"]["per_page_scores"] = per_page

    print(format_scorecard(report))

    if args.out:
        _write_json_atomic(pathlib.Path(args.out), report)
    return 0


def _collect_xml_dir(directory: pathlib.Path) -> dict[str, str]:
    xml_map: dict[str, str] = {}
    for p in sorted(directory.iterdir()):
        if not p.is_file():
            continue
        low = p.name.lower()
        if low.endswith((".musicxml", ".xml", ".mxl")):
            key = p.stem if p.stem not in xml_map else p.name
            if key in xml_map:
                idx = 2
                while f"{p.name}#{idx}" in xml_map:
                    idx += 1
                key = f"{p.name}#{idx}"
            xml_map[key] = read_musicxml_text(p)
    return xml_map


def _cmd_decontam(args: argparse.Namespace) -> int:
    if args.build_index:
        src_dir = pathlib.Path(args.build_index)
        if not src_dir.is_dir():
            print(f"Error: directory not found: {src_dir}", file=sys.stderr)
            return 1
        if not args.out:
            print("Error: --out is required with --build-index.", file=sys.stderr)
            return 1
        xml_map = _collect_xml_dir(src_dir)
        index = build_scrubbing_index(xml_map, n=args.n, salt=args.salt)
        _write_json_atomic(pathlib.Path(args.out), index)
        print(
            f"OK: built blind scrubbing index for {index['work_count']} work(s) "
            f"({len(index['hash_to_works'])} unique {args.n}-gram hashes) -> {args.out}"
        )
        return 0

    if args.index and args.candidate_dir:
        index_path = pathlib.Path(args.index)
        cand_dir = pathlib.Path(args.candidate_dir)
        if not index_path.is_file():
            print(f"Error: index file not found: {index_path}", file=sys.stderr)
            return 1
        if not cand_dir.is_dir():
            print(f"Error: candidate directory not found: {cand_dir}", file=sys.stderr)
            return 1
        index = json.loads(index_path.read_text(encoding="utf-8-sig"))
        cand_map = _collect_xml_dir(cand_dir)
        overlaps = check_corpus_overlap(
            cand_map, index, min_shared_8grams=args.min_shared
        )
        if args.out:
            _write_json_atomic(pathlib.Path(args.out), overlaps)
        if overlaps:
            print(f"OVERLAP DETECTED ({len(overlaps)} candidate work(s)):")
            for cid, hits in sorted(overlaps.items()):
                print(f"  - {cid}: {hits}")
            return 1
        print(f"OK: zero overlap detected across {len(cand_map)} candidate work(s).")
        return 0

    print(
        "Error: specify either --build-index <dir> --out <index.json> "
        "or --index <index.json> --candidate-dir <dir>.",
        file=sys.stderr,
    )
    return 1


def _cmd_compare(args: argparse.Namespace) -> int:
    rep_a = json.loads(pathlib.Path(args.report_a).read_text(encoding="utf-8-sig"))
    rep_b = json.loads(pathlib.Path(args.report_b).read_text(encoding="utf-8-sig"))
    diff = compare_reports(
        rep_a,
        rep_b,
        n_perm=args.n_perm,
        seed=args.seed,
        alpha=args.alpha,
    )
    print(format_comparison(diff))
    if args.json_out:
        _write_json_atomic(pathlib.Path(args.json_out), diff)
    return 0 if diff["passed"] else 1


def _cmd_validate_manifest(args: argparse.Namespace) -> int:
    src = pathlib.Path(args.manifest_json)
    payload = json.loads(src.read_text(encoding="utf-8-sig"))
    errors = validate_manifest(payload, allow_legacy_pd=args.allow_legacy_pd)
    if errors:
        for err in errors:
            print(f"INVALID: {err}", file=sys.stderr)
        return 1
    count = len(payload) if isinstance(payload, list) else len(payload.get("pages", []))
    print(f"OK: validated {count} page metadata record(s).")
    return 0


def _cmd_validate_splits(args: argparse.Namespace) -> int:
    dev = json.loads(pathlib.Path(args.dev_manifest).read_text(encoding="utf-8-sig"))
    test = json.loads(pathlib.Path(args.test_manifest).read_text(encoding="utf-8-sig"))
    errors: list[str] = []
    errors.extend(f"[dev] {e}" for e in validate_manifest(dev, allow_legacy_pd=args.allow_legacy_pd))
    errors.extend(f"[test] {e}" for e in validate_manifest(test, allow_legacy_pd=args.allow_legacy_pd))
    errors.extend(validate_disjoint_splits(dev, test))
    if errors:
        for err in errors:
            print(f"INVALID: {err}", file=sys.stderr)
        return 1
    dev_n = len(dev) if isinstance(dev, list) else len(dev.get("pages", []))
    test_n = len(test) if isinstance(test, list) else len(test.get("pages", []))
    print(f"OK: splits are valid and disjoint (dev={dev_n} pages, test={test_n} pages).")
    return 0


def _cmd_validate_report(args: argparse.Namespace) -> int:
    src = pathlib.Path(args.report_json)
    payload = json.loads(src.read_text(encoding="utf-8-sig"))
    errors = validate_report(payload)
    if errors:
        for err in errors:
            print(f"INVALID: {err}", file=sys.stderr)
        return 1
    print(
        f"OK: report '{payload.get('system_name')}' ({payload.get('split')}) "
        f"is valid (NS={payload['layer1_headline']['ns_score']:.2f})."
    )
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="omr-northstar",
        description="OMR-NorthStar (OMR-NS) reference scorer, comparator, and validator.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_score = sub.add_parser("score", help="Score a page-level results JSON file.")
    p_score.add_argument("results_json", help="Path to page-level results JSON.")
    p_score.add_argument("--system-name", default=None, help="Override system name.")
    p_score.add_argument("--split", default=None, help="Benchmark split (dev-v1, test-v1, fresh-YYYY).")
    p_score.add_argument("--json-out", default=None, help="Write canonical report.json to path.")
    p_score.add_argument(
        "--include-per-page",
        action="store_true",
        help="Include per_page_scores in layer4_forensic_pack for paired permutation compare().",
    )
    p_score.add_argument(
        "--allow-missing-tiers",
        action="store_true",
        help="Dev override: allow renormalizing tier_weighted_ns over present tiers on test splits.",
    )
    p_score.set_defaults(func=_cmd_score)

    p_eval = sub.add_parser(
        "eval-dir",
        help="Evaluate a directory of predicted MusicXML/MXL/sentinel files against a manifest.",
    )
    p_eval.add_argument("--manifest", required=True, help="Path to split manifest JSON.")
    p_eval.add_argument("--pred-dir", required=True, help="Directory of per-page prediction files.")
    p_eval.add_argument(
        "--out",
        "--json-out",
        dest="out",
        default=None,
        help="Write canonical report.json atomically to path.",
    )
    p_eval.add_argument("--system-name", default=None, help="Override system name (default: pred-dir name).")
    p_eval.add_argument("--split", default=None, help="Override benchmark split.")
    p_eval.add_argument("--n-boot", type=int, default=1000, help="Bootstrap resamples for NS 95%% CI.")
    p_eval.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed.")
    p_eval.add_argument(
        "--allow-missing-tiers",
        action="store_true",
        help="Dev override: allow renormalizing tier_weighted_ns over present tiers on test splits.",
    )
    p_eval.add_argument(
        "--allow-empty-nc",
        action="store_true",
        help="Allow empty negative-control set to pass NC-Gate.",
    )
    p_eval.add_argument(
        "--workers",
        type=int,
        default=0,
        help="Parallel worker processes for per-page scoring (0 = auto, 1 = sequential).",
    )
    p_eval.set_defaults(func=_cmd_eval_dir)

    p_dec = sub.add_parser(
        "decontam",
        help="Build a blind symbolic 8-gram scrubbing index or check a candidate corpus for overlap.",
    )
    p_dec.add_argument("--build-index", default=None, help="Directory of MusicXML/MXL files to index.")
    p_dec.add_argument("--index", default=None, help="Path to existing blind scrubbing index JSON.")
    p_dec.add_argument("--candidate-dir", default=None, help="Directory of candidate MusicXML/MXL files to check.")
    p_dec.add_argument("--out", "--json-out", dest="out", default=None, help="Output JSON path.")
    p_dec.add_argument("--n", type=int, default=8, help="Symbolic n-gram window size (default: 8).")
    p_dec.add_argument("--salt", default=DEFAULT_SCRUB_SALT, help="Salted SHA-256 prefix.")
    p_dec.add_argument("--min-shared", type=int, default=2, help="Minimum shared hashes to flag overlap.")
    p_dec.set_defaults(func=_cmd_decontam)

    p_cmp = sub.add_parser("compare", help="Compare two report.json files (Layer 4 regression diff).")
    p_cmp.add_argument("report_a", help="Baseline report.json (System A).")
    p_cmp.add_argument("report_b", help="Candidate report.json (System B).")
    p_cmp.add_argument("--n-perm", type=int, default=1000, help="Paired permutation count.")
    p_cmp.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed.")
    p_cmp.add_argument("--alpha", type=float, default=0.05, help="Significance threshold.")
    p_cmp.add_argument("--json-out", default=None, help="Write comparison diff JSON to path.")
    p_cmp.set_defaults(func=_cmd_compare)

    p_val = sub.add_parser("validate-manifest", help="Validate a split manifest JSON and governance rules.")
    p_val.add_argument("manifest_json", help="Path to manifest JSON.")
    p_val.add_argument(
        "--allow-legacy-pd",
        action="store_true",
        help="Allow legacy 'Public-Domain' string alongside SPDX PDM-1.0.",
    )
    p_val.set_defaults(func=_cmd_validate_manifest)

    p_splits = sub.add_parser(
        "validate-splits",
        help="Validate dev and test manifests plus zero-leakage cross-split disjointness.",
    )
    p_splits.add_argument("dev_manifest", help="Path to dev manifest JSON.")
    p_splits.add_argument("test_manifest", help="Path to test manifest JSON.")
    p_splits.add_argument(
        "--allow-legacy-pd",
        action="store_true",
        help="Allow legacy 'Public-Domain' string alongside SPDX PDM-1.0.",
    )
    p_splits.set_defaults(func=_cmd_validate_splits)

    p_rep = sub.add_parser("validate-report", help="Validate a canonical report.json file.")
    p_rep.add_argument("report_json", help="Path to report.json.")
    p_rep.set_defaults(func=_cmd_validate_report)

    parsed = parser.parse_args(argv)
    try:
        return int(parsed.func(parsed))
    except (OSError, json.JSONDecodeError, KeyError, ValueError, TypeError, ET.ParseError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

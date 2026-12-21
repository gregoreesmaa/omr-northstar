"""Deterministic reference scorer for OMR-NorthStar (OMR-NS).

Zero external dependencies (Python 3.10+ standard library only).
Implements the exact mathematical definitions from:
  - docs/01-architecture-and-governance.md
  - docs/04-metrics-and-human-utility.md
  - docs/05-adversarial-stress-tests.md
"""

from __future__ import annotations

import math
import random
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

DOMAINS: tuple[str, ...] = ("CDR", "ALS", "RWP", "HWM")
TIERS: tuple[str, ...] = ("T0", "T1", "T2", "T3", "T4", "T5")
TIER_WEIGHTS: dict[str, float] = {
    "T0": 0.05,
    "T1": 0.15,
    "T2": 0.25,
    "T3": 0.25,
    "T4": 0.18,
    "T5": 0.12,
}

ERROR_BUCKET_KEYS: tuple[str, ...] = (
    "layout_segmentation_pct",
    "global_context_drift_pct",
    "pitch_accidental_pct",
    "rhythm_meter_pct",
    "polyphony_routing_pct",
    "engraving_expressive_pct",
    "hallucination_truncation_pct",
    "annotation_contamination_pct",
)

CF_REASON_KEYS: tuple[str, ...] = (
    "unparseable",
    "empty_output",
    "dropped_system",
    "hallucination_loop",
    "structural_collapse",
)

_HWM_PHOTO_SOURCE_TOKENS: tuple[str, ...] = (
    "photo",
    "phone",
    "camera",
    "degrade",
    "rwp",
)

_VISUAL_SEVERITY_RANK: dict[str, int] = {
    "V1": 1,
    "V2": 2,
    "V3": 3,
    "V4": 4,
}


def _require_finite(name: str, value: float) -> float:
    """Validate that a numeric value is finite (not NaN or Inf)."""
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(f"{name} must be finite, got {value!r}.")
    return fval


def _require_unit_interval(name: str, value: float) -> float:
    """Validate that a numeric value is finite and in [0.0, 1.0]."""
    fval = _require_finite(name, value)
    if not (0.0 <= fval <= 1.0):
        raise ValueError(f"{name} must be in [0.0, 1.0], got {value!r}.")
    return fval


@dataclass(frozen=True)
class PageMetrics:
    """Per-page evaluation metrics extracted from CER alignment."""

    page_id: str
    work_id: str
    domain: str
    tier: str
    s_note: float
    s_struct: float
    s_expr: float
    s_play: float
    wfpp: float
    transcribe_cost: float
    parseable: bool = True
    n_gt: int = 1
    n_pred: int = 1
    k_dropped_systems: int = 0
    has_repetition_loop: bool = False
    bsvr: float = 1.0
    m_gt: int = 1
    m_pred: int = 1
    paired_anchor_id: str | None = None
    engraver: str | None = None
    error_buckets: Mapping[str, float] | None = None
    latency_s: float | None = None
    s_expr_music: float | None = None
    s_expr_text: float | None = None
    n_gt_text: int | None = None
    source_type: str | None = None
    visual_severity: str | None = None
    is_negative_control: bool = False
    engraving_variance: Mapping[str, Any] | None = None
    dpi_bucket: str | None = None
    tuplet_f1: float | None = None
    harm_f1: float | None = None
    harm_bar_f1: float | None = None
    harm_bag_f1: float | None = None
    n_gt_harm: int | None = None
    text_lyric_f1: float | None = None
    text_words_f1: float | None = None
    text_tempo_f1: float | None = None
    text_rehearsal_f1: float | None = None
    figured_bass_f1: float | None = None
    pedal_f1: float | None = None
    volta_f1: float | None = None
    part_name_f1: float | None = None
    meta_title_f1: float | None = None
    meta_author_f1: float | None = None
    meta_copyright_f1: float | None = None
    meta_f1: float | None = None

    def __post_init__(self) -> None:
        _require_finite("s_note", self.s_note)
        _require_finite("s_struct", self.s_struct)
        _require_finite("s_expr", self.s_expr)
        _require_finite("s_play", self.s_play)
        _require_finite("wfpp", self.wfpp)
        _require_finite("transcribe_cost", self.transcribe_cost)
        _require_finite("bsvr", self.bsvr)
        if self.latency_s is not None:
            _require_finite("latency_s", self.latency_s)
            if self.latency_s < 0.0:
                raise ValueError(
                    f"latency_s must be non-negative (>= 0.0), got {self.latency_s!r}."
                )
        if self.s_expr_music is not None:
            _require_unit_interval("s_expr_music", self.s_expr_music)
        if self.s_expr_text is not None:
            _require_unit_interval("s_expr_text", self.s_expr_text)
        if self.n_gt_text is not None and self.n_gt_text < 0:
            raise ValueError(
                f"n_gt_text must be non-negative (>= 0), got {self.n_gt_text!r}."
            )
        if self.error_buckets is not None:
            for k, v in self.error_buckets.items():
                _require_finite(f"error_buckets[{k!r}]", v)
        if self.tuplet_f1 is not None:
            _require_unit_interval("tuplet_f1", self.tuplet_f1)
        for _harm_k in (
            "harm_f1",
            "harm_bar_f1",
            "harm_bag_f1",
            "text_lyric_f1",
            "text_words_f1",
            "text_tempo_f1",
            "text_rehearsal_f1",
            "figured_bass_f1",
            "pedal_f1",
            "volta_f1",
            "part_name_f1",
            "meta_title_f1",
            "meta_author_f1",
            "meta_copyright_f1",
            "meta_f1",
        ):
            _harm_v = getattr(self, _harm_k)
            if _harm_v is not None:
                _require_unit_interval(_harm_k, _harm_v)
        if self.n_gt_harm is not None and self.n_gt_harm < 0:
            raise ValueError(
                f"n_gt_harm must be non-negative (>= 0), got {self.n_gt_harm!r}."
            )

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "PageMetrics":
        return cls(
            page_id=str(data["page_id"]),
            work_id=str(data.get("work_id", data["page_id"])),
            domain=str(data["domain"]),
            tier=str(data.get("tier", "T1")),
            s_note=float(data["s_note"]),
            s_struct=float(data["s_struct"]),
            s_expr=float(data["s_expr"]),
            s_play=float(data.get("s_play", data["s_note"])),
            wfpp=float(data["wfpp"]),
            transcribe_cost=float(data["transcribe_cost"]),
            parseable=bool(data.get("parseable", True)),
            n_gt=int(data.get("n_gt", 1)),
            n_pred=int(data.get("n_pred", 1)),
            k_dropped_systems=int(data.get("k_dropped_systems", 0)),
            has_repetition_loop=bool(data.get("has_repetition_loop", False)),
            bsvr=float(data.get("bsvr", 1.0)),
            m_gt=int(data.get("m_gt", 1)),
            m_pred=int(data.get("m_pred", 1)),
            paired_anchor_id=data.get("paired_anchor_id"),
            engraver=data.get("engraver"),
            error_buckets=data.get("error_buckets"),
            latency_s=(
                float(data["latency_s"])
                if data.get("latency_s") is not None
                else None
            ),
            s_expr_music=(
                float(data["s_expr_music"])
                if data.get("s_expr_music") is not None
                else None
            ),
            s_expr_text=(
                float(data["s_expr_text"])
                if data.get("s_expr_text") is not None
                else None
            ),
            n_gt_text=(
                int(data["n_gt_text"])
                if data.get("n_gt_text") is not None
                else None
            ),
            source_type=(
                str(data["source_type"])
                if data.get("source_type") is not None
                else None
            ),
            visual_severity=(
                str(data["visual_severity"])
                if data.get("visual_severity") is not None
                else None
            ),
            is_negative_control=bool(data.get("is_negative_control", False)),
            engraving_variance=(
                dict(data["engraving_variance"])
                if isinstance(data.get("engraving_variance"), Mapping)
                else None
            ),
            dpi_bucket=(
                str(data["dpi_bucket"])
                if data.get("dpi_bucket") is not None
                else None
            ),
            tuplet_f1=(
                float(data["tuplet_f1"])
                if data.get("tuplet_f1") is not None
                else None
            ),
            harm_f1=(
                float(data["harm_f1"])
                if data.get("harm_f1") is not None
                else None
            ),
            harm_bar_f1=(
                float(data["harm_bar_f1"])
                if data.get("harm_bar_f1") is not None
                else None
            ),
            harm_bag_f1=(
                float(data["harm_bag_f1"])
                if data.get("harm_bag_f1") is not None
                else None
            ),
            n_gt_harm=(
                int(data["n_gt_harm"])
                if data.get("n_gt_harm") is not None
                else None
            ),
            text_lyric_f1=(
                float(data["text_lyric_f1"])
                if data.get("text_lyric_f1") is not None
                else None
            ),
            text_words_f1=(
                float(data["text_words_f1"])
                if data.get("text_words_f1") is not None
                else None
            ),
            text_tempo_f1=(
                float(data["text_tempo_f1"])
                if data.get("text_tempo_f1") is not None
                else None
            ),
            text_rehearsal_f1=(
                float(data["text_rehearsal_f1"])
                if data.get("text_rehearsal_f1") is not None
                else None
            ),
            figured_bass_f1=(
                float(data["figured_bass_f1"])
                if data.get("figured_bass_f1") is not None
                else None
            ),
            pedal_f1=(
                float(data["pedal_f1"])
                if data.get("pedal_f1") is not None
                else None
            ),
            volta_f1=(
                float(data["volta_f1"])
                if data.get("volta_f1") is not None
                else None
            ),
            part_name_f1=(
                float(data["part_name_f1"])
                if data.get("part_name_f1") is not None
                else None
            ),
            meta_title_f1=(
                float(data["meta_title_f1"])
                if data.get("meta_title_f1") is not None
                else None
            ),
            meta_author_f1=(
                float(data["meta_author_f1"])
                if data.get("meta_author_f1") is not None
                else None
            ),
            meta_copyright_f1=(
                float(data["meta_copyright_f1"])
                if data.get("meta_copyright_f1") is not None
                else None
            ),
            meta_f1=(
                float(data["meta_f1"])
                if data.get("meta_f1") is not None
                else None
            ),
        )


def is_negative_control_page(page: PageMetrics) -> bool:
    """Return True if a page is a negative-control page (explicit flag or n_gt==0 & m_gt==0)."""
    return bool(page.is_negative_control) or (page.n_gt == 0 and page.m_gt == 0)


@dataclass(frozen=True)
class PageScoreResult:
    """Computed quality score and catastrophic failure flags for a single page."""

    page: PageMetrics
    q_raw: float
    q_score: float
    ntsr: float
    effective_wfpp: float
    catastrophic_failure: bool
    cf_reasons: tuple[str, ...] = field(default_factory=tuple)
    penalty_multiplier: float = 1.0


@dataclass(frozen=True)
class NorthStarResult:
    """Composite North Star (NS) headline summary."""

    ns_score: float
    m_geom: float
    worst_stratum_q: float
    cfr_max: float


def compute_effective_measure_cost(
    edit_cost: float,
    transcribe_cost: float,
    clear_cost: float = 1.5,
) -> float:
    """Rational musician re-entry cap for a single measure.

    Cost_eff(m) = min(EditCost(m_hat -> m), c_clear + TranscribeCost(m))
    """
    edit_cost = _require_finite("edit_cost", edit_cost)
    transcribe_cost = _require_finite("transcribe_cost", transcribe_cost)
    clear_cost = _require_finite("clear_cost", clear_cost)
    if edit_cost < 0 or transcribe_cost < 0 or clear_cost < 0:
        raise ValueError("Costs must be non-negative.")
    return min(edit_cost, clear_cost + transcribe_cost)


def compute_ntsr(wfpp: float, transcribe_cost: float) -> float:
    """Net Time Saved Ratio: NTSR(P) = 1 - wFPP(P) / TranscribeCost(P).

    Handles non-music negative-control pages (transcribe_cost == 0):
      - wfpp == 0 -> 1.0 (zero false-positive edits)
      - wfpp > 0  -> -wfpp (strictly negative utility)
    """
    wfpp = _require_finite("wfpp", wfpp)
    transcribe_cost = _require_finite("transcribe_cost", transcribe_cost)
    if wfpp < 0:
        raise ValueError("wfpp must be non-negative.")
    if transcribe_cost < 0:
        raise ValueError("transcribe_cost must be non-negative.")
    if transcribe_cost == 0.0:
        return 1.0 if wfpp == 0.0 else -float(wfpp)
    return 1.0 - (wfpp / transcribe_cost)


def compute_nupr(ntsr_values: Sequence[float]) -> float:
    """Negative-Utility Page Rate: fraction of pages with NTSR <= 0."""
    if not ntsr_values:
        return 0.0
    vals = [_require_finite("ntsr", v) for v in ntsr_values]
    neg = sum(1 for v in vals if v <= 0.0)
    return neg / len(vals)


def compute_catastrophic_penalties(
    page: PageMetrics,
) -> tuple[bool, tuple[str, ...], float, float]:
    """Evaluate all 5 Catastrophic Failure (CF) conditions and multiplicative penalties.

    Returns:
        (is_cf, reasons, penalty_multiplier, effective_wfpp)
    """
    if page.k_dropped_systems < 0:
        raise ValueError("k_dropped_systems must be non-negative.")
    if page.n_gt < 0 or page.n_pred < 0 or page.m_gt < 0 or page.m_pred < 0:
        raise ValueError("Note and measure counts must be non-negative.")
    _require_unit_interval("bsvr", page.bsvr)

    # 1. Unparseable / schema-invalid output (short-circuit to avoid cascading CF flags)
    if not page.parseable:
        effective_wfpp = max(
            1.2 * page.transcribe_cost,
            1.5 if page.transcribe_cost == 0.0 else 0.0,
        )
        return (True, ("unparseable",), 0.0, effective_wfpp)

    reasons: list[str] = []
    mult = 1.0
    effective_wfpp = page.wfpp

    # 2. Skipped / empty page (only when GT actually contains music)
    if page.n_gt > 0 and page.n_pred == 0:
        reasons.append("empty_output")
        mult = 0.0

    # 3. Dropped system(s)
    if page.k_dropped_systems > 0:
        reasons.append("dropped_system")
        mult *= 0.85 ** page.k_dropped_systems

    # 4. Hallucination / repetition loop
    #    On non-music pages (n_gt == 0 and m_gt == 0), any predicted note triggers hard CF.
    #    On tacet music pages (n_gt == 0 and m_gt > 0), only an explicit repetition loop triggers hard CF.
    #    On music pages (n_gt > 0), require actual runaway length inflation
    #    (n_pred > 1.5 * n_gt, or has_repetition_loop with n_pred > 1.15 * n_gt or m_pred > 1.25 * m_gt)
    #    so genuine musical ostinatos without runaway inflation do not falsely trip CF.
    over_predicted = (
        (page.n_gt > 0 and page.n_pred > 1.5 * page.n_gt)
        or (page.n_gt == 0 and page.m_gt == 0 and page.n_pred > 0)
    )
    runaway_loop = page.has_repetition_loop and (
        (page.n_gt == 0 and page.n_pred > 0)
        or (page.n_gt > 0 and page.n_pred > 1.15 * page.n_gt)
        or (page.m_gt > 0 and page.m_pred > 1.25 * page.m_gt)
    )
    if over_predicted or runaway_loop:
        reasons.append("hallucination_loop")
        if page.n_gt > 0:
            loop_pen = min(1.0, (1.5 * page.n_gt) / max(page.n_pred, 1))
            mult *= loop_pen
        elif (page.m_gt == 0 or page.has_repetition_loop) and page.n_pred > 0:
            mult = 0.0

    # 5. Structural collapse (safe when m_gt == 0 and m_pred == 0 on non-music pages;
    #    1-bar tolerance on very short 2-3 bar excerpts via max(1, 0.25 * m_gt))
    measure_ratio_bad = (
        (page.m_gt > 0 and abs(page.m_pred - page.m_gt) > max(1, 0.25 * page.m_gt))
        or (page.m_gt == 0 and page.m_pred > 0)
    )
    is_clean_non_music = (
        page.n_gt == 0 and page.n_pred == 0 and page.m_gt == 0 and page.m_pred == 0
    )
    if (not is_clean_non_music and page.bsvr < 0.50) or measure_ratio_bad:
        reasons.append("structural_collapse")

    return (len(reasons) > 0, tuple(reasons), mult, effective_wfpp)


def compute_page_quality(page: PageMetrics) -> PageScoreResult:
    """Compute per-page quality Q(P) in [0, 100] with catastrophic penalties."""
    s_note = _require_unit_interval("s_note", page.s_note)
    s_struct = _require_unit_interval("s_struct", page.s_struct)
    s_expr = _require_unit_interval("s_expr", page.s_expr)
    _require_unit_interval("s_play", page.s_play)
    _require_unit_interval("bsvr", page.bsvr)

    is_cf, reasons, mult, effective_wfpp = compute_catastrophic_penalties(page)
    ntsr = compute_ntsr(effective_wfpp, page.transcribe_cost)
    q_raw = 100.0 * (
        0.40 * s_note
        + 0.25 * s_struct
        + 0.20 * s_expr
        + 0.15 * max(0.0, ntsr)
    )
    q_raw = max(0.0, min(100.0, q_raw))
    q_score = max(0.0, min(100.0, q_raw * mult))
    return PageScoreResult(
        page=page,
        q_raw=q_raw,
        q_score=q_score,
        ntsr=ntsr,
        effective_wfpp=effective_wfpp,
        catastrophic_failure=is_cf,
        cf_reasons=reasons,
        penalty_multiplier=mult,
    )


def compute_stratum_scores(
    page_results: Sequence[PageScoreResult],
) -> tuple[dict[str, float], dict[str, float]]:
    """Compute piece-level macro-average Q_s and Catastrophic Failure Rate CFR_s per domain.

    Per anti-gaming rule #3, any missing domain stratum scores Q_s = 0.0 (and CFR_s = 1.0).
    """
    by_domain_work: dict[str, dict[str, list[PageScoreResult]]] = {
        d: defaultdict(list) for d in DOMAINS
    }
    by_domain_pages: dict[str, list[PageScoreResult]] = {d: [] for d in DOMAINS}

    for res in page_results:
        d = res.page.domain
        if d not in by_domain_pages:
            raise ValueError(f"Unknown domain {d!r}; expected one of {DOMAINS}.")
        by_domain_pages[d].append(res)
        by_domain_work[d][res.page.work_id].append(res)

    stratum_scores: dict[str, float] = {}
    stratum_cfr: dict[str, float] = {}

    for d in DOMAINS:
        pages = by_domain_pages[d]
        if not pages:
            stratum_scores[d] = 0.0
            stratum_cfr[d] = 1.0
            continue
        work_means = [
            sum(r.q_score for r in work_pages) / len(work_pages)
            for work_pages in by_domain_work[d].values()
        ]
        stratum_scores[d] = sum(work_means) / len(work_means)
        stratum_cfr[d] = sum(1 for r in pages if r.catastrophic_failure) / len(pages)

    return stratum_scores, stratum_cfr


def compute_tier_scores(
    page_results: Sequence[PageScoreResult],
) -> tuple[dict[str, float | None], dict[str, float | None]]:
    """Compute piece-level macro-average Q_t and CFR_t per complexity tier T0..T5."""
    by_tier_work: dict[str, dict[str, list[PageScoreResult]]] = {
        t: defaultdict(list) for t in TIERS
    }
    by_tier_pages: dict[str, list[PageScoreResult]] = {t: [] for t in TIERS}

    for res in page_results:
        t = res.page.tier
        if t not in by_tier_pages:
            raise ValueError(f"Unknown tier {t!r}; expected one of {TIERS}.")
        by_tier_pages[t].append(res)
        by_tier_work[t][res.page.work_id].append(res)

    tier_scores: dict[str, float | None] = {}
    tier_cfr: dict[str, float | None] = {}
    for t in TIERS:
        pages = by_tier_pages[t]
        if not pages:
            tier_scores[t] = None
            tier_cfr[t] = None
            continue
        work_means = [
            sum(r.q_score for r in work_pages) / len(work_pages)
            for work_pages in by_tier_work[t].values()
        ]
        tier_scores[t] = sum(work_means) / len(work_means)
        tier_cfr[t] = sum(1 for r in pages if r.catastrophic_failure) / len(pages)

    return tier_scores, tier_cfr


def compute_tier_weighted_ns(
    page_results: Sequence[PageScoreResult],
    tier_weights: Mapping[str, float] = TIER_WEIGHTS,
    *,
    strict_missing_tiers: bool = False,
) -> float:
    """Compute 6-tier weighted North Star (Spec Section 4.3).

    M_tier_geom = prod_{t in T} max(Q_t, 0.1)^{w_t}
    NS_tier = (0.75 * M_tier_geom + 0.25 * min_t Q_t) * (1 - 0.50 * max_t CFR_t)

    Uses weights T0: 0.05, T1: 0.15, T2: 0.25, T3: 0.25, T4: 0.18, T5: 0.12.
    - When `strict_missing_tiers=True`, missing complexity tiers score Q_t = 0.0 and
      CFR_t = 1.0 (full-matrix anti-gaming guarantee).
    - When `strict_missing_tiers=False` (default for partial/dev splits), weights are
      renormalized over active tiers present in `page_results`.
    When all 6 tiers are present, both modes produce the exact Spec 4.3 value.
    """
    tier_scores, tier_cfr = compute_tier_scores(page_results)
    if strict_missing_tiers:
        selected = list(TIERS)
        q_by_tier = {
            t: max(0.0, min(100.0, float(tier_scores[t]))) if tier_scores[t] is not None else 0.0
            for t in selected
        }
        cfr_by_tier = {
            t: max(0.0, min(1.0, float(tier_cfr[t]))) if tier_cfr[t] is not None else 1.0
            for t in selected
        }
    else:
        selected = [t for t in TIERS if tier_scores[t] is not None]
        if not selected:
            return 0.0
        q_by_tier = {
            t: max(0.0, min(100.0, float(tier_scores[t])))  # type: ignore[arg-type]
            for t in selected
        }
        cfr_by_tier = {
            t: max(0.0, min(1.0, float(tier_cfr[t])))  # type: ignore[arg-type]
            for t in selected
        }

    total_w = sum(_require_finite(f"tier_weights[{t!r}]", tier_weights[t]) for t in selected)
    if total_w <= 0.0:
        return 0.0

    m_tier_geom = 1.0
    for t in selected:
        w_norm = float(tier_weights[t]) / total_w
        m_tier_geom *= max(q_by_tier[t], 0.1) ** w_norm
    worst_q = min(q_by_tier.values())
    cfr_max = max(0.0, min(1.0, max(cfr_by_tier.values())))
    return (0.75 * m_tier_geom + 0.25 * worst_q) * (1.0 - 0.50 * cfr_max)


def compute_northstar_score(
    stratum_scores: Mapping[str, float],
    stratum_cfr: Mapping[str, float],
) -> NorthStarResult:
    """Compute the composite North Star Score (NS):

    M_geom = (prod_{s in D} max(Q_s, 0.1))^(1/4)
    NS = (0.75 * M_geom + 0.25 * min_s Q_s) * (1 - 0.50 * max_s CFR_s)
    """
    q_vals = [
        max(0.0, min(100.0, _require_finite(f"stratum_scores[{d!r}]", stratum_scores.get(d, 0.0))))
        for d in DOMAINS
    ]
    cfr_vals = [
        _require_finite(f"stratum_cfr[{d!r}]", stratum_cfr.get(d, 1.0))
        for d in DOMAINS
    ]

    prod = 1.0
    for q in q_vals:
        prod *= max(q, 0.1)
    m_geom = prod ** (1.0 / len(DOMAINS))
    worst_q = min(q_vals)
    cfr_max = max(0.0, min(1.0, max(cfr_vals)))
    ns_score = (0.75 * m_geom + 0.25 * worst_q) * (1.0 - 0.50 * cfr_max)

    return NorthStarResult(
        ns_score=ns_score,
        m_geom=m_geom,
        worst_stratum_q=worst_q,
        cfr_max=cfr_max,
    )


def compute_ns_bootstrap_ci(
    page_results: Sequence[PageScoreResult],
    *,
    n_boot: int = 1000,
    seed: int = 42,
    ci: float = 0.95,
) -> tuple[float, float] | None:
    """Deterministic work-clustered bootstrap confidence interval for NS.

    Resamples whole `work_id` clusters with replacement within each domain stratum
    using a seeded `random.Random(seed)` PRNG.
    """
    if not page_results:
        return None
    if n_boot <= 0:
        raise ValueError("n_boot must be strictly positive.")
    if not (0.0 < ci < 1.0):
        raise ValueError("ci must be strictly between 0 and 1.")

    by_domain_work: dict[str, dict[str, list[PageScoreResult]]] = {
        d: defaultdict(list) for d in DOMAINS
    }
    for res in page_results:
        d = res.page.domain
        if d not in by_domain_work:
            raise ValueError(f"Unknown domain {d!r}; expected one of {DOMAINS}.")
        by_domain_work[d][res.page.work_id].append(res)

    # Precompute deterministic sorted work summaries per domain: (mean_q, n_pages, n_cf)
    domain_clusters: dict[str, list[tuple[float, int, int]]] = {}
    for d in DOMAINS:
        clusters: list[tuple[float, int, int]] = []
        for wid in sorted(by_domain_work[d].keys()):
            w_pages = by_domain_work[d][wid]
            mean_q = sum(r.q_score for r in w_pages) / len(w_pages)
            n_cf = sum(1 for r in w_pages if r.catastrophic_failure)
            clusters.append((mean_q, len(w_pages), n_cf))
        domain_clusters[d] = clusters

    inv_n_domains = 1.0 / len(DOMAINS)
    cluster_lists = [domain_clusters[d] for d in DOMAINS]
    rng = random.Random(seed)
    randrange = rng.randrange
    boot_ns: list[float] = []
    boot_append = boot_ns.append
    for _ in range(n_boot):
        prod = 1.0
        worst_q = 100.0
        cfr_max = 0.0
        for clusters in cluster_lists:
            k = len(clusters)
            if k == 0:
                q_val = 0.0
                cfr_val = 1.0
            else:
                q_sum = 0.0
                total_pages = 0
                total_cf = 0
                for _ in range(k):
                    mq, npg, ncf = clusters[randrange(k)]
                    q_sum += mq
                    total_pages += npg
                    total_cf += ncf
                q_val = q_sum / k
                if q_val < 0.0:
                    q_val = 0.0
                elif q_val > 100.0:
                    q_val = 100.0
                cfr_val = total_cf / total_pages
            prod *= q_val if q_val > 0.1 else 0.1
            if q_val < worst_q:
                worst_q = q_val
            if cfr_val > cfr_max:
                cfr_max = cfr_val
        if cfr_max > 1.0:
            cfr_max = 1.0
        m_geom = prod ** inv_n_domains
        boot_append((0.75 * m_geom + 0.25 * worst_q) * (1.0 - 0.50 * cfr_max))

    boot_ns.sort()
    alpha = (1.0 - ci) / 2.0
    lo = _percentile(boot_ns, alpha * 100.0)
    hi = _percentile(boot_ns, (1.0 - alpha) * 100.0)
    return (lo, hi)


def _is_hwm_photo_source(source_type: str | None) -> bool:
    """Return True if a provenance source_type indicates a photographed/degraded HWM page."""
    if not source_type:
        return False
    low = source_type.lower()
    return any(tok in low for tok in _HWM_PHOTO_SOURCE_TOKENS)


def _partition_hwm_clean_vs_photo(
    hwm_items: Sequence[PageScoreResult],
) -> tuple[list[PageScoreResult], list[PageScoreResult]]:
    """Partition paired HWM pages sharing a paired_anchor_id into (clean, photo).

    Distinguishes clean archival/digital HWM pages from photographed/degraded HWM
    pages first by `source_type`, falling back to `visual_severity` (V1/V2 clean vs
    V3/V4 photo, or V1 vs V2 when only V1 and V2 are present).
    """
    if len(hwm_items) < 2:
        return ([], [])

    photo_by_src = [r for r in hwm_items if _is_hwm_photo_source(r.page.source_type)]
    if photo_by_src:
        clean_by_src = [r for r in hwm_items if not _is_hwm_photo_source(r.page.source_type)]
        if clean_by_src:
            return (clean_by_src, photo_by_src)

    rated: list[tuple[int, PageScoreResult]] = []
    for r in hwm_items:
        vs = r.page.visual_severity
        if isinstance(vs, str):
            rank = _VISUAL_SEVERITY_RANK.get(vs.upper())
            if rank is not None:
                rated.append((rank, r))

    if len(rated) >= 2:
        clean_v12 = [r for rank, r in rated if rank <= 2]
        photo_v34 = [r for rank, r in rated if rank >= 3]
        if clean_v12 and photo_v34:
            return (clean_v12, photo_v34)
        ranks = {rank for rank, _ in rated}
        if ranks == {1, 2}:
            return (
                [r for rank, r in rated if rank == 1],
                [r for rank, r in rated if rank == 2],
            )

    return ([], [])


def compute_paired_deltas(
    page_results: Sequence[PageScoreResult],
) -> dict[str, float | None]:
    """Compute confounder-free paired robustness deltas from shared paired_anchor_id.

    - delta_engraver: mean (max - min) Q spread across CDR engravers on the same anchor.
    - delta_photo: mean (Q(RWP) - Q(CDR or ALS)) on the same anchor.
    - delta_handwriting: mean (Q(HWM) - Q(CDR)) on the same anchor.
    - delta_hwm_photo: mean (Q(HWM_photo) - Q(HWM_clean)) across paired HWM pages on the
      same anchor, distinguished by `source_type` or `visual_severity`.
    """
    anchors: dict[str, list[PageScoreResult]] = defaultdict(list)
    for res in page_results:
        if res.page.paired_anchor_id:
            anchors[res.page.paired_anchor_id].append(res)

    engraver_spreads: list[float] = []
    photo_deltas: list[float] = []
    hw_deltas: list[float] = []
    hwm_photo_deltas: list[float] = []

    for items in anchors.values():
        cdr_items = [r for r in items if r.page.domain == "CDR"]
        als_items = [r for r in items if r.page.domain == "ALS"]
        rwp_items = [r for r in items if r.page.domain == "RWP"]
        hwm_items = [r for r in items if r.page.domain == "HWM"]

        # Engraver spread within CDR (grouped per engraver to avoid duplicate-render skew)
        by_engraver: dict[str, list[float]] = defaultdict(list)
        for r in cdr_items:
            if r.page.engraver:
                by_engraver[r.page.engraver].append(r.q_score)
        if len(by_engraver) >= 2:
            eng_means = [sum(qs) / len(qs) for qs in by_engraver.values()]
            engraver_spreads.append(max(eng_means) - min(eng_means))

        # Photo delta: RWP - baseline (CDR if present else ALS)
        baseline_for_photo = cdr_items if cdr_items else als_items
        if rwp_items and baseline_for_photo:
            rwp_mean = sum(r.q_score for r in rwp_items) / len(rwp_items)
            base_mean = sum(r.q_score for r in baseline_for_photo) / len(
                baseline_for_photo
            )
            photo_deltas.append(rwp_mean - base_mean)

        # Handwriting delta: HWM - CDR
        if hwm_items and cdr_items:
            hwm_mean = sum(r.q_score for r in hwm_items) / len(hwm_items)
            cdr_mean = sum(r.q_score for r in cdr_items) / len(cdr_items)
            hw_deltas.append(hwm_mean - cdr_mean)

        # HWM photo delta: HWM_photo - HWM_clean on the same anchor
        hwm_clean, hwm_photo = _partition_hwm_clean_vs_photo(hwm_items)
        if hwm_clean and hwm_photo:
            clean_mean = sum(r.q_score for r in hwm_clean) / len(hwm_clean)
            photo_mean = sum(r.q_score for r in hwm_photo) / len(hwm_photo)
            hwm_photo_deltas.append(photo_mean - clean_mean)

    def _mean_or_none(vals: list[float]) -> float | None:
        return (sum(vals) / len(vals)) if vals else None

    return {
        "delta_engraver": _mean_or_none(engraver_spreads),
        "delta_photo": _mean_or_none(photo_deltas),
        "delta_handwriting": _mean_or_none(hw_deltas),
        "delta_hwm_photo": _mean_or_none(hwm_photo_deltas),
    }


def compute_prior_hallucination_rate(
    mutated_sites_total: int,
    predicted_as_original_count: int,
) -> float:
    """Counterfactual Classics Prior-Hallucination Rate (PHR).

    PHR = (# mutated sites predicted as the original canonical note) / (# mutated sites)
    """
    if mutated_sites_total <= 0:
        raise ValueError("mutated_sites_total must be strictly positive.")
    if predicted_as_original_count < 0 or predicted_as_original_count > mutated_sites_total:
        raise ValueError("predicted_as_original_count must be in [0, mutated_sites_total].")
    return predicted_as_original_count / mutated_sites_total


def compute_negative_control_metrics(
    neg_pages: Sequence[PageMetrics],
    *,
    allow_empty_nc: bool = False,
) -> dict[str, Any]:
    """Compute dedicated Negative-Control Gate (NC-Gate) metrics (Spec Section 2.4).

    A negative-control page fails if it is unparseable or if n_pred != 0 or
    m_pred != 0 (catching rest-only hallucinations, note hallucinations,
    negative-count anomalies, and unparseable output gaming).

    When ``n_pages == 0``, ``nc_pass`` is ``False`` with ``status="INCONCLUSIVE"``
    to prevent vacuous NC-Gate passes unless ``allow_empty_nc=True`` is explicitly set.
    """
    n_pages = len(neg_pages)
    nc_fp = sum(max(0, p.n_pred) for p in neg_pages)
    failed = sum(
        1 for p in neg_pages if (not p.parseable) or p.n_pred != 0 or p.m_pred != 0
    )
    nmhr = (failed / n_pages) if n_pages > 0 else 0.0
    nc_minor_fp_pages = sum(1 for p in neg_pages if 1 <= p.n_pred <= 5)
    nc_runaway_fp_pages = sum(1 for p in neg_pages if p.n_pred > 5)
    if n_pages == 0:
        nc_pass = bool(allow_empty_nc)
        status = "PASS" if allow_empty_nc else "INCONCLUSIVE"
    else:
        nc_pass = failed == 0
        status = "PASS" if nc_pass else "FAIL"
    return {
        "n_pages": n_pages,
        "nc_fp": nc_fp,
        "nc_total_fp": nc_fp,
        "nc_minor_fp_pages": nc_minor_fp_pages,
        "nc_runaway_fp_pages": nc_runaway_fp_pages,
        "nmhr": nmhr,
        "nc_pass": nc_pass,
        "status": status,
    }


def _summarize_variance_group(
    items: Sequence[PageScoreResult],
    *,
    include_tuplet_f1: bool = False,
) -> dict[str, Any]:
    """Compute per-slice count, mean_f1, mean_s_note, mean_q (and optional mean_tuplet_f1)."""
    cnt = len(items)
    mean_s_note = sum(r.page.s_note for r in items) / cnt
    mean_q = sum(r.q_score for r in items) / cnt
    summary: dict[str, Any] = {
        "count": cnt,
        "mean_f1": round(mean_s_note, 4),
        "mean_s_note": round(mean_s_note, 4),
        "mean_q": round(mean_q, 4),
    }
    if include_tuplet_f1:
        tf1_vals = [r.page.tuplet_f1 for r in items if r.page.tuplet_f1 is not None]
        if tf1_vals:
            summary["mean_tuplet_f1"] = round(sum(tf1_vals) / len(tf1_vals), 4)
    return summary


def compute_engraving_variance_breakdown(
    pages: Sequence[PageMetrics | PageScoreResult],
) -> dict[str, Any] | None:
    """Compute per-tuplet-style, per-engraver-backend, per-style-tag, and per-DPI-bucket breakdowns.

    Returns ``None`` when no evaluated non-negative-control page carries
    ``engraving_variance`` or ``dpi_bucket`` metadata so legacy v0.3 reports
    remain 100% byte-for-byte identical.
    """
    tuplet_groups: dict[str, list[PageScoreResult]] = defaultdict(list)
    backend_groups: dict[str, list[PageScoreResult]] = defaultdict(list)
    tag_groups: dict[str, list[PageScoreResult]] = defaultdict(list)
    dpi_groups: dict[str, list[PageScoreResult]] = defaultdict(list)

    for item in pages:
        if isinstance(item, PageScoreResult):
            res = item
            page = item.page
        else:
            page = item
            if is_negative_control_page(page):
                continue
            res = compute_page_quality(page)

        if is_negative_control_page(page):
            continue

        ev = page.engraving_variance if isinstance(page.engraving_variance, Mapping) else None
        if ev is not None:
            ts = ev.get("tuplet_style")
            if isinstance(ts, str) and ts.strip():
                tuplet_groups[ts.strip()].append(res)

            eb = ev.get("engraver_backend")
            if isinstance(eb, str) and eb.strip():
                backend_groups[eb.strip()].append(res)

            raw_tags = ev.get("style_tags")
            if isinstance(raw_tags, Sequence) and not isinstance(raw_tags, (str, bytes)):
                seen_tags: set[str] = set()
                for tag in raw_tags:
                    if isinstance(tag, str) and tag.strip():
                        clean_tag = tag.strip()
                        if clean_tag not in seen_tags:
                            seen_tags.add(clean_tag)
                            tag_groups[clean_tag].append(res)

        dpi = page.dpi_bucket
        if dpi is None and ev is not None:
            dpi_ev = ev.get("dpi_bucket")
            if isinstance(dpi_ev, str) and dpi_ev.strip():
                dpi = dpi_ev
        if isinstance(dpi, str) and dpi.strip():
            dpi_groups[dpi.strip()].append(res)

    if not (tuplet_groups or backend_groups or tag_groups or dpi_groups):
        return None

    by_tuplet_style = {
        k: _summarize_variance_group(tuplet_groups[k], include_tuplet_f1=True)
        for k in sorted(tuplet_groups)
    }
    if len(tuplet_groups) >= 2:
        ts_means = [
            sum(r.page.s_note for r in items) / len(items)
            for items in tuplet_groups.values()
        ]
        delta_tuplet_style: float | None = round(max(ts_means) - min(ts_means), 4)
        tf1_style_means = [
            sum(r.page.tuplet_f1 for r in items if r.page.tuplet_f1 is not None)
            / sum(1 for r in items if r.page.tuplet_f1 is not None)
            for items in tuplet_groups.values()
            if any(r.page.tuplet_f1 is not None for r in items)
        ]
        delta_tuplet_f1: float | None = (
            round(max(tf1_style_means) - min(tf1_style_means), 4)
            if len(tf1_style_means) >= 2
            else None
        )
    else:
        delta_tuplet_style = None
        delta_tuplet_f1 = None

    by_engraver_backend = {
        k: _summarize_variance_group(backend_groups[k])
        for k in sorted(backend_groups)
    }
    if len(backend_groups) >= 2:
        eb_means = [
            sum(r.page.s_note for r in items) / len(items)
            for items in backend_groups.values()
        ]
        delta_engraver_backend: float | None = round(max(eb_means) - min(eb_means), 4)
    else:
        delta_engraver_backend = None

    by_style_tag = {
        k: _summarize_variance_group(tag_groups[k])
        for k in sorted(tag_groups)
    }
    by_dpi_bucket = {
        k: _summarize_variance_group(dpi_groups[k])
        for k in sorted(dpi_groups)
    }

    breakdown: dict[str, Any] = {
        "by_tuplet_style": by_tuplet_style,
        "delta_tuplet_style": delta_tuplet_style,
        "by_engraver_backend": by_engraver_backend,
        "delta_engraver_backend": delta_engraver_backend,
        "by_style_tag": by_style_tag,
        "by_dpi_bucket": by_dpi_bucket,
    }
    if delta_tuplet_f1 is not None:
        breakdown["delta_tuplet_f1"] = delta_tuplet_f1
    return breakdown


def _percentile(sorted_vals: Sequence[float], p: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    k = (len(sorted_vals) - 1) * (p / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return sorted_vals[int(k)]
    return sorted_vals[f] * (c - k) + sorted_vals[c] * (k - f)


def build_report(
    pages: Sequence[PageMetrics],
    *,
    system_name: str = "unnamed-system",
    split: str = "dev-v1",
    benchmark_version: str = "1.0.0",
    adversarial: Mapping[str, Any] | None = None,
    telemetry: Mapping[str, Any] | None = None,
    n_boot: int = 1000,
    bootstrap_seed: int = 42,
    strict_missing_tiers: bool = False,
    allow_empty_nc: bool = False,
    provenance: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a canonical 4-layer report.json dictionary.

    Negative-control pages (explicit ``is_negative_control=True`` or legacy
    ``n_gt == 0 and m_gt == 0``) are strictly excluded from Q(P), NS, stratum
    scores, tier_weighted_ns, axes_macro, and human_utility, and are scored
    separately under ``nc_gate`` (Spec Section 2.4).
    """
    neg_pages = [p for p in pages if is_negative_control_page(p)]
    music_pages = [p for p in pages if not is_negative_control_page(p)]

    results = [compute_page_quality(p) for p in music_pages]
    stratum_scores, stratum_cfr = compute_stratum_scores(results)
    ns = compute_northstar_score(stratum_scores, stratum_cfr)
    ns_ci = compute_ns_bootstrap_ci(results, n_boot=n_boot, seed=bootstrap_seed)
    tier_weighted_ns = compute_tier_weighted_ns(
        results, strict_missing_tiers=strict_missing_tiers
    )
    paired_deltas = compute_paired_deltas(results)

    nc_metrics = compute_negative_control_metrics(
        neg_pages, allow_empty_nc=allow_empty_nc
    )
    ns_nc = ns.ns_score * (1.0 - 0.25 * nc_metrics["nmhr"])
    nc_gate = {
        "n_pages": nc_metrics["n_pages"],
        "nc_fp": nc_metrics["nc_fp"],
        "nc_total_fp": nc_metrics["nc_total_fp"],
        "nc_minor_fp_pages": nc_metrics["nc_minor_fp_pages"],
        "nc_runaway_fp_pages": nc_metrics["nc_runaway_fp_pages"],
        "nmhr": round(nc_metrics["nmhr"], 4),
        "nc_pass": nc_metrics["nc_pass"],
        "status": nc_metrics["status"],
        "ns_nc": round(ns_nc, 4),
    }

    n = len(results)
    if n > 0:
        s_note_m = sum(r.page.s_note for r in results) / n
        s_struct_m = sum(r.page.s_struct for r in results) / n
        s_expr_m = sum(r.page.s_expr for r in results) / n
        s_play_m = sum(r.page.s_play for r in results) / n
        wfpp_sorted = sorted(r.effective_wfpp for r in results)
        ntsr_vals = [r.ntsr for r in results]
        median_wfpp = _percentile(wfpp_sorted, 50.0)
        p90_wfpp = _percentile(wfpp_sorted, 90.0)
        p99_wfpp = _percentile(wfpp_sorted, 99.0)
        mean_ntsr = sum(ntsr_vals) / n
        nupr = compute_nupr(ntsr_vals)
    else:
        s_note_m = s_struct_m = s_expr_m = s_play_m = 0.0
        median_wfpp = p90_wfpp = p99_wfpp = mean_ntsr = nupr = 0.0

    # Layer 2: 6x4 matrix (music pages only)
    matrix: dict[str, dict[str, dict[str, Any]]] = {}
    for t in TIERS:
        matrix[t] = {}
        for d in DOMAINS:
            cell = [r for r in results if r.page.tier == t and r.page.domain == d]
            if cell:
                cell_wfpp = sorted(r.effective_wfpp for r in cell)
                matrix[t][d] = {
                    "mean_q": round(sum(r.q_score for r in cell) / len(cell), 4),
                    "median_wfpp": round(_percentile(cell_wfpp, 50.0), 4),
                    "count": len(cell),
                }
            else:
                matrix[t][d] = {"mean_q": None, "median_wfpp": None, "count": 0}

    # Layer 3: 8-bucket error taxonomy (mean across pages with non-zero error mass)
    bucket_sums: dict[str, float] = {k: 0.0 for k in ERROR_BUCKET_KEYS}
    bucket_counts = 0
    for r in results:
        if r.page.error_buckets:
            page_vals = {
                k: float(r.page.error_buckets.get(k, 0.0))
                for k in ERROR_BUCKET_KEYS
            }
            if sum(page_vals.values()) > 0.0:
                bucket_counts += 1
                for k in ERROR_BUCKET_KEYS:
                    bucket_sums[k] += page_vals[k]
    layer3 = {
        k: round(bucket_sums[k] / bucket_counts, 4) if bucket_counts > 0 else 0.0
        for k in ERROR_BUCKET_KEYS
    }

    # Layer 4: Worst-10 and Best-10 forensic roster (music pages only)
    sorted_by_q = sorted(results, key=lambda r: (r.q_score, r.page.page_id))
    worst_pages = [
        {
            "page_id": r.page.page_id,
            "domain": r.page.domain,
            "q_score": round(r.q_score, 4),
            "wfpp": round(r.effective_wfpp, 4),
            "catastrophic_failure": r.catastrophic_failure,
        }
        for r in sorted_by_q[:10]
    ]
    best_pages = [
        {
            "page_id": r.page.page_id,
            "domain": r.page.domain,
            "q_score": round(r.q_score, 4),
            "wfpp": round(r.effective_wfpp, 4),
            "catastrophic_failure": r.catastrophic_failure,
        }
        for r in reversed(sorted_by_q[-10:])
    ]

    latencies = sorted(p.latency_s for p in pages if p.latency_s is not None)
    eff = {
        "median_latency_s": round(_percentile(latencies, 50.0), 4) if latencies else None,
        "p95_latency_s": round(_percentile(latencies, 95.0), 4) if latencies else None,
        "peak_memory_gb": (telemetry or {}).get("peak_memory_gb"),
        "parameter_count": (telemetry or {}).get("parameter_count"),
    }

    adv_scorecard = dict(adversarial) if adversarial else {}
    if neg_pages and "non_music_fp_count" not in adv_scorecard:
        adv_scorecard["non_music_fp_count"] = nc_metrics["nc_fp"]

    def _mean_non_null(attr: str) -> float | None:
        vals = [
            float(getattr(r.page, attr))
            for r in results
            if getattr(r.page, attr) is not None
        ]
        return round(sum(vals) / len(vals), 4) if vals else None

    axes_macro: dict[str, float | None] = {
        "s_note": round(s_note_m, 4),
        "s_struct": round(s_struct_m, 4),
        "s_expr": round(s_expr_m, 4),
        "s_play": round(s_play_m, 4),
        "s_expr_music": _mean_non_null("s_expr_music"),
        "s_expr_text": _mean_non_null("s_expr_text"),
        "s_expr_text_nonempty": None,
        "harm_f1": _mean_non_null("harm_f1"),
        "harm_bar_f1": _mean_non_null("harm_bar_f1"),
        "harm_bag_f1": _mean_non_null("harm_bag_f1"),
        "text_lyric_f1": _mean_non_null("text_lyric_f1"),
        "text_words_f1": _mean_non_null("text_words_f1"),
        "text_tempo_f1": _mean_non_null("text_tempo_f1"),
        "text_rehearsal_f1": _mean_non_null("text_rehearsal_f1"),
        "figured_bass_f1": _mean_non_null("figured_bass_f1"),
        "meta_f1": _mean_non_null("meta_f1"),
    }
    expr_text_nonempty_vals = [
        r.page.s_expr_text
        for r in results
        if r.page.s_expr_text is not None
        and (
            (r.page.n_gt_text is not None and r.page.n_gt_text > 0)
            or r.page.s_expr_text < 1.0
            or any(
                f is not None
                for f in (
                    r.page.text_lyric_f1,
                    r.page.text_words_f1,
                    r.page.text_tempo_f1,
                    r.page.text_rehearsal_f1,
                    r.page.harm_f1,
                    r.page.part_name_f1,
                    r.page.meta_f1,
                )
            )
        )
    ]
    if expr_text_nonempty_vals:
        axes_macro["s_expr_text_nonempty"] = round(
            sum(expr_text_nonempty_vals) / len(expr_text_nonempty_vals), 4
        )
    harm_pages_gt = sum(
        1 for r in results if r.page.n_gt_harm is not None and r.page.n_gt_harm > 0
    )
    harm_pages_eval = sum(
        1
        for r in results
        if r.page.harm_f1 is not None
        or r.page.harm_bar_f1 is not None
        or r.page.harm_bag_f1 is not None
    )
    harmony_telemetry = {
        "harm_f1": axes_macro["harm_f1"],
        "harm_bar_f1": axes_macro["harm_bar_f1"],
        "harm_bag_f1": axes_macro["harm_bag_f1"],
        "harm_pages_gt": harm_pages_gt,
        "harm_pages_eval": harm_pages_eval,
    }
    text_pages_gt = sum(
        1 for r in results if r.page.n_gt_text is not None and r.page.n_gt_text > 0
    )
    text_telemetry = {
        "lyric_f1": axes_macro["text_lyric_f1"],
        "words_f1": axes_macro["text_words_f1"],
        "tempo_f1": axes_macro["text_tempo_f1"],
        "rehearsal_f1": axes_macro["text_rehearsal_f1"],
        "harm_f1": axes_macro["harm_f1"],
        "harm_bar_f1": axes_macro["harm_bar_f1"],
        "harm_bag_f1": axes_macro["harm_bag_f1"],
        "figured_bass_f1": axes_macro["figured_bass_f1"],
        "pedal_f1": _mean_non_null("pedal_f1"),
        "volta_f1": _mean_non_null("volta_f1"),
        "part_name_f1": _mean_non_null("part_name_f1"),
        "meta_title_f1": _mean_non_null("meta_title_f1"),
        "meta_author_f1": _mean_non_null("meta_author_f1"),
        "meta_copyright_f1": _mean_non_null("meta_copyright_f1"),
        "meta_f1": axes_macro["meta_f1"],
        "text_pages_gt": text_pages_gt,
    }

    # Layer 4: Catastrophic Failure Rate by reason across music pages
    cf_reason_counts: dict[str, int] = {k: 0 for k in CF_REASON_KEYS}
    for r in results:
        for reason in r.cf_reasons:
            cf_reason_counts[reason] = cf_reason_counts.get(reason, 0) + 1
    cfr_by_reason: dict[str, float] = {
        k: round(cf_reason_counts[k] / n, 4) if n > 0 else 0.0
        for k in cf_reason_counts
    }

    report: dict[str, Any] = {
        "schema_version": "1.0.0",
        "benchmark_version": benchmark_version,
        "split": split,
        "system_name": system_name,
        "nc_gate": nc_gate,
        "harmony_telemetry": harmony_telemetry,
        "text_telemetry": text_telemetry,
        "layer1_headline": {
            "ns_score": round(ns.ns_score, 4),
            "ns_ci95": (
                [round(ns_ci[0], 4), round(ns_ci[1], 4)]
                if ns_ci is not None
                else None
            ),
            "tier_weighted_ns": round(tier_weighted_ns, 4),
            "m_geom": round(ns.m_geom, 4),
            "worst_stratum_q": round(ns.worst_stratum_q, 4),
            "cfr_max": round(ns.cfr_max, 4),
            "stratum_scores": {d: round(stratum_scores[d], 4) for d in DOMAINS},
            "stratum_cfr": {d: round(stratum_cfr[d], 4) for d in DOMAINS},
            "axes_macro": axes_macro,
            "human_utility": {
                "median_wfpp": round(median_wfpp, 4),
                "p90_wfpp": round(p90_wfpp, 4),
                "p99_wfpp": round(p99_wfpp, 4),
                "mean_ntsr": round(mean_ntsr, 4),
                "nupr": round(nupr, 4),
            },
        },
        "layer2_matrix_and_deltas": {
            "tier_domain_matrix": matrix,
            "paired_deltas": {
                k: (round(v, 4) if v is not None else None)
                for k, v in paired_deltas.items()
            },
            "adversarial_scorecard": adv_scorecard,
        },
        "layer3_error_taxonomy": layer3,
        "layer4_forensic_pack": {
            "worst_pages": worst_pages,
            "best_pages": best_pages,
            "cfr_by_reason": cfr_by_reason,
            "efficiency_telemetry": eff,
        },
    }
    if provenance is not None:
        report["provenance"] = dict(provenance)
    ev_breakdown = compute_engraving_variance_breakdown(results)
    if ev_breakdown:
        report["engraving_variance_breakdown"] = ev_breakdown
    return report

"""Stdlib manifest, split-disjointness, governance, and report validator.

Zero external dependencies (Python 3.10+ standard library only).
Enforces OMR-NorthStar schema bounds and governance rules:
  - Strict permissive license allowlist (zero CC-BY-NC or proprietary licenses).
  - <= 15% max share per engraver on CDR (when >= 10 CDR pages).
  - Zero work_id overlap across dev/test splits.
  - Zero writer_id / copyist overlap on HWM across splits.
  - Mandatory canary string presence on dev manifests.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any, Mapping, Sequence

from .scoring import CF_REASON_KEYS, DOMAINS, ERROR_BUCKET_KEYS, TIERS

PERMISSIVE_LICENSES: frozenset[str] = frozenset(
    {
        "CC0-1.0",
        "PDM-1.0",
        "CC-BY-4.0",
        "MIT",
        "BSD-3-Clause",
        "Apache-2.0",
    }
)
NC_EVAL_ONLY_LICENSES: frozenset[str] = frozenset(
    {
        "CC-BY-NC-4.0",
        "CC-BY-NC-SA-4.0",
        "CC-BY-NC-3.0",
    }
)
VALID_TRACKS: frozenset[str] = frozenset({"core_permissive", "research_nc_eval_only"})
LEGACY_PD_ALIASES: frozenset[str] = frozenset({"Public-Domain"})

VALID_VISUAL_TIERS: frozenset[str] = frozenset({"E", "M", "H", "B"})
VALID_VISUAL_SEVERITIES: frozenset[str] = frozenset({"V1", "V2", "V3", "V4"})
VALID_ERAS: frozenset[str] = frozenset({"<=18c", "19c", "20c_21c"})
VALID_ERA_SUB_BUCKETS: frozenset[str] = frozenset(
    {"<=18c", "19c", "early_20c_1900_1959", "contemporary_1960_2026"}
)
VALID_DPI_BUCKETS: frozenset[str] = frozenset(
    {
        "dpi_72_110",
        "dpi_115_145",
        "dpi_150_185",
        "dpi_190_240",
        "dpi_250_300",
        "dpi_gt_300",
        "sensor_24_48mp",
    }
)
VALID_PAIRED_PROTOCOLS: frozenset[str] = frozenset({"A", "B", "C", "D1", "D2", "D3", "E"})
VALID_GT_VERIFICATION: frozenset[str] = frozenset(
    {"born_digital_canonical", "double_blind_human_adjudicated"}
)
VALID_REPERTOIRE_STRATA: frozenset[str] = frozenset(
    {
        "T1.1", "T1.2", "T1.3", "T1.4",
        "T2.1", "T2.2", "T2.3", "T2.4",
        "T3.1", "T3.2", "T3.3", "T3.4", "T3.5", "T3.6", "T3.7",
    }
)
VALID_BIT_DEPTHS: frozenset[int] = frozenset({1, 8, 16, 24, 32})
VALID_STRESS_FAMILIES: frozenset[str] = frozenset(
    {"1A", "1B", "1C", "2A", "2B", "2C", "3A", "3B", "3C"}
)
_FRESH_SPLIT_RE = re.compile(r"^fresh-[0-9]{4}$")
_SHA256_HEX_RE = re.compile(r"^[0-9a-fA-F]{64}$")
_ENGRAVER_SUFFIX_RE = re.compile(r"\s*\([^)]*\)\s*$")
VALID_NC_STATUSES: frozenset[str] = frozenset({"PASS", "FAIL", "INCONCLUSIVE"})


def _normalize_engraver_name(name: str) -> str:
    """Normalize engraver name by stripping trailing parenthetical font suffixes.

    E.g., ``'MuseScore 4 (Leland)'`` -> ``'MuseScore 4'``.
    """
    stripped = name.strip()
    base = _ENGRAVER_SUFFIX_RE.sub("", stripped).strip()
    return base if base else stripped

REQUIRED_PAGE_FIELDS: tuple[str, ...] = (
    "page_id",
    "work_id",
    "split",
    "domain",
    "complexity_tier",
    "visual_tier",
    "repertoire_stratum",
    "geometry",
    "photometry",
    "optics_codec",
    "provenance",
    "license",
)

CDR_ENGRAVER_MAX_SHARE: float = 0.15
CDR_ENGRAVER_MIN_PAGES: int = 10


def _is_valid_split(split: Any) -> bool:
    if not isinstance(split, str):
        return False
    return split in {"dev-v1", "test-v1", "fresh"} or bool(_FRESH_SPLIT_RE.match(split))


def _is_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val)


def _extract_pages(manifest_or_pages: Mapping[str, Any] | Sequence[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    if isinstance(manifest_or_pages, Mapping):
        pages = manifest_or_pages.get("pages", [])
        return list(pages) if isinstance(pages, Sequence) and not isinstance(pages, (str, bytes)) else []
    if isinstance(manifest_or_pages, Sequence) and not isinstance(manifest_or_pages, (str, bytes)):
        return list(manifest_or_pages)
    return []


def validate_page_records(
    records: Sequence[Mapping[str, Any]],
    *,
    expected_split: str | None = None,
    expected_track: str | None = None,
    manifest_eval_only: bool | None = None,
    allow_legacy_pd: bool = False,
) -> list[str]:
    """Validate page metadata records and single-split governance rules."""
    errors: list[str] = []
    seen_ids: set[str] = set()
    base_permissive = (
        PERMISSIVE_LICENSES | LEGACY_PD_ALIASES if allow_legacy_pd else PERMISSIVE_LICENSES
    )
    cdr_pages: list[Mapping[str, Any]] = []

    for idx, rec in enumerate(records):
        prefix = f"record[{idx}]"
        if not isinstance(rec, Mapping):
            errors.append(f"{prefix}: expected object, got {type(rec).__name__}")
            continue

        raw_is_neg = rec.get("is_negative_control", False)
        if "is_negative_control" in rec and not isinstance(raw_is_neg, bool):
            errors.append(f"{prefix}: is_negative_control must be boolean, got {raw_is_neg!r}")
            is_neg = False
        else:
            is_neg = bool(raw_is_neg)

        for req in REQUIRED_PAGE_FIELDS:
            if req not in rec:
                errors.append(f"{prefix}: missing required field '{req}'")
        if "staff_space_px" not in rec:
            if not is_neg:
                errors.append(f"{prefix}: missing required field 'staff_space_px'")

        pid = rec.get("page_id")
        if not isinstance(pid, str) or not pid.strip():
            errors.append(f"{prefix}: invalid page_id {pid!r}")
        elif pid in seen_ids:
            errors.append(f"{prefix}: duplicate page_id '{pid}'")
        else:
            seen_ids.add(pid)

        wid = rec.get("work_id")
        if not isinstance(wid, str) or not wid.strip():
            errors.append(f"{prefix}: invalid work_id {wid!r}")

        sp = rec.get("split")
        if not _is_valid_split(sp):
            errors.append(f"{prefix}: invalid split {sp!r}")
        elif expected_split is not None and sp != expected_split:
            errors.append(f"{prefix}: page split {sp!r} does not match manifest split {expected_split!r}")

        dom = rec.get("domain")
        if not isinstance(dom, str) or dom not in DOMAINS:
            errors.append(f"{prefix}: invalid domain {dom!r}")
        elif dom == "CDR":
            cdr_pages.append(rec)

        ct = rec.get("complexity_tier")
        if not isinstance(ct, str) or ct not in TIERS:
            errors.append(f"{prefix}: invalid complexity_tier {ct!r}")

        vt = rec.get("visual_tier")
        if not isinstance(vt, str) or vt not in VALID_VISUAL_TIERS:
            errors.append(f"{prefix}: invalid visual_tier {vt!r}")

        if "visual_severity" in rec and rec["visual_severity"] is not None:
            vs = rec["visual_severity"]
            if not isinstance(vs, str) or vs not in VALID_VISUAL_SEVERITIES:
                errors.append(f"{prefix}: invalid visual_severity {vs!r}")

        if "era" in rec and rec["era"] is not None:
            era = rec["era"]
            if not isinstance(era, str) or era not in VALID_ERAS:
                errors.append(f"{prefix}: invalid era {era!r}")

        if "era_sub_bucket" in rec and rec["era_sub_bucket"] is not None:
            esb = rec["era_sub_bucket"]
            if not isinstance(esb, str) or esb not in VALID_ERA_SUB_BUCKETS:
                errors.append(f"{prefix}: invalid era_sub_bucket {esb!r}")

        if "dpi_bucket" in rec and rec["dpi_bucket"] is not None:
            db = rec["dpi_bucket"]
            if not isinstance(db, str) or db not in VALID_DPI_BUCKETS:
                errors.append(f"{prefix}: invalid dpi_bucket {db!r}")

        if "capture_artifacts" in rec:
            ca = rec["capture_artifacts"]
            if not isinstance(ca, Sequence) or isinstance(ca, (str, bytes)):
                errors.append(f"{prefix}: capture_artifacts must be a list")
            else:
                seen_ca: set[str] = set()
                for item in ca:
                    if not isinstance(item, str) or not item.strip():
                        errors.append(
                            f"{prefix}: capture_artifacts entries must be non-empty strings, got {item!r}"
                        )
                    elif item in seen_ca:
                        errors.append(
                            f"{prefix}: duplicate capture_artifacts entry {item!r}"
                        )
                    else:
                        seen_ca.add(item)

        rs = rec.get("repertoire_stratum")
        if not isinstance(rs, str) or rs not in VALID_REPERTOIRE_STRATA:
            errors.append(f"{prefix}: invalid repertoire_stratum {rs!r}")

        if "paired_protocol" in rec and rec["paired_protocol"] is not None:
            pp = rec["paired_protocol"]
            if not isinstance(pp, str) or pp not in VALID_PAIRED_PROTOCOLS:
                errors.append(f"{prefix}: invalid paired_protocol {pp!r}")

        if "stress_test_families" in rec and rec["stress_test_families"] is not None:
            stf = rec["stress_test_families"]
            if not isinstance(stf, Sequence) or isinstance(stf, (str, bytes)):
                errors.append(f"{prefix}: stress_test_families must be a list")
            else:
                for fam in stf:
                    if not isinstance(fam, str) or fam not in VALID_STRESS_FAMILIES:
                        errors.append(f"{prefix}: invalid stress_test_families entry {fam!r}")

        if "human_agreement_score" in rec and rec["human_agreement_score"] is not None:
            has_val = rec["human_agreement_score"]
            if not _is_number(has_val) or not (0.0 <= float(has_val) <= 1.0):
                errors.append(f"{prefix}: human_agreement_score must be in [0, 1], got {has_val!r}")

        if "staff_space_px" in rec:
            ss = rec["staff_space_px"]
            if ss is None:
                if not is_neg:
                    errors.append(f"{prefix}: staff_space_px cannot be null on non-negative-control music pages")
            elif not isinstance(ss, Mapping) or "median" not in ss:
                errors.append(f"{prefix}: staff_space_px must be an object with 'median'")
            else:
                med = ss["median"]
                if not _is_number(med) or (float(med) <= 0.0 and not is_neg) or float(med) < 0.0:
                    errors.append(f"{prefix}: invalid staff_space_px.median {med!r}")

        geom = rec.get("geometry")
        if isinstance(geom, Mapping):
            rot = geom.get("rotation_deg")
            if not _is_number(rot) or not (-180.0 <= float(rot) <= 180.0):
                errors.append(f"{prefix}: geometry.rotation_deg out of [-180, 180]: {rot!r}")
            for kfield in ("keystone_x_deg", "keystone_y_deg"):
                kv = geom.get(kfield)
                if not _is_number(kv) or not (-60.0 <= float(kv) <= 60.0):
                    errors.append(f"{prefix}: geometry.{kfield} out of [-60, 60]: {kv!r}")
        elif "geometry" in rec:
            errors.append(f"{prefix}: geometry must be an object")

        phot = rec.get("photometry")
        if isinstance(phot, Mapping):
            wc = phot.get("weber_contrast")
            if not _is_number(wc) or not (0.0 <= float(wc) <= 1.0):
                errors.append(f"{prefix}: photometry.weber_contrast out of [0, 1]: {wc!r}")
            ev = phot.get("illumination_gradient_ev")
            if not _is_number(ev) or float(ev) < 0.0:
                errors.append(f"{prefix}: photometry.illumination_gradient_ev must be >= 0: {ev!r}")
            if "bleed_through_alpha" in phot:
                bta = phot["bleed_through_alpha"]
                if not _is_number(bta) or not (0.0 <= float(bta) <= 1.0):
                    errors.append(
                        f"{prefix}: photometry.bleed_through_alpha out of [0, 1]: {bta!r}"
                    )
            if "specular_clip_area_pct" in phot:
                scap = phot["specular_clip_area_pct"]
                if not _is_number(scap) or not (0.0 <= float(scap) <= 100.0):
                    errors.append(
                        f"{prefix}: photometry.specular_clip_area_pct out of [0, 100]: {scap!r}"
                    )
        elif "photometry" in rec:
            errors.append(f"{prefix}: photometry must be an object")

        opt = rec.get("optics_codec")
        if isinstance(opt, Mapping):
            bs = opt.get("blur_sigma_px")
            if not _is_number(bs) or float(bs) < 0.0:
                errors.append(f"{prefix}: optics_codec.blur_sigma_px must be >= 0: {bs!r}")
            bd = opt.get("bit_depth")
            if not isinstance(bd, int) or isinstance(bd, bool) or bd not in VALID_BIT_DEPTHS:
                errors.append(f"{prefix}: optics_codec.bit_depth must be one of {sorted(VALID_BIT_DEPTHS)}, got {bd!r}")
            codec = opt.get("codec")
            if not isinstance(codec, str) or not codec.strip():
                errors.append(f"{prefix}: optics_codec.codec must be a non-empty string, got {codec!r}")
            if "quality_factor" in opt and opt["quality_factor"] is not None:
                qf = opt["quality_factor"]
                if not isinstance(qf, int) or isinstance(qf, bool) or not (1 <= qf <= 100):
                    errors.append(
                        f"{prefix}: optics_codec.quality_factor must be integer in [1, 100], got {qf!r}"
                    )
        elif "optics_codec" in rec:
            errors.append(f"{prefix}: optics_codec must be an object")

        prov = rec.get("provenance")
        if isinstance(prov, Mapping):
            st = prov.get("source_type")
            if not isinstance(st, str) or not st.strip():
                errors.append(f"{prefix}: provenance.source_type must be a non-empty string, got {st!r}")
            gtv = prov.get("gt_verification")
            if not isinstance(gtv, str) or gtv not in VALID_GT_VERIFICATION:
                errors.append(f"{prefix}: invalid provenance.gt_verification {gtv!r}")
            if "human_agreement_f1" in prov and prov["human_agreement_f1"] is not None:
                haf = prov["human_agreement_f1"]
                if not _is_number(haf) or not (0.0 <= float(haf) <= 1.0):
                    errors.append(
                        f"{prefix}: provenance.human_agreement_f1 must be in [0, 1], got {haf!r}"
                    )
        elif "provenance" in rec:
            errors.append(f"{prefix}: provenance must be an object")

        raw_track = rec.get("track")
        if raw_track is not None and (not isinstance(raw_track, str) or raw_track not in VALID_TRACKS):
            errors.append(f"{prefix}: invalid track {raw_track!r}")
            page_track = expected_track or "core_permissive"
        elif raw_track is not None and expected_track is not None and raw_track != expected_track:
            errors.append(
                f"{prefix}: page track {raw_track!r} does not match manifest track {expected_track!r}"
            )
            page_track = raw_track
        else:
            page_track = raw_track or expected_track or "core_permissive"

        page_eval_only = rec.get("eval_only")
        if "eval_only" in rec and not isinstance(page_eval_only, bool):
            errors.append(f"{prefix}: eval_only must be boolean, got {page_eval_only!r}")
            page_eval_only = None

        if page_track == "research_nc_eval_only":
            effective_eval_only = (
                page_eval_only if page_eval_only is not None else manifest_eval_only
            )
            if effective_eval_only is not True:
                errors.append(
                    f"{prefix}: governance: track 'research_nc_eval_only' requires eval_only=true "
                    "(strictly forbidden for training)"
                )
            allowed_licenses = base_permissive | NC_EVAL_ONLY_LICENSES
        else:
            allowed_licenses = base_permissive

        lic = rec.get("license")
        if isinstance(lic, Mapping):
            ml = lic.get("music_license")
            il = lic.get("image_license")
            if not isinstance(ml, str) or ml not in allowed_licenses:
                errors.append(
                    f"{prefix}: non-permissive music_license {ml!r} for track '{page_track}'"
                )
            if not isinstance(il, str) or il not in allowed_licenses:
                errors.append(
                    f"{prefix}: non-permissive image_license {il!r} for track '{page_track}'"
                )
        elif "license" in rec:
            errors.append(f"{prefix}: license must be an object")

    # Governance rule: <= 15% max share per engraver on CDR (when >= 10 CDR pages)
    if len(cdr_pages) >= CDR_ENGRAVER_MIN_PAGES:
        engraver_counts: Counter[str] = Counter()
        for rec in cdr_pages:
            prov = rec.get("provenance")
            eng = None
            if isinstance(prov, Mapping):
                eng = prov.get("engraver_or_publisher")
            if not eng:
                eng = rec.get("engraver")
            if isinstance(eng, str) and eng.strip():
                engraver_counts[_normalize_engraver_name(eng)] += 1
        total_cdr = len(cdr_pages)
        for eng, count in sorted(engraver_counts.items()):
            share = count / total_cdr
            if share > CDR_ENGRAVER_MAX_SHARE + 1e-12:
                errors.append(
                    f"governance: CDR engraver '{eng}' share {share * 100:.1f}% "
                    f"({count}/{total_cdr}) exceeds {CDR_ENGRAVER_MAX_SHARE * 100:.0f}% cap"
                )

    return errors


def validate_manifest(
    manifest: Mapping[str, Any] | Sequence[Mapping[str, Any]],
    *,
    allow_legacy_pd: bool = False,
) -> list[str]:
    """Validate a full manifest object (or bare list of page records)."""
    errors: list[str] = []
    expected_split: str | None = None
    expected_track: str | None = None
    manifest_eval_only: bool | None = None

    if isinstance(manifest, Mapping):
        for req in ("schema_version", "benchmark_version", "split", "pages"):
            if req not in manifest:
                errors.append(f"manifest: missing required field '{req}'")
        if "schema_version" in manifest and manifest["schema_version"] != "1.0.0":
            errors.append(f"manifest: unsupported schema_version {manifest['schema_version']!r}")
        if "benchmark_version" in manifest:
            bv = manifest["benchmark_version"]
            if not isinstance(bv, str) or not bv.strip():
                errors.append(f"manifest: benchmark_version must be a non-empty string, got {bv!r}")
        if "split" in manifest:
            sp = manifest["split"]
            if not _is_valid_split(sp):
                errors.append(f"manifest: invalid split {sp!r}")
            else:
                expected_split = sp
                if sp.startswith("dev"):
                    canary = manifest.get("canary")
                    if not isinstance(canary, str) or not canary.strip():
                        errors.append(
                            f"governance: dev manifest ('{sp}') must include a non-empty 'canary' string"
                        )
        raw_track = manifest.get("track")
        if raw_track is not None:
            if not isinstance(raw_track, str) or raw_track not in VALID_TRACKS:
                errors.append(f"manifest: invalid track {raw_track!r}")
            else:
                expected_track = raw_track
        if "eval_only" in manifest:
            if not isinstance(manifest["eval_only"], bool):
                errors.append(f"manifest: eval_only must be boolean, got {manifest['eval_only']!r}")
            else:
                manifest_eval_only = manifest["eval_only"]
        if expected_track == "research_nc_eval_only" and manifest_eval_only is not True:
            errors.append(
                "governance: manifest with track 'research_nc_eval_only' must set eval_only=true "
                "(strictly forbidden for training)"
            )

        pages = manifest.get("pages")
        if not isinstance(pages, Sequence) or isinstance(pages, (str, bytes)):
            errors.append("manifest: 'pages' must be a list")
            return errors
        errors.extend(
            validate_page_records(
                pages,
                expected_split=expected_split,
                expected_track=expected_track,
                manifest_eval_only=manifest_eval_only,
                allow_legacy_pd=allow_legacy_pd,
            )
        )
        return errors

    if isinstance(manifest, Sequence) and not isinstance(manifest, (str, bytes)):
        return validate_page_records(manifest, allow_legacy_pd=allow_legacy_pd)

    return [f"manifest: expected object or list, got {type(manifest).__name__}"]


def validate_disjoint_splits(
    dev_manifest: Mapping[str, Any] | Sequence[Mapping[str, Any]],
    test_manifest: Mapping[str, Any] | Sequence[Mapping[str, Any]],
) -> list[str]:
    """Enforce zero-leakage disjointness between dev and test manifests.

    Checks:
      - Zero page_id overlap across splits.
      - Zero work_id overlap across splits.
      - Zero writer_id / copyist overlap on HWM across splits.
    """
    errors: list[str] = []
    dev_pages = _extract_pages(dev_manifest)
    test_pages = _extract_pages(test_manifest)

    dev_page_ids = {str(p["page_id"]) for p in dev_pages if isinstance(p, Mapping) and p.get("page_id")}
    test_page_ids = {str(p["page_id"]) for p in test_pages if isinstance(p, Mapping) and p.get("page_id")}
    shared_pages = sorted(dev_page_ids & test_page_ids)
    if shared_pages:
        errors.append(f"governance: overlapping page_id(s) across splits: {', '.join(shared_pages)}")

    dev_works = {str(p["work_id"]) for p in dev_pages if isinstance(p, Mapping) and p.get("work_id")}
    test_works = {str(p["work_id"]) for p in test_pages if isinstance(p, Mapping) and p.get("work_id")}
    shared_works = sorted(dev_works & test_works)
    if shared_works:
        errors.append(f"governance: overlapping work_id(s) across splits: {', '.join(shared_works)}")

    def _hwm_writers(pages: Sequence[Mapping[str, Any]]) -> set[str]:
        writers: set[str] = set()
        for p in pages:
            if not isinstance(p, Mapping) or p.get("domain") != "HWM":
                continue
            prov = p.get("provenance")
            wid = prov.get("writer_id") if isinstance(prov, Mapping) else None
            if not wid:
                wid = p.get("writer_id")
            if isinstance(wid, str) and wid.strip():
                writers.add(wid.strip())
        return writers

    shared_writers = sorted(_hwm_writers(dev_pages) & _hwm_writers(test_pages))
    if shared_writers:
        errors.append(
            f"governance: overlapping HWM writer_id(s) across splits: {', '.join(shared_writers)}"
        )

    def _rwp_devices(pages: Sequence[Mapping[str, Any]]) -> set[str]:
        devices: set[str] = set()
        for p in pages:
            if not isinstance(p, Mapping) or p.get("domain") != "RWP":
                continue
            prov = p.get("provenance")
            did = prov.get("capture_device_id") if isinstance(prov, Mapping) else None
            if not did:
                did = p.get("capture_device_id")
            if isinstance(did, str) and did.strip():
                devices.add(did.strip())
        return devices

    dev_devices = _rwp_devices(dev_pages)
    test_devices = _rwp_devices(test_pages)
    if test_devices:
        unseen_devices = test_devices - dev_devices
        unseen_share = len(unseen_devices) / len(test_devices)
        if unseen_share < 0.5 - 1e-12:
            errors.append(
                f"governance: RWP unseen capture_device_id share {unseen_share * 100:.1f}% "
                f"({len(unseen_devices)}/{len(test_devices)}) is below 50% minimum"
            )

    return errors


def validate_report(report: Mapping[str, Any]) -> list[str]:
    """Validate a canonical 4-layer report.json dictionary."""
    errors: list[str] = []
    if not isinstance(report, Mapping):
        return [f"report: expected object, got {type(report).__name__}"]

    required_top = (
        "schema_version",
        "benchmark_version",
        "split",
        "system_name",
        "layer1_headline",
        "layer2_matrix_and_deltas",
        "layer3_error_taxonomy",
        "layer4_forensic_pack",
    )
    for req in required_top:
        if req not in report:
            errors.append(f"report: missing required field '{req}'")

    if "schema_version" in report and report["schema_version"] != "1.0.0":
        errors.append(f"report: invalid schema_version {report['schema_version']!r}")

    if "benchmark_version" in report and (
        not isinstance(report["benchmark_version"], str) or not report["benchmark_version"].strip()
    ):
        errors.append("report: benchmark_version must be a non-empty string")

    if "split" in report and not _is_valid_split(report["split"]):
        errors.append(f"report: invalid split {report['split']!r}")

    if "system_name" in report and (
        not isinstance(report["system_name"], str) or not report["system_name"].strip()
    ):
        errors.append("report: system_name must be a non-empty string")

    for sha_field in ("omr_northstar_git_sha", "sheet_music_converter_git_sha"):
        if sha_field in report and report[sha_field] is not None:
            sha_val = report[sha_field]
            if not isinstance(sha_val, str) or not sha_val.strip():
                errors.append(f"report: {sha_field} must be a non-empty string or null")

    # Layer 1
    l1 = report.get("layer1_headline")
    if isinstance(l1, Mapping):
        for field_name in ("ns_score", "m_geom", "worst_stratum_q"):
            v = l1.get(field_name)
            if not _is_number(v) or not (0.0 <= float(v) <= 100.0):
                errors.append(f"layer1_headline.{field_name}: must be in [0, 100], got {v!r}")
        if l1.get("tier_weighted_ns") is not None:
            tw = l1["tier_weighted_ns"]
            if not _is_number(tw) or not (0.0 <= float(tw) <= 100.0):
                errors.append(f"layer1_headline.tier_weighted_ns: must be in [0, 100], got {tw!r}")
        if l1.get("ns_ci95") is not None:
            ci = l1["ns_ci95"]
            if (
                not isinstance(ci, Sequence)
                or isinstance(ci, (str, bytes))
                or len(ci) != 2
                or not _is_number(ci[0])
                or not _is_number(ci[1])
                or not (0.0 <= float(ci[0]) <= 100.0)
                or not (0.0 <= float(ci[1]) <= 100.0)
                or float(ci[0]) > float(ci[1])
            ):
                errors.append(
                    f"layer1_headline.ns_ci95: must be [lo, hi] in [0, 100] with lo <= hi, got {ci!r}"
                )
        cfr_max = l1.get("cfr_max")
        if not _is_number(cfr_max) or not (0.0 <= float(cfr_max) <= 1.0):
            errors.append(f"layer1_headline.cfr_max: must be in [0, 1], got {cfr_max!r}")

        ss = l1.get("stratum_scores")
        if not isinstance(ss, Mapping):
            errors.append("layer1_headline.stratum_scores: must be an object")
        else:
            for d in DOMAINS:
                v = ss.get(d)
                if not _is_number(v) or not (0.0 <= float(v) <= 100.0):
                    errors.append(f"layer1_headline.stratum_scores.{d}: must be in [0, 100], got {v!r}")

        scfr = l1.get("stratum_cfr")
        if not isinstance(scfr, Mapping):
            errors.append("layer1_headline.stratum_cfr: must be an object")
        else:
            for d in DOMAINS:
                v = scfr.get(d)
                if not _is_number(v) or not (0.0 <= float(v) <= 1.0):
                    errors.append(f"layer1_headline.stratum_cfr.{d}: must be in [0, 1], got {v!r}")

        ax = l1.get("axes_macro")
        if not isinstance(ax, Mapping):
            errors.append("layer1_headline.axes_macro: must be an object")
        else:
            required_ax = ("s_note", "s_struct", "s_expr", "s_play")
            optional_ax = (
                "s_expr_music",
                "s_expr_text",
                "s_expr_text_nonempty",
                "harm_f1",
                "harm_bar_f1",
                "harm_bag_f1",
                "text_lyric_f1",
                "text_words_f1",
                "text_tempo_f1",
                "text_rehearsal_f1",
                "figured_bass_f1",
                "meta_f1",
            )
            allowed_ax = set(required_ax) | set(optional_ax)
            for ak in ax:
                if ak not in allowed_ax:
                    errors.append(f"layer1_headline.axes_macro: unknown field {ak!r}")
            for k in required_ax:
                v = ax.get(k)
                if not _is_number(v) or not (0.0 <= float(v) <= 1.0):
                    errors.append(f"layer1_headline.axes_macro.{k}: must be in [0, 1], got {v!r}")
            for k in optional_ax:
                if k in ax and ax[k] is not None:
                    v = ax[k]
                    if not _is_number(v) or not (0.0 <= float(v) <= 1.0):
                        errors.append(f"layer1_headline.axes_macro.{k}: must be in [0, 1], got {v!r}")

        hu = l1.get("human_utility")
        if not isinstance(hu, Mapping):
            errors.append("layer1_headline.human_utility: must be an object")
        else:
            for k in ("median_wfpp", "p90_wfpp", "p99_wfpp"):
                v = hu.get(k)
                if not _is_number(v) or float(v) < 0.0:
                    errors.append(f"layer1_headline.human_utility.{k}: must be >= 0, got {v!r}")
            ntsr = hu.get("mean_ntsr")
            if not _is_number(ntsr) or float(ntsr) > 1.0:
                errors.append(f"layer1_headline.human_utility.mean_ntsr: must be <= 1, got {ntsr!r}")
            nupr = hu.get("nupr")
            if not _is_number(nupr) or not (0.0 <= float(nupr) <= 1.0):
                errors.append(f"layer1_headline.human_utility.nupr: must be in [0, 1], got {nupr!r}")
    elif "layer1_headline" in report:
        errors.append("report: layer1_headline must be an object")

    # Layer 2
    l2 = report.get("layer2_matrix_and_deltas")
    if isinstance(l2, Mapping):
        tdm = l2.get("tier_domain_matrix")
        if not isinstance(tdm, Mapping):
            errors.append("layer2_matrix_and_deltas.tier_domain_matrix: must be an object")
        else:
            for req_t in TIERS:
                if req_t not in tdm:
                    errors.append(
                        f"layer2_matrix_and_deltas.tier_domain_matrix: missing tier '{req_t}'"
                    )
            for tk, row in tdm.items():
                if tk not in TIERS:
                    errors.append(
                        f"layer2_matrix_and_deltas.tier_domain_matrix: unknown tier {tk!r}"
                    )
                    continue
                row_prefix = f"layer2_matrix_and_deltas.tier_domain_matrix.{tk}"
                if not isinstance(row, Mapping):
                    errors.append(f"{row_prefix}: must be an object")
                    continue
                for req_d in DOMAINS:
                    if req_d not in row:
                        errors.append(f"{row_prefix}: missing domain '{req_d}'")
                for dk, cell in row.items():
                    if dk not in DOMAINS:
                        errors.append(f"{row_prefix}: unknown domain {dk!r}")
                        continue
                    cell_prefix = f"{row_prefix}.{dk}"
                    if not isinstance(cell, Mapping):
                        errors.append(f"{cell_prefix}: must be an object")
                        continue
                    for req_cf in ("mean_q", "median_wfpp", "count"):
                        if req_cf not in cell:
                            errors.append(f"{cell_prefix}: missing required field '{req_cf}'")
                    for extra_cf in cell:
                        if extra_cf not in {"mean_q", "median_wfpp", "count"}:
                            errors.append(f"{cell_prefix}: unknown field {extra_cf!r}")
                    if "mean_q" in cell and cell["mean_q"] is not None:
                        mq = cell["mean_q"]
                        if not _is_number(mq) or not (0.0 <= float(mq) <= 100.0):
                            errors.append(f"{cell_prefix}.mean_q: must be in [0, 100], got {mq!r}")
                    if "median_wfpp" in cell and cell["median_wfpp"] is not None:
                        mw = cell["median_wfpp"]
                        if not _is_number(mw) or float(mw) < 0.0:
                            errors.append(f"{cell_prefix}.median_wfpp: must be >= 0, got {mw!r}")
                    if "count" in cell:
                        cnt = cell["count"]
                        if not isinstance(cnt, int) or isinstance(cnt, bool) or cnt < 0:
                            errors.append(f"{cell_prefix}.count: must be integer >= 0, got {cnt!r}")
        pd = l2.get("paired_deltas")
        if not isinstance(pd, Mapping):
            errors.append("layer2_matrix_and_deltas.paired_deltas: must be an object")
        else:
            delta_bounds: dict[str, tuple[float, float]] = {
                "delta_engraver": (0.0, 100.0),
                "delta_photo": (-100.0, 100.0),
                "delta_handwriting": (-100.0, 100.0),
                "delta_hwm_photo": (-100.0, 100.0),
            }
            for dk, dv in pd.items():
                if dk not in delta_bounds:
                    errors.append(f"layer2_matrix_and_deltas.paired_deltas: unknown key {dk!r}")
                elif dv is not None:
                    lo, hi = delta_bounds[dk]
                    if not _is_number(dv) or not (lo <= float(dv) <= hi):
                        errors.append(
                            f"layer2_matrix_and_deltas.paired_deltas.{dk}: must be in [{lo:g}, {hi:g}], got {dv!r}"
                        )
    elif "layer2_matrix_and_deltas" in report:
        errors.append("report: layer2_matrix_and_deltas must be an object")

    # Layer 3
    l3 = report.get("layer3_error_taxonomy")
    if isinstance(l3, Mapping):
        l3_valid_nums: list[float] = []
        l3_has_invalid = False
        for k, v in l3.items():
            if not isinstance(k, str) or k not in ERROR_BUCKET_KEYS:
                errors.append(f"layer3_error_taxonomy: unknown bucket {k!r}")
                l3_has_invalid = True
            elif not _is_number(v) or not (0.0 <= float(v) <= 100.0):
                errors.append(f"layer3_error_taxonomy.{k}: must be in [0, 100], got {v!r}")
                l3_has_invalid = True
            else:
                l3_valid_nums.append(float(v))
        if not l3_has_invalid and l3_valid_nums:
            total_pct = sum(l3_valid_nums)
            if total_pct > 0.0 and abs(total_pct - 100.0) > 1.0:
                errors.append(
                    f"layer3_error_taxonomy: bucket percentages must sum to 100% (+/-1.0%) or all 0.0%, got {total_pct:.2f}%"
                )
    elif "layer3_error_taxonomy" in report:
        errors.append("report: layer3_error_taxonomy must be an object")

    def _validate_page_summary_list(items: Any, field_prefix: str) -> None:
        if not isinstance(items, Sequence) or isinstance(items, (str, bytes)):
            errors.append(f"{field_prefix}: must be a list")
            return
        for i, item in enumerate(items):
            ip = f"{field_prefix}[{i}]"
            if not isinstance(item, Mapping):
                errors.append(f"{ip}: must be an object")
                continue
            for req in ("page_id", "domain", "q_score", "wfpp", "catastrophic_failure"):
                if req not in item:
                    errors.append(f"{ip}: missing '{req}'")
            if "page_id" in item:
                ipid = item["page_id"]
                if not isinstance(ipid, str) or not ipid.strip():
                    errors.append(f"{ip}.page_id: must be a non-empty string, got {ipid!r}")
            if "work_id" in item:
                iwid = item["work_id"]
                if not isinstance(iwid, str) or not iwid.strip():
                    errors.append(f"{ip}.work_id: must be a non-empty string, got {iwid!r}")
            item_dom = item.get("domain")
            if not isinstance(item_dom, str) or item_dom not in DOMAINS:
                errors.append(f"{ip}: invalid domain {item_dom!r}")
            if "tier" in item:
                item_tier = item["tier"]
                if not isinstance(item_tier, str) or item_tier not in TIERS:
                    errors.append(f"{ip}: invalid tier {item_tier!r}")
            if "q_score" in item:
                qs = item["q_score"]
                if not _is_number(qs) or not (0.0 <= float(qs) <= 100.0):
                    errors.append(f"{ip}.q_score: must be finite in [0, 100], got {qs!r}")
            if "wfpp" in item:
                wf = item["wfpp"]
                if not _is_number(wf) or float(wf) < 0.0:
                    errors.append(f"{ip}.wfpp: must be finite >= 0, got {wf!r}")
            if "ntsr" in item:
                nt = item["ntsr"]
                if not _is_number(nt) or float(nt) > 1.0:
                    errors.append(f"{ip}.ntsr: must be finite <= 1, got {nt!r}")
            if "catastrophic_failure" in item and not isinstance(item["catastrophic_failure"], bool):
                errors.append(
                    f"{ip}.catastrophic_failure: must be boolean, got {item['catastrophic_failure']!r}"
                )
            if "cf_reasons" in item:
                cfr = item["cf_reasons"]
                if not isinstance(cfr, Sequence) or isinstance(cfr, (str, bytes)):
                    errors.append(f"{ip}.cf_reasons: must be a list")
                else:
                    for r_idx, r_val in enumerate(cfr):
                        if not isinstance(r_val, str):
                            errors.append(
                                f"{ip}.cf_reasons[{r_idx}]: must be a string, got {r_val!r}"
                            )

    # Layer 4
    l4 = report.get("layer4_forensic_pack")
    if isinstance(l4, Mapping):
        for roster in ("worst_pages", "best_pages"):
            _validate_page_summary_list(l4.get(roster), f"layer4_forensic_pack.{roster}")
        if "per_page_scores" in l4:
            _validate_page_summary_list(
                l4["per_page_scores"], "layer4_forensic_pack.per_page_scores"
            )
        if "cfr_by_reason" in l4:
            cbr = l4["cfr_by_reason"]
            if not isinstance(cbr, Mapping):
                errors.append("layer4_forensic_pack.cfr_by_reason: must be an object")
            else:
                for rk, rv in cbr.items():
                    if not isinstance(rk, str) or rk not in CF_REASON_KEYS:
                        errors.append(
                            f"layer4_forensic_pack.cfr_by_reason: unknown reason {rk!r}"
                        )
                    elif not _is_number(rv) or not (0.0 <= float(rv) <= 1.0):
                        errors.append(
                            f"layer4_forensic_pack.cfr_by_reason.{rk}: must be in [0, 1], got {rv!r}"
                        )
        if "metadata_slices" in l4:
            ms = l4["metadata_slices"]
            if not isinstance(ms, Mapping):
                errors.append("layer4_forensic_pack.metadata_slices: must be an object")
            else:
                allowed_slice_groups = {"by_era", "by_capture_artifact"}
                required_slice_fields = {
                    "count",
                    "mean_q",
                    "mean_s_note",
                    "mean_s_struct",
                    "mean_s_expr",
                    "cfr",
                }
                for gk, group in ms.items():
                    if gk not in allowed_slice_groups:
                        errors.append(
                            f"layer4_forensic_pack.metadata_slices: unknown slice group {gk!r}"
                        )
                        continue
                    if not isinstance(group, Mapping):
                        errors.append(
                            f"layer4_forensic_pack.metadata_slices.{gk}: must be an object"
                        )
                        continue
                    for sk, summary in group.items():
                        s_prefix = f"layer4_forensic_pack.metadata_slices.{gk}[{sk!r}]"
                        if not isinstance(sk, str) or not sk.strip():
                            errors.append(f"{s_prefix}: slice key must be a non-empty string")
                        if not isinstance(summary, Mapping):
                            errors.append(f"{s_prefix}: must be an object")
                            continue
                        for req_sf in sorted(required_slice_fields):
                            if req_sf not in summary:
                                errors.append(f"{s_prefix}: missing required field '{req_sf}'")
                        for extra_sf in summary:
                            if extra_sf not in required_slice_fields:
                                errors.append(f"{s_prefix}: unknown field {extra_sf!r}")
                        if "count" in summary:
                            cnt = summary["count"]
                            if not isinstance(cnt, int) or isinstance(cnt, bool) or cnt < 1:
                                errors.append(
                                    f"{s_prefix}.count: must be integer >= 1, got {cnt!r}"
                                )
                        if "mean_q" in summary:
                            mq = summary["mean_q"]
                            if not _is_number(mq) or not (0.0 <= float(mq) <= 100.0):
                                errors.append(
                                    f"{s_prefix}.mean_q: must be in [0, 100], got {mq!r}"
                                )
                        for unit_f in ("mean_s_note", "mean_s_struct", "mean_s_expr", "cfr"):
                            if unit_f in summary:
                                uv = summary[unit_f]
                                if not _is_number(uv) or not (0.0 <= float(uv) <= 1.0):
                                    errors.append(
                                        f"{s_prefix}.{unit_f}: must be in [0, 1], got {uv!r}"
                                    )
    elif "layer4_forensic_pack" in report:
        errors.append("report: layer4_forensic_pack must be an object")

    if "per_page_scores" in report:
        _validate_page_summary_list(report["per_page_scores"], "per_page_scores")

    # Top-level Negative-Control Gate (v0.3)
    if "nc_gate" in report:
        ncg = report["nc_gate"]
        if not isinstance(ncg, Mapping):
            errors.append("report: nc_gate must be an object")
        else:
            allowed_nc_keys = {
                "n_pages",
                "nc_fp",
                "nc_total_fp",
                "nc_minor_fp_pages",
                "nc_runaway_fp_pages",
                "nmhr",
                "nc_pass",
                "status",
                "ns_nc",
            }
            for req_nc in ("n_pages", "nc_fp", "nmhr", "nc_pass", "ns_nc"):
                if req_nc not in ncg:
                    errors.append(f"nc_gate: missing required field '{req_nc}'")
            for nk in ncg:
                if nk not in allowed_nc_keys:
                    errors.append(f"nc_gate: unknown field {nk!r}")
            for int_nc in (
                "n_pages",
                "nc_fp",
                "nc_total_fp",
                "nc_minor_fp_pages",
                "nc_runaway_fp_pages",
            ):
                if int_nc in ncg:
                    iv = ncg[int_nc]
                    if not isinstance(iv, int) or isinstance(iv, bool) or iv < 0:
                        errors.append(
                            f"nc_gate.{int_nc}: must be integer >= 0, got {iv!r}"
                        )
            nmhr_ok = False
            if "nmhr" in ncg:
                nmhr_v = ncg["nmhr"]
                if not _is_number(nmhr_v) or not (0.0 <= float(nmhr_v) <= 1.0):
                    errors.append(f"nc_gate.nmhr: must be in [0, 1], got {nmhr_v!r}")
                else:
                    nmhr_ok = True
            nc_pass_ok = False
            if "nc_pass" in ncg:
                if not isinstance(ncg["nc_pass"], bool):
                    errors.append(f"nc_gate.nc_pass: must be boolean, got {ncg['nc_pass']!r}")
                else:
                    nc_pass_ok = True
            if "status" in ncg:
                st_v = ncg["status"]
                if not isinstance(st_v, str) or st_v not in VALID_NC_STATUSES:
                    errors.append(f"nc_gate.status: must be one of {sorted(VALID_NC_STATUSES)}, got {st_v!r}")
                elif nc_pass_ok:
                    if st_v == "PASS" and not ncg["nc_pass"]:
                        errors.append("nc_gate.status: 'PASS' is inconsistent with nc_pass=False")
                    elif st_v in ("FAIL", "INCONCLUSIVE") and ncg["nc_pass"]:
                        errors.append(f"nc_gate.status: {st_v!r} is inconsistent with nc_pass=True")
            ns_nc_ok = False
            if "ns_nc" in ncg:
                ns_nc_v = ncg["ns_nc"]
                if not _is_number(ns_nc_v) or not (0.0 <= float(ns_nc_v) <= 100.0):
                    errors.append(f"nc_gate.ns_nc: must be in [0, 100], got {ns_nc_v!r}")
                else:
                    ns_nc_ok = True

            # Arithmetic consistency: ns_nc == ns_score * (1 - 0.25 * nmhr)
            if (
                ns_nc_ok
                and nmhr_ok
                and isinstance(l1, Mapping)
                and _is_number(l1.get("ns_score"))
            ):
                expected_ns_nc = float(l1["ns_score"]) * (1.0 - 0.25 * float(ncg["nmhr"]))
                # Allow 2e-3 tolerance for 4-decimal JSON rounding of ns_score and nmhr
                if abs(float(ncg["ns_nc"]) - expected_ns_nc) > 2e-3:
                    errors.append(
                        f"nc_gate.ns_nc: arithmetic mismatch ({float(ncg['ns_nc']):.4f} != "
                        f"expected {expected_ns_nc:.4f} = ns_score * (1 - 0.25 * nmhr))"
                    )

            # Consistency between nc_pass, n_pages, nmhr, and nc_fp
            if (
                nc_pass_ok
                and nmhr_ok
                and isinstance(ncg.get("n_pages"), int)
                and not isinstance(ncg.get("n_pages"), bool)
                and isinstance(ncg.get("nc_fp"), int)
                and not isinstance(ncg.get("nc_fp"), bool)
            ):
                n_nc_pages = ncg["n_pages"]
                nc_fp_val = ncg["nc_fp"]
                nmhr_val = float(ncg["nmhr"])
                if n_nc_pages > 0:
                    if ncg["nc_pass"] and (nmhr_val > 0.0 or nc_fp_val > 0):
                        errors.append(
                            "nc_gate.nc_pass: cannot be True when nmhr > 0 or nc_fp > 0"
                        )
                    elif (not ncg["nc_pass"]) and nmhr_val == 0.0 and nc_fp_val == 0:
                        errors.append(
                            "nc_gate.nc_pass: cannot be False when n_pages > 0, nmhr == 0, and nc_fp == 0"
                        )

    # Optional top-level harmony_telemetry object
    if "harmony_telemetry" in report:
        ht = report["harmony_telemetry"]
        if not isinstance(ht, Mapping):
            errors.append("report: harmony_telemetry must be an object")
        else:
            allowed_ht_keys = {
                "harm_f1",
                "harm_bar_f1",
                "harm_bag_f1",
                "harm_pages_gt",
                "harm_pages_eval",
            }
            for hk in ht:
                if hk not in allowed_ht_keys:
                    errors.append(f"harmony_telemetry: unknown field {hk!r}")
            for hk in ("harm_f1", "harm_bar_f1", "harm_bag_f1"):
                if ht.get(hk) is not None:
                    hv = ht[hk]
                    if not _is_number(hv) or not (0.0 <= float(hv) <= 1.0):
                        errors.append(
                            f"harmony_telemetry.{hk}: must be in [0, 1], got {hv!r}"
                        )
            for ik in ("harm_pages_gt", "harm_pages_eval"):
                if ik in ht:
                    iv = ht[ik]
                    if not isinstance(iv, int) or isinstance(iv, bool) or iv < 0:
                        errors.append(
                            f"harmony_telemetry.{ik}: must be integer >= 0, got {iv!r}"
                        )

    # Optional top-level text_telemetry object
    if "text_telemetry" in report:
        tt = report["text_telemetry"]
        if not isinstance(tt, Mapping):
            errors.append("report: text_telemetry must be an object")
        else:
            tt_unit_keys = (
                "lyric_f1",
                "words_f1",
                "tempo_f1",
                "rehearsal_f1",
                "harm_f1",
                "harm_bar_f1",
                "harm_bag_f1",
                "figured_bass_f1",
                "pedal_f1",
                "volta_f1",
                "part_name_f1",
                "meta_title_f1",
                "meta_author_f1",
                "meta_copyright_f1",
                "meta_f1",
            )
            allowed_tt_keys = set(tt_unit_keys) | {"text_pages_gt"}
            for tk in tt:
                if tk not in allowed_tt_keys:
                    errors.append(f"text_telemetry: unknown field {tk!r}")
            for tk in tt_unit_keys:
                if tt.get(tk) is not None:
                    tv = tt[tk]
                    if not _is_number(tv) or not (0.0 <= float(tv) <= 1.0):
                        errors.append(
                            f"text_telemetry.{tk}: must be in [0, 1], got {tv!r}"
                        )
            if "text_pages_gt" in tt:
                tpg = tt["text_pages_gt"]
                if not isinstance(tpg, int) or isinstance(tpg, bool) or tpg < 0:
                    errors.append(
                        f"text_telemetry.text_pages_gt: must be integer >= 0, got {tpg!r}"
                    )

    # Optional top-level provenance object
    if "provenance" in report:
        prov = report["provenance"]
        if not isinstance(prov, Mapping):
            errors.append("report: provenance must be an object")
        else:
            allowed_prov_keys = {
                "manifest_sha256",
                "scorer_version",
                "git_sha",
                "seed",
                "export_backend",
                "py_fallback_count",
                "rust_pages",
            }
            for pk in prov:
                if pk not in allowed_prov_keys:
                    errors.append(f"provenance: unknown field {pk!r}")
            if prov.get("manifest_sha256") is not None:
                sha = prov["manifest_sha256"]
                if not isinstance(sha, str) or not _SHA256_HEX_RE.match(sha):
                    errors.append(
                        f"provenance.manifest_sha256: must be a 64-char hex SHA-256 string, got {sha!r}"
                    )
            for str_field in ("scorer_version", "git_sha", "export_backend"):
                if prov.get(str_field) is not None:
                    sv = prov[str_field]
                    if not isinstance(sv, str) or not sv.strip():
                        errors.append(
                            f"provenance.{str_field}: must be a non-empty string, got {sv!r}"
                        )
            if prov.get("seed") is not None:
                sd = prov["seed"]
                if not isinstance(sd, int) or isinstance(sd, bool):
                    errors.append(f"provenance.seed: must be an integer, got {sd!r}")
            for nonneg_int in ("py_fallback_count", "rust_pages"):
                if prov.get(nonneg_int) is not None:
                    iv = prov[nonneg_int]
                    if not isinstance(iv, int) or isinstance(iv, bool) or iv < 0:
                        errors.append(
                            f"provenance.{nonneg_int}: must be integer >= 0, got {iv!r}"
                        )

    return errors

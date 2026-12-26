"""Unit tests for OMR-NorthStar v0.3 telemetry, paired HWM photo deltas, and schemas."""

from __future__ import annotations

import json
import pathlib
import unittest

from omr_northstar.scoring import (
    CF_REASON_KEYS,
    PageMetrics,
    build_report,
    compute_engraving_variance_breakdown,
    compute_page_quality,
    compute_paired_deltas,
)
from omr_northstar.validate import validate_manifest, validate_report

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent


def _make_page(
    page_id: str,
    *,
    work_id: str = "w1",
    domain: str = "HWM",
    tier: str = "T2",
    s_note: float = 0.90,
    s_struct: float = 0.90,
    s_expr: float = 0.90,
    s_play: float = 0.90,
    wfpp: float = 5.0,
    transcribe_cost: float = 100.0,
    parseable: bool = True,
    n_gt: int = 50,
    n_pred: int = 50,
    m_gt: int = 8,
    m_pred: int = 8,
    k_dropped_systems: int = 0,
    has_repetition_loop: bool = False,
    bsvr: float = 0.95,
    paired_anchor_id: str | None = None,
    engraver: str | None = None,
    s_expr_music: float | None = None,
    s_expr_text: float | None = None,
    source_type: str | None = None,
    visual_severity: str | None = None,
    is_negative_control: bool = False,
    engraving_variance: dict | None = None,
    dpi_bucket: str | None = None,
    tuplet_f1: float | None = None,
    harm_f1: float | None = None,
    harm_bar_f1: float | None = None,
    harm_bag_f1: float | None = None,
    n_gt_harm: int | None = None,
) -> PageMetrics:
    return PageMetrics(
        page_id=page_id,
        work_id=work_id,
        domain=domain,
        tier=tier,
        s_note=s_note,
        s_struct=s_struct,
        s_expr=s_expr,
        s_play=s_play,
        wfpp=wfpp,
        transcribe_cost=transcribe_cost,
        parseable=parseable,
        n_gt=n_gt,
        n_pred=n_pred,
        m_gt=m_gt,
        m_pred=m_pred,
        k_dropped_systems=k_dropped_systems,
        has_repetition_loop=has_repetition_loop,
        bsvr=bsvr,
        paired_anchor_id=paired_anchor_id,
        engraver=engraver,
        s_expr_music=s_expr_music,
        s_expr_text=s_expr_text,
        source_type=source_type,
        visual_severity=visual_severity,
        is_negative_control=is_negative_control,
        engraving_variance=engraving_variance,
        dpi_bucket=dpi_bucket,
        tuplet_f1=tuplet_f1,
        harm_f1=harm_f1,
        harm_bar_f1=harm_bar_f1,
        harm_bag_f1=harm_bag_f1,
        n_gt_harm=n_gt_harm,
    )


class TestDeltaHwmPhoto(unittest.TestCase):
    """Verify paired clean-vs-photo HWM delta computation."""

    def test_delta_hwm_photo_by_source_type(self) -> None:
        clean = _make_page(
            "hwm_clean_1",
            paired_anchor_id="anchor_hw1",
            s_note=0.80,
            s_struct=0.80,
            s_expr=0.80,
            wfpp=20.0,
            source_type="real_hw_archival_scan",
            visual_severity="V2",
        )
        photo = _make_page(
            "hwm_photo_1",
            paired_anchor_id="anchor_hw1",
            s_note=0.60,
            s_struct=0.60,
            s_expr=0.60,
            wfpp=40.0,
            source_type="real_hw_phone_photo",
            visual_severity="V4",
        )
        res_clean = compute_page_quality(clean)
        res_photo = compute_page_quality(photo)
        deltas = compute_paired_deltas([res_clean, res_photo])
        expected = res_photo.q_score - res_clean.q_score
        self.assertIsNotNone(deltas["delta_hwm_photo"])
        self.assertAlmostEqual(deltas["delta_hwm_photo"], expected, places=4)
        self.assertLess(deltas["delta_hwm_photo"], 0.0)

    def test_delta_hwm_photo_by_visual_severity_fallback(self) -> None:
        clean = _make_page(
            "hwm_v1",
            paired_anchor_id="anchor_hw2",
            s_note=0.85,
            s_struct=0.85,
            s_expr=0.85,
            wfpp=15.0,
            source_type="northstar_eval_pack_125p",
            visual_severity="V1",
        )
        photo = _make_page(
            "hwm_v4",
            paired_anchor_id="anchor_hw2",
            s_note=0.55,
            s_struct=0.55,
            s_expr=0.55,
            wfpp=45.0,
            source_type="northstar_eval_pack_125p",
            visual_severity="V4",
        )
        res_clean = compute_page_quality(clean)
        res_photo = compute_page_quality(photo)
        deltas = compute_paired_deltas([res_clean, res_photo])
        self.assertIsNotNone(deltas["delta_hwm_photo"])
        self.assertAlmostEqual(
            deltas["delta_hwm_photo"],
            res_photo.q_score - res_clean.q_score,
            places=4,
        )

    def test_delta_hwm_photo_none_without_clean_photo_pair(self) -> None:
        p1 = _make_page(
            "hwm_a",
            paired_anchor_id="anchor_same",
            source_type="iiif_archival_scan",
            visual_severity="V2",
        )
        p2 = _make_page(
            "hwm_b",
            paired_anchor_id="anchor_same",
            source_type="iiif_archival_scan",
            visual_severity="V2",
        )
        deltas = compute_paired_deltas([compute_page_quality(p1), compute_page_quality(p2)])
        self.assertIsNone(deltas["delta_hwm_photo"])

    def test_from_dict_preserves_v03_and_v02_compatibility(self) -> None:
        v02_dict = {
            "page_id": "p_v02",
            "domain": "HWM",
            "s_note": 0.7,
            "s_struct": 0.7,
            "s_expr": 0.7,
            "wfpp": 10.0,
            "transcribe_cost": 100.0,
        }
        pm_v02 = PageMetrics.from_dict(v02_dict)
        self.assertIsNone(pm_v02.source_type)
        self.assertIsNone(pm_v02.visual_severity)

        v03_dict = dict(v02_dict, source_type="hwm_photo", visual_severity="V4")
        pm_v03 = PageMetrics.from_dict(v03_dict)
        self.assertEqual(pm_v03.source_type, "hwm_photo")
        self.assertEqual(pm_v03.visual_severity, "V4")


class TestCfrByReasonAndExprSplit(unittest.TestCase):
    """Verify cfr_by_reason aggregation and s_expr_music/s_expr_text surfacing."""

    def test_cfr_by_reason_in_build_report(self) -> None:
        pages = [
            # Clean CDR page
            _make_page("p_cdr", work_id="w_cdr", domain="CDR"),
            # Unparseable ALS page
            _make_page("p_als", work_id="w_als", domain="ALS", parseable=False),
            # Dropped system + structural collapse on RWP page
            _make_page(
                "p_rwp",
                work_id="w_rwp",
                domain="RWP",
                k_dropped_systems=1,
                bsvr=0.30,
            ),
            # Hallucination loop on HWM page
            _make_page(
                "p_hwm",
                work_id="w_hwm",
                domain="HWM",
                n_gt=50,
                n_pred=90,
                has_repetition_loop=True,
            ),
            # Negative control (must be excluded from cfr_by_reason denominator)
            _make_page(
                "nc_1",
                work_id="w_nc",
                domain="CDR",
                tier="T0",
                n_gt=0,
                n_pred=10,
                m_gt=0,
                m_pred=2,
                transcribe_cost=0.0,
                wfpp=10.0,
            ),
        ]
        rep = build_report(pages, system_name="v03-test", n_boot=20)
        self.assertEqual(validate_report(rep), [])

        cfr_by_reason = rep["layer4_forensic_pack"]["cfr_by_reason"]
        for key in CF_REASON_KEYS:
            self.assertIn(key, cfr_by_reason)
        self.assertAlmostEqual(cfr_by_reason["unparseable"], 0.25, places=4)
        self.assertAlmostEqual(cfr_by_reason["empty_output"], 0.0, places=4)
        self.assertAlmostEqual(cfr_by_reason["dropped_system"], 0.25, places=4)
        self.assertAlmostEqual(cfr_by_reason["hallucination_loop"], 0.25, places=4)
        self.assertAlmostEqual(cfr_by_reason["structural_collapse"], 0.25, places=4)

    def test_axes_macro_surfaces_expr_split_and_preserves_s_expr(self) -> None:
        pages_with_split = [
            _make_page(
                f"p_{d}",
                work_id=f"w_{d}",
                domain=d,
                s_expr=0.70,
                s_expr_music=0.85,
                s_expr_text=0.40,
            )
            for d in ("CDR", "ALS", "RWP", "HWM")
        ]
        rep = build_report(pages_with_split, system_name="expr-split", n_boot=20)
        self.assertEqual(validate_report(rep), [])
        ax = rep["layer1_headline"]["axes_macro"]
        self.assertAlmostEqual(ax["s_expr"], 0.70, places=4)
        self.assertAlmostEqual(ax["s_expr_music"], 0.85, places=4)
        self.assertAlmostEqual(ax["s_expr_text"], 0.40, places=4)

        # Legacy pages without s_expr_music / s_expr_text still validate cleanly
        pages_legacy = [
            _make_page(f"p_leg_{d}", work_id=f"w_leg_{d}", domain=d, s_expr=0.75)
            for d in ("CDR", "ALS", "RWP", "HWM")
        ]
        rep_legacy = build_report(pages_legacy, system_name="legacy-v02", n_boot=20)
        self.assertEqual(validate_report(rep_legacy), [])
        ax_leg = rep_legacy["layer1_headline"]["axes_macro"]
        self.assertAlmostEqual(ax_leg["s_expr"], 0.75, places=4)
        self.assertIsNone(ax_leg["s_expr_music"])
        self.assertIsNone(ax_leg["s_expr_text"])


class TestV03SchemasAndBackwardCompat(unittest.TestCase):
    """Verify v0.3 JSON schema additions and v0.2 manifest backward compatibility."""

    def test_page_metadata_schema_has_optional_era_and_capture_artifacts(self) -> None:
        schema = json.loads(
            (REPO_ROOT / "schemas" / "page_metadata.schema.json").read_text(encoding="utf-8")
        )
        props = schema["properties"]
        required = set(schema["required"])

        self.assertIn("era", props)
        self.assertNotIn("era", required)
        self.assertEqual(props["era"]["enum"], ["<=18c", "19c", "20c_21c", None])

        self.assertIn("capture_artifacts", props)
        self.assertNotIn("capture_artifacts", required)
        self.assertEqual(props["capture_artifacts"]["type"], "array")
        self.assertTrue(props["capture_artifacts"]["uniqueItems"])

    def test_report_schema_has_v03_fields(self) -> None:
        schema = json.loads(
            (REPO_ROOT / "schemas" / "report.schema.json").read_text(encoding="utf-8")
        )
        pd_props = schema["properties"]["layer2_matrix_and_deltas"]["properties"]["paired_deltas"]["properties"]
        self.assertIn("delta_hwm_photo", pd_props)
        self.assertEqual(pd_props["delta_hwm_photo"]["minimum"], -100)
        self.assertEqual(pd_props["delta_hwm_photo"]["maximum"], 100)

        l4_props = schema["properties"]["layer4_forensic_pack"]["properties"]
        self.assertIn("cfr_by_reason", l4_props)
        self.assertIn("metadata_slices", l4_props)
        for reason in CF_REASON_KEYS:
            self.assertIn(reason, l4_props["cfr_by_reason"]["properties"])

        ax_props = schema["properties"]["layer1_headline"]["properties"]["axes_macro"]["properties"]
        self.assertIn("s_expr", ax_props)
        self.assertIn("s_expr_music", ax_props)
        self.assertIn("s_expr_text", ax_props)

    def test_v02_and_v03_manifests_both_validate(self) -> None:
        base_page = {
            "page_id": "p1",
            "work_id": "w1",
            "split": "dev-v1",
            "domain": "HWM",
            "complexity_tier": "T2",
            "visual_tier": "H",
            "visual_severity": "V3",
            "repertoire_stratum": "T1.1",
            "staff_space_px": {"median": 12.0},
            "geometry": {"rotation_deg": 0.0, "keystone_x_deg": 0.0, "keystone_y_deg": 0.0},
            "photometry": {"weber_contrast": 0.7, "illumination_gradient_ev": 0.2},
            "optics_codec": {"blur_sigma_px": 0.5, "bit_depth": 8, "codec": "png"},
            "provenance": {"source_type": "hwm_scan", "gt_verification": "born_digital_canonical"},
            "license": {"music_license": "CC0-1.0", "image_license": "CC0-1.0"},
        }
        v02_manifest = {
            "schema_version": "1.0.0",
            "benchmark_version": "0.2.0",
            "split": "dev-v1",
            "canary": "OMR_NS_V1_CANARY_DO_NOT_TRAIN",
            "pages": [base_page],
        }
        self.assertEqual(validate_manifest(v02_manifest), [])

        v03_page = dict(base_page, era="19c", capture_artifacts=["glare", "page_curl"])
        v03_manifest = dict(v02_manifest, benchmark_version="0.3.0", pages=[v03_page])
        self.assertEqual(validate_manifest(v03_manifest), [])

    def test_eval_dir_parallel_workers_byte_exact_parity(self) -> None:
        import tempfile
        from omr_northstar import cli

        manifest_path = REPO_ROOT / "pilot_dev_v0_1" / "manifest.json"
        gt_dir = REPO_ROOT / "pilot_dev_v0_1" / "gt"
        with tempfile.TemporaryDirectory() as tmpdir:
            out_seq = pathlib.Path(tmpdir) / "report_seq.json"
            out_par = pathlib.Path(tmpdir) / "report_par.json"
            rc_seq = cli.main(
                [
                    "eval-dir",
                    "--manifest",
                    str(manifest_path),
                    "--pred-dir",
                    str(gt_dir),
                    "--workers",
                    "1",
                    "--out",
                    str(out_seq),
                ]
            )
            rc_par = cli.main(
                [
                    "eval-dir",
                    "--manifest",
                    str(manifest_path),
                    "--pred-dir",
                    str(gt_dir),
                    "--workers",
                    "2",
                    "--out",
                    str(out_par),
                ]
            )
            self.assertEqual(rc_seq, 0)
            self.assertEqual(rc_par, 0)
            self.assertEqual(
                out_seq.read_text(encoding="utf-8"),
                out_par.read_text(encoding="utf-8"),
            )


class TestEngravingVarianceBreakdown(unittest.TestCase):
    """Verify strictly additive per-tuplet-style and per-engraving-style invariance reporting."""

    def test_v03_report_without_engraving_variance_omits_breakdown(self) -> None:
        pages = [
            _make_page(f"p_{d}", work_id=f"w_{d}", domain=d, engraver="MuseScore 4")
            for d in ("CDR", "ALS", "RWP", "HWM")
        ]
        # Negative-control page with engraving_variance must NOT trigger breakdown
        pages.append(
            _make_page(
                "nc_ev",
                work_id="w_nc",
                domain="CDR",
                tier="T0",
                n_gt=0,
                n_pred=0,
                m_gt=0,
                m_pred=0,
                transcribe_cost=0.0,
                wfpp=0.0,
                is_negative_control=True,
                engraving_variance={"tuplet_style": "curved_slur_arc", "engraver_backend": "lilypond"},
                dpi_bucket="dpi_190_240",
            )
        )
        self.assertIsNone(compute_engraving_variance_breakdown(pages))
        rep = build_report(pages, system_name="v03-legacy", n_boot=20)
        self.assertNotIn("engraving_variance_breakdown", rep)
        self.assertEqual(validate_report(rep), [])

    def test_from_dict_engraving_variance_and_dpi_bucket(self) -> None:
        base = {
            "page_id": "p_base",
            "domain": "CDR",
            "s_note": 0.90,
            "s_struct": 0.90,
            "s_expr": 0.90,
            "wfpp": 4.0,
            "transcribe_cost": 100.0,
        }
        pm_plain = PageMetrics.from_dict(base)
        self.assertIsNone(pm_plain.engraving_variance)
        self.assertIsNone(pm_plain.dpi_bucket)
        self.assertIsNone(pm_plain.tuplet_f1)

        enriched = dict(
            base,
            page_id="p_ev",
            engraving_variance={
                "engraver_backend": "lilypond",
                "tuplet_style": "curved_slur_arc",
                "style_tags": ["M0_curved_slur_triplet", "E2_french_beaming"],
            },
            dpi_bucket="dpi_190_240",
            tuplet_f1=0.52,
        )
        pm_ev = PageMetrics.from_dict(enriched)
        self.assertEqual(pm_ev.engraving_variance["tuplet_style"], "curved_slur_arc")
        self.assertEqual(pm_ev.dpi_bucket, "dpi_190_240")
        self.assertAlmostEqual(pm_ev.tuplet_f1, 0.52, places=4)

    def test_engraving_variance_breakdown_detects_tuplet_style_drop(self) -> None:
        pages = [
            _make_page(
                "p_beamed_1",
                work_id="w1",
                domain="CDR",
                s_note=0.95,
                tuplet_f1=0.96,
                engraving_variance={
                    "tuplet_style": "beamed_bare",
                    "engraver_backend": "musescore",
                    "style_tags": ["M0_standard_triplet", "E1_modern_beaming"],
                },
                dpi_bucket="dpi_250_300",
            ),
            _make_page(
                "p_curved_1",
                work_id="w2",
                domain="ALS",
                s_note=0.55,
                tuplet_f1=0.45,
                engraving_variance={
                    "tuplet_style": "curved_slur_arc",
                    "engraver_backend": "lilypond",
                    "style_tags": ["M0_curved_slur_triplet", "M0_curved_slur_triplet", "E3_romantic_slur"],
                },
                dpi_bucket="dpi_150_185",
            ),
            _make_page(
                "p_ratio_1",
                work_id="w3",
                domain="RWP",
                s_note=0.60,
                tuplet_f1=0.50,
                engraving_variance={
                    "tuplet_style": "ratio_3_2",
                    "engraver_backend": "verovio",
                    "style_tags": ["M1_ratio_tuplet", "E3_romantic_slur"],
                },
                dpi_bucket="dpi_150_185",
            ),
            _make_page(
                "p_hwm_1",
                work_id="w4",
                domain="HWM",
                s_note=0.85,
                tuplet_f1=0.80,
                engraving_variance={
                    "tuplet_style": "beamed_bare",
                    "engraver_backend": "handwritten",
                    "style_tags": ["M0_standard_triplet"],
                },
                dpi_bucket="dpi_250_300",
            ),
        ]

        rep = build_report(pages, system_name="tuplet-variance-test", n_boot=20)
        self.assertEqual(validate_report(rep), [])
        self.assertIn("engraving_variance_breakdown", rep)
        evb = rep["engraving_variance_breakdown"]

        # Parity between calling directly with PageMetrics vs PageScoreResult
        direct_pm = compute_engraving_variance_breakdown(pages)
        direct_res = compute_engraving_variance_breakdown([compute_page_quality(p) for p in pages])
        self.assertEqual(evb, direct_pm)
        self.assertEqual(evb, direct_res)

        # by_tuplet_style: beamed_bare mean=(0.95+0.85)/2=0.90, curved_slur_arc=0.55, ratio_3_2=0.60
        by_ts = evb["by_tuplet_style"]
        self.assertEqual(by_ts["beamed_bare"]["count"], 2)
        self.assertAlmostEqual(by_ts["beamed_bare"]["mean_f1"], 0.90, places=4)
        self.assertAlmostEqual(by_ts["beamed_bare"]["mean_s_note"], 0.90, places=4)
        self.assertAlmostEqual(by_ts["beamed_bare"]["mean_tuplet_f1"], 0.88, places=4)
        self.assertEqual(by_ts["curved_slur_arc"]["count"], 1)
        self.assertAlmostEqual(by_ts["curved_slur_arc"]["mean_f1"], 0.55, places=4)
        self.assertAlmostEqual(by_ts["curved_slur_arc"]["mean_tuplet_f1"], 0.45, places=4)
        self.assertEqual(by_ts["ratio_3_2"]["count"], 1)
        self.assertAlmostEqual(by_ts["ratio_3_2"]["mean_f1"], 0.60, places=4)

        # delta_tuplet_style = 0.90 - 0.55 = 0.35; delta_tuplet_f1 = 0.88 - 0.45 = 0.43
        self.assertAlmostEqual(evb["delta_tuplet_style"], 0.35, places=4)
        self.assertAlmostEqual(evb["delta_tuplet_f1"], 0.43, places=4)

        # by_engraver_backend: max=musescore(0.95), min=lilypond(0.55) -> delta=0.40
        by_eb = evb["by_engraver_backend"]
        self.assertEqual(set(by_eb.keys()), {"musescore", "lilypond", "verovio", "handwritten"})
        self.assertAlmostEqual(evb["delta_engraver_backend"], 0.40, places=4)

        # by_style_tag: deduplicated per page
        by_tag = evb["by_style_tag"]
        self.assertEqual(by_tag["M0_curved_slur_triplet"]["count"], 1)
        self.assertEqual(by_tag["E3_romantic_slur"]["count"], 2)
        self.assertAlmostEqual(by_tag["E3_romantic_slur"]["mean_s_note"], 0.575, places=4)

        # by_dpi_bucket
        by_dpi = evb["by_dpi_bucket"]
        self.assertEqual(by_dpi["dpi_250_300"]["count"], 2)
        self.assertAlmostEqual(by_dpi["dpi_250_300"]["mean_s_note"], 0.90, places=4)
        self.assertEqual(by_dpi["dpi_150_185"]["count"], 2)
        self.assertAlmostEqual(by_dpi["dpi_150_185"]["mean_s_note"], 0.575, places=4)

    def test_single_group_spread_deltas_emit_none(self) -> None:
        pages = [
            _make_page(
                "p_only_1",
                work_id="w1",
                domain="CDR",
                s_note=0.92,
                tuplet_f1=0.88,
                engraving_variance={
                    "tuplet_style": "beamed_bare",
                    "engraver_backend": "musescore",
                },
                dpi_bucket="dpi_250_300",
            ),
            _make_page(
                "p_only_2",
                work_id="w2",
                domain="ALS",
                s_note=0.80,
                tuplet_f1=0.72,
                engraving_variance={
                    "tuplet_style": "beamed_bare",
                    "engraver_backend": "musescore",
                },
                dpi_bucket="dpi_250_300",
            ),
        ]
        evb = compute_engraving_variance_breakdown(pages)
        self.assertIsNotNone(evb)
        assert evb is not None
        self.assertIsNone(evb["delta_tuplet_style"])
        self.assertNotIn("delta_tuplet_f1", evb)
        self.assertIsNone(evb["delta_engraver_backend"])

    def test_cer_tuplet_f1_and_eval_dir_forwarding(self) -> None:
        import tempfile
        from omr_northstar import cli
        from omr_northstar.cer import score_musicxml_pair

        xml_no_tuplet = (
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<score-partwise version="3.1">'
            '<part-list><score-part id="P1"><part-name>P1</part-name></score-part></part-list>'
            '<part id="P1"><measure number="1">'
            '<attributes><divisions>6</divisions><time><beats>4</beats><beat-type>4</beat-type></time></attributes>'
            '<note><pitch><step>C</step><octave>4</octave></pitch><duration>6</duration><type>quarter</type></note>'
            '</measure></part></score-partwise>'
        )
        xml_triplet = (
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<score-partwise version="3.1">'
            '<part-list><score-part id="P1"><part-name>P1</part-name></score-part></part-list>'
            '<part id="P1"><measure number="1">'
            '<attributes><divisions>6</divisions><time><beats>4</beats><beat-type>4</beat-type></time></attributes>'
            '<note><pitch><step>C</step><octave>4</octave></pitch><duration>2</duration><type>eighth</type>'
            '<time-modification><actual-notes>3</actual-notes><normal-notes>2</normal-notes></time-modification></note>'
            '<note><pitch><step>D</step><octave>4</octave></pitch><duration>2</duration><type>eighth</type>'
            '<time-modification><actual-notes>3</actual-notes><normal-notes>2</normal-notes></time-modification></note>'
            '<note><pitch><step>E</step><octave>4</octave></pitch><duration>2</duration><type>eighth</type>'
            '<time-modification><actual-notes>3</actual-notes><normal-notes>2</normal-notes></time-modification></note>'
            '</measure></part></score-partwise>'
        )
        pm_plain = score_musicxml_pair(
            xml_no_tuplet, xml_no_tuplet, page_id="p0", work_id="w0", domain="CDR"
        )
        self.assertIsNone(pm_plain.tuplet_f1)

        pm_perfect = score_musicxml_pair(
            xml_triplet,
            xml_triplet,
            page_id="p1",
            work_id="w1",
            domain="CDR",
            engraving_variance={"tuplet_style": "beamed_bare", "engraver_backend": "musescore"},
            dpi_bucket="dpi_250_300",
        )
        self.assertAlmostEqual(pm_perfect.tuplet_f1, 1.0, places=4)
        self.assertEqual(pm_perfect.engraving_variance["tuplet_style"], "beamed_bare")
        self.assertEqual(pm_perfect.dpi_bucket, "dpi_250_300")

        pm_miss = score_musicxml_pair(
            xml_no_tuplet, xml_triplet, page_id="p2", work_id="w2", domain="ALS"
        )
        self.assertAlmostEqual(pm_miss.tuplet_f1, 0.0, places=4)

        with tempfile.TemporaryDirectory() as tmpdir:
            root = pathlib.Path(tmpdir)
            gt_dir = root / "gt"
            pred_dir = root / "pred"
            gt_dir.mkdir()
            pred_dir.mkdir()
            (gt_dir / "p1.musicxml").write_text(xml_triplet, encoding="utf-8")
            (pred_dir / "p1.musicxml").write_text(xml_triplet, encoding="utf-8")
            (gt_dir / "p2.musicxml").write_text(xml_triplet, encoding="utf-8")
            (pred_dir / "p2.musicxml").write_text(xml_no_tuplet, encoding="utf-8")
            manifest = {
                "schema_version": "1.0.0",
                "benchmark_version": "0.3.0",
                "split": "dev-v1",
                "canary": "OMR_NS_V1_CANARY_DO_NOT_TRAIN",
                "pages": [
                    {
                        "page_id": "p1",
                        "work_id": "w1",
                        "domain": "CDR",
                        "complexity_tier": "T2",
                        "engraving_variance": {
                            "tuplet_style": "beamed_bare",
                            "engraver_backend": "musescore",
                        },
                        "dpi_bucket": "dpi_250_300",
                    },
                    {
                        "page_id": "p2",
                        "work_id": "w2",
                        "domain": "ALS",
                        "complexity_tier": "T2",
                        "engraving_variance": {
                            "tuplet_style": "curved_slur_arc",
                            "engraver_backend": "lilypond",
                        },
                        "dpi_bucket": "dpi_150_185",
                    },
                ],
            }
            manifest_path = root / "manifest.json"
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            out_path = root / "report.json"
            rc = cli.main(
                [
                    "eval-dir",
                    "--manifest",
                    str(manifest_path),
                    "--pred-dir",
                    str(pred_dir),
                    "--workers",
                    "1",
                    "--out",
                    str(out_path),
                ]
            )
            self.assertEqual(rc, 0)
            rep = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertIn("engraving_variance_breakdown", rep)
            evb = rep["engraving_variance_breakdown"]
            self.assertAlmostEqual(evb["by_tuplet_style"]["beamed_bare"]["mean_tuplet_f1"], 1.0, places=4)
            self.assertAlmostEqual(evb["by_tuplet_style"]["curved_slur_arc"]["mean_tuplet_f1"], 0.0, places=4)
            self.assertAlmostEqual(evb["delta_tuplet_f1"], 1.0, places=4)
            self.assertAlmostEqual(evb["delta_engraver_backend"], 1.0, places=4)
            self.assertIn("dpi_250_300", evb["by_dpi_bucket"])
            self.assertIn("dpi_150_185", evb["by_dpi_bucket"])


class TestHarmonyTelemetryAggregation(unittest.TestCase):
    """Verify aggregate harmony_telemetry and axes_macro forwarding without perturbing v0.3 NS."""

    def test_harmony_telemetry_aggregation_preserves_headline_ns(self) -> None:
        schema = json.loads(
            (REPO_ROOT / "schemas" / "report.schema.json").read_text(encoding="utf-8")
        )
        self.assertIn("harmony_telemetry", schema["properties"])
        ax_props = schema["properties"]["layer1_headline"]["properties"]["axes_macro"]["properties"]
        for hk in ("harm_f1", "harm_bar_f1", "harm_bag_f1"):
            self.assertIn(hk, ax_props)

        base_pages = [
            _make_page(f"p_{d}", work_id=f"w_{d}", domain=d)
            for d in ("CDR", "ALS", "RWP", "HWM")
        ]
        rep_base = build_report(base_pages, system_name="base", n_boot=20)
        self.assertEqual(validate_report(rep_base), [])
        self.assertIsNone(rep_base["harmony_telemetry"]["harm_f1"])
        self.assertEqual(rep_base["harmony_telemetry"]["harm_pages_gt"], 0)
        self.assertEqual(rep_base["harmony_telemetry"]["harm_pages_eval"], 0)

        # Page 1 has piled chords (bag=1.0, bar=0.25, exact=0.25); Page 2 has exact (1.0);
        # Pages 3-4 have no harmony (None); NC page has hallucinated harmony (must be excluded).
        harm_pages = [
            PageMetrics.from_dict(
                {
                    "page_id": "p_CDR",
                    "work_id": "w_CDR",
                    "domain": "CDR",
                    "tier": "T2",
                    "s_note": 0.90,
                    "s_struct": 0.90,
                    "s_expr": 0.90,
                    "s_play": 0.90,
                    "wfpp": 5.0,
                    "transcribe_cost": 100.0,
                    "harm_f1": 0.25,
                    "harm_bar_f1": 0.25,
                    "harm_bag_f1": 1.0,
                    "n_gt_harm": 4,
                }
            ),
            PageMetrics.from_dict(
                {
                    "page_id": "p_ALS",
                    "work_id": "w_ALS",
                    "domain": "ALS",
                    "tier": "T2",
                    "s_note": 0.90,
                    "s_struct": 0.90,
                    "s_expr": 0.90,
                    "s_play": 0.90,
                    "wfpp": 5.0,
                    "transcribe_cost": 100.0,
                    "harm_f1": 1.0,
                    "harm_bar_f1": 1.0,
                    "harm_bag_f1": 1.0,
                    "n_gt_harm": 2,
                }
            ),
            _make_page("p_RWP", work_id="w_RWP", domain="RWP"),
            _make_page("p_HWM", work_id="w_HWM", domain="HWM"),
            _make_page(
                "nc_harm",
                work_id="w_nc",
                domain="CDR",
                tier="T0",
                n_gt=0,
                n_pred=0,
                m_gt=0,
                m_pred=0,
                wfpp=0.0,
                transcribe_cost=0.0,
                is_negative_control=True,
                harm_f1=0.0,
                harm_bar_f1=0.0,
                harm_bag_f1=0.0,
                n_gt_harm=0,
            ),
        ]
        rep_harm = build_report(harm_pages, system_name="harm", n_boot=20)
        self.assertEqual(validate_report(rep_harm), [])

        # Frozen v0.3 headline NS is completely unchanged
        self.assertEqual(
            rep_harm["layer1_headline"]["ns_score"],
            rep_base["layer1_headline"]["ns_score"],
        )

        ht = rep_harm["harmony_telemetry"]
        ax = rep_harm["layer1_headline"]["axes_macro"]
        self.assertAlmostEqual(ht["harm_f1"], 0.625, places=4)
        self.assertAlmostEqual(ht["harm_bar_f1"], 0.625, places=4)
        self.assertAlmostEqual(ht["harm_bag_f1"], 1.0, places=4)
        self.assertEqual(ht["harm_pages_gt"], 2)
        self.assertEqual(ht["harm_pages_eval"], 2)
        self.assertAlmostEqual(ax["harm_f1"], 0.625, places=4)
        self.assertAlmostEqual(ax["harm_bar_f1"], 0.625, places=4)
        self.assertAlmostEqual(ax["harm_bag_f1"], 1.0, places=4)

        # Invalid harmony_telemetry catches validator errors
        bad_rep = json.loads(json.dumps(rep_harm))
        bad_rep["harmony_telemetry"]["harm_bar_f1"] = 1.5
        bad_rep["harmony_telemetry"]["harm_pages_gt"] = -1
        bad_rep["harmony_telemetry"]["extra"] = 1
        errs = validate_report(bad_rep)
        self.assertTrue(any("harmony_telemetry.harm_bar_f1" in e for e in errs), errs)
        self.assertTrue(any("harmony_telemetry.harm_pages_gt" in e for e in errs), errs)
        self.assertTrue(any("harmony_telemetry: unknown field" in e for e in errs), errs)

    def test_eval_dir_harmony_end_to_end_and_scorecard(self) -> None:
        import tempfile
        from omr_northstar import cli

        gt_xml = (
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<score-partwise version="3.1">'
            '<part-list><score-part id="P1"><part-name>P1</part-name></score-part></part-list>'
            '<part id="P1">'
            '<measure number="1">'
            '<attributes><divisions>1</divisions><time><beats>4</beats><beat-type>4</beat-type></time></attributes>'
            '<harmony><root><root-step>C</root-step></root><kind>major</kind>'
            '<bass><bass-step>E</bass-step></bass><staff>1</staff></harmony>'
            '<note><pitch><step>C</step><octave>4</octave></pitch><duration>4</duration><type>whole</type></note>'
            '</measure>'
            '<measure number="2">'
            '<harmony><root><root-step>G</root-step></root><kind>dominant</kind><staff>1</staff></harmony>'
            '<note><pitch><step>G</step><octave>4</octave></pitch><duration>4</duration><type>whole</type></note>'
            '</measure>'
            '</part></score-partwise>'
        )
        pred_piled_xml = (
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<score-partwise version="3.1">'
            '<part-list><score-part id="P1"><part-name>P1</part-name></score-part></part-list>'
            '<part id="P1">'
            '<measure number="1">'
            '<attributes><divisions>1</divisions><time><beats>4</beats><beat-type>4</beat-type></time></attributes>'
            '<harmony><root><root-step>C</root-step></root><kind>major</kind>'
            '<bass><bass-step>E</bass-step></bass><staff>1</staff></harmony>'
            '<harmony><root><root-step>G</root-step></root><kind>dominant</kind><staff>1</staff></harmony>'
            '<note><pitch><step>C</step><octave>4</octave></pitch><duration>4</duration><type>whole</type></note>'
            '</measure>'
            '<measure number="2">'
            '<note><pitch><step>G</step><octave>4</octave></pitch><duration>4</duration><type>whole</type></note>'
            '</measure>'
            '</part></score-partwise>'
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            root = pathlib.Path(tmpdir)
            gt_dir = root / "gt"
            pred_dir = root / "pred"
            gt_dir.mkdir()
            pred_dir.mkdir()
            (gt_dir / "p_harm.musicxml").write_text(gt_xml, encoding="utf-8")
            (pred_dir / "p_harm.musicxml").write_text(pred_piled_xml, encoding="utf-8")
            manifest = {
                "schema_version": "1.0.0",
                "benchmark_version": "0.3.0",
                "split": "dev-v1",
                "canary": "OMR_NS_V1_CANARY_DO_NOT_TRAIN",
                "pages": [
                    {
                        "page_id": "p_harm",
                        "work_id": "w_harm",
                        "domain": "CDR",
                        "complexity_tier": "T2",
                    }
                ],
            }
            manifest_path = root / "manifest.json"
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            out_path = root / "report.json"
            rc = cli.main(
                [
                    "eval-dir",
                    "--manifest",
                    str(manifest_path),
                    "--pred-dir",
                    str(pred_dir),
                    "--workers",
                    "1",
                    "--out",
                    str(out_path),
                ]
            )
            self.assertEqual(rc, 0)
            rep = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertEqual(validate_report(rep), [])
            ht = rep["harmony_telemetry"]
            self.assertAlmostEqual(ht["harm_bag_f1"], 1.0, places=4)
            self.assertAlmostEqual(ht["harm_bar_f1"], 0.5, places=4)
            self.assertAlmostEqual(ht["harm_f1"], 0.5, places=4)
            self.assertEqual(ht["harm_pages_gt"], 1)
            self.assertEqual(ht["harm_pages_eval"], 1)
            scorecard = cli.format_scorecard(rep)
            self.assertIn("Harmony Align", scorecard)
            self.assertIn("harm_bag_f1=1.0000", scorecard)

    def test_format_scorecard_includes_delta_hwm_photo_and_cli_catches_parse_error(self) -> None:
        import io
        import tempfile
        from unittest import mock
        from omr_northstar import cli

        pages = [
            _make_page(f"p_{d}", domain=d, source_type="synthetic" if d != "HWM" else "archival_photo_scan")
            for d in ("CDR", "RWP", "ALS", "HWM")
        ]
        rep = build_report(pages, system_name="sys-hwm", split="dev-v1")
        rep["layer2_matrix_and_deltas"]["paired_deltas"]["delta_hwm_photo"] = -4.25
        sc_with = cli.format_scorecard(rep)
        self.assertIn("delta_hwm_photo", sc_with)
        self.assertIn("-4.25", sc_with)

        rep["layer2_matrix_and_deltas"]["paired_deltas"]["delta_hwm_photo"] = None
        sc_without = cli.format_scorecard(rep)
        self.assertNotIn("delta_hwm_photo", sc_without)

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = pathlib.Path(tmpdir)
            xml_dir = tmp / "scores"
            xml_dir.mkdir()
            (xml_dir / "bad.musicxml").write_text(
                "<score-partwise><unclosed></score-partwise>", encoding="utf-8"
            )
            with mock.patch("sys.stderr", new_callable=io.StringIO) as err_buf:
                rc = cli.main(
                    ["decontam", "--build-index", str(xml_dir), "--out", str(tmp / "idx.json")]
                )
            self.assertEqual(rc, 1)
            self.assertIn("Error:", err_buf.getvalue())


if __name__ == "__main__":
    unittest.main()

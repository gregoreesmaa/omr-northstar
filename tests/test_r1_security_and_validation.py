"""Regression tests for R1 core scorer anti-gaming, crash safety, CLI, and v0.3 validation."""

from __future__ import annotations

import copy
import json
import pathlib
import tempfile
import unittest

from omr_northstar.cer import (
    _measure_bsvr_counts,
    _parse_fraction,
    _parse_int,
    parse_musicxml,
    score_musicxml_pair,
)
from omr_northstar.cli import main as cli_main
from omr_northstar.scoring import (
    PageMetrics,
    build_report,
    compute_negative_control_metrics,
)
from omr_northstar.validate import validate_page_records, validate_report


def _wrap_score(parts_xml: str) -> str:
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<score-partwise version="4.0">\n'
        f"{parts_xml}\n"
        "</score-partwise>\n"
    )


_VALID_GT_XML = _wrap_score(
    '<part id="P1">'
    '<measure number="1">'
    "<attributes><divisions>1</divisions>"
    "<time><beats>4</beats><beat-type>4</beat-type></time>"
    "<clef><sign>G</sign><line>2</line></clef></attributes>"
    "<note><pitch><step>C</step><octave>4</octave></pitch><duration>4</duration><voice>1</voice></note>"
    "</measure>"
    "</part>"
)


def _make_valid_page_record(**extra: object) -> dict[str, object]:
    rec: dict[str, object] = {
        "page_id": "ns-dev-0001",
        "work_id": "work-0001",
        "split": "dev-v1",
        "domain": "RWP",
        "complexity_tier": "T2",
        "visual_tier": "M",
        "repertoire_stratum": "T2.1",
        "staff_space_px": {"median": 10.5},
        "geometry": {"rotation_deg": 1.0, "keystone_x_deg": 2.0, "keystone_y_deg": -1.0},
        "photometry": {"weber_contrast": 0.7, "illumination_gradient_ev": 0.5},
        "optics_codec": {"blur_sigma_px": 0.8, "bit_depth": 24, "codec": "jpeg"},
        "provenance": {
            "source_type": "in_house_phone",
            "gt_verification": "double_blind_human_adjudicated",
        },
        "license": {"music_license": "PDM-1.0", "image_license": "CC-BY-4.0"},
    }
    rec.update(extra)
    return rec


def _make_base_report() -> dict[str, object]:
    pages = [
        PageMetrics(
            page_id=f"p_{d}",
            work_id=f"w_{d}",
            domain=d,
            tier="T2",
            s_note=0.9,
            s_struct=0.9,
            s_expr=0.9,
            s_play=0.9,
            wfpp=5.0,
            transcribe_cost=100.0,
        )
        for d in ("CDR", "ALS", "RWP", "HWM")
    ]
    return build_report(pages, system_name="test-sys", split="dev-v1")


class TestScoringAntiGamingAndLatency(unittest.TestCase):
    """Fix 1: NC-Gate unparseable/negative-count anti-gaming and latency_s >= 0."""

    def test_nc_gate_unparseable_fails(self) -> None:
        neg_unparseable = PageMetrics(
            page_id="nc_bad",
            work_id="w_nc",
            domain="RWP",
            tier="T0",
            s_note=0.0,
            s_struct=0.0,
            s_expr=0.0,
            s_play=0.0,
            wfpp=0.0,
            transcribe_cost=0.0,
            parseable=False,
            n_gt=0,
            n_pred=0,
            m_gt=0,
            m_pred=0,
        )
        res = compute_negative_control_metrics([neg_unparseable])
        self.assertFalse(res["nc_pass"])
        self.assertAlmostEqual(res["nmhr"], 1.0)
        self.assertEqual(res["nc_fp"], 0)

    def test_nc_gate_negative_counts_fail(self) -> None:
        neg_n = PageMetrics(
            page_id="nc_neg_n",
            work_id="w_nc1",
            domain="RWP",
            tier="T0",
            s_note=1.0,
            s_struct=1.0,
            s_expr=1.0,
            s_play=1.0,
            wfpp=0.0,
            transcribe_cost=0.0,
            parseable=True,
            n_gt=0,
            n_pred=-3,
            m_gt=0,
            m_pred=0,
        )
        neg_m = PageMetrics(
            page_id="nc_neg_m",
            work_id="w_nc2",
            domain="RWP",
            tier="T0",
            s_note=1.0,
            s_struct=1.0,
            s_expr=1.0,
            s_play=1.0,
            wfpp=0.0,
            transcribe_cost=0.0,
            parseable=True,
            n_gt=0,
            n_pred=0,
            m_gt=0,
            m_pred=-1,
        )
        res = compute_negative_control_metrics([neg_n, neg_m])
        self.assertFalse(res["nc_pass"])
        self.assertAlmostEqual(res["nmhr"], 1.0)
        self.assertEqual(res["nc_fp"], 0)

    def test_page_metrics_rejects_negative_latency(self) -> None:
        with self.assertRaises(ValueError):
            PageMetrics(
                page_id="p_neg_lat",
                work_id="w1",
                domain="CDR",
                tier="T1",
                s_note=0.9,
                s_struct=0.9,
                s_expr=0.9,
                s_play=0.9,
                wfpp=1.0,
                transcribe_cost=10.0,
                latency_s=-0.01,
            )
        ok = PageMetrics(
            page_id="p_zero_lat",
            work_id="w1",
            domain="CDR",
            tier="T1",
            s_note=0.9,
            s_struct=0.9,
            s_expr=0.9,
            s_play=0.9,
            wfpp=1.0,
            transcribe_cost=10.0,
            latency_s=0.0,
        )
        self.assertEqual(ok.latency_s, 0.0)


class TestCERSafetyAndBSVRAntiGaming(unittest.TestCase):
    """Fix 2: ArithmeticError safety, <=256 staff cap, and zero-duration BSVR anti-gaming."""

    def test_parse_helpers_catch_arithmetic_errors(self) -> None:
        with self.assertRaises(ValueError):
            _parse_fraction("1/0")
        with self.assertRaises(ValueError):
            _parse_int("1e500")
        with self.assertRaises(ValueError):
            _parse_int("1/0")

    def test_score_musicxml_pair_handles_arithmetic_errors_cleanly(self) -> None:
        malformed_cases = [
            _VALID_GT_XML.replace("<duration>4</duration>", "<duration>1/0</duration>"),
            _VALID_GT_XML.replace(
                "<step>C</step>", "<step>C</step><alter>1e500</alter>"
            ),
            _VALID_GT_XML.replace(
                "<step>C</step>", "<step>C</step><alter>1/0</alter>"
            ),
            _VALID_GT_XML.replace("<octave>4</octave>", "<octave>1e500</octave>"),
        ]
        for idx, bad_xml in enumerate(malformed_cases):
            pm = score_musicxml_pair(
                bad_xml,
                _VALID_GT_XML,
                page_id=f"arith_{idx}",
                work_id="w1",
                domain="CDR",
            )
            self.assertFalse(pm.parseable, f"case {idx} should return parseable=False")
            self.assertEqual(pm.n_pred, 0)

    def test_staves_and_staff_cap_at_256(self) -> None:
        xml_staves_257 = _wrap_score(
            '<part id="P1"><measure number="1">'
            "<attributes><divisions>1</divisions><staves>257</staves></attributes>"
            "</measure></part>"
        )
        with self.assertRaises(ValueError):
            parse_musicxml(xml_staves_257)
        pm1 = score_musicxml_pair(
            xml_staves_257, _VALID_GT_XML, page_id="staves257", work_id="w1", domain="CDR"
        )
        self.assertFalse(pm1.parseable)

        xml_staff_257 = _wrap_score(
            '<part id="P1"><measure number="1">'
            "<attributes><divisions>1</divisions></attributes>"
            "<note><pitch><step>C</step><octave>4</octave></pitch>"
            "<duration>4</duration><voice>1</voice><staff>257</staff></note>"
            "</measure></part>"
        )
        with self.assertRaises(ValueError):
            parse_musicxml(xml_staff_257)
        pm2 = score_musicxml_pair(
            xml_staff_257, _VALID_GT_XML, page_id="staff257", work_id="w1", domain="CDR"
        )
        self.assertFalse(pm2.parseable)

        xml_clef_257 = _wrap_score(
            '<part id="P1"><measure number="1">'
            '<attributes><divisions>1</divisions><clef number="257"><sign>G</sign><line>2</line></clef></attributes>'
            "</measure></part>"
        )
        with self.assertRaises(ValueError):
            parse_musicxml(xml_clef_257)

        xml_staves_256 = _wrap_score(
            '<part id="P1"><measure number="1">'
            "<attributes><divisions>1</divisions><staves>256</staves></attributes>"
            "</measure></part>"
        )
        parsed = parse_musicxml(xml_staves_256)
        self.assertEqual(len(parsed.parts), 256)

    def test_bsvr_zero_duration_gaming_penalized(self) -> None:
        gt = parse_musicxml(_VALID_GT_XML)
        gt_m = gt.measures[0]

        zero_rest_xml = _wrap_score(
            '<part id="P1"><measure number="1">'
            "<attributes><divisions>1</divisions>"
            "<time><beats>4</beats><beat-type>4</beat-type></time></attributes>"
            "<note><rest/><duration>0</duration><voice>1</voice></note>"
            "</measure></part>"
        )
        grace_only_xml = _wrap_score(
            '<part id="P1"><measure number="1">'
            "<attributes><divisions>1</divisions>"
            "<time><beats>4</beats><beat-type>4</beat-type></time></attributes>"
            "<note><grace/><pitch><step>C</step><octave>4</octave></pitch><voice>1</voice></note>"
            "</measure></part>"
        )
        orphan_chord_xml = _wrap_score(
            '<part id="P1"><measure number="1">'
            "<attributes><divisions>1</divisions>"
            "<time><beats>4</beats><beat-type>4</beat-type></time></attributes>"
            "<note><chord/><pitch><step>C</step><octave>4</octave></pitch><duration>4</duration><voice>1</voice></note>"
            "</measure></part>"
        )

        for label, bad_xml in [
            ("zero_rest", zero_rest_xml),
            ("grace_only", grace_only_xml),
            ("orphan_chord", orphan_chord_xml),
        ]:
            pred = parse_musicxml(bad_xml)
            self.assertEqual(
                _measure_bsvr_counts(pred.measures[0], gt_m, standalone=False),
                (0, 1),
                f"{label} should return (0, 1) against non-empty GT",
            )
            pm = score_musicxml_pair(
                bad_xml, _VALID_GT_XML, page_id=label, work_id="w1", domain="CDR"
            )
            self.assertEqual(pm.bsvr, 0.0, f"{label} should yield bsvr=0.0")


class TestCLIPerPageNegativeControlExclusion(unittest.TestCase):
    """Fix 3: CLI --include-per-page excludes negative-control pages."""

    def test_cli_excludes_negative_controls_from_per_page_scores(self) -> None:
        payload = {
            "system_name": "cli-nc-test",
            "split": "dev-v1",
            "pages": [
                {
                    "page_id": "music_1",
                    "work_id": "w1",
                    "domain": "CDR",
                    "tier": "T1",
                    "s_note": 0.95,
                    "s_struct": 0.95,
                    "s_expr": 0.95,
                    "s_play": 0.95,
                    "wfpp": 2.0,
                    "transcribe_cost": 50.0,
                    "n_gt": 20,
                    "n_pred": 20,
                    "m_gt": 4,
                    "m_pred": 4,
                },
                {
                    "page_id": "neg_ctrl_1",
                    "work_id": "w_nc",
                    "domain": "RWP",
                    "tier": "T0",
                    "s_note": 1.0,
                    "s_struct": 1.0,
                    "s_expr": 1.0,
                    "s_play": 1.0,
                    "wfpp": 0.0,
                    "transcribe_cost": 0.0,
                    "n_gt": 0,
                    "n_pred": 0,
                    "m_gt": 0,
                    "m_pred": 0,
                },
            ],
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            in_path = pathlib.Path(tmpdir) / "in.json"
            out_path = pathlib.Path(tmpdir) / "report.json"
            in_path.write_text(json.dumps(payload), encoding="utf-8")
            rc = cli_main(
                ["score", str(in_path), "--include-per-page", "--json-out", str(out_path)]
            )
            self.assertEqual(rc, 0)
            rep = json.loads(out_path.read_text(encoding="utf-8"))
            per_page = rep["layer4_forensic_pack"]["per_page_scores"]
            self.assertEqual([p["page_id"] for p in per_page], ["music_1"])
            self.assertEqual(rep["nc_gate"]["n_pages"], 1)
            self.assertTrue(rep["nc_gate"]["nc_pass"])


class TestValidateV03Fields(unittest.TestCase):
    """Fix 4: validate.py checks v0.3 page & report fields."""

    def test_validate_page_era_and_capture_artifacts(self) -> None:
        ok_rec = _make_valid_page_record(
            era="19c", capture_artifacts=["glare", "page_curl"]
        )
        self.assertEqual(validate_page_records([ok_rec]), [])

        ok_null_era = _make_valid_page_record(era=None)
        self.assertEqual(validate_page_records([ok_null_era]), [])

        bad_era = _make_valid_page_record(era="17c")
        self.assertTrue(any("era" in e for e in validate_page_records([bad_era])))

        bad_ca_dup = _make_valid_page_record(capture_artifacts=["glare", "glare"])
        self.assertTrue(
            any("duplicate capture_artifacts" in e for e in validate_page_records([bad_ca_dup]))
        )

        bad_ca_empty = _make_valid_page_record(capture_artifacts=["glare", "  "])
        self.assertTrue(
            any("non-empty strings" in e for e in validate_page_records([bad_ca_empty]))
        )

        bad_ca_type = _make_valid_page_record(capture_artifacts="glare")
        self.assertTrue(
            any("capture_artifacts must be a list" in e for e in validate_page_records([bad_ca_type]))
        )

    def test_validate_report_nc_gate(self) -> None:
        rep = _make_base_report()
        self.assertEqual(validate_report(rep), [])

        bad_missing = copy.deepcopy(rep)
        del bad_missing["nc_gate"]["ns_nc"]  # type: ignore[index]
        self.assertTrue(any("nc_gate" in e for e in validate_report(bad_missing)))

        bad_nmhr = copy.deepcopy(rep)
        bad_nmhr["nc_gate"]["nmhr"] = 1.5  # type: ignore[index]
        self.assertTrue(any("nc_gate.nmhr" in e for e in validate_report(bad_nmhr)))

        bad_extra = copy.deepcopy(rep)
        bad_extra["nc_gate"]["bogus"] = 1  # type: ignore[index]
        self.assertTrue(any("nc_gate: unknown field" in e for e in validate_report(bad_extra)))

    def test_validate_report_paired_deltas_bounds(self) -> None:
        rep = _make_base_report()
        rep["layer2_matrix_and_deltas"]["paired_deltas"]["delta_hwm_photo"] = -12.5  # type: ignore[index]
        self.assertEqual(validate_report(rep), [])

        bad_hwm = copy.deepcopy(rep)
        bad_hwm["layer2_matrix_and_deltas"]["paired_deltas"]["delta_hwm_photo"] = -105.0  # type: ignore[index]
        self.assertTrue(any("delta_hwm_photo" in e for e in validate_report(bad_hwm)))

        bad_key = copy.deepcopy(rep)
        bad_key["layer2_matrix_and_deltas"]["paired_deltas"]["delta_unknown"] = 1.0  # type: ignore[index]
        self.assertTrue(any("unknown key" in e for e in validate_report(bad_key)))

    def test_validate_report_cfr_by_reason(self) -> None:
        rep = _make_base_report()
        bad_key = copy.deepcopy(rep)
        bad_key["layer4_forensic_pack"]["cfr_by_reason"]["mystery"] = 0.1  # type: ignore[index]
        self.assertTrue(any("unknown reason" in e for e in validate_report(bad_key)))

        bad_val = copy.deepcopy(rep)
        bad_val["layer4_forensic_pack"]["cfr_by_reason"]["unparseable"] = 1.2  # type: ignore[index]
        self.assertTrue(any("cfr_by_reason.unparseable" in e for e in validate_report(bad_val)))

    def test_validate_report_metadata_slices(self) -> None:
        rep = _make_base_report()
        rep["layer4_forensic_pack"]["metadata_slices"] = {  # type: ignore[index]
            "by_era": {
                "19c": {
                    "count": 5,
                    "mean_q": 75.0,
                    "mean_s_note": 0.8,
                    "mean_s_struct": 0.75,
                    "mean_s_expr": 0.7,
                    "cfr": 0.0,
                }
            },
            "by_capture_artifact": {
                "glare": {
                    "count": 2,
                    "mean_q": 60.0,
                    "mean_s_note": 0.65,
                    "mean_s_struct": 0.6,
                    "mean_s_expr": 0.55,
                    "cfr": 0.5,
                }
            },
        }
        self.assertEqual(validate_report(rep), [])

        bad_group = copy.deepcopy(rep)
        bad_group["layer4_forensic_pack"]["metadata_slices"]["by_mood"] = {}  # type: ignore[index]
        self.assertTrue(any("unknown slice group" in e for e in validate_report(bad_group)))

        bad_count = copy.deepcopy(rep)
        bad_count["layer4_forensic_pack"]["metadata_slices"]["by_era"]["19c"]["count"] = 0  # type: ignore[index]
        self.assertTrue(any(".count" in e for e in validate_report(bad_count)))

        bad_q = copy.deepcopy(rep)
        bad_q["layer4_forensic_pack"]["metadata_slices"]["by_era"]["19c"]["mean_q"] = 101.0  # type: ignore[index]
        self.assertTrue(any(".mean_q" in e for e in validate_report(bad_q)))

    def test_validate_report_page_summary_and_matrix_cell_bounds(self) -> None:
        rep = _make_base_report()
        rep["layer4_forensic_pack"]["per_page_scores"] = [  # type: ignore[index]
            {
                "page_id": "p1",
                "work_id": "w1",
                "domain": "CDR",
                "tier": "T1",
                "q_score": 88.0,
                "wfpp": 5.0,
                "ntsr": 0.9,
                "catastrophic_failure": False,
            }
        ]
        self.assertEqual(validate_report(rep), [])

        # Invalid worst_pages / best_pages / per_page_scores bounds
        for roster_path in (
            ("layer4_forensic_pack", "worst_pages"),
            ("layer4_forensic_pack", "best_pages"),
            ("layer4_forensic_pack", "per_page_scores"),
        ):
            bad_q = copy.deepcopy(rep)
            bad_q[roster_path[0]][roster_path[1]][0]["q_score"] = 105.0  # type: ignore[index]
            self.assertTrue(any(".q_score" in e for e in validate_report(bad_q)), roster_path)

            bad_wfpp = copy.deepcopy(rep)
            bad_wfpp[roster_path[0]][roster_path[1]][0]["wfpp"] = -0.5  # type: ignore[index]
            self.assertTrue(any(".wfpp" in e for e in validate_report(bad_wfpp)), roster_path)

            bad_cf = copy.deepcopy(rep)
            bad_cf[roster_path[0]][roster_path[1]][0]["catastrophic_failure"] = 1  # type: ignore[index]
            self.assertTrue(
                any(".catastrophic_failure" in e for e in validate_report(bad_cf)), roster_path
            )

        bad_top_pps = copy.deepcopy(rep)
        bad_top_pps["per_page_scores"] = [
            {
                "page_id": "p1",
                "domain": "CDR",
                "q_score": float("nan"),
                "wfpp": 0.0,
                "catastrophic_failure": False,
            }
        ]
        self.assertTrue(any("per_page_scores[0].q_score" in e for e in validate_report(bad_top_pps)))

        # Invalid tier_domain_matrix cell schemas
        bad_mat_missing = copy.deepcopy(rep)
        del bad_mat_missing["layer2_matrix_and_deltas"]["tier_domain_matrix"]["T0"]  # type: ignore[index]
        self.assertTrue(any("missing tier 'T0'" in e for e in validate_report(bad_mat_missing)))

        bad_mat_cell = copy.deepcopy(rep)
        bad_mat_cell["layer2_matrix_and_deltas"]["tier_domain_matrix"]["T0"]["CDR"]["mean_q"] = 120.0  # type: ignore[index]
        self.assertTrue(any("T0.CDR.mean_q" in e for e in validate_report(bad_mat_cell)))

        bad_mat_cnt = copy.deepcopy(rep)
        bad_mat_cnt["layer2_matrix_and_deltas"]["tier_domain_matrix"]["T0"]["CDR"]["count"] = True  # type: ignore[index]
        self.assertTrue(any("T0.CDR.count" in e for e in validate_report(bad_mat_cnt)))

        bad_mat_extra = copy.deepcopy(rep)
        bad_mat_extra["layer2_matrix_and_deltas"]["tier_domain_matrix"]["T0"]["CDR"]["extra"] = 1  # type: ignore[index]
        self.assertTrue(any("T0.CDR: unknown field" in e for e in validate_report(bad_mat_extra)))

    def test_validate_page_records_missing_enum_and_range_checks(self) -> None:
        ok = _make_valid_page_record(
            era_sub_bucket="early_20c_1900_1959",
            dpi_bucket="dpi_gt_300",
        )
        ok["photometry"]["bleed_through_alpha"] = 0.2
        ok["photometry"]["specular_clip_area_pct"] = 5.0
        ok["optics_codec"]["quality_factor"] = 85
        ok["provenance"]["human_agreement_f1"] = 0.96
        self.assertEqual(validate_page_records([ok]), [])

        for bucket in (
            "dpi_72_110",
            "dpi_115_145",
            "dpi_150_185",
            "dpi_190_240",
            "dpi_250_300",
            "dpi_gt_300",
            "sensor_24_48mp",
        ):
            self.assertEqual(
                validate_page_records([_make_valid_page_record(dpi_bucket=bucket)]),
                [],
                f"Expected dpi_bucket={bucket!r} to be valid",
            )

        bad_esb = _make_valid_page_record(era_sub_bucket="18c_early")
        self.assertTrue(any("era_sub_bucket" in e for e in validate_page_records([bad_esb])))

        bad_dpi = _make_valid_page_record(dpi_bucket="dpi_999")
        self.assertTrue(any("dpi_bucket" in e for e in validate_page_records([bad_dpi])))

        bad_qf = _make_valid_page_record()
        bad_qf["optics_codec"]["quality_factor"] = 101
        self.assertTrue(any("quality_factor" in e for e in validate_page_records([bad_qf])))

        bad_qf_bool = _make_valid_page_record()
        bad_qf_bool["optics_codec"]["quality_factor"] = True
        self.assertTrue(any("quality_factor" in e for e in validate_page_records([bad_qf_bool])))

        bad_bta = _make_valid_page_record()
        bad_bta["photometry"]["bleed_through_alpha"] = 1.5
        self.assertTrue(any("bleed_through_alpha" in e for e in validate_page_records([bad_bta])))

        bad_spec = _make_valid_page_record()
        bad_spec["photometry"]["specular_clip_area_pct"] = -1.0
        self.assertTrue(any("specular_clip_area_pct" in e for e in validate_page_records([bad_spec])))

        bad_haf = _make_valid_page_record()
        bad_haf["provenance"]["human_agreement_f1"] = 1.2
        self.assertTrue(any("human_agreement_f1" in e for e in validate_page_records([bad_haf])))


if __name__ == "__main__":
    unittest.main()

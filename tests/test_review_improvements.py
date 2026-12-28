"""Regression tests for 5-reviewer audit P0/P1 improvements in OMR-NorthStar."""

from __future__ import annotations

import copy
import json
import pathlib
import shutil
import tempfile
import unittest
import zipfile

from omr_northstar.cer import (
    MAX_MXL_UNCOMPRESSED_BYTES,
    parse_musicxml_file,
    score_musicxml_pair,
)
from omr_northstar.cli import main as cli_main
from omr_northstar.compare import compare_reports
from omr_northstar.pilot import run_oracle_baseline
from omr_northstar.scoring import (
    DOMAINS,
    PageMetrics,
    build_report,
    compute_negative_control_metrics,
)
from omr_northstar.validate import (
    validate_manifest,
    validate_page_records,
    validate_report,
)

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
PILOT_DIR = REPO_ROOT / "pilot_dev_v0_1"


def _make_music_pages(s_val: float = 0.90) -> list[PageMetrics]:
    return [
        PageMetrics(
            page_id=f"p_{d}",
            work_id=f"w_{d}",
            domain=d,
            tier="T2",
            s_note=s_val,
            s_struct=s_val,
            s_expr=s_val,
            s_play=s_val,
            wfpp=(1.0 - s_val) * 100.0,
            transcribe_cost=100.0,
            n_gt=40,
            n_pred=40,
            m_gt=8,
            m_pred=8,
        )
        for d in DOMAINS
    ]


class TestNegativeControlIntegrity(unittest.TestCase):
    """Explicit is_negative_control, blank-staff routing, and vacuous NC-Gate fail."""

    def test_blank_staff_with_measures_routed_to_nc_gate_not_als(self) -> None:
        music = _make_music_pages(0.85)
        blank_staff = PageMetrics(
            page_id="ns-pilot-006",
            work_id="pilot-w05",
            domain="ALS",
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
            m_gt=4,
            m_pred=0,
            is_negative_control=True,
        )
        rep_music = build_report(music, system_name="s", n_boot=20)
        rep_with_nc = build_report(music + [blank_staff], system_name="s", n_boot=20)

        # ALS stratum must be untouched by the blank-staff negative control
        self.assertEqual(
            rep_music["layer1_headline"]["stratum_scores"]["ALS"],
            rep_with_nc["layer1_headline"]["stratum_scores"]["ALS"],
        )
        self.assertEqual(rep_with_nc["nc_gate"]["n_pages"], 1)
        self.assertTrue(rep_with_nc["nc_gate"]["nc_pass"])
        self.assertEqual(rep_with_nc["nc_gate"]["status"], "PASS")
        self.assertEqual(validate_report(rep_with_nc), [])

    def test_pilot_oracle_routes_ns_pilot_006_to_nc_gate(self) -> None:
        rep = run_oracle_baseline(PILOT_DIR)
        self.assertEqual(validate_report(rep), [])
        self.assertEqual(rep["nc_gate"]["n_pages"], 1)
        self.assertTrue(rep["nc_gate"]["nc_pass"])
        self.assertAlmostEqual(rep["nc_gate"]["ns_nc"], 100.0, places=4)
        # ALS should only contain music pages (ns-pilot-004, ns-pilot-005), not ns-pilot-006
        t0_als = rep["layer2_matrix_and_deltas"]["tier_domain_matrix"]["T0"]["ALS"]
        self.assertEqual(t0_als["count"], 0)

    def test_vacuous_nc_gate_fails_by_default_unless_allow_empty_nc(self) -> None:
        res_default = compute_negative_control_metrics([])
        self.assertEqual(res_default["n_pages"], 0)
        self.assertFalse(res_default["nc_pass"])
        self.assertEqual(res_default["status"], "INCONCLUSIVE")

        res_allowed = compute_negative_control_metrics([], allow_empty_nc=True)
        self.assertEqual(res_allowed["n_pages"], 0)
        self.assertTrue(res_allowed["nc_pass"])
        self.assertEqual(res_allowed["status"], "PASS")

        rep_default = build_report(_make_music_pages(), system_name="no-nc", n_boot=20)
        self.assertFalse(rep_default["nc_gate"]["nc_pass"])
        self.assertEqual(rep_default["nc_gate"]["status"], "INCONCLUSIVE")
        self.assertEqual(validate_report(rep_default), [])

        rep_allowed = build_report(
            _make_music_pages(), system_name="no-nc-ok", n_boot=20, allow_empty_nc=True
        )
        self.assertTrue(rep_allowed["nc_gate"]["nc_pass"])
        self.assertEqual(rep_allowed["nc_gate"]["status"], "PASS")
        self.assertEqual(validate_report(rep_allowed), [])


class TestValidationAndComparisonHardening(unittest.TestCase):
    """NC-Gate arithmetic, compare_reports NC/split/page-set regressions, engraver normalization, provenance."""

    def test_validate_report_enforces_nc_gate_arithmetic_and_consistency(self) -> None:
        nc_fail = PageMetrics(
            page_id="nc1",
            work_id="w_nc",
            domain="ALS",
            tier="T0",
            s_note=0.0,
            s_struct=0.0,
            s_expr=0.0,
            s_play=0.0,
            wfpp=5.0,
            transcribe_cost=0.0,
            n_gt=0,
            n_pred=3,
            m_gt=0,
            m_pred=1,
            is_negative_control=True,
        )
        rep = build_report(_make_music_pages() + [nc_fail], system_name="sys", n_boot=20)
        self.assertEqual(validate_report(rep), [])

        # Tampered ns_nc arithmetic
        bad_arith = copy.deepcopy(rep)
        bad_arith["nc_gate"]["ns_nc"] = bad_arith["layer1_headline"]["ns_score"]
        errs = validate_report(bad_arith)
        self.assertTrue(any("arithmetic mismatch" in e for e in errs), errs)

        # Inconsistent nc_pass=True with nmhr > 0
        bad_pass = copy.deepcopy(rep)
        bad_pass["nc_gate"]["nc_pass"] = True
        bad_pass["nc_gate"]["status"] = "PASS"
        errs2 = validate_report(bad_pass)
        self.assertTrue(any("nc_pass" in e for e in errs2), errs2)

    def test_compare_reports_fails_on_nc_regression_and_integrity_mismatch(self) -> None:
        nc_ok = PageMetrics(
            "nc1", "w_nc", "ALS", "T0", 1.0, 1.0, 1.0, 1.0, 0.0, 0.0,
            n_gt=0, n_pred=0, m_gt=0, m_pred=0, is_negative_control=True,
        )
        nc_bad = PageMetrics(
            "nc1", "w_nc", "ALS", "T0", 0.0, 0.0, 0.0, 0.0, 5.0, 0.0,
            n_gt=0, n_pred=4, m_gt=0, m_pred=1, is_negative_control=True,
        )
        rep_a = build_report(_make_music_pages(0.80) + [nc_ok], system_name="a", n_boot=20)
        rep_b = build_report(_make_music_pages(0.90) + [nc_bad], system_name="b", n_boot=20)

        diff = compare_reports(rep_a, rep_b, n_perm=100, seed=42)
        self.assertFalse(diff["passed"])
        self.assertTrue(
            any(r["scope"] == "nc_gate" and r["key"] == "nc_pass" for r in diff["regressions"]),
            diff["regressions"],
        )

        # Split mismatch fails in strict (default) mode, passes when strict=False
        rep_c = build_report(_make_music_pages(0.90) + [nc_ok], system_name="c", split="test-v1", n_boot=20)
        diff_strict = compare_reports(rep_a, rep_c, n_perm=100, seed=42)
        self.assertFalse(diff_strict["passed"])
        self.assertTrue(
            any(r["scope"] == "integrity" and r["key"] == "split_mismatch" for r in diff_strict["regressions"])
        )
        diff_relaxed = compare_reports(rep_a, rep_c, n_perm=100, seed=42, strict=False)
        self.assertTrue(diff_relaxed["passed"])

    def test_engraver_cap_normalizes_parenthetical_font_suffix(self) -> None:
        def _rec(idx: int, eng: str) -> dict[str, object]:
            return {
                "page_id": f"cdr_{idx}",
                "work_id": f"w_{idx}",
                "split": "dev-v1",
                "domain": "CDR",
                "complexity_tier": "T1",
                "visual_tier": "E",
                "repertoire_stratum": "T1.1",
                "staff_space_px": {"median": 12.0},
                "geometry": {"rotation_deg": 0.0, "keystone_x_deg": 0.0, "keystone_y_deg": 0.0},
                "photometry": {"weber_contrast": 0.95, "illumination_gradient_ev": 0.0},
                "optics_codec": {"blur_sigma_px": 0.0, "bit_depth": 8, "codec": "png"},
                "provenance": {
                    "source_type": "born_digital_engraving",
                    "engraver_or_publisher": eng,
                    "gt_verification": "born_digital_canonical",
                },
                "license": {"music_license": "CC0-1.0", "image_license": "CC0-1.0"},
            }

        # 10 CDR pages: 2 MuseScore 4 variants with different parenthetical fonts -> 20% > 15% cap!
        pages = [
            _rec(0, "MuseScore 4 (Leland)"),
            _rec(1, "MuseScore 4 (Bravura)"),
        ] + [_rec(i, f"OtherEngraver_{i}") for i in range(2, 10)]
        errs = validate_page_records(pages)
        self.assertTrue(
            any("MuseScore 4" in e and "exceeds 15% cap" in e for e in errs),
            errs,
        )

    def test_provenance_schema_and_validation(self) -> None:
        schema = json.loads(
            (REPO_ROOT / "schemas" / "report.schema.json").read_text(encoding="utf-8")
        )
        self.assertIn("provenance", schema["properties"])
        prov_props = schema["properties"]["provenance"]["properties"]
        for key in (
            "manifest_sha256",
            "scorer_version",
            "git_sha",
            "seed",
            "export_backend",
            "py_fallback_count",
            "rust_pages",
        ):
            self.assertIn(key, prov_props)

        rep = build_report(
            _make_music_pages(),
            system_name="prov-test",
            n_boot=20,
            provenance={
                "manifest_sha256": "a" * 64,
                "scorer_version": "1.0.0",
                "git_sha": "abcdef1",
                "seed": 42,
                "export_backend": "mscz-rs",
                "py_fallback_count": 0,
                "rust_pages": 125,
            },
        )
        self.assertEqual(validate_report(rep), [])

        bad_prov = copy.deepcopy(rep)
        bad_prov["provenance"]["manifest_sha256"] = "not-a-sha"
        bad_prov["provenance"]["py_fallback_count"] = -1
        bad_prov["provenance"]["extra_key"] = True
        errs = validate_report(bad_prov)
        self.assertTrue(any("manifest_sha256" in e for e in errs), errs)
        self.assertTrue(any("py_fallback_count" in e for e in errs), errs)
        self.assertTrue(any("unknown field" in e for e in errs), errs)


class TestSecurityAndScoringAccuracy(unittest.TestCase):
    """MXL 32 MiB zip-bomb guard, strict_missing_tiers, repeat/volta barline checks."""

    def test_mxl_zip_bomb_rejected_over_32_mib(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bomb_path = pathlib.Path(tmp) / "bomb.mxl"
            # > 32 MiB of spaces compresses to ~33 KB on disk
            payload = b" " * (MAX_MXL_UNCOMPRESSED_BYTES + 1024)
            with zipfile.ZipFile(bomb_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                zf.writestr("score.musicxml", payload)
            with self.assertRaises(ValueError) as ctx:
                parse_musicxml_file(bomb_path)
            self.assertIn("exceeds limit", str(ctx.exception))

    def test_repeat_and_volta_mismatch_penalizes_barline_structure(self) -> None:
        gt_xml = (
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<score-partwise version="3.1"><part-list><score-part id="P1"><part-name>P1</part-name></score-part></part-list>'
            '<part id="P1"><measure number="1">'
            '<attributes><divisions>1</divisions><time><beats>4</beats><beat-type>4</beat-type></time></attributes>'
            '<barline location="left"><repeat direction="forward"/></barline>'
            '<note><pitch><step>C</step><octave>4</octave></pitch><duration>4</duration><type>whole</type></note>'
            '<barline location="right"><repeat direction="backward"/></barline>'
            '</measure></part></score-partwise>'
        )
        pred_no_repeat = (
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<score-partwise version="3.1"><part-list><score-part id="P1"><part-name>P1</part-name></score-part></part-list>'
            '<part id="P1"><measure number="1">'
            '<attributes><divisions>1</divisions><time><beats>4</beats><beat-type>4</beat-type></time></attributes>'
            '<note><pitch><step>C</step><octave>4</octave></pitch><duration>4</duration><type>whole</type></note>'
            '</measure></part></score-partwise>'
        )
        pm_exact = score_musicxml_pair(gt_xml, gt_xml, page_id="r1", work_id="w1", domain="CDR")
        pm_miss = score_musicxml_pair(pred_no_repeat, gt_xml, page_id="r1", work_id="w1", domain="CDR")
        self.assertAlmostEqual(pm_exact.s_struct, 1.0, places=4)
        self.assertLess(pm_miss.s_struct, pm_exact.s_struct)

    def test_build_report_strict_missing_tiers_and_cli_override(self) -> None:
        pages = _make_music_pages(0.90)  # only T2 present
        rep_dev = build_report(pages, system_name="s", split="dev-v1", strict_missing_tiers=False, n_boot=20)
        rep_strict = build_report(pages, system_name="s", split="test-v1", strict_missing_tiers=True, n_boot=20)
        self.assertGreater(
            rep_dev["layer1_headline"]["tier_weighted_ns"],
            rep_strict["layer1_headline"]["tier_weighted_ns"],
        )


class TestEvalDirAndDecontamCLI(unittest.TestCase):
    """End-to-end CLI tests for `eval-dir` and `decontam`."""

    def test_eval_dir_end_to_end_on_pilot_with_sentinels_and_crash_isolation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            pred_dir = root / "preds"
            pred_dir.mkdir()

            # Copy all GT XMLs as predictions, except:
            # - ns-pilot-006 (NC blank staff): use .empty.json sentinel -> clean NC pass!
            # - ns-pilot-001: write corrupted XML -> caught into parseable=False, CF=1 without crashing!
            for gt_file in (PILOT_DIR / "gt").glob("*.musicxml"):
                if gt_file.stem == "ns-pilot-006":
                    (pred_dir / "ns-pilot-006.empty.json").write_text(
                        json.dumps({"item_id": "ns-pilot-006", "has_music": False}),
                        encoding="utf-8",
                    )
                elif gt_file.stem == "ns-pilot-001":
                    (pred_dir / "ns-pilot-001.musicxml").write_text(
                        "<score-partwise><broken", encoding="utf-8"
                    )
                else:
                    shutil.copy2(gt_file, pred_dir / gt_file.name)

            out_path = root / "out" / "pilot_report.json"
            rc = cli_main(
                [
                    "eval-dir",
                    "--manifest",
                    str(PILOT_DIR / "manifest.json"),
                    "--pred-dir",
                    str(pred_dir),
                    "--out",
                    str(out_path),
                    "--n-boot",
                    "50",
                    "--seed",
                    "7",
                ]
            )
            self.assertEqual(rc, 0)
            self.assertTrue(out_path.is_file())
            self.assertFalse(out_path.with_name(out_path.name + ".tmp").exists())

            rep = json.loads(out_path.read_text(encoding="utf-8"))
            rep["omr_northstar_git_sha"] = "deadbeef"
            rep["sheet_music_converter_git_sha"] = "cafebabe"
            self.assertEqual(validate_report(rep), [])
            self.assertEqual(rep["nc_gate"]["n_pages"], 1)
            self.assertTrue(rep["nc_gate"]["nc_pass"])
            self.assertEqual(len(rep["provenance"]["manifest_sha256"]), 64)
            # ns-pilot-001 corrupted XML must be isolated as unparseable CF=1
            per_page = {p["page_id"]: p for p in rep["layer4_forensic_pack"]["per_page_scores"]}
            self.assertNotIn("ns-pilot-006", per_page)
            self.assertTrue(per_page["ns-pilot-001"]["catastrophic_failure"])
            self.assertEqual(per_page["ns-pilot-001"]["q_score"], 0.0)
            # Other music pages score 100.0
            self.assertAlmostEqual(per_page["ns-pilot-002"]["q_score"], 100.0, places=4)

    def test_decontam_cli_build_and_check_overlap(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            idx_path = root / "index.json"
            rc_build = cli_main(
                [
                    "decontam",
                    "--build-index",
                    str(PILOT_DIR / "gt"),
                    "--out",
                    str(idx_path),
                ]
            )
            self.assertEqual(rc_build, 0)
            self.assertTrue(idx_path.is_file())

            # Checking pilot GT against itself must detect overlap (exit 1)
            overlap_out = root / "overlaps.json"
            rc_leak = cli_main(
                [
                    "decontam",
                    "--index",
                    str(idx_path),
                    "--candidate-dir",
                    str(PILOT_DIR / "gt"),
                    "--out",
                    str(overlap_out),
                ]
            )
            self.assertEqual(rc_leak, 1)
            overlaps = json.loads(overlap_out.read_text(encoding="utf-8"))
            self.assertGreater(len(overlaps), 0)

            # Empty candidate dir -> clean (exit 0)
            clean_dir = root / "clean"
            clean_dir.mkdir()
            rc_clean = cli_main(
                [
                    "decontam",
                    "--index",
                    str(idx_path),
                    "--candidate-dir",
                    str(clean_dir),
                ]
            )
            self.assertEqual(rc_clean, 0)

    def test_compare_reports_fails_on_manifest_sha256_mismatch_in_strict_mode(self) -> None:
        rep_a = build_report(_make_music_pages(0.85), system_name="a", n_boot=20)
        rep_b = build_report(_make_music_pages(0.90), system_name="b", n_boot=20)
        rep_a["provenance"] = {"manifest_sha256": "a" * 64}
        rep_b["provenance"] = {"manifest_sha256": "b" * 64}
        diff_strict = compare_reports(rep_a, rep_b, n_perm=100, seed=42, strict=True)
        self.assertFalse(diff_strict["passed"])
        self.assertTrue(
            any(
                r["scope"] == "integrity" and r["key"] == "manifest_sha256_mismatch"
                for r in diff_strict["regressions"]
            ),
            diff_strict["regressions"],
        )
        diff_relaxed = compare_reports(rep_a, rep_b, n_perm=100, seed=42, strict=False)
        self.assertTrue(diff_relaxed["passed"])

    def test_r2_git_sha_validation_and_one_sided_manifest_sha(self) -> None:
        rep_a = build_report(_make_music_pages(0.85), system_name="a", n_boot=20)
        rep_b = build_report(_make_music_pages(0.90), system_name="b", n_boot=20)

        # Validate omr_northstar_git_sha and sheet_music_converter_git_sha
        rep_bad = copy.deepcopy(rep_a)
        rep_bad["omr_northstar_git_sha"] = "   "
        rep_bad["sheet_music_converter_git_sha"] = 123
        errs = validate_report(rep_bad)
        self.assertTrue(any("omr_northstar_git_sha" in e for e in errs), errs)
        self.assertTrue(any("sheet_music_converter_git_sha" in e for e in errs), errs)

        rep_null = copy.deepcopy(rep_a)
        rep_null["omr_northstar_git_sha"] = None
        rep_null["sheet_music_converter_git_sha"] = None
        self.assertEqual(validate_report(rep_null), [])

        # One-sided manifest_sha256 must flag mismatch & fail strict compare
        rep_a["provenance"] = {"manifest_sha256": "a" * 64}
        diff_strict = compare_reports(rep_a, rep_b, n_perm=100, seed=42, strict=True)
        self.assertFalse(diff_strict["passed"])
        self.assertIsNotNone(diff_strict["manifest_warning"])
        self.assertTrue(
            any(
                r["scope"] == "integrity" and r["key"] == "manifest_sha256_mismatch"
                for r in diff_strict["regressions"]
            ),
            diff_strict["regressions"],
        )

    def test_r2_multistaff_pickup_and_part_wide_context_changes(self) -> None:
        from omr_northstar.cer import align_and_score_cer, parse_musicxml

        # 1. Multi-staff pickup where staff 1 has quarter pickup and staff 2 is empty
        gt_xml = """<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <part-list><score-part id="P1"><part-name>Piano</part-name></score-part></part-list>
  <part id="P1">
    <measure number="0" implicit="yes">
      <attributes>
        <divisions>1</divisions><staves>2</staves>
        <key><fifths>0</fifths></key><time><beats>4</beats><beat-type>4</beat-type></time>
        <clef number="1"><sign>G</sign><line>2</line></clef>
        <clef number="2"><sign>F</sign><line>4</line></clef>
      </attributes>
      <note><pitch><step>C</step><octave>5</octave></pitch><duration>1</duration><voice>1</voice><type>quarter</type><staff>1</staff></note>
    </measure>
    <measure number="1">
      <note><pitch><step>D</step><octave>5</octave></pitch><duration>4</duration><voice>1</voice><type>whole</type><staff>1</staff></note>
      <backup><duration>4</duration></backup>
      <note><pitch><step>G</step><octave>3</octave></pitch><duration>4</duration><voice>2</voice><type>whole</type><staff>2</staff></note>
    </measure>
  </part>
</score-partwise>"""
        # Pred omits implicit="yes" on measure 0; staff 2 is still empty so must use shared g_part_act=1/4
        pred_xml = gt_xml.replace(' implicit="yes"', '')
        res = align_and_score_cer(parse_musicxml(pred_xml), parse_musicxml(gt_xml))
        self.assertAlmostEqual(res.s_play, 1.0, places=6)

        # 2. Mid-piece part-wide key/time after staff 1 diverged emits changes only for differing staves
        diverged_xml = """<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <part-list><score-part id="P1"><part-name>Piano</part-name></score-part></part-list>
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>1</divisions><staves>2</staves>
        <key><fifths>0</fifths></key><time><beats>4</beats><beat-type>4</beat-type></time>
        <clef number="1"><sign>G</sign><line>2</line></clef>
        <clef number="2"><sign>F</sign><line>4</line></clef>
      </attributes>
      <note><pitch><step>C</step><octave>5</octave></pitch><duration>4</duration><voice>1</voice><type>whole</type><staff>1</staff></note>
      <backup><duration>4</duration></backup>
      <note><pitch><step>C</step><octave>3</octave></pitch><duration>4</duration><voice>2</voice><type>whole</type><staff>2</staff></note>
    </measure>
    <measure number="2">
      <attributes><key number="1"><fifths>2</fifths></key></attributes>
      <note><pitch><step>D</step><octave>5</octave></pitch><duration>4</duration><voice>1</voice><type>whole</type><staff>1</staff></note>
      <backup><duration>4</duration></backup>
      <note><pitch><step>C</step><octave>3</octave></pitch><duration>4</duration><voice>2</voice><type>whole</type><staff>2</staff></note>
    </measure>
    <measure number="3">
      <attributes><key><fifths>0</fifths></key></attributes>
      <note><pitch><step>C</step><octave>5</octave></pitch><duration>4</duration><voice>1</voice><type>whole</type><staff>1</staff></note>
      <backup><duration>4</duration></backup>
      <note><pitch><step>C</step><octave>3</octave></pitch><duration>4</duration><voice>2</voice><type>whole</type><staff>2</staff></note>
    </measure>
  </part>
</score-partwise>"""
        cer_sc = parse_musicxml(diverged_xml)
        m3_s1 = [m for m in cer_sc.measures if m.part_id == "P1_s1" and m.index == 2][0]
        m3_s2 = [m for m in cer_sc.measures if m.part_id == "P1_s2" and m.index == 2][0]
        self.assertEqual([(c[2], c[3]) for c in m3_s1.context_changes], [("key", "0")])
        self.assertEqual(m3_s2.context_changes, ())

    def test_part_wide_transpose_per_staff_tracking(self) -> None:
        from fractions import Fraction
        from omr_northstar.cer import CERTranspose, parse_musicxml

        # Measure 1: staff 2 set to Bb (-2 semitones), staff 1 concert (0).
        # Measure 2: part-wide reset to concert (0) -> only staff 2 changed!
        # Measure 3: part-wide set to -2 -> only staff 1 changed (staff 2 was already concert in m2, wait:
        # if m2 reset both to 0, then in m3 both change; so test reset in m2, and separate score for -2!)
        reset_xml = """<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <part-list><score-part id="P1"><part-name>Horns</part-name></score-part></part-list>
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>1</divisions><staves>2</staves>
        <key><fifths>0</fifths></key><time><beats>4</beats><beat-type>4</beat-type></time>
        <transpose number="2"><diatonic>-1</diatonic><chromatic>-2</chromatic></transpose>
      </attributes>
      <note><pitch><step>C</step><octave>4</octave></pitch><duration>4</duration><voice>1</voice><staff>1</staff></note>
      <backup><duration>4</duration></backup>
      <note><pitch><step>D</step><octave>4</octave></pitch><duration>4</duration><voice>2</voice><staff>2</staff></note>
    </measure>
    <measure number="2">
      <attributes><transpose><diatonic>0</diatonic><chromatic>0</chromatic></transpose></attributes>
      <note><pitch><step>C</step><octave>4</octave></pitch><duration>4</duration><voice>1</voice><staff>1</staff></note>
      <backup><duration>4</duration></backup>
      <note><pitch><step>C</step><octave>4</octave></pitch><duration>4</duration><voice>2</voice><staff>2</staff></note>
    </measure>
  </part>
</score-partwise>"""
        sc_reset = parse_musicxml(reset_xml)
        m2_s1 = [m for m in sc_reset.measures if m.part_id == "P1_s1" and m.index == 1][0]
        m2_s2 = [m for m in sc_reset.measures if m.part_id == "P1_s2" and m.index == 1][0]
        self.assertEqual(m2_s1.transpose_changes, ())
        self.assertEqual(m2_s2.transpose_changes, ((1, Fraction(0, 1), CERTranspose(0, 0, 0)),))

        # Part-wide shift to -2 after staff 2 was already -2 -> only staff 1 emits change
        converge_xml = reset_xml.replace(
            "<transpose><diatonic>0</diatonic><chromatic>0</chromatic></transpose>",
            "<transpose><diatonic>-1</diatonic><chromatic>-2</chromatic></transpose>",
        )
        sc_conv = parse_musicxml(converge_xml)
        c2_s1 = [m for m in sc_conv.measures if m.part_id == "P1_s1" and m.index == 1][0]
        c2_s2 = [m for m in sc_conv.measures if m.part_id == "P1_s2" and m.index == 1][0]
        self.assertEqual(
            c2_s1.transpose_changes, ((1, Fraction(0, 1), CERTranspose(-1, -2, 0)),)
        )
        self.assertEqual(c2_s2.transpose_changes, ())

    def test_multipart_vs_grandstaff_pickup_bucket_a_equivalence(self) -> None:
        from omr_northstar.cer import (
            _extract_sounding_event_counts,
            _extract_sounding_events,
            align_and_score_cer,
            parse_musicxml,
        )

        # Grand-staff 2-stave score: staff 1 has 1/4 pickup, staff 2 has full-measure rest padding
        grand_xml = """<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <part-list><score-part id="P1"><part-name>Piano</part-name></score-part></part-list>
  <part id="P1">
    <measure number="0" implicit="yes">
      <attributes>
        <divisions>1</divisions><staves>2</staves>
        <key><fifths>0</fifths></key><time><beats>4</beats><beat-type>4</beat-type></time>
        <clef number="1"><sign>G</sign><line>2</line></clef>
        <clef number="2"><sign>F</sign><line>4</line></clef>
      </attributes>
      <note><pitch><step>C</step><octave>5</octave></pitch><duration>1</duration><voice>1</voice><type>quarter</type><staff>1</staff></note>
      <backup><duration>1</duration></backup>
      <note><rest measure="yes"/><duration>4</duration><voice>2</voice><staff>2</staff></note>
    </measure>
    <measure number="1">
      <note><pitch><step>D</step><octave>5</octave></pitch><duration>4</duration><voice>1</voice><type>whole</type><staff>1</staff></note>
      <backup><duration>4</duration></backup>
      <note><pitch><step>G</step><octave>3</octave></pitch><duration>4</duration><voice>2</voice><type>whole</type><staff>2</staff></note>
    </measure>
  </part>
</score-partwise>"""

        # Equivalent 2-part encoding: P1 has 1/4 pickup, P2 has full-measure rest padding
        multipart_fullrest_xml = """<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <part-list>
    <score-part id="P1"><part-name>RH</part-name></score-part>
    <score-part id="P2"><part-name>LH</part-name></score-part>
  </part-list>
  <part id="P1">
    <measure number="0" implicit="yes">
      <attributes>
        <divisions>1</divisions><key><fifths>0</fifths></key>
        <time><beats>4</beats><beat-type>4</beat-type></time>
        <clef><sign>G</sign><line>2</line></clef>
      </attributes>
      <note><pitch><step>C</step><octave>5</octave></pitch><duration>1</duration><voice>1</voice><type>quarter</type></note>
    </measure>
    <measure number="1">
      <note><pitch><step>D</step><octave>5</octave></pitch><duration>4</duration><voice>1</voice><type>whole</type></note>
    </measure>
  </part>
  <part id="P2">
    <measure number="0" implicit="yes">
      <attributes>
        <divisions>1</divisions><key><fifths>0</fifths></key>
        <time><beats>4</beats><beat-type>4</beat-type></time>
        <clef><sign>F</sign><line>4</line></clef>
      </attributes>
      <note><rest measure="yes"/><duration>4</duration><voice>1</voice></note>
    </measure>
    <measure number="1">
      <note><pitch><step>G</step><octave>3</octave></pitch><duration>4</duration><voice>1</voice><type>whole</type></note>
    </measure>
  </part>
</score-partwise>"""

        # Equivalent 2-part encoding with empty m0 in P2
        multipart_empty_xml = multipart_fullrest_xml.replace(
            '<note><rest measure="yes"/><duration>4</duration><voice>1</voice></note>',
            "",
        )

        # Pred that omits implicit="yes" and pads P1 pickup with 3/4 trailing rest
        pred_padded_xml = multipart_fullrest_xml.replace(' implicit="yes"', "").replace(
            '<note><pitch><step>C</step><octave>5</octave></pitch><duration>1</duration><voice>1</voice><type>quarter</type></note>',
            '<note><pitch><step>C</step><octave>5</octave></pitch><duration>1</duration><voice>1</voice><type>quarter</type></note>'
            '<note><rest/><duration>3</duration><voice>1</voice><type>half</type><dot/></note>',
        )

        sc_grand = parse_musicxml(grand_xml)
        sc_mp_rest = parse_musicxml(multipart_fullrest_xml)
        sc_mp_empty = parse_musicxml(multipart_empty_xml)
        sc_pred_pad = parse_musicxml(pred_padded_xml)

        ev_grand = _extract_sounding_events(sc_grand)
        self.assertEqual(_extract_sounding_events(sc_mp_rest), ev_grand)
        self.assertEqual(_extract_sounding_events(sc_mp_empty), ev_grand)
        c_grand, n_grand = _extract_sounding_event_counts(sc_grand)
        c_mp_rest, n_mp_rest = _extract_sounding_event_counts(sc_mp_rest)
        self.assertEqual((c_mp_rest, n_mp_rest), (c_grand, n_grand))

        res_cross = align_and_score_cer(sc_mp_rest, sc_grand)
        self.assertAlmostEqual(res_cross.s_play, 1.0, places=6)
        res_padded = align_and_score_cer(sc_pred_pad, sc_mp_empty)
        self.assertAlmostEqual(res_padded.s_play, 1.0, places=6)
        res_padded_grand = align_and_score_cer(sc_pred_pad, sc_grand)
        self.assertAlmostEqual(res_padded_grand.s_play, 1.0, places=6)

    def test_cli_empty_json_requires_has_music_false_and_collect_xml_dir_no_overwrite(self) -> None:
        from omr_northstar.cli import _collect_xml_dir

        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            # 1. _collect_xml_dir preserves colliding stems (e.g. piece.musicxml + piece.xml)
            xml_dir = root / "xmls"
            xml_dir.mkdir()
            (xml_dir / "piece.musicxml").write_text("<score-partwise/>", encoding="utf-8")
            (xml_dir / "piece.xml").write_text("<score-partwise><part id='P2'/></score-partwise>", encoding="utf-8")
            collected = _collect_xml_dir(xml_dir)
            self.assertEqual(len(collected), 2)
            self.assertIn("piece", collected)
            self.assertIn("piece.xml", collected)

            # 2. .empty.json sentinel missing "has_music" (e.g. {}) must be rejected as unparseable
            gt_dir = root / "gt"
            gt_dir.mkdir()
            nc_xml = '<?xml version="1.0" encoding="UTF-8"?><score-partwise version="3.1"><part-list/><part id="P1"/></score-partwise>'
            (gt_dir / "nc_bad.musicxml").write_text(nc_xml, encoding="utf-8")
            (gt_dir / "nc_ok.musicxml").write_text(nc_xml, encoding="utf-8")
            manifest = {
                "schema_version": "1.0.0",
                "benchmark_version": "1.0.0",
                "split": "dev-v1",
                "canary": "c",
                "pages": [
                    {"page_id": "nc_bad", "work_id": "w1", "domain": "CDR", "complexity_tier": "T0", "is_negative_control": True},
                    {"page_id": "nc_ok", "work_id": "w2", "domain": "CDR", "complexity_tier": "T0", "is_negative_control": True},
                ],
            }
            m_path = root / "manifest.json"
            m_path.write_text(json.dumps(manifest), encoding="utf-8")

            pred_dir = root / "pred"
            pred_dir.mkdir()
            (pred_dir / "nc_bad.empty.json").write_text("{}", encoding="utf-8")
            (pred_dir / "nc_ok.empty.json").write_text('{"has_music": false}', encoding="utf-8")
            out_path = root / "report.json"

            rc = cli_main(
                [
                    "eval-dir",
                    "--manifest",
                    str(m_path),
                    "--pred-dir",
                    str(pred_dir),
                    "--out",
                    str(out_path),
                ]
            )
            self.assertEqual(rc, 0)
            rep = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertFalse(rep["nc_gate"]["nc_pass"])
            self.assertEqual(rep["nc_gate"]["status"], "FAIL")
            self.assertAlmostEqual(rep["nc_gate"]["nmhr"], 0.5)
            self.assertEqual(rep["provenance"]["scorer_version"], "1.0.1")

    def test_symmetric_split_bar_s_play_and_oracle_gt_invariant(self) -> None:
        """Symmetric s_play parity when GT pads a split/partial bar with rests while Pred is implicit."""
        import omr_northstar
        from omr_northstar import align_and_score_cer, parse_musicxml

        self.assertEqual(omr_northstar.__version__, "1.0.1")

        # GT pads pickup bar m0 with a trailing 3/4 rest (full 4/4 nominal length), followed by m1 whole note
        gt_padded_pickup = """<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <part-list><score-part id="P1"><part-name>Piano</part-name></score-part></part-list>
  <part id="P1">
    <measure number="0">
      <attributes>
        <divisions>1</divisions><key><fifths>0</fifths></key>
        <time><beats>4</beats><beat-type>4</beat-type></time>
        <clef><sign>G</sign><line>2</line></clef>
      </attributes>
      <note><pitch><step>C</step><octave>5</octave></pitch><duration>1</duration><voice>1</voice><type>quarter</type></note>
      <note><rest/><duration>3</duration><voice>1</voice><type>half</type><dot/></note>
    </measure>
    <measure number="1">
      <note><pitch><step>D</step><octave>5</octave></pitch><duration>4</duration><voice>1</voice><type>whole</type></note>
    </measure>
  </part>
</score-partwise>"""

        # Pred emits an implicit="yes" 1/4 pickup bar m0 without trailing rest, followed by m1 whole note
        pred_implicit_pickup = gt_padded_pickup.replace('<measure number="0">', '<measure number="0" implicit="yes">').replace(
            '<note><rest/><duration>3</duration><voice>1</voice><type>half</type><dot/></note>',
            "",
        )

        sc_gt = parse_musicxml(gt_padded_pickup)
        sc_pred = parse_musicxml(pred_implicit_pickup)

        # Oracle GT == 1.0 strictly invariant for both representations
        self.assertAlmostEqual(align_and_score_cer(sc_gt, sc_gt).s_play, 1.0, places=6)
        self.assertAlmostEqual(align_and_score_cer(sc_pred, sc_pred).s_play, 1.0, places=6)

        # Symmetric split-bar fix aligns Pred m0 length to GT g_len so m1 does not phase-shift
        res_sym = align_and_score_cer(sc_pred, sc_gt)
        self.assertAlmostEqual(res_sym.s_play, 1.0, places=6)

        # Mid-score split bar: GT has 1/4 note + 3/4 rest in m1 (bar 1), Pred has implicit="yes" 1/4 note in m1, then m2
        gt_split_mid = """<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <part-list><score-part id="P1"><part-name>Violin</part-name></score-part></part-list>
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>1</divisions><key><fifths>0</fifths></key>
        <time><beats>4</beats><beat-type>4</beat-type></time>
        <clef><sign>G</sign><line>2</line></clef>
      </attributes>
      <note><pitch><step>E</step><octave>5</octave></pitch><duration>1</duration><voice>1</voice><type>quarter</type></note>
      <note><rest/><duration>3</duration><voice>1</voice><type>half</type><dot/></note>
    </measure>
    <measure number="2">
      <note><pitch><step>F</step><octave>5</octave></pitch><duration>4</duration><voice>1</voice><type>whole</type></note>
    </measure>
  </part>
</score-partwise>"""
        pred_split_mid = gt_split_mid.replace('<measure number="1">', '<measure number="1" implicit="yes">').replace(
            '<note><rest/><duration>3</duration><voice>1</voice><type>half</type><dot/></note>',
            "",
        )
        res_mid = align_and_score_cer(parse_musicxml(pred_split_mid), parse_musicxml(gt_split_mid))
        self.assertAlmostEqual(res_mid.s_play, 1.0, places=6)
        self.assertAlmostEqual(align_and_score_cer(parse_musicxml(gt_split_mid), parse_musicxml(gt_split_mid)).s_play, 1.0, places=6)

        # Negative check: if GT has a note AFTER p_eff_act (at beat 2), Pred omitting it must NOT get s_play == 1.0
        gt_note_after_rest = gt_padded_pickup.replace(
            '<note><rest/><duration>3</duration><voice>1</voice><type>half</type><dot/></note>',
            '<note><rest/><duration>1</duration><voice>1</voice><type>quarter</type></note>'
            '<note><pitch><step>G</step><octave>5</octave></pitch><duration>2</duration><voice>1</voice><type>half</type></note>',
        )
        res_miss = align_and_score_cer(sc_pred, parse_musicxml(gt_note_after_rest))
        self.assertLess(res_miss.s_play, 1.0)

    def test_forced_pred_lens_requires_all_staves_of_piano_base_part(self) -> None:
        """2-staff Piano where RH fails guard and LH passes must force NEITHER staff (no desync)."""
        from omr_northstar import align_and_score_cer, parse_musicxml

        gt_piano_pickup = """<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <part-list><score-part id="P1"><part-name>Piano</part-name></score-part></part-list>
  <part id="P1">
    <measure number="0" implicit="yes">
      <attributes>
        <divisions>1</divisions><key><fifths>0</fifths></key>
        <time><beats>4</beats><beat-type>4</beat-type></time>
        <staves>2</staves>
        <clef number="1"><sign>G</sign><line>2</line></clef>
        <clef number="2"><sign>F</sign><line>4</line></clef>
      </attributes>
      <note><pitch><step>C</step><octave>5</octave></pitch><duration>1</duration><voice>1</voice><type>quarter</type><staff>1</staff></note>
      <backup><duration>1</duration></backup>
      <note><pitch><step>C</step><octave>3</octave></pitch><duration>1</duration><voice>2</voice><type>quarter</type><staff>2</staff></note>
    </measure>
    <measure number="1">
      <note><pitch><step>D</step><octave>5</octave></pitch><duration>4</duration><voice>1</voice><type>whole</type><staff>1</staff></note>
      <backup><duration>4</duration></backup>
      <note><pitch><step>D</step><octave>3</octave></pitch><duration>4</duration><voice>2</voice><type>whole</type><staff>2</staff></note>
    </measure>
  </part>
</score-partwise>"""

        # Pred omits implicit="yes" and pads m0 to 4/4:
        # RH (staff 1) has extra note E5 at beat 1 (fails p_note_end <= 1 guard),
        # LH (staff 2) has only C3 at beat 0 + 3/4 rest (passes p_note_end <= 1 guard).
        # Because RH fails, neither P1_s1 nor P1_s2 may be forced (both stay 4/4 in m0):
        # matched = 2 (C5@0, C3@0), n_pred = 5, n_gt = 4 -> s_play == 4/9 (not 6/9).
        pred_piano_desync_risk = """<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <part-list><score-part id="P1"><part-name>Piano</part-name></score-part></part-list>
  <part id="P1">
    <measure number="0">
      <attributes>
        <divisions>1</divisions><key><fifths>0</fifths></key>
        <time><beats>4</beats><beat-type>4</beat-type></time>
        <staves>2</staves>
        <clef number="1"><sign>G</sign><line>2</line></clef>
        <clef number="2"><sign>F</sign><line>4</line></clef>
      </attributes>
      <note><pitch><step>C</step><octave>5</octave></pitch><duration>1</duration><voice>1</voice><type>quarter</type><staff>1</staff></note>
      <note><pitch><step>E</step><octave>5</octave></pitch><duration>2</duration><voice>1</voice><type>half</type><staff>1</staff></note>
      <note><rest/><duration>1</duration><voice>1</voice><type>quarter</type><staff>1</staff></note>
      <backup><duration>4</duration></backup>
      <note><pitch><step>C</step><octave>3</octave></pitch><duration>1</duration><voice>2</voice><type>quarter</type><staff>2</staff></note>
      <note><rest/><duration>3</duration><voice>2</voice><type>half</type><dot/><staff>2</staff></note>
    </measure>
    <measure number="1">
      <note><pitch><step>D</step><octave>5</octave></pitch><duration>4</duration><voice>1</voice><type>whole</type><staff>1</staff></note>
      <backup><duration>4</duration></backup>
      <note><pitch><step>D</step><octave>3</octave></pitch><duration>4</duration><voice>2</voice><type>whole</type><staff>2</staff></note>
    </measure>
  </part>
</score-partwise>"""

        res = align_and_score_cer(parse_musicxml(pred_piano_desync_risk), parse_musicxml(gt_piano_pickup))
        self.assertAlmostEqual(res.s_play, 4.0 / 9.0, places=6)

        # Control: when both RH and LH satisfy the guard, both staves are forced together -> s_play == 1.0.
        pred_piano_both_pass = pred_piano_desync_risk.replace(
            '<note><pitch><step>E</step><octave>5</octave></pitch><duration>2</duration><voice>1</voice><type>half</type><staff>1</staff></note>\n'
            '      <note><rest/><duration>1</duration><voice>1</voice><type>quarter</type><staff>1</staff></note>',
            '<note><rest/><duration>3</duration><voice>1</voice><type>half</type><dot/><staff>1</staff></note>',
        )
        self.assertNotEqual(pred_piano_both_pass, pred_piano_desync_risk)
        res_both = align_and_score_cer(parse_musicxml(pred_piano_both_pass), parse_musicxml(gt_piano_pickup))
        self.assertAlmostEqual(res_both.s_play, 1.0, places=6)

    def test_forced_pred_lens_requires_all_sibling_staves_aligned(self) -> None:
        from omr_northstar.cer import align_and_score_cer, parse_musicxml

        # GT is single-staff P1 with a 1/4 pickup in m0 and whole note D5 in m1.
        gt_single_staff = """<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <part-list><score-part id="P1"><part-name>Voice</part-name></score-part></part-list>
  <part id="P1">
    <measure number="0" implicit="yes">
      <attributes>
        <divisions>1</divisions><key><fifths>0</fifths></key>
        <time><beats>4</beats><beat-type>4</beat-type></time>
        <clef><sign>G</sign><line>2</line></clef>
      </attributes>
      <note><pitch><step>C</step><octave>5</octave></pitch><duration>1</duration><voice>1</voice><type>quarter</type></note>
    </measure>
    <measure number="1">
      <note><pitch><step>D</step><octave>5</octave></pitch><duration>4</duration><voice>1</voice><type>whole</type></note>
    </measure>
  </part>
</score-partwise>"""

        # Pred hallucinates a 2-staff grand staff under P1 (P1_s1 + P1_s2) and omits implicit="yes":
        # P1_s1 aligns with GT P1, while P1_s2 is unaligned (g_i is None).
        # Because P1_s2 is unaligned (len(cands) == 1 != len(staves) == 2),
        # forced_pred_lens must NOT force P1_s1/P1_s2 m0 to 1/4:
        # matched = 1 (C5@0), n_pred = 4, n_gt = 2 -> s_play == 2/6 == 1/3.
        pred_extra_unaligned_staff = """<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <part-list><score-part id="P1"><part-name>Voice</part-name></score-part></part-list>
  <part id="P1">
    <measure number="0">
      <attributes>
        <divisions>1</divisions><key><fifths>0</fifths></key>
        <time><beats>4</beats><beat-type>4</beat-type></time>
        <staves>2</staves>
        <clef number="1"><sign>G</sign><line>2</line></clef>
        <clef number="2"><sign>F</sign><line>4</line></clef>
      </attributes>
      <note><pitch><step>C</step><octave>5</octave></pitch><duration>1</duration><voice>1</voice><type>quarter</type><staff>1</staff></note>
      <note><rest/><duration>3</duration><voice>1</voice><type>half</type><dot/><staff>1</staff></note>
      <backup><duration>4</duration></backup>
      <note><pitch><step>C</step><octave>3</octave></pitch><duration>1</duration><voice>2</voice><type>quarter</type><staff>2</staff></note>
      <note><rest/><duration>3</duration><voice>2</voice><type>half</type><dot/><staff>2</staff></note>
    </measure>
    <measure number="1">
      <note><pitch><step>D</step><octave>5</octave></pitch><duration>4</duration><voice>1</voice><type>whole</type><staff>1</staff></note>
      <backup><duration>4</duration></backup>
      <note><pitch><step>D</step><octave>3</octave></pitch><duration>4</duration><voice>2</voice><type>whole</type><staff>2</staff></note>
    </measure>
  </part>
</score-partwise>"""

        res = align_and_score_cer(
            parse_musicxml(pred_extra_unaligned_staff),
            parse_musicxml(gt_single_staff),
        )
        self.assertAlmostEqual(res.s_play, 1.0 / 3.0, places=6)

    def test_creator_type_normalizes_spaces_hyphens_and_underscores(self) -> None:
        from omr_northstar.cer import parse_musicxml

        xml = """<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <identification>
    <creator type="composer">J. S. Bach</creator>
    <creator type="electronic editor">Jane Doe</creator>
    <creator type="original-document-owner">Archival Library</creator>
    <creator type="first_publisher">Old Press</creator>
    <creator type="Electronic-Encoder">AutoBot</creator>
  </identification>
  <part-list><score-part id="P1"><part-name>Piano</part-name></score-part></part-list>
  <part id="P1">
    <measure number="1">
      <attributes><divisions>1</divisions><time><beats>4</beats><beat-type>4</beat-type></time></attributes>
      <note><pitch><step>C</step><octave>4</octave></pitch><duration>4</duration><voice>1</voice><type>whole</type></note>
    </measure>
  </part>
</score-partwise>"""
        score = parse_musicxml(xml)
        self.assertEqual(score.page_metadata.authors, ["J. S. Bach"])


if __name__ == "__main__":
    unittest.main()

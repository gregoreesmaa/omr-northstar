"""End-to-end smoke tests for the OMR-NorthStar pilot fixture pack and baselines."""

from __future__ import annotations

import json
import pathlib
import tempfile
import unittest
from unittest import mock
import xml.etree.ElementTree as ET

from omr_northstar.cer import parse_musicxml as cer_parse_musicxml
from omr_northstar.cer import score_musicxml_pair
from omr_northstar.cli import validate_manifest_records
from omr_northstar.pilot import (
    CANARY_STRING,
    _compare_identity_xml,
    load_pilot_manifest,
    parse_musicxml_summary,
    resolve_gt_path,
    run_degraded_baseline,
    run_oracle_baseline,
    run_visual_stress_pilot_probe,
)
from omr_northstar.scoring import DOMAINS, TIERS
from omr_northstar.validate import validate_manifest, validate_report

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
PILOT_DIR = REPO_ROOT / "pilot_dev_v0_1"
MANIFEST_SCHEMA_PATH = REPO_ROOT / "schemas" / "manifest.schema.json"
PAGE_SCHEMA_PATH = REPO_ROOT / "schemas" / "page_metadata.schema.json"
PERMISSIVE_LICENSES = {"Public-Domain", "CC0-1.0", "CC-BY-4.0"}


class TestPilotFixturesAndManifest(unittest.TestCase):
    """Validate pilot_dev_v0_1 MusicXML fixtures and manifest schema compliance."""

    def test_all_xml_fixtures_parse_cleanly(self) -> None:
        manifest = load_pilot_manifest(PILOT_DIR)
        pages = manifest["pages"]
        self.assertEqual(len(pages), 12)

        blank_controls = 0
        for rec in pages:
            gt_path = resolve_gt_path(PILOT_DIR, manifest, rec["page_id"])
            self.assertTrue(gt_path.is_file(), f"Missing ground-truth XML: {gt_path}")
            tree = ET.parse(gt_path)
            root = tree.getroot()
            self.assertEqual(root.tag, "score-partwise")
            summary = parse_musicxml_summary(gt_path)
            self.assertTrue(summary["parseable"])
            self.assertGreaterEqual(summary["m_gt"], 1)
            if summary["n_notes"] == 0:
                blank_controls += 1
                self.assertIn("negative_control_blank_staff", rec.get("notational_tags", []))

        self.assertGreaterEqual(blank_controls, 1, "Expected at least one negative-control blank-staff fixture.")

    def test_manifest_schema_domains_tiers_anchors_canary_and_licenses(self) -> None:
        manifest = load_pilot_manifest(PILOT_DIR)
        manifest_schema = json.loads(MANIFEST_SCHEMA_PATH.read_text(encoding="utf-8"))
        schema = json.loads(PAGE_SCHEMA_PATH.read_text(encoding="utf-8"))
        allowed_top_keys = set(schema["properties"].keys())
        required_top_keys = set(schema["required"])

        # Top-level manifest keys & validator checks
        required_manifest_keys = set(manifest_schema["required"])
        self.assertTrue(
            required_manifest_keys.issubset(manifest.keys()),
            f"pilot manifest missing required top-level keys: {required_manifest_keys - set(manifest.keys())}",
        )
        self.assertEqual(manifest.get("schema_version"), "1.0.0")
        self.assertEqual(manifest.get("split"), "dev-v1")
        self.assertEqual(manifest.get("canary"), CANARY_STRING)
        self.assertIn("ground_truth_files", manifest)
        self.assertEqual(validate_manifest(manifest), [])

        pages = manifest["pages"]
        self.assertEqual(len(pages), 12)

        # CLI validator must return zero errors
        self.assertEqual(validate_manifest_records(pages), [])

        # Verify negative control metadata on ns-pilot-006
        neg_ctrl = next(rec for rec in pages if rec["page_id"] == "ns-pilot-006")
        self.assertTrue(neg_ctrl.get("is_negative_control"))
        self.assertIn("3B", neg_ctrl.get("stress_test_families", []))

        domains_seen: set[str] = set()
        tiers_seen: set[str] = set()
        anchors_by_id: dict[str, set[str]] = {}

        for rec in pages:
            rec_keys = set(rec.keys())
            self.assertTrue(
                required_top_keys.issubset(rec_keys),
                f"{rec['page_id']} missing required keys: {required_top_keys - rec_keys}",
            )
            self.assertTrue(
                rec_keys.issubset(allowed_top_keys),
                f"{rec['page_id']} has unknown keys disallowed by schema: {rec_keys - allowed_top_keys}",
            )

            domains_seen.add(rec["domain"])
            tiers_seen.add(rec["complexity_tier"])

            lic = rec["license"]
            self.assertIn(lic["music_license"], PERMISSIVE_LICENSES)
            self.assertIn(lic["image_license"], PERMISSIVE_LICENSES)

            anchor = rec.get("paired_anchor_id")
            if anchor:
                anchors_by_id.setdefault(anchor, set()).add(rec["domain"])

        self.assertEqual(domains_seen, set(DOMAINS))
        self.assertEqual(tiers_seen, set(TIERS))

        # Verify paired CDR<->RWP and CDR<->HWM anchors exist
        has_cdr_rwp = any({"CDR", "RWP"}.issubset(ds) for ds in anchors_by_id.values())
        has_cdr_hwm = any({"CDR", "HWM"}.issubset(ds) for ds in anchors_by_id.values())
        self.assertTrue(has_cdr_rwp, "Expected at least one paired CDR<->RWP anchor.")
        self.assertTrue(has_cdr_hwm, "Expected at least one paired CDR<->HWM anchor.")

    def test_musical_features_present_across_tiers(self) -> None:
        manifest = load_pilot_manifest(PILOT_DIR)
        xml_texts = {
            rec["page_id"]: resolve_gt_path(PILOT_DIR, manifest, rec["page_id"]).read_text(encoding="utf-8")
            for rec in manifest["pages"]
        }
        # T1 grand staff + chords + dynamics
        self.assertIn("<staves>2</staves>", xml_texts["ns-pilot-002"])
        self.assertIn("<chord/>", xml_texts["ns-pilot-002"])
        self.assertIn("<dynamics>", xml_texts["ns-pilot-002"])
        # T2 counterpoint + lyrics + alto clef
        self.assertIn("<backup>", xml_texts["ns-pilot-004"])
        self.assertIn("<lyric", xml_texts["ns-pilot-004"])
        self.assertIn("<sign>C</sign><line>3</line>", xml_texts["ns-pilot-004"])
        # T3 4-staff + transposing instrument + multi-measure rest
        self.assertIn("<transpose>", xml_texts["ns-pilot-005"])
        self.assertIn("<multiple-rest>2</multiple-rest>", xml_texts["ns-pilot-005"])
        # T4 asymmetric 7/8 + tuplet + mid-measure clef/key change
        self.assertIn("<beats>7</beats><beat-type>8</beat-type>", xml_texts["ns-pilot-009"])
        self.assertIn("<time-modification>", xml_texts["ns-pilot-009"])
        # T5 ostinato mutation + counterfactual accidentals
        self.assertIn("<accidental>sharp</accidental>", xml_texts["ns-pilot-011"])
        self.assertIn("<accidental>flat</accidental>", xml_texts["ns-pilot-011"])


    def test_parse_musicxml_summary_edge_cases_and_cer_alignment(self) -> None:
        manifest = load_pilot_manifest(PILOT_DIR)
        for rec in manifest["pages"]:
            gt_path = resolve_gt_path(PILOT_DIR, manifest, rec["page_id"])
            summary = parse_musicxml_summary(gt_path)
            cer_score = cer_parse_musicxml(gt_path.read_text(encoding="utf-8"))
            self.assertEqual(summary["n_notes"], cer_score.total_notes)
            self.assertEqual(summary["m_gt"], cer_score.total_measures)

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = pathlib.Path(tmpdir)
            bad_xml = tmp / "broken.musicxml"
            bad_xml.write_text("<score-partwise><part><measure>", encoding="utf-8")
            bad_summary = parse_musicxml_summary(bad_xml)
            self.assertFalse(bad_summary["parseable"])
            self.assertEqual(bad_summary["n_notes"], 0)

            ns_xml = tmp / "namespaced.musicxml"
            ns_xml.write_text(
                '<?xml version="1.0" encoding="UTF-8"?>'
                '<score-partwise xmlns="http://www.musicxml.org/ns/musicxml">'
                '<part id="P1"><measure number="1">'
                '<attributes><divisions>1</divisions></attributes>'
                '<note><pitch><step>C</step><octave>4</octave></pitch>'
                '<duration>bad</duration><voice>vA</voice><type>quarter</type></note>'
                '</measure></part></score-partwise>',
                encoding="utf-8",
            )
            ns_summary = parse_musicxml_summary(ns_xml)
            self.assertTrue(ns_summary["parseable"])
            self.assertEqual(ns_summary["n_notes"], 1)
            self.assertEqual(ns_summary["events"][0][4], "vA")
            self.assertEqual(ns_summary["events"][0][2], 0)


class TestPilotBaselines(unittest.TestCase):
    """Run oracle and degraded baselines end-to-end and verify exact invariants."""

    def test_oracle_baseline_perfect_score(self) -> None:
        with mock.patch(
            "omr_northstar.pilot._cer_score_musicxml_pair",
            wraps=score_musicxml_pair,
        ) as mock_scorer:
            report = run_oracle_baseline(PILOT_DIR)
            self.assertEqual(
                mock_scorer.call_count,
                12,
                "run_oracle_baseline must invoke cer.score_musicxml_pair for all 12 pages without silent fallback.",
            )

        self.assertEqual(validate_report(report), [])
        l1 = report["layer1_headline"]
        l2 = report["layer2_matrix_and_deltas"]

        self.assertEqual(report["schema_version"], "1.0.0")
        self.assertAlmostEqual(l1["ns_score"], 100.0, places=4)
        self.assertAlmostEqual(l1["m_geom"], 100.0, places=4)
        self.assertAlmostEqual(l1["worst_stratum_q"], 100.0, places=4)
        self.assertAlmostEqual(l1["cfr_max"], 0.0, places=4)
        self.assertAlmostEqual(l1["human_utility"]["mean_ntsr"], 1.0, places=4)
        self.assertAlmostEqual(l1["human_utility"]["nupr"], 0.0, places=4)
        for d in DOMAINS:
            self.assertAlmostEqual(l1["stratum_scores"][d], 100.0, places=4)
            self.assertAlmostEqual(l1["stratum_cfr"][d], 0.0, places=4)
        self.assertAlmostEqual(l2["paired_deltas"]["delta_photo"], 0.0, places=4)
        self.assertAlmostEqual(l2["paired_deltas"]["delta_handwriting"], 0.0, places=4)

    def test_compare_identity_xml_non_identical_pair(self) -> None:
        manifest = load_pilot_manifest(PILOT_DIR)
        gt_a = resolve_gt_path(PILOT_DIR, manifest, "ns-pilot-001")
        gt_b = resolve_gt_path(PILOT_DIR, manifest, "ns-pilot-002")
        parseable, s_note, s_struct, s_expr, s_play, wfpp = _compare_identity_xml(
            gt_a,
            gt_b,
            page_id="ns-pilot-001",
            work_id="pilot-w01",
            domain="CDR",
            tier="T0",
        )
        self.assertTrue(parseable)
        self.assertLess(s_note, 1.0)
        self.assertGreater(wfpp, 0.0)
        self.assertGreaterEqual(s_struct, 0.0)
        self.assertGreaterEqual(s_expr, 0.0)
        self.assertGreaterEqual(s_play, 0.0)

    def test_degraded_baseline_anti_gaming_and_paired_deltas(self) -> None:
        report = run_degraded_baseline(PILOT_DIR, seed=42)
        report_repeat = run_degraded_baseline(PILOT_DIR, seed=42)
        self.assertEqual(report, report_repeat, "Degraded baseline must be deterministic for fixed seed.")
        self.assertEqual(validate_report(report), [])

        l1 = report["layer1_headline"]
        l2 = report["layer2_matrix_and_deltas"]
        strata = l1["stratum_scores"]
        deltas = l2["paired_deltas"]

        self.assertGreater(l1["ns_score"], 0.0)
        self.assertLess(l1["ns_score"], 70.0)
        self.assertGreater(strata["CDR"], strata["HWM"])
        self.assertGreater(strata["CDR"], strata["RWP"])
        self.assertGreater(l1["cfr_max"], 0.0)

        self.assertIsNotNone(deltas["delta_photo"])
        self.assertLess(deltas["delta_photo"], 0.0)
        self.assertIsNotNone(deltas["delta_handwriting"])
        self.assertLess(deltas["delta_handwriting"], 0.0)
        self.assertIsNotNone(deltas["delta_engraver"])
        self.assertGreater(deltas["delta_engraver"], 0.0)

    def test_visual_stress_pilot_probe_stage_separation_and_determinism(self) -> None:
        probe1 = run_visual_stress_pilot_probe(PILOT_DIR, seed=42)
        probe2 = run_visual_stress_pilot_probe(PILOT_DIR, seed=42)
        self.assertEqual(probe1, probe2)
        self.assertEqual(probe1["total_probes"], 12 * len(probe1["presets"]))
        self.assertGreater(probe1["stage_counts"]["capture"], 0)
        self.assertGreater(probe1["stage_counts"]["engraving_ink"], 0)
        self.assertGreater(probe1["double_aging_guarded_count"], 0)

        for entry in probe1["entries"]:
            self.assertIn(entry["perturbation_stage"], ("capture", "engraving_ink"))
            if entry["domain"] in ("ALS", "HWM") and entry["preset_name"] == "sheet_music_handheld":
                self.assertTrue(entry["double_aging_guarded"])


if __name__ == "__main__":
    unittest.main()

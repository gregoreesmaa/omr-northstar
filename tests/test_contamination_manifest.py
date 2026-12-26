"""Unit and integration tests for scripts/build_contamination_manifest.py and
eval_contamination_manifest.json.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest
import zipfile

from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import build_contamination_manifest as bcm  # noqa: E402


def _make_musicxml(
    notes: list[tuple[str, int, int, int]],
    *,
    divisions: int = 4,
    title: str = "Test Work",
    composer: str = "Test Composer",
    extra_creator: str | None = None,
) -> str:
    note_xml = []
    for step, alter, octave, dur in notes:
        alt_tag = f"<alter>{alter}</alter>" if alter != 0 else ""
        note_xml.append(
            f"<note><pitch><step>{step}</step>{alt_tag}<octave>{octave}</octave></pitch>"
            f"<duration>{dur}</duration><voice>1</voice></note>"
        )
    extra_cr_tag = f'<creator type="arranger">{extra_creator}</creator>' if extra_creator else ""
    return (
        '<?xml version="1.0" encoding="utf-8"?>'
        '<score-partwise version="4.0">'
        f"<work><work-title>{title}</work-title></work>"
        f'<identification><creator type="composer">{composer}</creator>{extra_cr_tag}</identification>'
        '<part-list><score-part id="P1"><part-name>P1</part-name></score-part></part-list>'
        '<part id="P1"><measure number="1">'
        f"<attributes><divisions>{divisions}</divisions></attributes>"
        + "".join(note_xml)
        + "</measure></part></score-partwise>"
    )


class TestLayer2NormalizationAndExtraction(unittest.TestCase):
    """Test typo-tolerant metadata, multilingual aliases, catalog keys, and repo IDs."""

    def test_composer_typo_and_aliases(self) -> None:
        canon, aliases = bcm.normalize_composer("Fryderyk Chopipn")
        self.assertEqual(canon, "frederic chopin")
        self.assertIn("chopin", aliases)
        self.assertIn("szopen", aliases)
        self.assertIn("fryderyk chopipn", aliases)

        for raw, expected_canon, expected_alias in (
            ("Rachmaninov", "sergei rachmaninoff", "rachmaninoff"),
            ("Tschaikowsky, P.I.", "pyotr ilyich tchaikovsky", "tchaikovsky"),
            ("Moussorgsky", "modest mussorgsky", "mussorgsky"),
        ):
            c, al = bcm.normalize_composer(raw)
            self.assertEqual(c, expected_canon)
            self.assertIn(expected_alias, al)

    def test_title_multilingual_aliases_and_trigrams(self) -> None:
        t_canon, t_aliases = bcm.build_title_aliases(["Życzenie"], composer_canonical="frederic chopin")
        self.assertEqual(t_canon, "zyczenie")
        self.assertIn("maiden's wish", t_aliases)
        self.assertIn("yczenie", t_aliases)
        trigrams = bcm.compute_title_trigrams(t_canon)
        self.assertEqual(trigrams, ["cze", "eni", "nie", "ycz", "zen", "zyc"])

        _, t_pic = bcm.build_title_aliases(["Tableaux d'une exposition"])
        self.assertIn("pictures at an exhibition", t_pic)
        self.assertIn("tableaux d une exposition", t_pic)

        _, t_reves = bcm.build_title_aliases(["Les Rêves"])
        self.assertIn("les reves", t_reves)

        _, t_linden = bcm.build_title_aliases(["Der Lindenbaum"])
        self.assertIn("lindenbaum", t_linden)

    def test_opus_catalog_key_extraction(self) -> None:
        keys = bcm.extract_opus_catalog_keys(
            [
                "Bach WTC BWV 846",
                "String Quartet No.15, K.421/417b",
                "Op.135",
                "haydn-op74n1-1",
                "D.810",
                "!!!SCT: H III:32",
                "!!!OPS: Opus 20",
                "!!!ONM: No. 2",
                "Plattdeutsche Lieder, Opp.32-34",
            ]
        )
        for expected in ("bwv846", "k421", "kv421", "k417b", "kv417b", "op135", "op74n1", "op20n2", "d810", "hob3_32", "op32", "op33", "op34"):
            self.assertIn(expected, keys)
        self.assertNotIn("op32n34", keys)

    def test_repo_id_extraction_and_path_sanitization(self) -> None:
        ids = bcm.extract_repo_ids(
            [
                "big500/ds0072.mscx (upstream scores/Brahms/lc5033089.mscx)",
                "sq7070319.mscx",
                "pdmx_bach_bwv846_fugue_QmNy4ovJ2Q4moeT2UAFr1XHnj4hcU9wfzXeX38fdovJDjZ_C1.musicxml",
                "https://rism.online/sources/462017400",
                "12148_btv1b100760232",
                "nifc_musicxml/chopin/074-1-G-001.musicxml",
                "https://imslp.org/wiki/Special:ReverseLookup/04770",
            ],
            source_sha16="0123456789abcdef",
        )
        self.assertEqual(ids["openscore_ids"], ["lc5033089", "sq7070319"])
        self.assertIn("QmNy4ovJ2Q4moeT2UAFr1XHnj4hcU9wfzXeX38fdovJDjZ", ids["pdmx_ids"])
        self.assertIn("0123456789abcdef", ids["pdmx_ids"])
        self.assertEqual(ids["rism_ids"], ["462017400"])
        self.assertEqual(ids["gallica_arks"], ["btv1b100760232"])
        self.assertEqual(ids["nifc_stems"], ["074-1-G-001"])
        self.assertEqual(ids["imslp_ids"], ["04770"])

        san = bcm.sanitize_source_paths(
            [
                r"D:\tmp\hw_scale_100x\digital_scores_pd\nifc_musicxml\chopin\074-1-G-001.musicxml",
                "big500/ds0072.mscx (upstream scores/Brahms,_Johannes/lc5033089.mscx)",
            ]
        )
        joined = "\n".join(san)
        self.assertNotIn("D:", joined)
        self.assertIn("nifc_musicxml/chopin/074-1-G-001.musicxml", san)
        self.assertIn("scores/Brahms,_Johannes/lc5033089.mscx", san)


class TestLayer3SymbolicAndLayer4ImageHashing(unittest.TestCase):
    """Test cross-format symbolic shingle consistency and perceptual image hashes."""

    def test_cross_format_pd10_and_p12_consistency(self) -> None:
        # 14-note melody -> 5 pd10 shingles and 3 p12 shingles
        melody = [
            ("C", 0, 4, 4),
            ("D", 0, 4, 2),
            ("E", 0, 4, 2),
            ("F", 1, 4, 4),
            ("G", 0, 4, 6),
            ("A", 0, 4, 2),
            ("B", -1, 4, 4),
            ("C", 0, 5, 4),
            ("B", 0, 4, 2),
            ("A", 0, 4, 2),
            ("G", 0, 4, 4),
            ("F", 0, 4, 4),
            ("E", 0, 4, 4),
            ("C", 0, 4, 8),
        ]
        xml_div4 = _make_musicxml(melody, divisions=4)
        xml_div12 = _make_musicxml([(s, a, o, d * 3) for s, a, o, d in melody], divisions=12)

        krn_str = "\n".join(
            [
                "**kern",
                "4c",
                "8d",
                "8e",
                "4f#",
                "4.g",
                "8a",
                "4b-",
                "4cc",
                "8b",
                "8a",
                "4g",
                "4f",
                "4e",
                "2c",
                "*-",
            ]
        )

        bekern_str = (
            "<sys> clef-G2 quarter C 4 eighth D 4 eighth E 4 quarter F 4 a1 "
            "quarter G 4 dot eighth A 4 quarter B 4 a-1 quarter C 5 "
            "eighth B 4 eighth A 4 quarter G 4 quarter F 4 quarter E 4 half C 4"
        )

        pd10_xml4, p12_xml4 = bcm.compute_symbolic_shingle_hashes(
            bcm.extract_musicxml_note_streams(xml_div4)
        )
        pd10_xml12, p12_xml12 = bcm.compute_symbolic_shingle_hashes(
            bcm.extract_musicxml_note_streams(xml_div12)
        )
        pd10_krn, p12_krn = bcm.compute_symbolic_shingle_hashes(
            bcm.extract_kern_note_streams(krn_str)
        )
        pd10_bk, p12_bk = bcm.compute_symbolic_shingle_hashes(
            bcm.extract_bekern_note_streams(bekern_str)
        )

        self.assertEqual(len(pd10_xml4), 5)
        self.assertEqual(len(p12_xml4), 3)
        self.assertEqual(pd10_xml4, pd10_xml12)
        self.assertEqual(pd10_xml4, pd10_krn)
        self.assertEqual(pd10_xml4, pd10_bk)
        self.assertEqual(p12_xml4, p12_xml12)
        self.assertEqual(p12_xml4, p12_krn)
        self.assertEqual(p12_xml4, p12_bk)

        # Transposed (+2 semitones): p12 stays identical while pd10 changes
        melody_t = [("D", 0, 4, 4), ("E", 0, 4, 2), ("F", 1, 4, 2), ("G", 1, 4, 4),
                    ("A", 0, 4, 6), ("B", 0, 4, 2), ("C", 0, 5, 4), ("D", 0, 5, 4),
                    ("C", 1, 5, 2), ("B", 0, 4, 2), ("A", 0, 4, 4), ("G", 0, 4, 4),
                    ("F", 1, 4, 4), ("D", 0, 4, 8)]
        pd10_t, p12_t = bcm.compute_symbolic_shingle_hashes(
            bcm.extract_musicxml_note_streams(_make_musicxml(melody_t, divisions=4))
        )
        self.assertEqual(p12_t, p12_xml4)
        self.assertNotEqual(pd10_t, pd10_xml4)

    def test_bottom_64_cap_and_mxl_roundtrip(self) -> None:
        # 120 non-periodic pseudo-random notes -> >64 unique shingles, capped at 64
        import random
        rng = random.Random(42)
        steps = ["C", "D", "E", "F", "G", "A", "B"]
        long_notes = [
            (rng.choice(steps), rng.choice((-1, 0, 1)), rng.choice((3, 4, 5)), rng.choice((1, 2, 3, 4, 6)))
            for _ in range(120)
        ]
        xml_str = _make_musicxml(long_notes, divisions=4)

        with tempfile.TemporaryDirectory() as tmp:
            mxl_path = Path(tmp) / "test.mxl"
            with zipfile.ZipFile(mxl_path, "w") as zf:
                zf.writestr("META-INF/container.xml", '<?xml version="1.0"?><container><rootfiles><rootfile full-path="score.musicxml"/></rootfiles></container>')
                zf.writestr("score.musicxml", xml_str)
            info = bcm.inspect_symbolic_file(mxl_path)
            self.assertEqual(len(info["pd10_hashes"]), 64)
            self.assertEqual(len(info["p12_hashes"]), 64)
            self.assertEqual(info["pd10_hashes"], sorted(info["pd10_hashes"]))
            self.assertEqual(info["p12_hashes"], sorted(info["p12_hashes"]))

    def test_perceptual_hashes_deterministic_and_hex16(self) -> None:
        im = Image.new("RGB", (180, 120), (240, 240, 240))
        draw = ImageDraw.Draw(im)
        for y in range(20, 100, 15):
            draw.line([(10, y), (170, y)], fill=(15, 15, 15), width=2)
        draw.ellipse([50, 35, 65, 50], fill=(10, 10, 10))
        h1 = bcm.compute_image_hashes_from_pil(im)
        h2 = bcm.compute_image_hashes_from_pil(im)
        self.assertEqual(h1, h2)
        for k in ("dhash64_art4", "dhash_bilin_lr", "dhash_bilin_rl", "phash_dct"):
            self.assertRegex(h1[k], r"^[0-9a-f]{16}$")

    def test_synthetic_manifest_build_is_deterministic(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            img_p = root / "p1.png"
            Image.new("L", (64, 64), 200).save(img_p)
            gt_p = root / "p1.musicxml"
            melody = [("C", 0, 4, 4)] * 6 + [("D", 0, 4, 4)] * 6
            gt_p.write_text(_make_musicxml(melody, title="Der Lindenbaum", composer="Franz Schubert"), encoding="utf-8")
            mf_p = root / "manifest.json"
            mf_p.write_text(
                json.dumps(
                    {
                        "pages": [
                            {
                                "page_id": "p1",
                                "work_id": "w1",
                                "domain": "CDR",
                                "is_negative_control": False,
                                "image_path": str(img_p),
                                "gt_musicxml": str(gt_p),
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
            missing = root / "does_not_exist.json"
            m1 = bcm.build_contamination_manifest(
                v03_manifest=mf_p,
                v02_manifest=missing,
                vault60_manifest=missing,
                suite31_manifest=missing,
                gate20_manifest=missing,
                gate20_exclusion=missing,
                pilot_manifest=missing,
                v03_blocklist=missing,
                vault60_blocklist=missing,
                generated_at="2026-12-17T00:00:00Z",
            )
            m2 = bcm.build_contamination_manifest(
                v03_manifest=mf_p,
                v02_manifest=missing,
                vault60_manifest=missing,
                suite31_manifest=missing,
                gate20_manifest=missing,
                gate20_exclusion=missing,
                pilot_manifest=missing,
                v03_blocklist=missing,
                vault60_blocklist=missing,
                generated_at="2026-12-17T00:00:00Z",
            )
            self.assertEqual(m1, m2)
            self.assertEqual(len(m1["entries"]), 1)
            self.assertEqual(m1["entries"][0]["composer_canonical"], "franz schubert")


class TestPublishedContaminationManifest(unittest.TestCase):
    """Validate the published eval_contamination_manifest.json at repo root."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.manifest_path = REPO_ROOT / "eval_contamination_manifest.json"
        if not cls.manifest_path.is_file():
            raise unittest.SkipTest("eval_contamination_manifest.json not yet generated")
        cls.raw_text = cls.manifest_path.read_text(encoding="utf-8")
        cls.data = json.loads(cls.raw_text)

    def test_top_level_schema_and_compact_size(self) -> None:
        self.assertEqual(self.data["schema_version"], "1.0")
        self.assertRegex(self.data["generated_at"], r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$")
        for key in (
            "all_sha16s",
            "all_openscore_ids",
            "all_rism_ids",
            "all_opus_catalog_keys",
            "summary_counts",
            "entries",
        ):
            self.assertIn(key, self.data)
        size_mb = self.manifest_path.stat().st_size / (1024 * 1024)
        self.assertLess(size_mb, 5.0, f"Manifest unexpectedly large: {size_mb:.2f} MB")

    def test_no_private_machine_paths(self) -> None:
        low = self.raw_text.lower()
        for forbidden in ("c:\\users", "c:/users", "d:\\tmp", "d:/tmp"):
            self.assertNotIn(forbidden, low)

    def test_all_eval_packs_covered(self) -> None:
        by_pack = self.data["summary_counts"]["by_eval_pack"]
        if Path(r"D:\tmp\northstar-eval-pack-v0.3\manifest.json").is_file():
            self.assertEqual(by_pack.get("northstar_v0.3"), 261)
        if Path(r"D:\tmp\northstar-eval-pack-v0.2\manifest.json").is_file():
            self.assertEqual(by_pack.get("northstar_v0.2"), 117)
        if Path(r"D:\tmp\northstar-vault-60\manifest.json").is_file():
            self.assertEqual(by_pack.get("northstar_vault60"), 60)
        if Path(r"C:\Users\grego\projects\sheet-music-converter\data-gen\score-corpus\suite31\suite31_hw_manifest.json").is_file():
            self.assertEqual(by_pack.get("suite31"), 90)
        if Path(r"C:\Users\grego\projects\sheet-music-converter\data-gen\score-corpus\gate20\gate_manifest.json").is_file():
            self.assertEqual(by_pack.get("gate20"), 40)
        self.assertEqual(by_pack.get("pilot_dev_v0_1"), 12)

    def test_every_entry_has_all_5_layers_and_zero_missing_critical_works(self) -> None:
        required_keys = {
            "eval_pack",
            "page_id",
            "work_id",
            "category",
            "source_paths",
            "source_sha256",
            "image_sha256",
            "gt_sha256",
            "openscore_ids",
            "pdmx_ids",
            "rism_ids",
            "nifc_stems",
            "gallica_arks",
            "imslp_ids",
            "composer_canonical",
            "composer_aliases",
            "title_canonical",
            "title_aliases",
            "opus_catalog_keys",
            "title_trigrams",
            "pd10_hashes",
            "p12_hashes",
            "dhash64_art4",
            "dhash_bilin_lr",
            "dhash_bilin_rl",
            "phash_dct",
        }
        sha16_union = set(self.data["all_sha16s"])
        os_union = set(self.data["all_openscore_ids"])
        rism_union = set(self.data["all_rism_ids"])
        cat_union = set(self.data["all_opus_catalog_keys"])

        missing_critical_symbolic: list[tuple[str, str, str]] = []
        for entry in self.data["entries"]:
            self.assertTrue(required_keys.issubset(entry.keys()))
            self.assertIn(entry["category"], ("HWM", "CDR", "RWP", "ALS", "NC"))
            self.assertLessEqual(len(entry["pd10_hashes"]), 64)
            self.assertLessEqual(len(entry["p12_hashes"]), 64)
            for sha_key in ("source_sha256", "image_sha256", "gt_sha256"):
                self.assertEqual(set(entry[sha_key].keys()), {"full", "sha16"})
                if entry[sha_key]["sha16"]:
                    self.assertIn(entry[sha_key]["sha16"], sha16_union)
            for oid in entry["openscore_ids"]:
                self.assertIn(oid, os_union)
            for rid in entry["rism_ids"]:
                self.assertIn(rid, rism_union)
            for ckey in entry["opus_catalog_keys"]:
                self.assertIn(ckey, cat_union)

            if entry["category"] == "NC":
                self.assertEqual(entry["pd10_hashes"], [])
                self.assertEqual(entry["p12_hashes"], [])
                self.assertIsNone(entry["gt_sha256"]["full"])
            else:
                if entry["eval_pack"] in ("northstar_v0.3", "northstar_v0.2", "northstar_vault60", "suite31", "gate20"):
                    if not entry["pd10_hashes"]:
                        missing_critical_symbolic.append(
                            (entry["eval_pack"], entry["page_id"], entry["category"])
                        )

        self.assertEqual(
            missing_critical_symbolic,
            [],
            f"Critical HWM/CDR/RWP/ALS works missing pd10_hashes: {missing_critical_symbolic}",
        )

    def test_expected_benchmark_ids_and_aliases_present(self) -> None:
        self.assertIn("bwv846", self.data["all_opus_catalog_keys"])
        self.assertIn("k421", self.data["all_opus_catalog_keys"])
        self.assertIn("kv421", self.data["all_opus_catalog_keys"])
        self.assertIn("op135", self.data["all_opus_catalog_keys"])
        self.assertIn("op74n1", self.data["all_opus_catalog_keys"])
        self.assertIn("op20n2", self.data["all_opus_catalog_keys"])
        self.assertIn("d810", self.data["all_opus_catalog_keys"])
        self.assertIn("hob3_32", self.data["all_opus_catalog_keys"])
        self.assertIn("lc5033089", self.data["all_openscore_ids"])
        self.assertIn("sq7070319", self.data["all_openscore_ids"])
        self.assertIn("462017400", self.data["all_rism_ids"])
        self.assertIn("btv1b100760232", self.data["all_gallica_arks"])

    def test_extract_musicxml_note_streams_timewise_parity(self) -> None:
        notes = [("C", 0, 4, 4), ("D", 0, 4, 4), ("E", 0, 4, 4), ("F", 0, 4, 4)]
        partwise_xml = _make_musicxml(notes, divisions=4)
        note_tags = "".join(
            f"<note><pitch><step>{s}</step><octave>{o}</octave></pitch>"
            f"<duration>{d}</duration><voice>1</voice></note>"
            for s, _, o, d in notes
        )
        timewise_xml = (
            '<?xml version="1.0" encoding="utf-8"?>'
            '<score-timewise version="3.1">'
            '<part-list><score-part id="P1"><part-name>P1</part-name></score-part></part-list>'
            '<measure number="1"><part id="P1">'
            "<attributes><divisions>4</divisions></attributes>"
            f"{note_tags}"
            "</part></measure></score-timewise>"
        )
        self.assertEqual(
            bcm.extract_musicxml_note_streams(timewise_xml),
            bcm.extract_musicxml_note_streams(partwise_xml),
        )


if __name__ == "__main__":
    unittest.main()

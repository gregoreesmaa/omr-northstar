"""Unit tests for OMR-NorthStar v0.4 text fairness, dialect canonicalization,
print-object filtering, abstention/unparseable parity, anti-DoS guardrails, and schema parity.
"""

from __future__ import annotations

import json
import pathlib
import tempfile
import unittest
from fractions import Fraction

import jsonschema

from omr_northstar.cer import (
    _clean_music_text,
    _norm_label,
    _norm_text_for_cer,
    _soft_match_text_lists,
    align_and_score_cer,
    parse_musicxml,
    score_musicxml_pair,
)
from omr_northstar.cli import _eval_single_page_task
from omr_northstar.scoring import PageMetrics, build_report, compute_page_quality
from omr_northstar.validate import validate_report

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent

_ATTRS_4_4 = (
    "<attributes><divisions>1</divisions>"
    "<time><beats>4</beats><beat-type>4</beat-type></time>"
    "<clef><sign>G</sign><line>2</line></clef></attributes>"
)
_NOTE_C4_WHOLE = (
    "<note><pitch><step>C</step><octave>4</octave></pitch>"
    "<duration>4</duration><type>whole</type></note>"
)


def _wrap_score(
    measures_xml: str,
    part_list_xml: str = "",
    header_xml: str = "",
) -> str:
    pl = (
        part_list_xml
        if part_list_xml
        else '<part-list><score-part id="P1"><part-name/></score-part></part-list>'
    )
    hdr = f"{header_xml}\n" if header_xml else ""
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<score-partwise version="4.0">\n'
        f"{hdr}"
        f"{pl}\n"
        f'<part id="P1">\n{measures_xml}\n</part>\n'
        "</score-partwise>\n"
    )


class TestTextFairnessV04(unittest.TestCase):
    """Comprehensive tests for NorthStar v0.4 text fairness and edge-case parity."""

    def test_soft_cer_partial_credit_quotes_and_abbrev(self) -> None:
        gt = parse_musicxml(
            _wrap_score(
                f'<measure number="1">{_ATTRS_4_4}'
                '<direction><direction-type><words>molto espressivo</words></direction-type></direction>'
                f"{_NOTE_C4_WHOLE}</measure>"
            )
        )
        # 1-char typo ("espresivo" vs "espressivo", len=16 -> sim = 15/16 = 0.9375)
        pred_typo = parse_musicxml(
            _wrap_score(
                f'<measure number="1">{_ATTRS_4_4}'
                '<direction><direction-type><words>molto espresivo</words></direction-type></direction>'
                f"{_NOTE_C4_WHOLE}</measure>"
            )
        )
        res_typo = align_and_score_cer(pred_typo, gt)
        self.assertAlmostEqual(res_typo.s_expr_text, 15.0 / 16.0)
        self.assertAlmostEqual(res_typo.text_words_f1, 15.0 / 16.0)

        # Curly quotes/dashes vs straight quotes/dashes, and "rit." vs "rit"
        gt_q = parse_musicxml(
            _wrap_score(
                f'<measure number="1">{_ATTRS_4_4}'
                '<direction><direction-type><words>\u201cdolce\u201d \u2014 rit.</words></direction-type></direction>'
                f"{_NOTE_C4_WHOLE}</measure>"
            )
        )
        pred_q = parse_musicxml(
            _wrap_score(
                f'<measure number="1">{_ATTRS_4_4}'
                '<direction><direction-type><words>"dolce" - rit</words></direction-type></direction>'
                f"{_NOTE_C4_WHOLE}</measure>"
            )
        )
        res_q = align_and_score_cer(pred_q, gt_q)
        self.assertAlmostEqual(res_q.s_expr_text, 1.0)
        self.assertAlmostEqual(res_q.text_words_f1, 1.0)

    def test_harmony_strict_degree_and_dialect_folding(self) -> None:
        # Strict degree: B7b9 vs B7 must score 0.0
        gt_b7b9 = parse_musicxml(
            _wrap_score(
                f'<measure number="1">{_ATTRS_4_4}'
                "<harmony><root><root-step>B</root-step></root>"
                "<kind>dominant</kind>"
                "<degree><degree-value>9</degree-value><degree-alter>-1</degree-alter><degree-type>add</degree-type></degree>"
                "</harmony>"
                f"{_NOTE_C4_WHOLE}</measure>"
            )
        )
        pred_b7 = parse_musicxml(
            _wrap_score(
                f'<measure number="1">{_ATTRS_4_4}'
                "<harmony><root><root-step>B</root-step></root><kind>dominant</kind></harmony>"
                f"{_NOTE_C4_WHOLE}</measure>"
            )
        )
        res_b7 = align_and_score_cer(pred_b7, gt_b7b9)
        self.assertAlmostEqual(res_b7.harm_f1, 0.0)
        self.assertAlmostEqual(res_b7.s_expr_text, 0.0)

        # Dialect folding equivalence pairs
        pairs = [
            (
                "<harmony><root><root-step>D</root-step></root><kind>half-diminished</kind></harmony>",
                "<harmony><root><root-step>D</root-step></root><kind>minor-seventh</kind>"
                "<degree><degree-value>5</degree-value><degree-alter>-1</degree-alter><degree-type>alter</degree-type></degree></harmony>",
            ),
            (
                "<harmony><root><root-step>A</root-step></root><kind>minor-sixth</kind></harmony>",
                "<harmony><root><root-step>A</root-step></root><kind>minor</kind>"
                "<degree><degree-value>6</degree-value><degree-type>add</degree-type></degree></harmony>",
            ),
            (
                "<harmony><root><root-step>C</root-step></root><kind>major-seventh</kind></harmony>",
                "<harmony><root><root-step>C</root-step></root><kind>major</kind>"
                "<degree><degree-value>7</degree-value><degree-type>add</degree-type></degree></harmony>",
            ),
            (
                "<harmony><root><root-step>E</root-step></root><kind>diminished-seventh</kind></harmony>",
                "<harmony><root><root-step>E</root-step></root><kind>diminished</kind>"
                "<degree><degree-value>7</degree-value><degree-alter>-1</degree-alter><degree-type>add</degree-type></degree></harmony>",
            ),
            (
                '<harmony><root><root-step>C</root-step></root><kind text="N.C.">none</kind></harmony>',
                '<harmony><kind text="No Chord">other</kind></harmony>',
            ),
            (
                '<harmony><kind text="nc">none</kind></harmony>',
                '<harmony><kind text="n.c">none</kind></harmony>',
            ),
            (
                "<harmony><root><root-step>G</root-step></root><kind>suspended-fourth</kind></harmony>",
                '<harmony><root><root-step>G</root-step></root><kind text="sus4">other</kind></harmony>',
            ),
        ]
        for xml_a, xml_b in pairs:
            sa = parse_musicxml(_wrap_score(f'<measure number="1">{_ATTRS_4_4}{xml_a}{_NOTE_C4_WHOLE}</measure>'))
            sb = parse_musicxml(_wrap_score(f'<measure number="1">{_ATTRS_4_4}{xml_b}{_NOTE_C4_WHOLE}</measure>'))
            res = align_and_score_cer(sa, sb)
            self.assertAlmostEqual(res.harm_f1, 1.0, msg=f"Failed dialect parity for {xml_a} vs {xml_b}")
            self.assertAlmostEqual(res.s_expr_text, 1.0)

    def test_lyric_elision_and_hyphen_stripping_without_syllabic(self) -> None:
        gt = parse_musicxml(
            _wrap_score(
                f'<measure number="1">{_ATTRS_4_4}'
                "<note><pitch><step>C</step><octave>4</octave></pitch><duration>2</duration><type>half</type>"
                "<lyric number=\"1\"><syllabic>single</syllabic><text>al</text><elision>_</elision><text>la</text></lyric>"
                "<lyric number=\"2\"><syllabic>middle</syllabic><text>-le-</text></lyric>"
                "</note>"
                "<note><pitch><step>D</step><octave>4</octave></pitch><duration>2</duration><type>half</type>"
                "<lyric number=\"1\"><syllabic>single</syllabic><text>nel</text><elision>\u203f</elision><text>la</text></lyric>"
                "<lyric number=\"2\"><syllabic>begin</syllabic><text>Hal-</text></lyric>"
                "</note></measure>"
            )
        )
        pred = parse_musicxml(
            _wrap_score(
                f'<measure number="1">{_ATTRS_4_4}'
                "<note><pitch><step>C</step><octave>4</octave></pitch><duration>2</duration><type>half</type>"
                "<lyric number=\"1\"><text>al</text><elision>\u203f</elision><text>la</text></lyric>"
                "<lyric number=\"2\"><text>-le-</text></lyric>"
                "</note>"
                "<note><pitch><step>D</step><octave>4</octave></pitch><duration>2</duration><type>half</type>"
                "<lyric number=\"1\"><text>nel</text><elision>_</elision><text>la</text></lyric>"
                "<lyric number=\"2\"><text>Hal-</text></lyric>"
                "</note></measure>"
            )
        )
        res = align_and_score_cer(pred, gt)
        self.assertAlmostEqual(res.text_lyric_f1, 1.0)
        self.assertAlmostEqual(res.s_expr_text, 1.0)

    def test_multi_words_coda_segno_other_direction_metronome_and_figured_bass(self) -> None:
        gt = parse_musicxml(
            _wrap_score(
                f'<measure number="1">{_ATTRS_4_4}'
                '<direction><direction-type><words>rit.</words><words>molto</words></direction-type></direction>'
                '<direction><direction-type><coda/></direction-type></direction>'
                '<direction><direction-type><segno/></direction-type></direction>'
                '<direction><direction-type><other-direction>dal segno</other-direction></direction-type></direction>'
                '<direction><direction-type><metronome><beat-unit>quarter</beat-unit><beat-unit-dot/>'
                '<beat-unit>half</beat-unit></metronome></direction-type></direction>'
                '<figured-bass><figure><prefix>#</prefix><figure-number>6</figure-number></figure></figured-bass>'
                f"{_NOTE_C4_WHOLE}</measure>"
            )
        )
        pred = parse_musicxml(
            _wrap_score(
                f'<measure number="1">{_ATTRS_4_4}'
                '<direction><direction-type><words>rit. molto</words></direction-type></direction>'
                '<direction><direction-type><words>\U0001D10C</words></direction-type></direction>'
                '<direction><direction-type><words>\U0001D10B</words></direction-type></direction>'
                '<direction><direction-type><words>dal segno</words></direction-type></direction>'
                '<direction><direction-type><metronome><beat-unit>quarter</beat-unit><beat-unit-dot/>'
                '<beat-unit>half</beat-unit></metronome></direction-type></direction>'
                '<figured-bass><figure><prefix>sharp</prefix><figure-number>6</figure-number></figure></figured-bass>'
                f"{_NOTE_C4_WHOLE}</measure>"
            )
        )
        res = align_and_score_cer(pred, gt)
        self.assertAlmostEqual(res.text_words_f1, 1.0)
        self.assertAlmostEqual(res.text_tempo_f1, 1.0)
        self.assertAlmostEqual(res.figured_bass_f1, 1.0)
        self.assertAlmostEqual(res.s_expr_text, 1.0)

    def test_print_object_no_skipping_across_all_tags(self) -> None:
        # Score with every target element marked print-object="no"
        hidden_xml = _wrap_score(
            f'<measure number="1">{_ATTRS_4_4}'
            '<barline location="left"><ending number="1" type="start" print-object="no"/></barline>'
            '<direction><direction-type><words print-object="no">Hidden</words></direction-type></direction>'
            '<direction><direction-type><rehearsal print-object="no">Z</rehearsal></direction-type></direction>'
            '<direction><direction-type><other-direction print-object="no">OD</other-direction></direction-type></direction>'
            '<direction><direction-type><coda print-object="no"/></direction-type></direction>'
            '<direction><direction-type><segno print-object="no"/></direction-type></direction>'
            '<direction><direction-type><metronome print-object="no"><beat-unit>quarter</beat-unit><per-minute>120</per-minute></metronome></direction-type></direction>'
            '<direction><direction-type><pedal type="start" print-object="no"/></direction-type></direction>'
            '<figured-bass print-object="no"><figure><figure-number>6</figure-number></figure></figured-bass>'
            '<harmony print-object="no"><root><root-step>C</root-step></root><kind>major</kind></harmony>'
            "<note><pitch><step>C</step><octave>4</octave></pitch><duration>4</duration><type>whole</type>"
            '<lyric print-object="no"><text>la</text></lyric>'
            "</note></measure>",
            '<part-list><score-part id="P1"><part-name print-object="no">HiddenPart</part-name></score-part></part-list>',
        )
        plain_xml = _wrap_score(
            f'<measure number="1">{_ATTRS_4_4}{_NOTE_C4_WHOLE}</measure>',
            '<part-list><score-part id="P1"><part-name/></score-part></part-list>',
        )
        s_hidden = parse_musicxml(hidden_xml)
        s_plain = parse_musicxml(plain_xml)
        m = s_hidden.measures[0]
        self.assertEqual(m.directions, ())
        self.assertEqual(m.pedals, ())
        self.assertEqual(m.figured_bass, ())
        self.assertIsNone(m.volta)
        self.assertEqual(m.notes[0].lyrics, ())
        self.assertEqual(s_hidden.part_info["P1"].part_name, "")

        res = align_and_score_cer(s_plain, s_hidden)
        self.assertEqual(res.n_gt_text, 0)
        self.assertIsNone(res.volta_f1)
        self.assertIsNone(res.pedal_f1)
        self.assertIsNone(res.figured_bass_f1)
        self.assertIsNone(res.part_name_f1)
        self.assertAlmostEqual(res.s_expr_text, 1.0)

    def test_wfpp_and_ntsr_penalize_deleted_text(self) -> None:
        gt_xml = _wrap_score(
            f'<measure number="1">{_ATTRS_4_4}'
            '<direction><direction-type><words>Allegro</words></direction-type></direction>'
            "<harmony><root><root-step>C</root-step></root><kind>major</kind></harmony>"
            "<note><pitch><step>C</step><octave>4</octave></pitch><duration>4</duration><type>whole</type>"
            "<lyric><text>la</text></lyric></note>"
            "</measure>"
        )
        pred_no_text = _wrap_score(f'<measure number="1">{_ATTRS_4_4}{_NOTE_C4_WHOLE}</measure>')
        pm_exact = score_musicxml_pair(gt_xml, gt_xml, page_id="p1", work_id="w1", domain="CDR")
        pm_del = score_musicxml_pair(pred_no_text, gt_xml, page_id="p2", work_id="w1", domain="CDR")

        self.assertGreater(pm_del.wfpp, pm_exact.wfpp)
        q_exact = compute_page_quality(pm_exact)
        q_del = compute_page_quality(pm_del)
        self.assertLess(q_del.ntsr, q_exact.ntsr)
        self.assertLess(q_del.q_score, q_exact.q_score)

    def test_abstention_and_unparseable_text_parity(self) -> None:
        gt_text_xml = _wrap_score(
            f'<measure number="1">{_ATTRS_4_4}'
            '<direction><direction-type><words>Allegro</words></direction-type></direction>'
            f"{_NOTE_C4_WHOLE}</measure>"
        )
        gt_textless_xml = _wrap_score(f'<measure number="1">{_ATTRS_4_4}{_NOTE_C4_WHOLE}</measure>')

        # Unparseable textless via score_musicxml_pair -> s_expr_text=1.0, n_gt_text=0
        pm_unp_textless = score_musicxml_pair(
            "<not-valid-xml", gt_textless_xml, page_id="u0", work_id="wu0", domain="CDR"
        )
        self.assertFalse(pm_unp_textless.parseable)
        self.assertEqual(pm_unp_textless.n_gt_text, 0)
        self.assertAlmostEqual(pm_unp_textless.s_expr_text, 1.0)

        # Unparseable text-heavy via score_musicxml_pair -> s_expr_text=0.0, n_gt_text=1
        pm_unp_text = score_musicxml_pair(
            "<not-valid-xml", gt_text_xml, page_id="u1", work_id="wu1", domain="ALS"
        )
        self.assertFalse(pm_unp_text.parseable)
        self.assertEqual(pm_unp_text.n_gt_text, 1)
        self.assertAlmostEqual(pm_unp_text.s_expr_text, 0.0)

        # CLI worker path for .abstain (text-heavy and textless) and missing prediction
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            gt_dir = root / "gt"
            pred_dir = root / "pred"
            gt_dir.mkdir()
            pred_dir.mkdir()

            gt_txt_p = gt_dir / "p_txt.musicxml"
            gt_txt_p.write_text(gt_text_xml, encoding="utf-8")
            (pred_dir / "p_txt.abstain").write_text("", encoding="utf-8")

            gt_notxt_p = gt_dir / "p_notxt.musicxml"
            gt_notxt_p.write_text(gt_textless_xml, encoding="utf-8")
            (pred_dir / "p_notxt.abstain").write_text("", encoding="utf-8")

            gt_miss_p = gt_dir / "p_miss.musicxml"
            gt_miss_p.write_text(gt_textless_xml, encoding="utf-8")

            pm_abs_txt = _eval_single_page_task(
                ("p_txt", "w1", "CDR", "T1", False, None, None, None, None, None, None, gt_txt_p, pred_dir)
            )
            pm_abs_notxt = _eval_single_page_task(
                ("p_notxt", "w2", "ALS", "T1", False, None, None, None, None, None, None, gt_notxt_p, pred_dir)
            )
            pm_missing_notxt = _eval_single_page_task(
                ("p_miss", "w3", "RWP", "T1", False, None, None, None, None, None, None, gt_miss_p, pred_dir)
            )

            self.assertAlmostEqual(pm_abs_txt.s_expr_music, 0.0)
            self.assertAlmostEqual(pm_abs_txt.s_expr_text, 0.0)
            self.assertEqual(pm_abs_txt.n_gt_text, 1)

            self.assertAlmostEqual(pm_abs_notxt.s_expr_music, 0.0)
            self.assertAlmostEqual(pm_abs_notxt.s_expr_text, 1.0)
            self.assertEqual(pm_abs_notxt.n_gt_text, 0)

            self.assertAlmostEqual(pm_missing_notxt.s_expr_music, 0.0)
            self.assertAlmostEqual(pm_missing_notxt.s_expr_text, 1.0)
            self.assertEqual(pm_missing_notxt.n_gt_text, 0)

            # A partial-text page alongside textless unparseable/abstain pages must NOT have
            # s_expr_text_nonempty dragged down by textless pages.
            pm_partial = PageMetrics(
                "p_part", "w4", "HWM", "T1", 0.9, 0.9, 0.8, 0.9, 5.0, 100.0,
                n_gt=10, n_pred=10, m_gt=2, m_pred=2,
                s_expr_music=1.0, s_expr_text=0.8, n_gt_text=2,
            )
            rep = build_report(
                [pm_unp_textless, pm_abs_notxt, pm_missing_notxt, pm_partial],
                system_name="textless-parity",
                n_boot=20,
                allow_empty_nc=True,
            )
            self.assertAlmostEqual(rep["layer1_headline"]["axes_macro"]["s_expr_text_nonempty"], 0.8)

    def test_boilerplate_part_names_bounds_and_greedy_antidos(self) -> None:
        for bp in ("Decoded", "MusicXML Part", "Part 1", "Unnamed", "Empty", "  part  1 "):
            self.assertEqual(_norm_label(bp), "")
        self.assertEqual(_norm_label("Clarinet in B-flat"), "clarinet in bb")

        gt_bp = parse_musicxml(
            _wrap_score(
                f'<measure number="1">{_ATTRS_4_4}{_NOTE_C4_WHOLE}</measure>',
                '<part-list><score-part id="P1"><part-name>Part 1</part-name></score-part></part-list>',
            )
        )
        pred_bp = parse_musicxml(
            _wrap_score(
                f'<measure number="1">{_ATTRS_4_4}{_NOTE_C4_WHOLE}</measure>',
                '<part-list><score-part id="P1"><part-name>Decoded</part-name></score-part></part-list>',
            )
        )
        res_bp = align_and_score_cer(pred_bp, gt_bp)
        self.assertIsNone(res_bp.part_name_f1)

        # PageMetrics unit-interval enforcement on s_expr_music / s_expr_text
        with self.assertRaises(ValueError):
            PageMetrics("p", "w", "CDR", "T1", 1.0, 1.0, 1.0, 1.0, 0.0, 10.0, s_expr_music=1.2)
        with self.assertRaises(ValueError):
            PageMetrics("p", "w", "CDR", "T1", 1.0, 1.0, 1.0, 1.0, 0.0, 10.0, s_expr_text=-0.1)

        # Anti-DoS greedy fallback (> 64 items)
        items_p = [(1, Fraction(0), f"word_{i}") for i in range(80)]
        items_g = [(1, Fraction(0), f"word_{i}") for i in range(80)]
        matched = _soft_match_text_lists(
            items_p, items_g, require_same_staff=False, shifted_onset_factor=0.7
        )
        self.assertAlmostEqual(matched, 80.0)

    def test_jsonschema_report_with_engraving_variance_breakdown_and_text_telemetry(self) -> None:
        pages = [
            PageMetrics(
                "p1", "w1", "CDR", "T2", 0.95, 0.95, 0.9, 0.95, 2.0, 80.0,
                n_gt=20, n_pred=20, m_gt=4, m_pred=4,
                s_expr_music=1.0, s_expr_text=0.85, n_gt_text=4,
                text_lyric_f1=0.9, text_words_f1=0.8,
                engraving_variance={"clef": "treble", "tuplet_style": "bracketed"},
            ),
            PageMetrics(
                "p2", "w2", "ALS", "T2", 0.92, 0.92, 0.88, 0.92, 3.0, 80.0,
                n_gt=20, n_pred=20, m_gt=4, m_pred=4,
                s_expr_music=0.95, s_expr_text=0.80, n_gt_text=2,
                text_tempo_f1=1.0, part_name_f1=1.0,
                engraving_variance={"clef": "bass", "tuplet_style": "none"},
            ),
            PageMetrics(
                "nc1", "wnc", "CDR", "T0", 1.0, 1.0, 1.0, 1.0, 0.0, 0.0,
                n_gt=0, n_pred=0, m_gt=0, m_pred=0,
                is_negative_control=True,
            ),
        ]
        rep = build_report(pages, system_name="v04-schema-check", n_boot=20)
        self.assertIn("engraving_variance_breakdown", rep)
        self.assertIn("text_telemetry", rep)
        self.assertEqual(validate_report(rep), [])

        schema = json.loads((REPO_ROOT / "schemas" / "report.schema.json").read_text(encoding="utf-8"))
        jsonschema.Draft202012Validator(schema).validate(rep)

    def test_title_parsing_dedup_boilerplate_and_soft_cer(self) -> None:
        gt_xml = _wrap_score(
            f'<measure number="1">{_ATTRS_4_4}{_NOTE_C4_WHOLE}</measure>',
            header_xml=(
                "<work><work-title>Autumn Leaves</work-title></work>"
                "<movement-title>Jazz Standard</movement-title>"
                '<credit page="1"><credit-type>title</credit-type>'
                "<credit-words>Autumn Leaves</credit-words></credit>"
                '<credit page="1"><credit-type>subtitle</credit-type>'
                '<credit-words print-object="no">Hidden Subtitle</credit-words></credit>'
                '<credit page="2"><credit-type>title</credit-type>'
                "<credit-words>Running Header Page 2</credit-words></credit>"
            ),
        )
        gt = parse_musicxml(gt_xml)
        self.assertEqual(gt.page_metadata.titles, ["Autumn Leaves", "Jazz Standard"])

        # Boilerplate titles (.mxl/.xml/.musicxml/.mscx/.mscz/.pdf, Untitled, Untitled Score) are skipped
        bp_xml = _wrap_score(
            f'<measure number="1">{_ATTRS_4_4}{_NOTE_C4_WHOLE}</measure>',
            header_xml=(
                "<work><work-title>score_01.mxl</work-title></work>"
                "<movement-title>Untitled Score</movement-title>"
                '<credit><credit-type>title</credit-type><credit-words>untitled</credit-words></credit>'
                '<credit><credit-type>subtitle</credit-type><credit-words>draft.pdf</credit-words></credit>'
            ),
        )
        bp = parse_musicxml(bp_xml)
        self.assertEqual(bp.page_metadata.titles, [])
        self.assertIsNone(align_and_score_cer(bp, bp).meta_title_f1)

        # 1-char typo in "Autumn Leeves" vs "Autumn Leaves" (len=13 -> 12/13) and exact "Jazz Standard"
        pred_typo = parse_musicxml(
            _wrap_score(
                f'<measure number="1">{_ATTRS_4_4}{_NOTE_C4_WHOLE}</measure>',
                header_xml=(
                    "<work><work-title>Autumn Leeves</work-title></work>"
                    "<movement-title>Jazz Standard</movement-title>"
                ),
            )
        )
        res_typo = align_and_score_cer(pred_typo, gt)
        expected_title_f1 = (12.0 / 13.0 + 1.0) / 2.0
        self.assertAlmostEqual(res_typo.meta_title_f1, expected_title_f1)
        self.assertAlmostEqual(res_typo.meta_f1, expected_title_f1)
        self.assertAlmostEqual(res_typo.s_expr_text, expected_title_f1)

    def test_author_parsing_reconciliation_and_boilerplate_skip(self) -> None:
        gt_xml = _wrap_score(
            f'<measure number="1">{_ATTRS_4_4}{_NOTE_C4_WHOLE}</measure>',
            header_xml=(
                "<identification>"
                '<creator type="composer">Joseph Kosma</creator>'
                '<creator type="lyricist">Johnny Mercer</creator>'
                '<creator type="arranger">Transcribed from the IMSLP #12345</creator>'
                '<creator type="software">Music21</creator>'
                "</identification>"
                '<credit page="1"><credit-type>composer</credit-type>'
                "<credit-words>Joseph Kosma</credit-words></credit>"
                '<credit page="1"><credit-type>arranger</credit-type>'
                "<credit-words>MuseScore</credit-words></credit>"
                '<credit page="1"><credit-type>lyricist</credit-type>'
                "<credit-words>Unknown</credit-words></credit>"
            ),
        )
        gt = parse_musicxml(gt_xml)
        self.assertEqual(gt.page_metadata.authors, ["Joseph Kosma", "Johnny Mercer"])

        # Synthetic tool names skipped
        for tool in ("LilyPond", "Verovio", "Finale", "Sibelius", "Dorico", "MuseScore 4"):
            s_tool = parse_musicxml(
                _wrap_score(
                    f'<measure number="1">{_ATTRS_4_4}{_NOTE_C4_WHOLE}</measure>',
                    header_xml=f'<identification><creator type="composer">{tool}</creator></identification>',
                )
            )
            self.assertEqual(s_tool.page_metadata.authors, [], msg=f"Failed to skip {tool}")

        pred_partial = parse_musicxml(
            _wrap_score(
                f'<measure number="1">{_ATTRS_4_4}{_NOTE_C4_WHOLE}</measure>',
                header_xml='<identification><creator type="composer">Joseph Kosma</creator></identification>',
            )
        )
        res = align_and_score_cer(pred_partial, gt)
        # 1 matched out of 1 pred + 2 gt -> F1 = 2*1 / (1+2) = 2/3
        self.assertAlmostEqual(res.meta_author_f1, 2.0 / 3.0)
        self.assertAlmostEqual(res.meta_f1, 2.0 / 3.0)

    def test_copyright_parsing_reconciliation_and_boilerplate_skip(self) -> None:
        gt_xml = _wrap_score(
            f'<measure number="1">{_ATTRS_4_4}{_NOTE_C4_WHOLE}</measure>',
            header_xml=(
                "<identification><rights>\u00a9 1945 Enoch &amp; Cie</rights></identification>"
                '<credit page="1"><credit-type>rights</credit-type>'
                "<credit-words>\u00a9 1945 Enoch &amp; Cie</credit-words></credit>"
                '<credit page="2"><credit-type>rights</credit-type>'
                "<credit-words>\u00a9 2099 Page 2 Only</credit-words></credit>"
            ),
        )
        gt = parse_musicxml(gt_xml)
        self.assertEqual(gt.page_metadata.copyrights, ["\u00a9 1945 Enoch & Cie"])

        for bp_right in ("©", "Copyright", "Copyright ©", "OpenScore (CC0)", "CC0", "Public Domain", "Unknown"):
            s_bp = parse_musicxml(
                _wrap_score(
                    f'<measure number="1">{_ATTRS_4_4}{_NOTE_C4_WHOLE}</measure>',
                    header_xml=f"<identification><rights>{bp_right}</rights></identification>",
                )
            )
            self.assertEqual(s_bp.page_metadata.copyrights, [], msg=f"Failed to skip {bp_right}")

        res_exact = align_and_score_cer(gt, gt)
        self.assertAlmostEqual(res_exact.meta_copyright_f1, 1.0)
        self.assertAlmostEqual(res_exact.meta_f1, 1.0)

    def test_part_name_soft_cer_and_boilerplate_skip(self) -> None:
        gt_xml = _wrap_score(
            f'<measure number="1">{_ATTRS_4_4}{_NOTE_C4_WHOLE}</measure>',
            part_list_xml=(
                '<part-list><score-part id="P1">'
                "<part-name>Violin 1</part-name>"
                "</score-part></part-list>"
            ),
        )
        pred_roman_xml = _wrap_score(
            f'<measure number="1">{_ATTRS_4_4}{_NOTE_C4_WHOLE}</measure>',
            part_list_xml=(
                '<part-list><score-part id="P1">'
                "<part-name>Violin I</part-name>"
                "</score-part></part-list>"
            ),
        )
        res_roman = align_and_score_cer(parse_musicxml(pred_roman_xml), parse_musicxml(gt_xml))
        # "violin 1" vs "violin i": 1 edit over length 8 -> 7/8 = 0.875 >= 0.50
        self.assertAlmostEqual(res_roman.part_name_f1, 0.875)
        self.assertAlmostEqual(res_roman.f1_part_name, 0.875)
        self.assertAlmostEqual(res_roman.meta_f1, 0.875)
        self.assertAlmostEqual(res_roman.s_expr_text, 0.875)

        # Clarinet in Bb vs Clarinet in B-flat -> 1.0
        gt_cl = parse_musicxml(
            _wrap_score(
                f'<measure number="1">{_ATTRS_4_4}{_NOTE_C4_WHOLE}</measure>',
                part_list_xml='<part-list><score-part id="P1"><part-name>Clarinet in Bb</part-name></score-part></part-list>',
            )
        )
        pred_cl = parse_musicxml(
            _wrap_score(
                f'<measure number="1">{_ATTRS_4_4}{_NOTE_C4_WHOLE}</measure>',
                part_list_xml='<part-list><score-part id="P1"><part-name>Clarinet in B-flat</part-name></score-part></part-list>',
            )
        )
        res_cl = align_and_score_cer(pred_cl, gt_cl)
        self.assertAlmostEqual(res_cl.part_name_f1, 1.0)

        # "decoded" boilerplate skipped
        pred_dec = parse_musicxml(
            _wrap_score(
                f'<measure number="1">{_ATTRS_4_4}{_NOTE_C4_WHOLE}</measure>',
                part_list_xml='<part-list><score-part id="P1"><part-name>decoded</part-name></score-part></part-list>',
            )
        )
        res_dec = align_and_score_cer(pred_dec, gt_cl)
        self.assertAlmostEqual(res_dec.part_name_f1, 0.0)

    def test_missing_visible_metadata_penalizes_s_expr_text_meta_f1_ntsr_and_wfpp(self) -> None:
        gt_xml = _wrap_score(
            f'<measure number="1">{_ATTRS_4_4}{_NOTE_C4_WHOLE}</measure>',
            part_list_xml='<part-list><score-part id="P1"><part-name>Alto Saxophone</part-name></score-part></part-list>',
            header_xml=(
                "<work><work-title>Autumn Leaves</work-title></work>"
                "<identification>"
                '<creator type="composer">Joseph Kosma</creator>'
                "<rights>\u00a9 1945 Enoch &amp; Cie</rights>"
                "</identification>"
            ),
        )
        pred_no_meta_xml = _wrap_score(
            f'<measure number="1">{_ATTRS_4_4}{_NOTE_C4_WHOLE}</measure>',
        )
        pm_exact = score_musicxml_pair(
            gt_xml, gt_xml, page_id="m_ok", work_id="w_meta", domain="CDR"
        )
        pm_miss = score_musicxml_pair(
            pred_no_meta_xml, gt_xml, page_id="m_miss", work_id="w_meta", domain="CDR"
        )

        self.assertAlmostEqual(pm_exact.meta_title_f1, 1.0)
        self.assertAlmostEqual(pm_exact.meta_author_f1, 1.0)
        self.assertAlmostEqual(pm_exact.meta_copyright_f1, 1.0)
        self.assertAlmostEqual(pm_exact.part_name_f1, 1.0)
        self.assertAlmostEqual(pm_exact.meta_f1, 1.0)
        self.assertEqual(pm_exact.n_gt_text, 4)
        self.assertAlmostEqual(pm_exact.wfpp, 0.0)

        self.assertAlmostEqual(pm_miss.meta_title_f1, 0.0)
        self.assertAlmostEqual(pm_miss.meta_author_f1, 0.0)
        self.assertAlmostEqual(pm_miss.meta_copyright_f1, 0.0)
        self.assertAlmostEqual(pm_miss.part_name_f1, 0.0)
        self.assertAlmostEqual(pm_miss.meta_f1, 0.0)
        self.assertAlmostEqual(pm_miss.s_expr_text, 0.0)
        self.assertEqual(pm_miss.n_gt_text, 4)
        # 4 missing metadata items * 0.5 NEU = +2.0 wFPP and +2.0 TranscribeCost
        self.assertAlmostEqual(pm_miss.wfpp, 2.0)
        self.assertAlmostEqual(pm_exact.transcribe_cost, pm_miss.transcribe_cost)

        q_exact = compute_page_quality(pm_exact)
        q_miss = compute_page_quality(pm_miss)
        self.assertLess(q_miss.ntsr, q_exact.ntsr)
        self.assertLess(q_miss.q_score, q_exact.q_score)

        # Report validation + jsonschema with new metadata telemetry fields
        rep = build_report(
            [
                pm_miss,
                PageMetrics(
                    "nc1", "wnc", "CDR", "T0", 1.0, 1.0, 1.0, 1.0, 0.0, 0.0,
                    n_gt=0, n_pred=0, m_gt=0, m_pred=0, is_negative_control=True,
                ),
            ],
            system_name="v04-meta-check",
            n_boot=20,
        )
        self.assertEqual(validate_report(rep), [])
        self.assertAlmostEqual(rep["layer1_headline"]["axes_macro"]["meta_f1"], 0.0)
        self.assertAlmostEqual(rep["text_telemetry"]["meta_title_f1"], 0.0)
        self.assertAlmostEqual(rep["text_telemetry"]["meta_author_f1"], 0.0)
        self.assertAlmostEqual(rep["text_telemetry"]["meta_copyright_f1"], 0.0)
        self.assertAlmostEqual(rep["text_telemetry"]["part_name_f1"], 0.0)
        self.assertAlmostEqual(rep["text_telemetry"]["meta_f1"], 0.0)
        schema = json.loads((REPO_ROOT / "schemas" / "report.schema.json").read_text(encoding="utf-8"))
        jsonschema.Draft202012Validator(schema).validate(rep)

    def test_system_tempo_and_directions_staff_invariant_across_parts(self) -> None:
        """System-level directions (Moderato, metronome, rehearsal, navigation, directive=yes)
        attached to lower staves/parts in GT match top-staff predictions 1.0."""
        attrs_piano = (
            "<attributes><divisions>1</divisions><staves>2</staves>"
            "<time><beats>4</beats><beat-type>4</beat-type></time>"
            "<clef number=\"1\"><sign>G</sign><line>2</line></clef>"
            "<clef number=\"2\"><sign>F</sign><line>4</line></clef></attributes>"
        )
        note_rh = (
            "<note><pitch><step>E</step><octave>4</octave></pitch>"
            "<duration>4</duration><type>whole</type><staff>1</staff></note>"
        )
        note_lh = (
            "<note><pitch><step>C</step><octave>3</octave></pitch>"
            "<duration>4</duration><type>whole</type><staff>2</staff></note>"
        )
        part_list = (
            '<part-list>'
            '<score-part id="P1"><part-name>Soprano</part-name></score-part>'
            '<score-part id="P2"><part-name>Piano</part-name></score-part>'
            '</part-list>'
        )
        # GT attaches Moderato, metronome, rehearsal, segno, and directive="yes" custom text onto Piano RH/LH (P2),
        # mirroring aloha-oe where Moderato sits on Piano RH while Soprano (P1) is the top staff.
        gt_xml = (
            '<?xml version="1.0" encoding="UTF-8"?><score-partwise version="4.0">'
            f"{part_list}"
            '<part id="P1">'
            f'<measure number="1">{_ATTRS_4_4}{_NOTE_C4_WHOLE}</measure>'
            f'<measure number="2">{_NOTE_C4_WHOLE}</measure>'
            "</part>"
            '<part id="P2">'
            f'<measure number="1">{attrs_piano}'
            '<direction><direction-type><words>Moderato</words></direction-type><staff>1</staff></direction>'
            '<direction><direction-type><metronome><beat-unit>quarter</beat-unit><per-minute>96</per-minute></metronome></direction-type><staff>1</staff></direction>'
            '<direction directive="yes"><direction-type><words>con moto</words></direction-type><staff>2</staff></direction>'
            f"{note_rh}<backup><duration>4</duration></backup>{note_lh}</measure>"
            '<measure number="2">'
            '<direction><direction-type><rehearsal>B</rehearsal></direction-type><staff>1</staff></direction>'
            '<direction><direction-type><segno/></direction-type><staff>1</staff></direction>'
            '<direction><direction-type><words>Fine</words></direction-type><staff>2</staff></direction>'
            f"{note_rh}<backup><duration>4</duration></backup>{note_lh}</measure>"
            "</part></score-partwise>"
        )
        # Pred emits all system-level directions on top staff (P1 Soprano) following standard MuseScore convention.
        pred_xml = (
            '<?xml version="1.0" encoding="UTF-8"?><score-partwise version="4.0">'
            f"{part_list}"
            '<part id="P1">'
            f'<measure number="1">{_ATTRS_4_4}'
            '<direction><direction-type><words>Moderato</words></direction-type></direction>'
            '<direction><direction-type><metronome><beat-unit>quarter</beat-unit><per-minute>96</per-minute></metronome></direction-type></direction>'
            '<direction directive="yes"><direction-type><words>con moto</words></direction-type></direction>'
            f"{_NOTE_C4_WHOLE}</measure>"
            '<measure number="2">'
            '<direction><direction-type><rehearsal>B</rehearsal></direction-type></direction>'
            '<direction><direction-type><segno/></direction-type></direction>'
            '<direction><direction-type><words>Fine</words></direction-type></direction>'
            f"{_NOTE_C4_WHOLE}</measure>"
            "</part>"
            '<part id="P2">'
            f'<measure number="1">{attrs_piano}{note_rh}<backup><duration>4</duration></backup>{note_lh}</measure>'
            f'<measure number="2">{note_rh}<backup><duration>4</duration></backup>{note_lh}</measure>'
            "</part></score-partwise>"
        )
        pm = score_musicxml_pair(pred_xml, gt_xml, page_id="aloha_parity", work_id="w_aloha", domain="CDR")
        self.assertAlmostEqual(pm.text_words_f1, 1.0)
        self.assertAlmostEqual(pm.text_tempo_f1, 1.0)
        self.assertAlmostEqual(pm.text_rehearsal_f1, 1.0)
        self.assertAlmostEqual(pm.s_expr_text, 1.0)
        self.assertAlmostEqual(pm.wfpp, 0.0)

        # Duplicated system tempo/metronome across parts in GT (like weber-concertino) vs single top-staff Pred -> 1.0
        gt_dup_xml = (
            '<?xml version="1.0" encoding="UTF-8"?><score-partwise version="4.0">'
            f"{part_list}"
            '<part id="P1">'
            f'<measure number="1">{_ATTRS_4_4}'
            '<direction><direction-type><words>Adagio ma non troppo</words></direction-type></direction>'
            '<direction><direction-type><metronome><beat-unit>quarter</beat-unit><per-minute>60</per-minute></metronome></direction-type></direction>'
            f"{_NOTE_C4_WHOLE}</measure></part>"
            '<part id="P2">'
            f'<measure number="1">{attrs_piano}'
            '<direction><direction-type><words>Adagio ma non troppo</words></direction-type><staff>1</staff></direction>'
            '<direction><direction-type><metronome><beat-unit>quarter</beat-unit><per-minute>60</per-minute></metronome></direction-type><staff>1</staff></direction>'
            '<direction><direction-type><words>Adagio ma non troppo</words></direction-type><staff>2</staff></direction>'
            f"{note_rh}<backup><duration>4</duration></backup>{note_lh}</measure></part>"
            "</score-partwise>"
        )
        pred_single_xml = (
            '<?xml version="1.0" encoding="UTF-8"?><score-partwise version="4.0">'
            f"{part_list}"
            '<part id="P1">'
            f'<measure number="1">{_ATTRS_4_4}'
            '<direction><direction-type><words>Adagio ma non troppo</words></direction-type></direction>'
            '<direction><direction-type><metronome><beat-unit>quarter</beat-unit><per-minute>60</per-minute></metronome></direction-type></direction>'
            f"{_NOTE_C4_WHOLE}</measure></part>"
            '<part id="P2">'
            f'<measure number="1">{attrs_piano}{note_rh}<backup><duration>4</duration></backup>{note_lh}</measure></part>'
            "</score-partwise>"
        )
        pm_dup = score_musicxml_pair(pred_single_xml, gt_dup_xml, page_id="weber_dup", work_id="w_dup", domain="CDR")
        self.assertAlmostEqual(pm_dup.text_words_f1, 1.0)
        self.assertAlmostEqual(pm_dup.text_tempo_f1, 1.0)
        self.assertAlmostEqual(pm_dup.s_expr_text, 1.0)
        self.assertAlmostEqual(pm_dup.wfpp, 0.0)

    def test_per_staff_local_expressions_remain_part_specific(self) -> None:
        """Per-staff playing instructions (pizz., arco, legato) must match only on their target part/staff."""
        part_list = (
            '<part-list>'
            '<score-part id="P1"><part-name>Violin</part-name></score-part>'
            '<score-part id="P2"><part-name>Cello</part-name></score-part>'
            '</part-list>'
        )
        note_e4 = (
            "<note><pitch><step>E</step><octave>4</octave></pitch>"
            "<duration>4</duration><type>whole</type></note>"
        )
        gt_xml = (
            '<?xml version="1.0" encoding="UTF-8"?><score-partwise version="4.0">'
            f"{part_list}"
            f'<part id="P1"><measure number="1">{_ATTRS_4_4}'
            '<direction><direction-type><words>arco</words></direction-type></direction>'
            f"{_NOTE_C4_WHOLE}</measure></part>"
            f'<part id="P2"><measure number="1">{_ATTRS_4_4}'
            '<direction><direction-type><words>pizz.</words></direction-type></direction>'
            '<direction><direction-type><words>legato</words></direction-type></direction>'
            f"{note_e4}</measure></part>"
            "</score-partwise>"
        )
        # Exact part assignment -> 1.0
        pm_ok = score_musicxml_pair(gt_xml, gt_xml, page_id="local_ok", work_id="w_loc", domain="CDR")
        self.assertAlmostEqual(pm_ok.text_words_f1, 1.0)

        # Swapped part assignment (arco on Cello, pizz./legato on Violin) -> 0.0
        pred_swapped_xml = (
            '<?xml version="1.0" encoding="UTF-8"?><score-partwise version="4.0">'
            f"{part_list}"
            f'<part id="P1"><measure number="1">{_ATTRS_4_4}'
            '<direction><direction-type><words>pizz.</words></direction-type></direction>'
            '<direction><direction-type><words>legato</words></direction-type></direction>'
            f"{_NOTE_C4_WHOLE}</measure></part>"
            f'<part id="P2"><measure number="1">{_ATTRS_4_4}'
            '<direction><direction-type><words>arco</words></direction-type></direction>'
            f"{note_e4}</measure></part>"
            "</score-partwise>"
        )
        pm_swap = score_musicxml_pair(pred_swapped_xml, gt_xml, page_id="local_swap", work_id="w_loc", domain="CDR")
        self.assertAlmostEqual(pm_swap.text_words_f1, 0.0)

    def test_junk_words_filtered_symmetrically_preserving_musical_text(self) -> None:
        """Bare bar numbers, warning/editor emojis, TODO/FIXME, and editor placeholders
        are filtered cleanly in both GT and Pred, while valid musical text is preserved."""
        # GT with tons-of-funk style bar numbers (347 at m1, 348 at m4), matching bar number 12 at m12,
        # warning/editor emojis, TODO/FIXME, MuseScore placeholders, plus one real word "12x Funk" & beat count "1".."4"
        gt_junk_xml = _wrap_score(
            f'<measure number="1">{_ATTRS_4_4}'
            '<direction><direction-type><words>347</words></direction-type></direction>'
            '<direction><direction-type><words>\u26a0</words></direction-type></direction>'
            '<direction><direction-type><words>\U0001f6a8</words></direction-type></direction>'
            '<direction><direction-type><words>TODO: fix beaming</words></direction-type></direction>'
            '<direction><direction-type><words>FIXME</words></direction-type></direction>'
            '<direction><direction-type><words>Staff Text</words></direction-type></direction>'
            '<direction><direction-type><words>Page 2</words></direction-type></direction>'
            '<direction><direction-type><words>12x Funk</words></direction-type></direction>'
            f"{_NOTE_C4_WHOLE}</measure>"
            '<measure number="12">'
            '<direction><direction-type><words>12</words></direction-type></direction>'
            '<direction><direction-type><words>1</words></direction-type></direction>'
            '<direction><direction-type><words>348</words></direction-type><offset>1</offset></direction>'
            '<direction><direction-type><words>2</words></direction-type><offset>1</offset></direction>'
            f"{_NOTE_C4_WHOLE}</measure>"
        )
        parsed_gt = parse_musicxml(gt_junk_xml)
        m1_vals = [d.value for d in parsed_gt.measures[0].directions]
        m12_vals = [d.value for d in parsed_gt.measures[1].directions]
        self.assertEqual(m1_vals, ["12x Funk"])
        # Beat-count digits "1", "2" are preserved, while matching bar number "12" (at onset 0) and "348" are filtered
        self.assertEqual(m12_vals, ["1", "2"])

        # Clean prediction omitting all junk and emitting only "12x Funk" + "1", "2" scores 1.0!
        pred_clean_xml = _wrap_score(
            f'<measure number="1">{_ATTRS_4_4}'
            '<direction><direction-type><words>12x Funk</words></direction-type></direction>'
            f"{_NOTE_C4_WHOLE}</measure>"
            '<measure number="12">'
            '<direction><direction-type><words>1</words></direction-type></direction>'
            '<direction><direction-type><words>2</words></direction-type><offset>1</offset></direction>'
            f"{_NOTE_C4_WHOLE}</measure>"
        )
        pm = score_musicxml_pair(pred_clean_xml, gt_junk_xml, page_id="junk_clean", work_id="w_junk", domain="CDR")
        self.assertAlmostEqual(pm.text_words_f1, 1.0)
        self.assertAlmostEqual(pm.s_expr_text, 1.0)
        self.assertAlmostEqual(pm.wfpp, 0.0)

        # GT containing ONLY junk (<words>⚠</words> and <words>347</words>) yields text_words_f1=None and n_gt_text=0
        gt_only_junk_xml = _wrap_score(
            f'<measure number="347">{_ATTRS_4_4}'
            '<direction><direction-type><words>347</words></direction-type></direction>'
            '<direction><direction-type><words>\u26a0</words></direction-type></direction>'
            f"{_NOTE_C4_WHOLE}</measure>"
        )
        pred_no_words_xml = _wrap_score(f'<measure number="347">{_ATTRS_4_4}{_NOTE_C4_WHOLE}</measure>')
        pm_only_junk = score_musicxml_pair(
            pred_no_words_xml, gt_only_junk_xml, page_id="only_junk", work_id="w_junk", domain="CDR"
        )
        self.assertIsNone(pm_only_junk.text_words_f1)
        self.assertEqual(pm_only_junk.n_gt_text, 0)
        self.assertAlmostEqual(pm_only_junk.s_expr_text, 1.0)

    def test_hyphen_stray_whitespace_normalization_preserves_spaced_dash(self) -> None:
        """Normalize stray spaces adjacent to hyphens without collapsing spaced en-dashes."""
        self.assertEqual(_clean_music_text("krö -"), "krö-")
        self.assertEqual(_clean_music_text("schild -"), "schild-")
        self.assertEqual(_clean_music_text("e -"), "e-")
        self.assertEqual(_clean_music_text("le -"), "le-")
        self.assertEqual(_clean_music_text("- le"), "-le")
        self.assertEqual(_clean_music_text("- a -"), "-a-")
        self.assertEqual(_clean_music_text("krö -nen"), "krö-nen")
        self.assertEqual(_clean_music_text("krö- nen"), "krö-nen")
        self.assertEqual(_clean_music_text("a - b"), "a - b")
        self.assertEqual(_clean_music_text("a - b -"), "a - b-")
        self.assertEqual(_norm_text_for_cer("Krö \u2013", is_words=True), "krö-")
        self.assertEqual(_norm_text_for_cer("a \u2014 b", is_words=True), "a - b")

        # End-to-end <words> matching: GT with trailing space before hyphen (or split <words>) vs Pred without space
        gt_words_xml = _wrap_score(
            f'<measure number="1">{_ATTRS_4_4}'
            '<direction><direction-type><words>krö -</words></direction-type></direction>'
            '<direction><direction-type><words>schild</words><words>-</words></direction-type><offset>1</offset></direction>'
            '<direction><direction-type><words>e -</words></direction-type><offset>2</offset></direction>'
            '<direction><direction-type><words>a - b</words></direction-type><offset>3</offset></direction>'
            f"{_NOTE_C4_WHOLE}</measure>"
        )
        pred_words_xml = _wrap_score(
            f'<measure number="1">{_ATTRS_4_4}'
            '<direction><direction-type><words>krö-</words></direction-type></direction>'
            '<direction><direction-type><words>schild-</words></direction-type><offset>1</offset></direction>'
            '<direction><direction-type><words>e-</words></direction-type><offset>2</offset></direction>'
            '<direction><direction-type><words>a - b</words></direction-type><offset>3</offset></direction>'
            f"{_NOTE_C4_WHOLE}</measure>"
        )
        pm_words = score_musicxml_pair(
            pred_words_xml, gt_words_xml, page_id="hyphen_words", work_id="w_hyph", domain="CDR"
        )
        self.assertAlmostEqual(pm_words.text_words_f1, 1.0)
        self.assertAlmostEqual(pm_words.s_expr_text, 1.0)
        self.assertAlmostEqual(pm_words.wfpp, 0.0)

        # End-to-end <lyric> matching: stray space before/after hyphen in lyrics
        gt_lyric_xml = _wrap_score(
            f'<measure number="1">{_ATTRS_4_4}'
            "<note><pitch><step>C</step><octave>4</octave></pitch><duration>1</duration><type>quarter</type>"
            '<lyric number="1"><syllabic>end</syllabic><text>le -</text></lyric></note>'
            "<note><pitch><step>D</step><octave>4</octave></pitch><duration>1</duration><type>quarter</type>"
            '<lyric number="1"><syllabic>single</syllabic><text>krö -nen</text></lyric></note>'
            "<note><pitch><step>E</step><octave>4</octave></pitch><duration>1</duration><type>quarter</type>"
            '<lyric number="1"><syllabic>single</syllabic><text>e- le</text></lyric></note>'
            "<note><pitch><step>F</step><octave>4</octave></pitch><duration>1</duration><type>quarter</type>"
            '<lyric number="1"><syllabic>single</syllabic><text>a - b</text></lyric></note>'
            "</measure>"
        )
        pred_lyric_xml = _wrap_score(
            f'<measure number="1">{_ATTRS_4_4}'
            "<note><pitch><step>C</step><octave>4</octave></pitch><duration>1</duration><type>quarter</type>"
            '<lyric number="1"><syllabic>end</syllabic><text>le-</text></lyric></note>'
            "<note><pitch><step>D</step><octave>4</octave></pitch><duration>1</duration><type>quarter</type>"
            '<lyric number="1"><text>krö-nen</text></lyric></note>'
            "<note><pitch><step>E</step><octave>4</octave></pitch><duration>1</duration><type>quarter</type>"
            '<lyric number="1"><text>e-le</text></lyric></note>'
            "<note><pitch><step>F</step><octave>4</octave></pitch><duration>1</duration><type>quarter</type>"
            '<lyric number="1"><text>a - b</text></lyric></note>'
            "</measure>"
        )
        pm_lyric = score_musicxml_pair(
            pred_lyric_xml, gt_lyric_xml, page_id="hyphen_lyric", work_id="w_hyph", domain="CDR"
        )
        self.assertAlmostEqual(pm_lyric.text_lyric_f1, 1.0)
        self.assertAlmostEqual(pm_lyric.s_expr_text, 1.0)
        self.assertAlmostEqual(pm_lyric.wfpp, 0.0)


if __name__ == "__main__":
    unittest.main()

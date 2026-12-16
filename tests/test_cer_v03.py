"""Unit tests for NorthStar v0.3 CER parsers, sub-metrics, and split-measure fixes.

Covers VARIANCE.md v3 parity constructs while asserting 100% backward
compatibility with frozen NorthStar v0.2 headline metrics.
"""

from __future__ import annotations

import unittest
from fractions import Fraction

from omr_northstar.cer import (
    CERTranspose,
    _extract_sounding_events,
    align_and_score_cer,
    parse_musicxml,
    score_musicxml_pair,
)
from omr_northstar.scoring import compute_page_quality


def _wrap_score(
    parts_xml: str,
    part_list_xml: str = "",
) -> str:
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<score-partwise version="4.0">\n'
        f"{part_list_xml}\n"
        f"{parts_xml}\n"
        "</score-partwise>\n"
    )


def _note(
    step: str,
    octave: int,
    dur: int,
    *,
    alter: int = 0,
    voice: str = "1",
    staff: int = 1,
    chord: bool = False,
    notehead: str | None = None,
    notehead_attrs: str = "",
    tremolo: tuple[str, int | None] | None = None,
) -> str:
    parts = ["<note>"]
    if chord:
        parts.append("<chord/>")
    alt = f"<alter>{alter}</alter>" if alter != 0 else ""
    parts.append(f"<pitch><step>{step}</step>{alt}<octave>{octave}</octave></pitch>")
    parts.append(f"<duration>{dur}</duration>")
    parts.append(f"<voice>{voice}</voice>")
    parts.append(f"<staff>{staff}</staff>")
    if notehead is not None:
        attr_str = f" {notehead_attrs}" if notehead_attrs else ""
        parts.append(f"<notehead{attr_str}>{notehead}</notehead>")
    if tremolo is not None:
        t_type, t_marks = tremolo
        if t_marks is None:
            parts.append(f'<notations><ornaments><tremolo type="{t_type}"/></ornaments></notations>')
        else:
            parts.append(
                f'<notations><ornaments><tremolo type="{t_type}">{t_marks}</tremolo></ornaments></notations>'
            )
    parts.append("</note>")
    return "".join(parts)


class TestCERV03ParsersAndMetrics(unittest.TestCase):
    """Verify v0.3 parsers and sub-metrics with v0.2 backward compatibility."""

    def test_figured_bass_parsing_and_scoring(self) -> None:
        fb_xml = (
            '<figured-bass parentheses="yes">'
            "<figure><prefix>sharp</prefix><figure-number>6</figure-number><extend type=\"start\"/></figure>"
            "<figure><figure-number>4</figure-number><suffix>slash</suffix></figure>"
            "<duration>2</duration>"
            "<staff>2</staff>"
            "</figured-bass>"
        )
        m1 = (
            '<measure number="1">'
            "<attributes><divisions>1</divisions><staves>2</staves>"
            "<time><beats>4</beats><beat-type>4</beat-type></time>"
            '<clef number="1"><sign>G</sign><line>2</line></clef>'
            '<clef number="2"><sign>F</sign><line>4</line></clef></attributes>'
            + _note("C", 5, 4, voice="1", staff=1)
            + "<backup><duration>4</duration></backup>"
            + fb_xml
            + _note("C", 3, 2, voice="2", staff=2)
            + _note("G", 2, 2, voice="2", staff=2)
            + "</measure>"
        )
        score = parse_musicxml(_wrap_score(f'<part id="P1">{m1}</part>'))
        self.assertEqual(score.parts, ("P1_s1", "P1_s2"))
        # Staff 1 has no figured bass; staff 2 has the parsed figure at onset 0
        self.assertEqual(score.measures[0].figured_bass, ())
        self.assertEqual(len(score.measures[1].figured_bass), 1)
        fb = score.measures[1].figured_bass[0]
        self.assertEqual(fb.staff, 1)
        self.assertEqual(fb.onset, Fraction(0))
        self.assertEqual(fb.duration, Fraction(1, 2))
        self.assertTrue(fb.parentheses)
        self.assertEqual(fb.figures, ("sharp:6:ext-start", "4:slash"))
        # <figured-bass> must NOT advance the note cursor
        self.assertEqual(score.measures[1].notes[0].onset, Fraction(0))
        self.assertEqual(score.measures[1].notes[1].onset, Fraction(1, 2))

        res_exact = align_and_score_cer(score, score)
        self.assertAlmostEqual(res_exact.f1_figured_bass, 1.0)

        # Missing figured bass in prediction drops f1_figured_bass to 0.0 without touching v0.2 axes
        m1_no_fb = m1.replace(fb_xml, "")
        pred_no_fb = parse_musicxml(_wrap_score(f'<part id="P1">{m1_no_fb}</part>'))
        res_miss = align_and_score_cer(pred_no_fb, score)
        self.assertAlmostEqual(res_miss.f1_figured_bass, 0.0)
        self.assertAlmostEqual(res_miss.s_note, 1.0)
        self.assertAlmostEqual(res_miss.s_struct, 1.0)
        self.assertAlmostEqual(res_miss.s_expr, 1.0)
        self.assertAlmostEqual(res_miss.s_play, 1.0)
        self.assertAlmostEqual(res_miss.transcribe_cost, res_exact.transcribe_cost)

    def test_pedal_parsing_bucket_a_and_scoring(self) -> None:
        m_sign = (
            '<measure number="1">'
            "<attributes><divisions>1</divisions><time><beats>4</beats><beat-type>4</beat-type></time></attributes>"
            '<direction><direction-type><pedal type="start" sign="yes" line="no"/></direction-type><staff>1</staff></direction>'
            + _note("C", 4, 2)
            + '<direction><direction-type><pedal type="change" sign="yes"/></direction-type><staff>1</staff></direction>'
            + _note("G", 4, 2)
            + '<direction><direction-type><pedal type="stop" sign="yes"/></direction-type><staff>1</staff></direction>'
            + "</measure>"
        )
        m_line = (
            m_sign.replace('sign="yes" line="no"', 'sign="no" line="yes"')
            .replace('sign="yes"', 'line="yes"')
        )
        s_sign = parse_musicxml(_wrap_score(f'<part id="P1">{m_sign}</part>'))
        s_line = parse_musicxml(_wrap_score(f'<part id="P1">{m_line}</part>'))

        self.assertEqual([p.pedal_type for p in s_sign.measures[0].pedals], ["start", "change", "stop"])
        self.assertEqual([p.onset for p in s_sign.measures[0].pedals], [Fraction(0), Fraction(1, 2), Fraction(1)])
        # <pedal> must not inflate legacy m.directions (preserves v0.2 transcribe_cost)
        self.assertEqual(s_sign.measures[0].directions, ())

        # Bucket-A parity: text Ped. (sign) vs bracket (line) at identical onsets -> 1.0
        res_equiv = align_and_score_cer(s_line, s_sign)
        self.assertAlmostEqual(res_equiv.f1_pedal, 1.0)

        # Missing pedal -> 0.0
        m_none = (
            '<measure number="1">'
            "<attributes><divisions>1</divisions><time><beats>4</beats><beat-type>4</beat-type></time></attributes>"
            + _note("C", 4, 2)
            + _note("G", 4, 2)
            + "</measure>"
        )
        s_none = parse_musicxml(_wrap_score(f'<part id="P1">{m_none}</part>'))
        res_miss = align_and_score_cer(s_none, s_sign)
        self.assertAlmostEqual(res_miss.f1_pedal, 0.0)
        self.assertAlmostEqual(res_miss.s_expr, 1.0)

    def test_measure_repeat_and_slash_parsing_and_scoring(self) -> None:
        m1 = (
            '<measure number="1">'
            "<attributes><divisions>1</divisions><time><beats>4</beats><beat-type>4</beat-type></time>"
            '<measure-style><measure-repeat type="start" slashes="1">1</measure-repeat></measure-style>'
            "</attributes>"
            + _note("C", 4, 4)
            + "</measure>"
        )
        m2 = (
            '<measure number="2">'
            "<attributes>"
            '<measure-style><measure-repeat type="stop"/></measure-style>'
            '<measure-style><slash type="start" use-stems="yes"><slash-type>quarter</slash-type><slash-dot/></slash></measure-style>'
            "</attributes>"
            + _note("D", 4, 4)
            + "</measure>"
        )
        m3 = (
            '<measure number="3">'
            "<attributes>"
            '<measure-style><slash type="stop"/></measure-style>'
            "</attributes>"
            + _note("E", 4, 4)
            + "</measure>"
        )
        gt = parse_musicxml(_wrap_score(f'<part id="P1">{m1}{m2}{m3}</part>'))
        self.assertEqual(gt.measures[0].measure_repeats[0].repeat_type, "start")
        self.assertEqual(gt.measures[0].measure_repeats[0].num_measures, 1)
        self.assertEqual(gt.measures[1].measure_repeats[0].repeat_type, "stop")
        self.assertEqual(gt.measures[1].slashes[0].slash_type, "start")
        self.assertTrue(gt.measures[1].slashes[0].use_stems)
        self.assertEqual(gt.measures[1].slashes[0].beat_type, "quarter")
        self.assertEqual(gt.measures[1].slashes[0].dots, 1)
        self.assertEqual(gt.measures[2].slashes[0].slash_type, "stop")

        res_ok = align_and_score_cer(gt, gt)
        self.assertAlmostEqual(res_ok.f1_measure_repeat, 1.0)
        self.assertAlmostEqual(res_ok.f1_slash, 1.0)

        # Wrong measure-repeat span (2-bar instead of 1-bar) & wrong use-stems="no"
        pred = parse_musicxml(
            _wrap_score(
                '<part id="P1">'
                + m1.replace(">1</measure-repeat>", ">2</measure-repeat>")
                + m2.replace('use-stems="yes"', 'use-stems="no"')
                + m3
                + "</part>"
            )
        )
        res_diff = align_and_score_cer(pred, gt)
        # m1 start mismatches, m2 stop matches -> 1/2 = 0.5
        self.assertAlmostEqual(res_diff.f1_measure_repeat, 0.5)
        # m2 start mismatches (use_stems), m3 stop matches -> 1/2 = 0.5
        self.assertAlmostEqual(res_diff.f1_slash, 0.5)

    def test_tremolo_and_notehead_parsing_and_scoring(self) -> None:
        m_gt = (
            '<measure number="1">'
            "<attributes><divisions>1</divisions><time><beats>4</beats><beat-type>4</beat-type></time></attributes>"
            + _note("G", 5, 2, notehead="x", tremolo=("single", 3))
            + _note("C", 5, 2, chord=True, notehead="normal", notehead_attrs='color="#000000"')
            + _note("E", 4, 2, notehead="slash", tremolo=("unmeasured", None))
            + "</measure>"
        )
        gt = parse_musicxml(_wrap_score(f'<part id="P1">{m_gt}</part>'))
        n0, n1, n2 = gt.measures[0].notes
        self.assertEqual(n0.notehead, "x")
        self.assertEqual(n0.tremolo, ("single", 3))
        # "normal" notehead is canonicalized to None for Bucket-A parity
        self.assertIsNone(n1.notehead)
        self.assertEqual(n2.notehead, "slash")
        self.assertEqual(n2.tremolo, ("unmeasured", 0))
        # v0.2 articulations still records "tremolo"
        self.assertIn("tremolo", n0.articulations)

        # Pred omits explicit <notehead>normal</notehead> -> still 1.0
        m_equiv = (
            '<measure number="1">'
            "<attributes><divisions>1</divisions><time><beats>4</beats><beat-type>4</beat-type></time></attributes>"
            + _note("G", 5, 2, notehead="x", tremolo=("single", 3))
            + _note("C", 5, 2, chord=True)
            + _note("E", 4, 2, notehead="slash", tremolo=("unmeasured", None))
            + "</measure>"
        )
        res_equiv = align_and_score_cer(parse_musicxml(_wrap_score(f'<part id="P1">{m_equiv}</part>')), gt)
        self.assertAlmostEqual(res_equiv.f1_notehead, 1.0)
        self.assertAlmostEqual(res_equiv.f1_tremolo, 1.0)

        # Wrong tremolo stroke count (2 vs 3) and wrong notehead ("diamond" vs "x")
        m_wrong = (
            '<measure number="1">'
            "<attributes><divisions>1</divisions><time><beats>4</beats><beat-type>4</beat-type></time></attributes>"
            + _note("G", 5, 2, notehead="diamond", tremolo=("single", 2))
            + _note("C", 5, 2, chord=True)
            + _note("E", 4, 2, notehead="slash", tremolo=("unmeasured", None))
            + "</measure>"
        )
        res_wrong = align_and_score_cer(parse_musicxml(_wrap_score(f'<part id="P1">{m_wrong}</part>')), gt)
        self.assertAlmostEqual(res_wrong.f1_notehead, 0.5)
        self.assertAlmostEqual(res_wrong.f1_tremolo, 0.5)
        # v0.2 s_expr still sees "tremolo" in articulations (unchanged)
        self.assertAlmostEqual(res_wrong.s_expr, 1.0)

    def test_structural_transpose_diatonic_chromatic_octave_and_doubling(self) -> None:
        # Bb Clarinet (-1, -2, 0) doubling to Bari Sax (-5, -9, -1) in measure 2
        m1 = (
            '<measure number="1">'
            "<attributes><divisions>1</divisions><time><beats>4</beats><beat-type>4</beat-type></time>"
            "<transpose><diatonic>-1</diatonic><chromatic>-2</chromatic></transpose>"
            "</attributes>"
            + _note("D", 4, 4)
            + "</measure>"
        )
        m2 = (
            '<measure number="2">'
            "<attributes>"
            "<transpose><diatonic>-5</diatonic><chromatic>-9</chromatic><octave-change>-1</octave-change></transpose>"
            "</attributes>"
            + _note("A", 4, 4)
            + "</measure>"
        )
        gt = parse_musicxml(_wrap_score(f'<part id="P1">{m1}{m2}</part>'))
        self.assertEqual(gt.measures[0].transposes[1], CERTranspose(-1, -2, 0))
        self.assertEqual(gt.measures[1].transposes[1], CERTranspose(-5, -9, -1))
        self.assertEqual(len(gt.measures[1].transpose_changes), 1)
        # MIDI pitch shift still works for S_play: D4 (62) - 2 = 60 (C4); A4 (69) - 21 = 48 (C3)
        self.assertEqual(gt.measures[0].notes[0].midi, 60)
        self.assertEqual(gt.measures[1].notes[0].midi, 48)

        res_exact = align_and_score_cer(gt, gt)
        self.assertAlmostEqual(res_exact.f1_transpose, 1.0)
        self.assertAlmostEqual(res_exact.s_play, 1.0)

        # Pred omits <diatonic> in m1 (chromatic=-2 matches MIDI/s_play, but structural <transpose> fails!)
        m1_no_diat = m1.replace("<diatonic>-1</diatonic>", "")
        pred_no_diat = parse_musicxml(_wrap_score(f'<part id="P1">{m1_no_diat}{m2}</part>'))
        res_diat = align_and_score_cer(pred_no_diat, gt)
        self.assertAlmostEqual(res_diat.s_play, 1.0)
        self.assertAlmostEqual(res_diat.f1_transpose, 0.5)

        # Concert-pitch pred against transposed GT -> f1_transpose == 0.0
        m1_c = m1.replace("<transpose><diatonic>-1</diatonic><chromatic>-2</chromatic></transpose>", "")
        m2_c = m2.replace(
            "<transpose><diatonic>-5</diatonic><chromatic>-9</chromatic><octave-change>-1</octave-change></transpose>",
            "",
        )
        pred_concert = parse_musicxml(_wrap_score(f'<part id="P1">{m1_c}{m2_c}</part>'))
        res_concert = align_and_score_cer(pred_concert, gt)
        self.assertAlmostEqual(res_concert.f1_transpose, 0.0)

    def test_part_name_and_instrument_name_fidelity(self) -> None:
        pl_gt = (
            "<part-list>"
            '<score-part id="P1">'
            "<part-name>Clarinet in Bb</part-name>"
            "<part-abbreviation>Cl. in Bb</part-abbreviation>"
            '<score-instrument id="P1-I1"><instrument-name>Clarinet in B-flat</instrument-name>'
            "<instrument-sound>wind.reed.clarinet.bflat</instrument-sound></score-instrument>"
            '<score-instrument id="P1-I2"><instrument-name>Bass Clarinet</instrument-name></score-instrument>'
            "</score-part>"
            "</part-list>"
        )
        # Case + whitespace variant should match 1.0
        pl_pred_ok = (
            "<part-list>"
            '<score-part id="P1">'
            "<part-name>  CLARINET   IN Bb </part-name>"
            '<score-instrument id="P1-I1"><instrument-name>clarinet in b-flat</instrument-name></score-instrument>'
            '<score-instrument id="P1-I2"><instrument-name>BASS CLARINET</instrument-name></score-instrument>'
            "</score-part>"
            "</part-list>"
        )
        pl_pred_wrong = (
            "<part-list>"
            '<score-part id="P1">'
            "<part-name>Flute</part-name>"
            '<score-instrument id="P1-I1"><instrument-name>Flute</instrument-name></score-instrument>'
            "</score-part>"
            "</part-list>"
        )
        body = (
            '<part id="P1"><measure number="1">'
            "<attributes><divisions>1</divisions><time><beats>4</beats><beat-type>4</beat-type></time></attributes>"
            + _note("C", 4, 4)
            + "</measure></part>"
        )
        s_gt = parse_musicxml(_wrap_score(body, pl_gt))
        s_ok = parse_musicxml(_wrap_score(body, pl_pred_ok))
        s_wrong = parse_musicxml(_wrap_score(body, pl_pred_wrong))

        self.assertEqual(s_gt.part_info["P1"].part_name, "Clarinet in Bb")
        self.assertEqual(s_gt.part_info["P1"].instrument_names, ("Clarinet in B-flat", "Bass Clarinet"))
        self.assertEqual(s_gt.part_info["P1"].instrument_sounds, ("wind.reed.clarinet.bflat",))

        res_ok = align_and_score_cer(s_ok, s_gt)
        self.assertAlmostEqual(res_ok.f1_part_name, 1.0)
        self.assertAlmostEqual(res_ok.f1_instrument_name, 1.0)

        res_wrong = align_and_score_cer(s_wrong, s_gt)
        self.assertAlmostEqual(res_wrong.f1_part_name, 0.0)
        self.assertAlmostEqual(res_wrong.f1_instrument_name, 0.0)
        # v0.2 headline axes are untouched by part-name mismatch
        self.assertAlmostEqual(res_wrong.s_note, 1.0)
        self.assertAlmostEqual(res_wrong.s_struct, 1.0)
        self.assertAlmostEqual(res_wrong.s_expr, 1.0)
        self.assertAlmostEqual(res_wrong.s_play, 1.0)

    def test_mid_measure_split_aloha_oe_regression_and_anti_gaming(self) -> None:
        """Mid-measure split (4 + 4X1 even with implicit='no') must score Q=100.0 on oracle."""
        split_xml = _wrap_score(
            '<part id="P1">'
            '<measure number="1"><attributes><divisions>1</divisions>'
            "<time><beats>4</beats><beat-type>4</beat-type></time></attributes>"
            + _note("C", 4, 4)
            + "</measure>"
            # Split measure: 3/4 + 1/4 = 4/4, with implicit="no" on both (matches aloha-oe P6)
            '<measure implicit="no" number="4">'
            + _note("D", 4, 3)
            + '<barline location="right"><bar-style>light-light</bar-style></barline>'
            + "</measure>"
            '<measure implicit="no" number="4X1">'
            + _note("E", 4, 1)
            + "</measure>"
            '<measure number="5">'
            + _note("F", 4, 4)
            + "</measure>"
            "</part>"
        )
        score = parse_musicxml(split_xml)
        self.assertFalse(score.measures[0].is_implicit)
        self.assertTrue(score.measures[1].is_implicit)  # measure 4 (split prefix)
        self.assertTrue(score.measures[2].is_implicit)  # measure 4X1 (split continuation)
        self.assertFalse(score.measures[3].is_implicit)

        pm = score_musicxml_pair(
            split_xml, split_xml, page_id="cdr-split", work_id="split", domain="CDR", tier="T1"
        )
        q = compute_page_quality(pm)
        self.assertAlmostEqual(pm.s_struct, 1.0)
        self.assertAlmostEqual(pm.bsvr, 1.0)
        self.assertAlmostEqual(q.q_score, 100.0)

        # Verify sounding onset of measure 5 is exact beat 2 (1 + 3/4 + 1/4 = 2 whole notes)
        events = _extract_sounding_events(score)
        self.assertIn((65, Fraction(2, 1), Fraction(1, 1)), events)  # F4 at onset 2

        # Anti-gaming: if GT has a full non-split 4/4 measure, pred cannot dodge BSVR via 4 + 4X1
        full_gt_xml = _wrap_score(
            '<part id="P1">'
            '<measure number="1"><attributes><divisions>1</divisions>'
            "<time><beats>4</beats><beat-type>4</beat-type></time></attributes>"
            + _note("C", 4, 4)
            + "</measure>"
            '<measure number="4">'
            + _note("D", 4, 4)
            + "</measure>"
            '<measure number="5">'
            + _note("F", 4, 4)
            + "</measure>"
            "</part>"
        )
        res_game = align_and_score_cer(score, parse_musicxml(full_gt_xml))
        self.assertLess(res_game.bsvr, 1.0)

    def test_preparsed_gt_and_fast_sounding_counts_bit_exact_parity(self) -> None:
        from omr_northstar.cer import _extract_sounding_event_counts

        gt_xml = _wrap_score(
            '<part id="P1">'
            '<measure number="1"><attributes><divisions>2</divisions><staves>2</staves>'
            "<time><beats>4</beats><beat-type>4</beat-type></time>"
            '<clef number="1"><sign>G</sign><line>2</line></clef>'
            '<clef number="2"><sign>F</sign><line>4</line></clef></attributes>'
            + _note("C", 5, 4, voice="1", staff=1)
            + _note("E", 5, 4, voice="1", staff=1, tremolo=("single", 2))
            + "<backup><duration>8</duration></backup>"
            + _note("C", 3, 8, voice="2", staff=2, notehead="diamond")
            + "</measure>"
            '<measure number="2">'
            + _note("G", 4, 8, voice="1", staff=1)
            + "<backup><duration>8</duration></backup>"
            + _note("G", 2, 8, voice="2", staff=2)
            + "</measure></part>"
        )
        raw_gt = parse_musicxml(gt_xml)

        # Parseable prediction parity
        pm_raw = score_musicxml_pair(
            gt_xml, gt_xml, page_id="p1", work_id="w1", domain="CDR", tier="T2"
        )
        pm_pre = score_musicxml_pair(
            gt_xml, gt_xml, page_id="p1", work_id="w1", domain="CDR", tier="T2", gt_score=raw_gt
        )
        self.assertEqual(pm_raw, pm_pre)

        # Unparseable prediction parity
        pm_bad_raw = score_musicxml_pair(
            "<not-valid-xml", gt_xml, page_id="p2", work_id="w1", domain="CDR", tier="T2"
        )
        pm_bad_pre = score_musicxml_pair(
            "<not-valid-xml", gt_xml, page_id="p2", work_id="w1", domain="CDR", tier="T2", gt_score=raw_gt
        )
        self.assertEqual(pm_bad_raw, pm_bad_pre)

        # Fast sounding event count dict matches _extract_sounding_events Counter exactly
        ev_counter = _extract_sounding_events(raw_gt)
        ev_fast, ev_tot = _extract_sounding_event_counts(raw_gt)
        self.assertEqual(ev_tot, sum(ev_counter.values()))
        reconstructed = {
            (m, on.numerator, on.denominator, d.numerator, d.denominator): c
            for (m, on, d), c in ev_counter.items()
        }
        self.assertEqual(ev_fast, reconstructed)


if __name__ == "__main__":
    unittest.main()

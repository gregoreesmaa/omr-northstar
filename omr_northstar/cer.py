"""Deterministic MusicXML -> Canonical Evaluation Representation (CER) & 2-Stage Aligner.

Zero external dependencies (Python 3.10+ standard library only).
Implements the CER data model and two-stage hierarchical alignment specified in
docs/04-metrics-and-human-utility.md:
  1. Part-level Hungarian bijection + Measure-level Needleman-Wunsch DP
     (sim = 0.7 * Dice + 0.3 * barline_match when Dice > 0, gap = 0.25).
  2. Optimal voice-ID bijection (exact linear sum assignment via Hungarian algorithm)
     + exact bipartite/multiset matching across L1a (Sounding), L1b (Rhythmic),
     and L1c (Strict Engraving) tiers.
"""

from __future__ import annotations

import io
import math
import re
import unicodedata
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter, defaultdict
from dataclasses import dataclass, field, replace
from fractions import Fraction
from pathlib import Path
from typing import Any, Hashable, Mapping, Sequence

from .scoring import ERROR_BUCKET_KEYS, PageMetrics, compute_effective_measure_cost

_SPLIT_MEASURE_NUM_RE = re.compile(r"^\d+X\d*$", re.IGNORECASE)

STEP_TO_SEMITONE: dict[str, int] = {
    "C": 0,
    "D": 2,
    "E": 4,
    "F": 5,
    "G": 7,
    "A": 9,
    "B": 11,
}

_TYPE_TO_WHOLE: dict[str, Fraction] = {
    "maxima": Fraction(8, 1),
    "long": Fraction(4, 1),
    "breve": Fraction(2, 1),
    "whole": Fraction(1, 1),
    "half": Fraction(1, 2),
    "quarter": Fraction(1, 4),
    "eighth": Fraction(1, 8),
    "16th": Fraction(1, 16),
    "32nd": Fraction(1, 32),
    "64th": Fraction(1, 64),
    "128th": Fraction(1, 128),
    "256th": Fraction(1, 256),
    "512th": Fraction(1, 512),
    "1024th": Fraction(1, 1024),
}

BAR_STYLE_MAP: dict[str, str] = {
    "regular": "regular",
    "light-light": "double",
    "light-heavy": "final",
    "heavy-light": "regular",
    "heavy-heavy": "double",
    "dashed": "dashed",
    "dotted": "dashed",
    "none": "regular",
}

# Standard musical rational denominators (whole-note units) up to 192:
# binary subdivisions (1..128), triplets/sextuplets/nontuplets (3..192),
# quintuplets (5..160), septuplets (7..112), and compound tuplets (15..120).
_MUSICAL_DENOMINATORS: tuple[int, ...] = (
    1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 14, 15, 16, 18, 20, 24,
    28, 30, 32, 36, 40, 48, 56, 60, 64, 72, 80, 96, 112, 120, 128, 144, 160, 192,
)
_SNAP_MAX_DENOM: int = 192
_SNAP_TIGHT_TOL: Fraction = Fraction(1, 10000)
_SNAP_TOL: Fraction = Fraction(1, 1000)
_FRAC_ZERO: Fraction = Fraction(0)
_INT_FRACTIONS: dict[str, Fraction] = {str(i): Fraction(i) for i in range(-16, 1025)}


def _snap_rational(val: Fraction, tol: Fraction = _SNAP_TOL) -> Fraction:
    """Snap MusicXML <divisions> rounding residuals to exact musical rationals.

    Values already on the denominator <= 192 grid (e.g. 1/3, 1/6, 1/12, 1/24,
    1/48, 1/5, 1/7, 1/32, 1/64, 1/128) are returned unchanged. Otherwise, values
    within ``tol`` (default 1e-3 whole notes) of 0 or of a simple musical
    rational with denominator <= 192 are snapped cleanly, using a tight pass
    (1e-4) first so tiny cursor residuals (e.g. 1/40320) preserve exact fine
    subdivisions.
    """
    if val.denominator <= _SNAP_MAX_DENOM:
        return val
    if abs(val) <= tol:
        return _FRAC_ZERO
    tight = min(_SNAP_TIGHT_TOL, tol)
    for pass_tol in (tight, tol):
        for d in _MUSICAL_DENOMINATORS:
            cand = Fraction(round(val * d), d)
            if abs(val - cand) <= pass_tol:
                return cand
    cand = val.limit_denominator(_SNAP_MAX_DENOM)
    if abs(val - cand) <= tol:
        return cand
    return val


def _local_tag(tag: str) -> str:
    """Strip XML namespace URI if present."""
    if "}" in tag:
        return tag.rsplit("}", 1)[1]
    return tag


def _find_child(elem: ET.Element, name: str) -> ET.Element | None:
    for child in elem:
        ctag = child.tag
        if "}" in ctag:
            ctag = ctag.rsplit("}", 1)[1]
        if ctag == name:
            return child
    return None


def _iter_children(elem: ET.Element, name: str) -> list[ET.Element]:
    out: list[ET.Element] = []
    for child in elem:
        ctag = child.tag
        if "}" in ctag:
            ctag = ctag.rsplit("}", 1)[1]
        if ctag == name:
            out.append(child)
    return out


def _child_text(elem: ET.Element, name: str, default: str = "") -> str:
    for child in elem:
        ctag = child.tag
        if "}" in ctag:
            ctag = ctag.rsplit("}", 1)[1]
        if ctag == name:
            if child.text is None:
                return default
            stripped = child.text.strip()
            return stripped if stripped else default
    return default


_MAX_STAVES: int = 256


def _validate_staff_number(staff_num: int, label: str = "staff") -> int:
    """Validate that a staff count/index is within [1, _MAX_STAVES]."""
    clamped = max(1, staff_num)
    if clamped > _MAX_STAVES:
        raise ValueError(
            f"{label} value {clamped} exceeds maximum allowed ({_MAX_STAVES})."
        )
    return clamped


def _is_print_object_no(elem: ET.Element) -> bool:
    """Return True when an XML element explicitly suppresses rendering via print-object='no'."""
    return elem.attrib.get("print-object", "").strip().lower() == "no"


def _parse_harmony_pitch_part(
    elem: ET.Element | None, step_tag: str, alter_tag: str, label: str
) -> str:
    """Parse <root> or <bass> child elements into canonical '<step><alter>' string."""
    if elem is None:
        return ""
    step = _nfc(_child_text(elem, step_tag)).upper()
    if not step:
        return ""
    alt_raw = _child_text(elem, alter_tag)
    alt_str = ""
    if alt_raw:
        alt_frac = _parse_fraction(alt_raw)
        if alt_frac != 0:
            try:
                alt_str = (
                    str(int(alt_frac))
                    if alt_frac.denominator == 1
                    else str(float(alt_frac))
                )
            except ArithmeticError as exc:
                raise ValueError(
                    f"Invalid harmony {label} {alt_raw!r}: {exc}"
                ) from exc
    return f"{step}{alt_str}"


def _parse_fraction(txt: str) -> Fraction:
    """Parse an integer or decimal numeric string into an exact Fraction."""
    s = txt.strip()
    cached = _INT_FRACTIONS.get(s)
    if cached is not None:
        return cached
    try:
        return Fraction(int(s), 1)
    except ValueError:
        pass
    try:
        return Fraction(s)
    except ArithmeticError as exc:
        raise ValueError(f"Invalid numeric fraction {txt!r}: {exc}") from exc


def _parse_int(txt: str, default: int = 0) -> int:
    """Parse an integer or decimal-formatted integer string (e.g. '1.0')."""
    s = txt.strip()
    if not s:
        return default
    if len(s) <= 15:
        try:
            return int(s)
        except ValueError:
            pass
    try:
        return int(round(float(_parse_fraction(s))))
    except ArithmeticError as exc:
        raise ValueError(f"Invalid integer value {txt!r}: {exc}") from exc


def _duration_from_type(note_el: ET.Element) -> Fraction:
    """Fallback duration calculation from <type>, <dot/>, and <time-modification>."""
    type_txt = _child_text(note_el, "type").lower()
    base = _TYPE_TO_WHOLE.get(type_txt, Fraction(0))
    if base <= 0:
        return Fraction(0)
    n_dots = len(_iter_children(note_el, "dot"))
    if n_dots > 0:
        base = base * Fraction((1 << (n_dots + 1)) - 1, 1 << n_dots)
    tm_el = _find_child(note_el, "time-modification")
    if tm_el is not None:
        act_txt = _child_text(tm_el, "actual-notes")
        norm_txt = _child_text(tm_el, "normal-notes")
        if act_txt and norm_txt:
            act_v = _parse_int(act_txt, 0)
            norm_v = _parse_int(norm_txt, 0)
            if act_v > 0 and norm_v > 0:
                base = base * Fraction(norm_v, act_v)
    return base


def _base_part_id(part_id: str) -> str:
    """Strip canonical multi-staff split suffix ('_s<N>') to recover base part ID."""
    idx = part_id.rfind("_s")
    if idx > 0 and part_id[idx + 2 :].isdigit():
        return part_id[:idx]
    return part_id


_WARN_AND_PUA_RE = re.compile(
    r"[\u2600-\u2668\u2670-\u27bf\U0001f300-\U0001faff\ue000-\uf8ff\U000f0000-\U0010ffff][\ufe0e\ufe0f]?"
    r"|[\ufe0e\ufe0f]"
)
_BARE_INT_RE = re.compile(r"\d+")
_BAR_OR_PAGE_NUM_WORDS_RE = re.compile(
    r"(?:p\.?|pg\.?|page|m\.?|bar|meas\.?)\s*\d+",
    re.IGNORECASE,
)
_TODO_JUNK_WORDS_RE = re.compile(
    r"(?:todo|fixme|xxx|hack|tbd|wip)(?:[:!\-\s].*)?",
    re.IGNORECASE,
)
_EDITOR_PLACEHOLDER_WORDS_RE = re.compile(
    r"(?:staff\s+text|system\s+text|expression\s+text|tempo\s+text|rehearsal\s+mark|"
    r"enter\s+text|type\s+text|click\s+to\s+edit|placeholder|untitled(?:\s+score)?)",
    re.IGNORECASE,
)
_SYSTEM_WORDS_RE = re.compile(
    r"\b(?:"
    r"allegro|allegretto|andante|andantino|adagio|adagietto|largo|larghetto|lento|"
    r"moderato|modere|modéré|presto|prestissimo|vivace|vivo|grave|maestoso|sostenuto|"
    r"tranquillo|mosso|tempo|rubato|rit|ritard|ritardando|riten|ritenuto|"
    r"rall|rallentando|accel|accelerando|stringendo|allargando|allarg|calando|"
    r"morendo|smorzando|perdendosi|slargando|slentando|affrettando|"
    r"fine|coda|segno|da\s+capo|dal\s+segno|d\.?\s*c|d\.?\s*s|al\s+fine|al\s+coda|to\s+coda|"
    r"trio|intermezzo|prelude|prélude|recit|recitativ|arie|aria|cadenza|attacca|scherzo|"
    r"massig|mäßig|mässig|langsam|schnell|lebhaft|bewegt|ruhig|gemächlich|gemachlich|"
    r"lent|mouvt|mouvement|retenu|cédez|cedez|en\s+animant|en\s+serrant|animé|anime|"
    r"giusto|agitato|grazioso|swing|bossa|comping|marsch|march|walzer|waltz"
    r")\b",
    re.IGNORECASE,
)
_SYSTEM_WORDS_EXACT: frozenset[str] = frozenset(
    {"poco a poco", "molto", "i.", "ii.", "iii.", "iv.", "v.", "vi."}
)
_WORDS_ABBREV_DOT_RE = re.compile(
    r"\b(rit|cresc|dim|accel|pizz|stacc|leg|espr|marc|dol|rall|ten|sim)\.(?=\s|$)"
)
_CA_SPACE_RE = re.compile(r"\bca\.\s*", re.IGNORECASE)
_FB_ACC_MAP: dict[str, str] = {
    "#": "sharp",
    "♯": "sharp",
    "sharp": "sharp",
    "b": "flat",
    "♭": "flat",
    "flat": "flat",
    "♮": "natural",
    "natural": "natural",
    "/": "slash",
    "slash": "slash",
    "\\": "back-slash",
    "back-slash": "back-slash",
    "##": "double-sharp",
    "𝄪": "double-sharp",
    "double-sharp": "double-sharp",
    "bb": "flat-flat",
    "𝄫": "flat-flat",
    "flat-flat": "flat-flat",
}


_HYPHEN_STRAY_SPACE_RE = re.compile(
    r"(?:^-\s+|\s+-$|(?<=\S)\s+-(?=\S)|(?<=\S)-\s+(?=\S))"
)


def _nfc(text: str) -> str:
    """Normalize textual annotations to Unicode NFC."""
    return unicodedata.normalize("NFC", text)


def _clean_music_text(text: str) -> str:
    """Strip PUA/warning artifacts, normalize symbols/quotes/dashes, collapse whitespace."""
    cleaned = _WARN_AND_PUA_RE.sub("", text)
    s = unicodedata.normalize("NFKC", cleaned)
    s = s.replace("\u2018", "'").replace("\u2019", "'")
    s = s.replace("\u201c", '"').replace("\u201d", '"')
    s = s.replace("\u2013", "-").replace("\u2014", "-")
    s = s.replace("\U0001d10c", " coda ").replace("\U0001d10b", " segno ")
    s = " ".join(s.split())
    if "-" in s:
        s = _HYPHEN_STRAY_SPACE_RE.sub("-", s)
    return s


def _norm_text_for_cer(s: str, *, is_words: bool = False) -> str:
    """Normalize textual annotations for fair soft-CER matching."""
    t = _clean_music_text(s).lower()
    if is_words and t:
        t = _WORDS_ABBREV_DOT_RE.sub(r"\1", t)
    return t


def _is_junk_words_text(
    text: str,
    measure_number: str = "",
    onset: Fraction = _FRAC_ZERO,
) -> bool:
    """Return True for non-musical <words> junk (bar/page numbers, TODO/FIXME, placeholders)."""
    s = text.strip()
    if not s:
        return True
    if _TODO_JUNK_WORDS_RE.fullmatch(s) or _EDITOR_PLACEHOLDER_WORDS_RE.fullmatch(s):
        return True
    if _BAR_OR_PAGE_NUM_WORDS_RE.fullmatch(s):
        return True
    if _BARE_INT_RE.fullmatch(s):
        val = int(s)
        if val >= 13:
            return True
        if onset == _FRAC_ZERO and val >= 2:
            m_clean = measure_number.strip()
            if _BARE_INT_RE.fullmatch(m_clean) and val == int(m_clean):
                return True
    return False


def _is_system_words_text(text: str) -> bool:
    """Return True when a <words> direction is a system-level tempo/navigation/section mark."""
    norm = _norm_text_for_cer(text, is_words=True)
    if not norm:
        return False
    if norm in _SYSTEM_WORDS_EXACT:
        return True
    return bool(_SYSTEM_WORDS_RE.search(norm))


def _is_system_direction(d: "CERDirection") -> bool:
    """Return True when a CERDirection is system-level (staff-invariant across parts)."""
    if d.is_system or d.kind in ("tempo", "rehearsal"):
        return True
    if d.kind == "words":
        return _is_system_words_text(d.value)
    return False


def _levenshtein(a: str, b: str) -> int:
    """Compute exact Levenshtein edit distance between two short strings."""
    if a == b:
        return 0
    la, lb = len(a), len(b)
    if la == 0:
        return lb
    if lb == 0:
        return la
    if la < lb:
        a, b = b, a
        la, lb = lb, la
    prev = list(range(lb + 1))
    for i, ca in enumerate(a, 1):
        curr = [i] + [0] * lb
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[lb]


def _char_sim(a: str, b: str) -> float:
    """Normalized character similarity in [0.0, 1.0]."""
    if a == b:
        return 1.0
    denom = max(len(a), len(b), 1)
    return max(0.0, 1.0 - (_levenshtein(a, b) / denom))


def _canonicalize_volta(raw: str) -> str | None:
    """Canonicalize volta <ending> numbers into comma-separated tokens (e.g. '1,2')."""
    s = _nfc(raw).strip()
    if not s:
        return None
    parts = [
        tok.strip().rstrip(".")
        for tok in re.split(r"[,/\-\s]+", s)
        if tok.strip().rstrip(".")
    ]
    if not parts:
        return None
    return ",".join(parts)


_BOILERPLATE_PART_LABELS: frozenset[str] = frozenset(
    {"decoded", "musicxml part", "part 1", "unnamed", "empty"}
)
_BOILERPLATE_PART_ID_RE = re.compile(r"^(?:p|part\s*)\d+$")
_FILENAME_TITLE_EXTS: tuple[str, ...] = (
    ".mxl",
    ".xml",
    ".musicxml",
    ".mscx",
    ".mscz",
    ".pdf",
)
_BOILERPLATE_TITLES: frozenset[str] = frozenset({"untitled", "untitled score"})
_BOILERPLATE_AUTHOR_TOOLS: frozenset[str] = frozenset(
    {
        "music21",
        "musescore",
        "lilypond",
        "verovio",
        "finale",
        "sibelius",
        "dorico",
        "unknown",
    }
)
_BOILERPLATE_AUTHOR_TOOL_RE = re.compile(
    r"^(?:music21|musescore|lilypond|verovio|finale|sibelius|dorico)(?:[\s/\-_]+v?\d.*)?$"
)
# Non-visible XML provenance <creator type="..."> roles (never printed on score pages)
_NON_VISIBLE_CREATOR_TYPES: frozenset[str] = frozenset(
    {
        "electroniceditor",
        "electronicencoder",
        "originaldocumentowner",
        "firstpublisher",
        "engraver",
        "encoder",
        "software",
        "transcriber",
    }
)
_BOILERPLATE_COPYRIGHTS: frozenset[str] = frozenset(
    {
        "©",
        "(c)",
        "copyright",
        "copyright ©",
        "copyright (c)",
        "openscore (cc0)",
        "cc0",
        "cc0-1.0",
        "cc0 1.0",
        "public domain",
        "unknown",
    }
)


def _is_boilerplate_metadata(kind: str, norm: str) -> bool:
    """Return True if a normalized page/header metadata string is synthetic boilerplate."""
    if not norm:
        return True
    if kind == "title":
        return norm.endswith(_FILENAME_TITLE_EXTS) or norm in _BOILERPLATE_TITLES
    if kind == "author":
        if norm in _BOILERPLATE_AUTHOR_TOOLS or _BOILERPLATE_AUTHOR_TOOL_RE.match(norm):
            return True
        if (
            "transcribed from the imslp" in norm
            or "transcribed from imslp" in norm
            or norm.startswith("transcribed from ")
            or norm.startswith(("http://", "https://"))
        ):
            return True
        if "imslp" in norm and (
            "transcribed" in norm
            or "source:" in norm
            or "http://" in norm
            or "https://" in norm
            or "#" in norm
        ):
            return True
        return False
    if kind == "copyright":
        return norm in _BOILERPLATE_COPYRIGHTS
    return False


def _norm_label(text: str) -> str:
    """Normalize part/instrument labels (NFKC + accidentals + collapsed whitespace + casefold)."""
    s = unicodedata.normalize("NFKC", " ".join(text.split())).casefold()
    s = s.replace("♭", "b").replace("♯", "#")
    s = s.replace("-flat", "b").replace("-sharp", "#")
    if s in _BOILERPLATE_PART_LABELS or _BOILERPLATE_PART_ID_RE.match(s):
        return ""
    return s


def _f1_from_counts(matched: int | float, n_pred: int, n_gt: int) -> float:
    if n_pred == 0 and n_gt == 0:
        return 1.0
    if n_pred == 0 or n_gt == 0:
        return 0.0
    return min(1.0, max(0.0, (2.0 * matched) / (n_pred + n_gt)))


def _multiset_intersection_size(
    a: Mapping[Hashable, int], b: Mapping[Hashable, int]
) -> int:
    if not a or not b:
        return 0
    if len(a) > len(b):
        a, b = b, a
    b_get = b.get
    total = 0
    for k, va in a.items():
        if va > 0:
            vb = b_get(k)
            if vb is not None and vb > 0:
                total += va if va < vb else vb
    return total


@dataclass(frozen=True)
class CERContext:
    """Active musical context state on a staff at a given onset."""

    clef: str = "G2"
    key_fifths: int = 0
    time_num: int = 4
    time_den: int = 4
    ottava: int = 0


@dataclass(frozen=True)
class CERTranspose:
    """Canonical structural MusicXML <transpose> specification."""

    diatonic: int = 0
    chromatic: int = 0
    octave_change: int = 0

    @property
    def semitones(self) -> int:
        return self.chromatic + 12 * self.octave_change

    @property
    def is_concert(self) -> bool:
        return self.diatonic == 0 and self.chromatic == 0 and self.octave_change == 0


@dataclass(frozen=True)
class CERPartInfo:
    """Canonical part and instrument naming metadata from <part-list><score-part>."""

    part_name: str = ""
    part_abbreviation: str = ""
    instrument_names: tuple[str, ...] = ()
    instrument_sounds: tuple[str, ...] = ()


@dataclass(frozen=True)
class CERPageMetadata:
    """Canonical visible page/header textual metadata (titles, authors, copyrights)."""

    titles: list[str] = field(default_factory=list)
    authors: list[str] = field(default_factory=list)
    copyrights: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class CERFiguredBass:
    """Canonical <figured-bass> event anchored to a staff and rational onset."""

    staff: int
    onset: Fraction
    figures: tuple[str, ...]
    duration: Fraction | None = None
    parentheses: bool = False


@dataclass(frozen=True)
class CERPedal:
    """Canonical <pedal> direction anchored to a staff and rational onset."""

    pedal_type: str
    staff: int
    onset: Fraction
    line: bool = False
    sign: bool = False


@dataclass(frozen=True)
class CERMeasureRepeat:
    """Canonical <measure-style><measure-repeat> event."""

    staff: int
    onset: Fraction
    repeat_type: str
    num_measures: int = 1
    slashes: int = 1


@dataclass(frozen=True)
class CERSlash:
    """Canonical <measure-style><slash> rhythm-slash span event."""

    staff: int
    onset: Fraction
    slash_type: str
    use_stems: bool = False
    beat_type: str = ""
    dots: int = 0


@dataclass(frozen=True)
class CERNote:
    """Canonical note event with exact rational onset and duration (in whole notes)."""

    staff: int
    voice: str
    onset: Fraction
    duration: Fraction
    step: str
    alter: int | float
    octave: int
    midi: int
    tie_start: bool = False
    tie_stop: bool = False
    grace: bool = False
    tuplet: tuple[int, int] | None = None
    is_chord: bool = False
    cue: bool = False
    articulations: tuple[str, ...] = ()
    lyrics: tuple[str, ...] = ()
    slur_starts: int = 0
    slur_stops: int = 0
    notehead: str | None = None
    tremolo: tuple[str, int] | None = None


@dataclass(frozen=True)
class CERRest:
    """Canonical rest event with exact rational onset and duration (in whole notes)."""

    staff: int
    voice: str
    onset: Fraction
    duration: Fraction
    is_full_measure: bool = False
    articulations: tuple[str, ...] = ()


@dataclass(frozen=True)
class CERForward:
    """Canonical MusicXML <forward> cursor advance (in whole notes)."""

    staff: int
    voice: str | None
    onset: Fraction
    duration: Fraction


@dataclass(frozen=True)
class CERDirection:
    """Expressive or textual attachment anchored to a staff and rational onset."""

    kind: str
    value: str
    staff: int
    onset: Fraction
    end_onset: Fraction | None = None
    is_system: bool = False


@dataclass(frozen=True)
class CERMeasure:
    """Canonical representation of a single measure within a part."""

    part_id: str
    number: str
    index: int
    barline_left: str = "regular"
    barline_right: str = "regular"
    repeat_start: bool = False
    repeat_end: bool = False
    volta: str | None = None
    is_implicit: bool = False
    contexts: dict[int, CERContext] = field(default_factory=dict)
    context_changes: tuple[tuple[int, Fraction, str, str], ...] = ()
    notes: tuple[CERNote, ...] = ()
    note_contexts: tuple[CERContext, ...] = ()
    rests: tuple[CERRest, ...] = ()
    forwards: tuple[CERForward, ...] = ()
    directions: tuple[CERDirection, ...] = ()
    is_senza_misura: bool = False
    figured_bass: tuple[CERFiguredBass, ...] = ()
    pedals: tuple[CERPedal, ...] = ()
    measure_repeats: tuple[CERMeasureRepeat, ...] = ()
    slashes: tuple[CERSlash, ...] = ()
    transposes: dict[int, CERTranspose] = field(default_factory=dict)
    transpose_changes: tuple[tuple[int, Fraction, CERTranspose], ...] = ()


@dataclass(frozen=True)
class CERScore:
    """Canonical Evaluation Representation of a parsed MusicXML score."""

    parts: tuple[str, ...]
    measures: tuple[CERMeasure, ...]
    num_staves: int = 1
    system_breaks: tuple[int, ...] = ()
    part_info: dict[str, CERPartInfo] = field(default_factory=dict)
    page_metadata: CERPageMetadata = field(default_factory=CERPageMetadata)

    @property
    def total_notes(self) -> int:
        return sum(len(m.notes) for m in self.measures)

    @property
    def total_measures(self) -> int:
        return len(self.measures)


@dataclass(frozen=True)
class CERAlignmentResult:
    """Full diagnostic output from 2-stage hierarchical CER alignment."""

    f1_t1a: float
    f1_t1b: float
    f1_t1c: float
    f1_rest: float
    mer: float
    f1_bar: float
    bsvr: float
    a_state: float
    s_note: float
    s_struct: float
    s_expr: float
    s_play: float
    wfpp: float
    transcribe_cost: float
    n_gt: int
    n_pred: int
    m_gt: int
    m_pred: int
    k_dropped_systems: int
    has_repetition_loop: bool
    measure_alignment: tuple[tuple[int | None, int | None], ...]
    error_buckets: dict[str, float] = field(default_factory=dict)
    s_expr_music: float = 1.0
    s_expr_text: float = 1.0
    n_gt_text: int = 0
    f1_volta: float = 1.0
    f1_figured_bass: float = 1.0
    f1_pedal: float = 1.0
    f1_measure_repeat: float = 1.0
    f1_tremolo: float = 1.0
    f1_notehead: float = 1.0
    f1_slash: float = 1.0
    f1_transpose: float = 1.0
    f1_part_name: float = 1.0
    f1_instrument_name: float = 1.0
    tuplet_f1: float | None = None
    harm_f1: float | None = None
    harm_bar_f1: float | None = None
    harm_bag_f1: float | None = None
    n_gt_harm: int = 0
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


def _split_multistaff_part(
    part_id: str,
    part_measures: list[CERMeasure],
    part_max_staff: int,
    part_system_breaks: list[int],
    base_measure_offset: int,
) -> tuple[list[str], list[CERMeasure], list[int]]:
    """Canonicalize a multi-staff <part> into separate 1-staff part streams (Bucket A).

    Ensures a 1-part N-staff grand-staff encoding and an N-part 1-staff encoding
    produce identical CER measure sequences, normalized staff=1 coordinates,
    per-staff contexts, and system break indices. Recomputes per-staff chord flags
    and credits cross-staff voice durations via synthetic CERForward entries.
    """
    if part_max_staff <= 1:
        norm_measures: list[CERMeasure] = []
        for m in part_measures:
            needs_fix = (
                any(c_staff == 0 for c_staff, _, _, _ in m.context_changes)
                or any(mr.staff == 0 for mr in m.measure_repeats)
                or any(sl.staff == 0 for sl in m.slashes)
                or any(t_staff == 0 for t_staff, _, _ in m.transpose_changes)
            )
            if not needs_fix:
                norm_measures.append(m)
            else:
                norm_measures.append(
                    replace(
                        m,
                        context_changes=tuple(
                            (1 if c_staff == 0 else c_staff, c_onset, c_kind, c_val)
                            for c_staff, c_onset, c_kind, c_val in m.context_changes
                        ),
                        measure_repeats=tuple(
                            replace(mr, staff=1 if mr.staff == 0 else mr.staff)
                            for mr in m.measure_repeats
                        ),
                        slashes=tuple(
                            replace(sl, staff=1 if sl.staff == 0 else sl.staff)
                            for sl in m.slashes
                        ),
                        transpose_changes=tuple(
                            (1 if t_staff == 0 else t_staff, t_onset, t_spec)
                            for t_staff, t_onset, t_spec in m.transpose_changes
                        ),
                    )
                )
        return (
            [part_id],
            norm_measures,
            [base_measure_offset + b for b in part_system_breaks],
        )

    split_parts: list[str] = []
    split_measures: list[CERMeasure] = []
    split_breaks: list[int] = []
    n_measures = len(part_measures)

    # Precompute per-measure, per-(voice, staff) occupied onset->duration slots
    # for cross-staff voice BSVR credit.
    measure_voice_staff_slots: list[dict[tuple[str, int], dict[Fraction, Fraction]]] = []
    for m in part_measures:
        slots: dict[tuple[str, int], dict[Fraction, Fraction]] = defaultdict(dict)
        for n in m.notes:
            if not n.grace and n.duration > 0:
                d_map = slots[(n.voice, n.staff)]
                if n.onset not in d_map or n.duration > d_map[n.onset]:
                    d_map[n.onset] = n.duration
        for r in m.rests:
            if r.duration > 0:
                d_map = slots[(r.voice, r.staff)]
                if r.onset not in d_map or r.duration > d_map[r.onset]:
                    d_map[r.onset] = r.duration
        for f in m.forwards:
            if f.voice is not None and f.duration > 0:
                d_map = slots[(f.voice, f.staff)]
                if f.onset not in d_map or f.duration > d_map[f.onset]:
                    d_map[f.onset] = f.duration
        measure_voice_staff_slots.append(slots)

    for s in range(1, part_max_staff + 1):
        s_part_id = f"{part_id}_s{s}"
        split_parts.append(s_part_id)
        s_offset = base_measure_offset + (s - 1) * n_measures
        for b in part_system_breaks:
            split_breaks.append(s_offset + b)

        for m_i, m in enumerate(part_measures):
            s_notes: list[CERNote] = []
            s_note_ctxs: list[CERContext] = []
            seen_ov: set[tuple[str, Fraction, bool]] = set()
            for n, ctx in zip(m.notes, m.note_contexts):
                if n.staff == s:
                    ov_key = (n.voice, n.onset, n.grace)
                    new_is_chord = ov_key in seen_ov
                    seen_ov.add(ov_key)
                    if n.staff == 1 and n.is_chord == new_is_chord:
                        s_notes.append(n)
                    else:
                        s_notes.append(
                            CERNote(
                                staff=1,
                                voice=n.voice,
                                onset=n.onset,
                                duration=n.duration,
                                step=n.step,
                                alter=n.alter,
                                octave=n.octave,
                                midi=n.midi,
                                tie_start=n.tie_start,
                                tie_stop=n.tie_stop,
                                grace=n.grace,
                                tuplet=n.tuplet,
                                is_chord=new_is_chord,
                                cue=n.cue,
                                articulations=n.articulations,
                                lyrics=n.lyrics,
                                slur_starts=n.slur_starts,
                                slur_stops=n.slur_stops,
                                notehead=n.notehead,
                                tremolo=n.tremolo,
                            )
                        )
                    s_note_ctxs.append(ctx)

            s_rests = tuple(
                r
                if r.staff == 1
                else CERRest(
                    staff=1,
                    voice=r.voice,
                    onset=r.onset,
                    duration=r.duration,
                    is_full_measure=r.is_full_measure,
                    articulations=r.articulations,
                )
                for r in m.rests
                if r.staff == s
            )
            s_forwards_list: list[CERForward] = [
                f
                if f.staff == 1
                else CERForward(
                    staff=1,
                    voice=f.voice,
                    onset=f.onset,
                    duration=f.duration,
                )
                for f in m.forwards
                if f.staff == s
            ]

            # Credit cross-staff voice events from sibling staves via synthetic CERForward
            # ONLY when the voice on staff `s` is genuinely incomplete (own_sum < expected)
            # and sibling-staff non-overlapping slots complete it without exceeding expected.
            s_ctx = m.contexts.get(s) or next(iter(m.contexts.values()), CERContext())
            expected_dur = Fraction(s_ctx.time_num, s_ctx.time_den)
            active_voices = {n.voice for n in s_notes} | {r.voice for r in s_rests}
            slots = measure_voice_staff_slots[m_i]
            for v in sorted(active_voices):
                own_sum = (
                    sum((n.duration for n in s_notes if n.voice == v and not n.grace and not n.is_chord), Fraction(0))
                    + sum((r.duration for r in s_rests if r.voice == v), Fraction(0))
                    + sum((f.duration for f in s_forwards_list if f.voice == v), Fraction(0))
                )
                if own_sum >= expected_dur:
                    continue
                own_onsets = (
                    {n.onset for n in s_notes if n.voice == v and not n.grace}
                    | {r.onset for r in s_rests if r.voice == v}
                    | {f.onset for f in s_forwards_list if f.voice == v}
                )
                sib_onsets: dict[Fraction, Fraction] = {}
                for other_s in range(1, part_max_staff + 1):
                    if other_s == s:
                        continue
                    for sib_on, sib_dur in slots.get((v, other_s), {}).items():
                        if sib_on not in own_onsets:
                            if sib_on not in sib_onsets or sib_dur > sib_onsets[sib_on]:
                                sib_onsets[sib_on] = sib_dur
                sib_total = sum(sib_onsets.values(), Fraction(0))
                if sib_total > 0 and own_sum + sib_total <= expected_dur + Fraction(1, 32):
                    for sib_on in sorted(sib_onsets):
                        s_forwards_list.append(
                            CERForward(
                                staff=1,
                                voice=v,
                                onset=sib_on,
                                duration=sib_onsets[sib_on],
                            )
                        )

            s_dirs = tuple(
                d if d.staff == 1 else replace(d, staff=1)
                for d in m.directions
                if d.staff == s
            )
            s_fb = tuple(
                fb
                if fb.staff == 1
                else CERFiguredBass(
                    staff=1,
                    onset=fb.onset,
                    figures=fb.figures,
                    duration=fb.duration,
                    parentheses=fb.parentheses,
                )
                for fb in m.figured_bass
                if fb.staff == s
            )
            s_pedals = tuple(
                p
                if p.staff == 1
                else CERPedal(
                    pedal_type=p.pedal_type,
                    staff=1,
                    onset=p.onset,
                    line=p.line,
                    sign=p.sign,
                )
                for p in m.pedals
                if p.staff == s
            )
            s_mreps = tuple(
                mr
                if mr.staff == 1
                else CERMeasureRepeat(
                    staff=1,
                    onset=mr.onset,
                    repeat_type=mr.repeat_type,
                    num_measures=mr.num_measures,
                    slashes=mr.slashes,
                )
                for mr in m.measure_repeats
                if mr.staff == 0 or mr.staff == s
            )
            s_slashes = tuple(
                sl
                if sl.staff == 1
                else CERSlash(
                    staff=1,
                    onset=sl.onset,
                    slash_type=sl.slash_type,
                    use_stems=sl.use_stems,
                    beat_type=sl.beat_type,
                    dots=sl.dots,
                )
                for sl in m.slashes
                if sl.staff == 0 or sl.staff == s
            )
            s_tr = m.transposes.get(s) or next(iter(m.transposes.values()), CERTranspose())
            s_tr_changes = tuple(
                (1, t_onset, t_spec)
                for t_staff, t_onset, t_spec in m.transpose_changes
                if t_staff == 0 or t_staff == s
            )
            s_ctx_changes = tuple(
                (1, c_onset, c_kind, c_val)
                for c_staff, c_onset, c_kind, c_val in m.context_changes
                if c_staff == 0 or c_staff == s
            )
            split_measures.append(
                CERMeasure(
                    part_id=s_part_id,
                    number=m.number,
                    index=m.index,
                    barline_left=m.barline_left,
                    barline_right=m.barline_right,
                    repeat_start=m.repeat_start,
                    repeat_end=m.repeat_end,
                    volta=m.volta,
                    is_implicit=m.is_implicit,
                    contexts={1: s_ctx},
                    context_changes=s_ctx_changes,
                    notes=tuple(s_notes),
                    note_contexts=tuple(s_note_ctxs),
                    rests=s_rests,
                    forwards=tuple(s_forwards_list),
                    directions=s_dirs,
                    is_senza_misura=m.is_senza_misura,
                    figured_bass=s_fb,
                    pedals=s_pedals,
                    measure_repeats=s_mreps,
                    slashes=s_slashes,
                    transposes={1: s_tr},
                    transpose_changes=s_tr_changes,
                )
            )

    return split_parts, split_measures, split_breaks


def _timewise_to_partwise(root: ET.Element) -> ET.Element:
    """Convert a <score-timewise> XML tree to an equivalent <score-partwise> tree."""
    pw_root = ET.Element("score-partwise", dict(root.attrib))
    part_nodes: dict[str, ET.Element] = {}
    part_order: list[str] = []

    for child in root:
        tag = _local_tag(child.tag)
        if tag != "measure":
            pw_root.append(child)
            continue
        m_attrib = dict(child.attrib)
        for p_idx, part_el in enumerate(_iter_children(child, "part")):
            pid = part_el.attrib.get("id", f"P{p_idx + 1}")
            if pid not in part_nodes:
                part_nodes[pid] = ET.Element("part", {"id": pid})
                part_order.append(pid)
            m_copy = ET.Element("measure", m_attrib)
            for m_child in part_el:
                m_copy.append(m_child)
            part_nodes[pid].append(m_copy)

    for pid in part_order:
        pw_root.append(part_nodes[pid])
    return pw_root


def parse_musicxml(xml_str: str) -> CERScore:
    """Parse a MusicXML (<score-partwise> or <score-timewise>) document into a CERScore.

    Multi-staff <part> elements (<staves> > 1) are deterministically split into
    separate canonical 1-staff part streams so grand-staff and multi-part
    encodings are Bucket-A equivalent.

    Raises ValueError or xml.etree.ElementTree.ParseError on invalid input.
    """
    if not isinstance(xml_str, str) or not xml_str.strip():
        raise ValueError("Empty MusicXML input.")

    root = ET.fromstring(xml_str)
    root_tag = _local_tag(root.tag)
    if root_tag == "score-timewise":
        root = _timewise_to_partwise(root)
    elif root_tag != "score-partwise":
        raise ValueError(
            f"Unsupported MusicXML root element <{root_tag}>; "
            "expected <score-partwise> or <score-timewise>."
        )

    # Parse page/header metadata (titles, authors, copyrights) with boilerplate & @page>1 filtering
    meta_buckets: dict[str, list[str]] = {"title": [], "author": [], "copyright": []}
    meta_seen: dict[str, set[str]] = {"title": set(), "author": set(), "copyright": set()}

    def _add_page_meta(kind: str, raw_text: str) -> None:
        cleaned = _clean_music_text(raw_text)
        if not cleaned:
            return
        norm = _norm_text_for_cer(cleaned, is_words=False)
        if _is_boilerplate_metadata(kind, norm):
            return
        if norm not in meta_seen[kind]:
            meta_seen[kind].add(norm)
            meta_buckets[kind].append(cleaned)

    work_el = _find_child(root, "work")
    if work_el is not None:
        wt_el = _find_child(work_el, "work-title")
        if wt_el is not None and not _is_print_object_no(wt_el):
            _add_page_meta("title", "".join(wt_el.itertext()))

    mt_el = _find_child(root, "movement-title")
    if mt_el is not None and not _is_print_object_no(mt_el):
        _add_page_meta("title", "".join(mt_el.itertext()))

    ident_el = _find_child(root, "identification")
    if ident_el is not None:
        for cr_el in _iter_children(ident_el, "creator"):
            if _is_print_object_no(cr_el):
                continue
            cr_type = re.sub(r"[\s\-_]+", "", _nfc(cr_el.attrib.get("type", "")).lower())
            if cr_type in _NON_VISIBLE_CREATOR_TYPES:
                continue
            _add_page_meta("author", "".join(cr_el.itertext()))
        for r_el in _iter_children(ident_el, "rights"):
            if not _is_print_object_no(r_el):
                _add_page_meta("copyright", "".join(r_el.itertext()))

    for credit_el in _iter_children(root, "credit"):
        if _is_print_object_no(credit_el):
            continue
        page_attr = credit_el.attrib.get("page", "").strip()
        if page_attr:
            try:
                page_num = _parse_int(page_attr, 1)
            except ValueError:
                page_num = 1
            if page_num != 1:
                continue
        ctypes = {
            _nfc(" ".join((ct.text or "").split())).lower()
            for ct in _iter_children(credit_el, "credit-type")
            if (ct.text or "").strip()
        }
        if not ctypes:
            continue
        cw_parts: list[str] = []
        for cw_el in _iter_children(credit_el, "credit-words"):
            if _is_print_object_no(cw_el):
                continue
            piece = "".join(cw_el.itertext())
            if piece and piece.strip():
                cw_parts.append(piece)
        if not cw_parts:
            continue
        credit_txt = " ".join(cw_parts)
        if ctypes & {"title", "subtitle"}:
            _add_page_meta("title", credit_txt)
        if ctypes & {"composer", "lyricist", "arranger"}:
            _add_page_meta("author", credit_txt)
        if "rights" in ctypes:
            _add_page_meta("copyright", credit_txt)

    page_metadata = CERPageMetadata(
        titles=meta_buckets["title"],
        authors=meta_buckets["author"],
        copyrights=meta_buckets["copyright"],
    )

    # Parse <part-list><score-part> metadata (part-name, part-abbreviation, instrument-name/sound)
    raw_part_info: dict[str, CERPartInfo] = {}
    part_list_el = _find_child(root, "part-list")
    if part_list_el is not None:
        for sp_el in _iter_children(part_list_el, "score-part"):
            sp_id = sp_el.attrib.get("id", "").strip()
            if not sp_id:
                continue
            pn_el = _find_child(sp_el, "part-name")
            p_name = (
                _nfc(" ".join((pn_el.text or "").split()))
                if pn_el is not None and not _is_print_object_no(pn_el)
                else ""
            )
            p_abbr = _nfc(" ".join(_child_text(sp_el, "part-abbreviation").split()))
            inst_names: list[str] = []
            inst_sounds: list[str] = []
            for si_el in _iter_children(sp_el, "score-instrument"):
                i_name = _nfc(" ".join(_child_text(si_el, "instrument-name").split()))
                if i_name:
                    inst_names.append(i_name)
                i_sound = _nfc(" ".join(_child_text(si_el, "instrument-sound").split()))
                if i_sound:
                    inst_sounds.append(i_sound)
            raw_part_info[sp_id] = CERPartInfo(
                part_name=p_name,
                part_abbreviation=p_abbr,
                instrument_names=tuple(inst_names),
                instrument_sounds=tuple(inst_sounds),
            )

    part_elems = _iter_children(root, "part")
    parts: list[str] = []
    all_measures: list[CERMeasure] = []
    system_breaks: list[int] = []
    part_info_map: dict[str, CERPartInfo] = {}

    for p_idx, part_el in enumerate(part_elems):
        part_id = part_el.attrib.get("id", f"P{p_idx + 1}")
        part_measures: list[CERMeasure] = []
        part_measure_max_cursors: list[Fraction] = []
        part_system_breaks: list[int] = []

        divisions: Fraction = Fraction(1)
        four_divisions: Fraction = Fraction(4)
        dur_cache: dict[str, tuple[Fraction, Fraction]] = {}
        staff_ctx_cache: dict[int, CERContext] = {}
        num_staves = 1
        part_max_staff = 1
        staff_clefs: dict[int, str] = {1: "G2"}
        staff_clef_initialized: set[int] = set()
        staff_ottava: dict[int, int] = {1: 0}
        staff_time: dict[int, tuple[int, int]] = {1: (4, 4)}
        staff_senza_misura: dict[int, bool] = {1: False}
        part_time: tuple[int, int] = (4, 4)
        part_senza_misura: bool = False
        part_transpose: int = 0
        staff_transpose: dict[int, int] = {}
        part_transpose_spec: CERTranspose = CERTranspose()
        staff_transpose_spec: dict[int, CERTranspose] = {}
        part_key_fifths: int = 0
        staff_key_fifths: dict[int, int] = {1: 0}
        initialized_context = False

        # Carry open wedges across measures keyed by (staff, wedge_number)
        open_wedges: dict[tuple[int, str], tuple[str, int, Fraction]] = {}

        measure_elems = _iter_children(part_el, "measure")
        for m_idx, m_el in enumerate(measure_elems):
            if m_idx > 0:
                initialized_context = True
            m_num = m_el.attrib.get("number", str(m_idx + 1))
            m_num_s = m_num.strip()
            is_split_continuation = bool(_SPLIT_MEASURE_NUM_RE.fullmatch(m_num_s))
            is_split_prefix = False
            if m_num_s and m_idx + 1 < len(measure_elems):
                next_num_s = measure_elems[m_idx + 1].attrib.get("number", "").strip()
                if (
                    bool(_SPLIT_MEASURE_NUM_RE.fullmatch(next_num_s))
                    and next_num_s.upper().startswith(f"{m_num_s.upper()}X")
                ):
                    is_split_prefix = True
            is_implicit = (
                m_el.attrib.get("implicit", "no").lower() == "yes"
                or m_num_s == "0"
                or m_num_s.upper().startswith("X")
                or is_split_continuation
                or is_split_prefix
            )

            cursor = Fraction(0)
            measure_max_cursor = Fraction(0)
            last_note_onset = Fraction(0)
            barline_left = "regular"
            barline_right = "regular"
            repeat_start = False
            repeat_end = False
            volta: str | None = None

            notes: list[CERNote] = []
            note_contexts: list[CERContext] = []
            rests: list[CERRest] = []
            raw_forwards: list[tuple[int, Fraction, Fraction, str | None, int | None]] = []
            seg_idx = 0
            seg_voices: dict[int, set[str]] = defaultdict(set)
            seg_voice_staves: dict[tuple[int, str], set[int]] = defaultdict(set)
            measure_voice_staves: dict[str, set[int]] = defaultdict(set)
            directions: list[CERDirection] = []
            context_changes: list[tuple[int, Fraction, str, str]] = []
            figured_bass_list: list[CERFiguredBass] = []
            pedals_list: list[CERPedal] = []
            measure_repeats_list: list[CERMeasureRepeat] = []
            slashes_list: list[CERSlash] = []
            transpose_changes_list: list[tuple[int, Fraction, CERTranspose]] = []

            for child in m_el:
                tag = _local_tag(child.tag)

                if tag == "print":
                    if (
                        child.attrib.get("new-system", "no").lower() == "yes"
                        or child.attrib.get("new-page", "no").lower() == "yes"
                    ):
                        part_system_breaks.append(m_idx)

                elif tag == "attributes":
                    staff_ctx_cache.clear()
                    is_mid_context = initialized_context or _snap_rational(cursor) > 0

                    div_txt = _child_text(child, "divisions")
                    if div_txt:
                        parsed_div = _parse_fraction(div_txt)
                        divisions = parsed_div if parsed_div > 0 else _FRAC_ZERO
                        four_divisions = 4 * divisions
                        dur_cache.clear()

                    staves_txt = _child_text(child, "staves")
                    if staves_txt:
                        num_staves = _validate_staff_number(_parse_int(staves_txt, 1), "staves")
                        part_max_staff = max(part_max_staff, num_staves)
                        for s_i in range(1, num_staves + 1):
                            staff_clefs.setdefault(s_i, "F4" if s_i == 2 else "G2")
                            staff_key_fifths.setdefault(s_i, part_key_fifths)
                            staff_ottava.setdefault(s_i, 0)
                            staff_time.setdefault(s_i, part_time)
                            staff_senza_misura.setdefault(s_i, part_senza_misura)

                    for tr_el in _iter_children(child, "transpose"):
                        diat = _parse_int(_child_text(tr_el, "diatonic", "0"), 0)
                        chrom = _parse_int(_child_text(tr_el, "chromatic", "0"), 0)
                        oct_c = _parse_int(_child_text(tr_el, "octave-change", "0"), 0)
                        tr_spec = CERTranspose(
                            diatonic=diat, chromatic=chrom, octave_change=oct_c
                        )
                        shift = tr_spec.semitones
                        tr_num_txt = tr_el.attrib.get("number")
                        if tr_num_txt:
                            tr_s = _validate_staff_number(_parse_int(tr_num_txt, 1), "transpose staff")
                            prev_tr = staff_transpose_spec.get(tr_s, part_transpose_spec)
                            if is_mid_context and tr_spec != prev_tr:
                                transpose_changes_list.append(
                                    (tr_s, _snap_rational(cursor), tr_spec)
                                )
                            staff_transpose[tr_s] = shift
                            staff_transpose_spec[tr_s] = tr_spec
                            part_max_staff = max(part_max_staff, tr_s)
                        else:
                            n_active_staves = max(1, num_staves, part_max_staff)
                            if is_mid_context:
                                t_onset = _snap_rational(cursor)
                                for s_i in range(1, n_active_staves + 1):
                                    prev_tr = staff_transpose_spec.get(s_i, part_transpose_spec)
                                    if tr_spec != prev_tr:
                                        transpose_changes_list.append(
                                            (s_i, t_onset, tr_spec)
                                        )
                            part_transpose = shift
                            part_transpose_spec = tr_spec
                            staff_transpose.clear()
                            staff_transpose_spec.clear()
                            for s_i in range(1, n_active_staves + 1):
                                staff_transpose[s_i] = part_transpose
                                staff_transpose_spec[s_i] = part_transpose_spec

                    for ms_el in _iter_children(child, "measure-style"):
                        ms_num_txt = ms_el.attrib.get("number")
                        ms_staff = (
                            _validate_staff_number(_parse_int(ms_num_txt, 1), "measure-style staff")
                            if ms_num_txt
                            else 0
                        )
                        if ms_staff > 0:
                            part_max_staff = max(part_max_staff, ms_staff)
                        ms_onset = _snap_rational(cursor)
                        for mr_el in _iter_children(ms_el, "measure-repeat"):
                            mr_type = mr_el.attrib.get("type", "start").lower().strip()
                            if mr_type == "start":
                                mr_num = _parse_int(mr_el.text or "", 1)
                                mr_slashes = _parse_int(mr_el.attrib.get("slashes", "1"), 1)
                            else:
                                mr_num = 0
                                mr_slashes = 0
                            measure_repeats_list.append(
                                CERMeasureRepeat(
                                    staff=ms_staff,
                                    onset=ms_onset,
                                    repeat_type=mr_type,
                                    num_measures=mr_num,
                                    slashes=mr_slashes,
                                )
                            )
                        for sl_el in _iter_children(ms_el, "slash"):
                            sl_type = sl_el.attrib.get("type", "start").lower().strip()
                            sl_stems = sl_el.attrib.get("use-stems", "no").lower() == "yes"
                            sl_btype = _child_text(sl_el, "slash-type", "").lower()
                            sl_dots = len(_iter_children(sl_el, "slash-dot"))
                            slashes_list.append(
                                CERSlash(
                                    staff=ms_staff,
                                    onset=ms_onset,
                                    slash_type=sl_type,
                                    use_stems=sl_stems,
                                    beat_type=sl_btype,
                                    dots=sl_dots,
                                )
                            )

                    for key_el in _iter_children(child, "key"):
                        fifths_txt = _child_text(key_el, "fifths")
                        if fifths_txt:
                            new_fifths = _parse_int(fifths_txt, 0)
                            k_num_txt = key_el.attrib.get("number")
                            k_staff = (
                                _validate_staff_number(_parse_int(k_num_txt, 1), "key staff")
                                if k_num_txt
                                else 0
                            )
                            if k_staff > 0:
                                prev_k = staff_key_fifths.get(k_staff, part_key_fifths)
                                if is_mid_context and new_fifths != prev_k:
                                    context_changes.append(
                                        (k_staff, _snap_rational(cursor), "key", str(new_fifths))
                                    )
                                staff_key_fifths[k_staff] = new_fifths
                                part_max_staff = max(part_max_staff, k_staff)
                            else:
                                n_active_staves = max(1, num_staves, part_max_staff)
                                if is_mid_context:
                                    c_onset = _snap_rational(cursor)
                                    for s_i in range(1, n_active_staves + 1):
                                        prev_k = staff_key_fifths.get(s_i, part_key_fifths)
                                        if new_fifths != prev_k:
                                            context_changes.append(
                                                (s_i, c_onset, "key", str(new_fifths))
                                            )
                                part_key_fifths = new_fifths
                                for s_i in range(1, n_active_staves + 1):
                                    staff_key_fifths[s_i] = part_key_fifths

                    for time_el in _iter_children(child, "time"):
                        t_num_txt = time_el.attrib.get("number")
                        t_staff = (
                            _validate_staff_number(_parse_int(t_num_txt, 1), "time staff")
                            if t_num_txt
                            else 0
                        )
                        if _find_child(time_el, "senza-misura") is not None:
                            if t_staff > 0:
                                staff_senza_misura[t_staff] = True
                                part_max_staff = max(part_max_staff, t_staff)
                            else:
                                part_senza_misura = True
                                for s_i in range(1, max(num_staves, part_max_staff) + 1):
                                    staff_senza_misura[s_i] = True
                            continue

                        beats_els = _iter_children(time_el, "beats")
                        btype_els = _iter_children(time_el, "beat-type")
                        if beats_els and btype_els:
                            pairs: list[tuple[int, int]] = []
                            for b_el, bt_el in zip(beats_els, btype_els):
                                b_txt = (b_el.text or "").strip()
                                bt_txt = (bt_el.text or "").strip()
                                if not b_txt or not bt_txt:
                                    continue
                                b_parts = [_parse_int(tok, 0) for tok in b_txt.split("+") if tok.strip()]
                                b_sum = sum(b_parts) if b_parts else 0
                                bt_val = _parse_int(bt_txt, 0)
                                if b_sum <= 0 or bt_val <= 0:
                                    raise ValueError(f"Invalid time signature {b_sum}/{bt_val}.")
                                pairs.append((b_sum, bt_val))
                            if not pairs:
                                continue
                            if len(pairs) == 1:
                                new_num, new_den = pairs[0]
                            else:
                                common_den = math.lcm(*(d for _, d in pairs))
                                new_num = sum(n * (common_den // d) for n, d in pairs)
                                new_den = common_den

                            if t_staff > 0:
                                prev_t = staff_time.get(t_staff, part_time)
                                if is_mid_context and (new_num, new_den) != prev_t:
                                    context_changes.append(
                                        (t_staff, _snap_rational(cursor), "time", f"{new_num}/{new_den}")
                                    )
                                staff_time[t_staff] = (new_num, new_den)
                                staff_senza_misura[t_staff] = False
                                part_max_staff = max(part_max_staff, t_staff)
                            else:
                                n_active_staves = max(1, num_staves, part_max_staff)
                                if is_mid_context:
                                    c_onset = _snap_rational(cursor)
                                    for s_i in range(1, n_active_staves + 1):
                                        prev_t = staff_time.get(s_i, part_time)
                                        if (new_num, new_den) != prev_t:
                                            context_changes.append(
                                                (s_i, c_onset, "time", f"{new_num}/{new_den}")
                                            )
                                part_time = (new_num, new_den)
                                part_senza_misura = False
                                for s_i in range(1, n_active_staves + 1):
                                    staff_time[s_i] = part_time
                                    staff_senza_misura[s_i] = False

                    for clef_el in _iter_children(child, "clef"):
                        s_num = _validate_staff_number(
                            _parse_int(clef_el.attrib.get("number", "1"), 1), "clef staff"
                        )
                        sign = _child_text(clef_el, "sign", "G")
                        line = _child_text(clef_el, "line", "2")
                        oct_chg_txt = _child_text(clef_el, "clef-octave-change")
                        oct_chg = _parse_int(oct_chg_txt, 0) if oct_chg_txt else 0
                        # TAB <line> is a non-semantic placeholder in MusicXML 3.1 (string count lives in <staff-details><staff-lines>).
                        clef_base = "TAB" if sign.upper() == "TAB" else f"{sign}{line}"
                        clef_str = f"{clef_base}({oct_chg:+d}o)" if oct_chg != 0 else clef_base
                        prev_clef = staff_clefs.get(s_num)
                        if (
                            is_mid_context
                            and s_num in staff_clef_initialized
                            and prev_clef is not None
                            and clef_str != prev_clef
                        ):
                            context_changes.append((s_num, _snap_rational(cursor), "clef", clef_str))
                        staff_clefs[s_num] = clef_str
                        staff_clef_initialized.add(s_num)
                        staff_key_fifths.setdefault(s_num, part_key_fifths)
                        staff_ottava.setdefault(s_num, 0)
                        staff_time.setdefault(s_num, part_time)
                        staff_senza_misura.setdefault(s_num, part_senza_misura)
                        part_max_staff = max(part_max_staff, s_num)

                elif tag == "backup":
                    dur_txt = _child_text(child, "duration")
                    if dur_txt and divisions > 0:
                        raw_ticks = max(Fraction(0), _parse_fraction(dur_txt))
                        delta = raw_ticks / (4 * divisions)
                        cursor = _snap_rational(max(Fraction(0), cursor - delta))
                    seg_idx += 1

                elif tag == "forward":
                    dur_txt = _child_text(child, "duration")
                    if dur_txt and divisions > 0:
                        fwd_ticks = max(Fraction(0), _parse_fraction(dur_txt))
                        fwd_onset = _snap_rational(cursor)
                        fwd_raw = fwd_ticks / (4 * divisions)
                        fwd_dur = _snap_rational(fwd_raw)
                        if fwd_ticks > 0:
                            fwd_voice_txt = _child_text(child, "voice")
                            fwd_voice = fwd_voice_txt if fwd_voice_txt else None
                            fwd_staff_txt = _child_text(child, "staff")
                            fwd_staff = (
                                _validate_staff_number(_parse_int(fwd_staff_txt, 1), "forward staff")
                                if fwd_staff_txt
                                else None
                            )
                            if fwd_staff is not None:
                                part_max_staff = max(part_max_staff, fwd_staff)
                            raw_forwards.append((seg_idx, fwd_onset, fwd_dur, fwd_voice, fwd_staff))
                        cursor = _snap_rational(cursor + fwd_raw)
                        if cursor > measure_max_cursor:
                            measure_max_cursor = cursor

                elif tag == "barline":
                    loc = child.attrib.get("location", "right").lower()
                    style_txt = _child_text(child, "bar-style")
                    mapped_style = BAR_STYLE_MAP.get(style_txt, "regular") if style_txt else "regular"
                    rep_el = _find_child(child, "repeat")
                    end_el = _find_child(child, "ending")
                    if end_el is not None and not _is_print_object_no(end_el):
                        end_raw = end_el.attrib.get("number", "") or (end_el.text or "")
                        cand_volta = _canonicalize_volta(end_raw)
                        if cand_volta is not None:
                            volta = cand_volta
                    for bl_sub in child:
                        bl_tag = _local_tag(bl_sub.tag)
                        if bl_tag in ("coda", "segno") and not _is_print_object_no(bl_sub):
                            directions.append(
                                CERDirection(
                                    "words",
                                    bl_tag,
                                    1,
                                    _snap_rational(cursor),
                                    is_system=True,
                                )
                            )
                    if rep_el is not None:
                        direction = rep_el.attrib.get("direction", "").lower()
                        if direction == "forward":
                            repeat_start = True
                            barline_left = "repeat-start"
                        elif direction == "backward":
                            repeat_end = True
                            barline_right = "repeat-end"
                    else:
                        if style_txt:
                            if loc == "left":
                                if barline_left != "repeat-start":
                                    barline_left = mapped_style
                            else:
                                if barline_right != "repeat-end":
                                    barline_right = mapped_style

                elif tag == "direction":
                    dir_is_system = child.attrib.get("directive", "no").strip().lower() == "yes"
                    dir_staff = _validate_staff_number(
                        _parse_int(_child_text(child, "staff", "1"), 1), "direction staff"
                    )
                    part_max_staff = max(part_max_staff, dir_staff)
                    offset_txt = _child_text(child, "offset")
                    dir_onset = _snap_rational(cursor)
                    if offset_txt and divisions > 0:
                        dir_onset = _snap_rational(
                            max(
                                Fraction(0),
                                cursor + _parse_fraction(offset_txt) / (4 * divisions),
                            )
                        )
                    words_buf: list[str] = []

                    def _flush_words_buf() -> None:
                        if not words_buf:
                            return
                        joined = _clean_music_text(" ".join(w for w in words_buf if w))
                        words_buf.clear()
                        if joined and not _is_junk_words_text(joined, m_num_s, dir_onset):
                            directions.append(
                                CERDirection(
                                    "words",
                                    joined,
                                    dir_staff,
                                    dir_onset,
                                    is_system=dir_is_system or _is_system_words_text(joined),
                                )
                            )

                    for dt in _iter_children(child, "direction-type"):
                        for dt_child in dt:
                            dt_tag = _local_tag(dt_child.tag)
                            if dt_tag == "words":
                                if not _is_print_object_no(dt_child):
                                    w_piece = "".join(dt_child.itertext())
                                    if w_piece:
                                        words_buf.append(w_piece)
                                continue
                            _flush_words_buf()
                            if dt_tag == "dynamics":
                                for dyn_el in dt_child:
                                    dyn_name = _local_tag(dyn_el.tag)
                                    directions.append(
                                        CERDirection("dynamic", dyn_name, dir_staff, dir_onset)
                                    )
                            elif dt_tag == "wedge":
                                w_type = dt_child.attrib.get("type", "").lower()
                                w_num = dt_child.attrib.get("number", "1")
                                w_key = (dir_staff, w_num)
                                if w_type in ("crescendo", "diminuendo"):
                                    open_wedges[w_key] = (w_type, m_idx, dir_onset)
                                elif w_type == "stop" and w_key in open_wedges:
                                    w_kind, start_m_idx, w_start = open_wedges.pop(w_key)
                                    if start_m_idx == m_idx:
                                        directions.append(
                                            CERDirection(
                                                "wedge",
                                                w_kind,
                                                dir_staff,
                                                w_start,
                                                max(dir_onset, w_start),
                                            )
                                        )
                                    else:
                                        prev_m = part_measures[start_m_idx]
                                        part_measures[start_m_idx] = replace(
                                            prev_m,
                                            directions=prev_m.directions
                                            + (
                                                CERDirection(
                                                    "wedge", w_kind, dir_staff, w_start, None
                                                ),
                                            ),
                                        )
                            elif dt_tag == "octave-shift":
                                o_type = dt_child.attrib.get("type", "").lower()
                                if o_type == "continue":
                                    continue
                                o_size = _parse_int(dt_child.attrib.get("size", "8"), 8)
                                oct_val = 1 if o_size <= 8 else 2
                                if o_type == "down":
                                    new_ott = oct_val  # 8va alta shifts written notes down
                                elif o_type == "up":
                                    new_ott = -oct_val  # 8vb bassa shifts written notes up
                                else:
                                    new_ott = 0
                                prev_ott = staff_ottava.get(dir_staff, 0)
                                if new_ott != prev_ott:
                                    context_changes.append(
                                        (dir_staff, dir_onset, "ottava", str(new_ott))
                                    )
                                staff_ottava[dir_staff] = new_ott
                                staff_ctx_cache.pop(dir_staff, None)
                            elif dt_tag == "metronome":
                                if not _is_print_object_no(dt_child):
                                    sides: list[list[str]] = []
                                    pm_raw = ""
                                    for m_sub in dt_child:
                                        m_tag = _local_tag(m_sub.tag)
                                        if m_tag == "beat-unit":
                                            bu = _nfc((m_sub.text or "").strip()).lower()
                                            if bu:
                                                sides.append([bu])
                                        elif m_tag == "beat-unit-dot":
                                            if sides:
                                                sides[-1][-1] = sides[-1][-1] + "."
                                        elif m_tag == "beat-unit-tied":
                                            tied_bu = _nfc(_child_text(m_sub, "beat-unit")).lower()
                                            tied_dots = len(_iter_children(m_sub, "beat-unit-dot"))
                                            if tied_bu:
                                                tied_str = f"{tied_bu}{'.' * tied_dots}"
                                                if sides:
                                                    sides[-1].append(tied_str)
                                                else:
                                                    sides.append([tied_str])
                                        elif m_tag == "per-minute":
                                            pm_raw = _clean_music_text("".join(m_sub.itertext()))
                                            if pm_raw:
                                                pm_raw = _CA_SPACE_RE.sub("ca. ", pm_raw).strip()
                                    lhs = "+".join(sides[0]) if len(sides) >= 1 else ""
                                    if pm_raw:
                                        t_val = f"{lhs}={pm_raw}" if lhs else pm_raw
                                        directions.append(
                                            CERDirection(
                                                "tempo", t_val, dir_staff, dir_onset, is_system=True
                                            )
                                        )
                                    elif len(sides) >= 2:
                                        rhs = "+".join(sides[1])
                                        t_val = f"{lhs}={rhs}" if lhs else rhs
                                        directions.append(
                                            CERDirection(
                                                "tempo", t_val, dir_staff, dir_onset, is_system=True
                                            )
                                        )
                            elif dt_tag == "rehearsal":
                                if not _is_print_object_no(dt_child):
                                    r_txt = _clean_music_text("".join(dt_child.itertext()))
                                    while len(r_txt) >= 2 and (
                                        (r_txt[0] == "[" and r_txt[-1] == "]")
                                        or (r_txt[0] == "(" and r_txt[-1] == ")")
                                    ):
                                        r_txt = r_txt[1:-1].strip()
                                    if r_txt:
                                        directions.append(
                                            CERDirection(
                                                "rehearsal",
                                                r_txt,
                                                dir_staff,
                                                dir_onset,
                                                is_system=True,
                                            )
                                        )
                            elif dt_tag == "other-direction":
                                if not _is_print_object_no(dt_child):
                                    od_txt = _clean_music_text("".join(dt_child.itertext()))
                                    if od_txt and not _is_junk_words_text(od_txt, m_num_s, dir_onset):
                                        directions.append(
                                            CERDirection(
                                                "words",
                                                od_txt,
                                                dir_staff,
                                                dir_onset,
                                                is_system=dir_is_system or _is_system_words_text(od_txt),
                                            )
                                        )
                            elif dt_tag in ("coda", "segno"):
                                if not _is_print_object_no(dt_child):
                                    directions.append(
                                        CERDirection(
                                            "words", dt_tag, dir_staff, dir_onset, is_system=True
                                        )
                                    )
                            elif dt_tag == "pedal":
                                if not _is_print_object_no(dt_child):
                                    p_type = dt_child.attrib.get("type", "start").lower().strip()
                                    if p_type:
                                        p_line = dt_child.attrib.get("line", "no").lower() == "yes"
                                        p_sign = dt_child.attrib.get("sign", "no").lower() == "yes"
                                        pedals_list.append(
                                            CERPedal(
                                                pedal_type=p_type,
                                                staff=dir_staff,
                                                onset=dir_onset,
                                                line=p_line,
                                                sign=p_sign,
                                            )
                                        )
                    _flush_words_buf()

                elif tag == "figured-bass":
                    if _is_print_object_no(child):
                        continue
                    fb_staff = _validate_staff_number(
                        _parse_int(_child_text(child, "staff", "1"), 1), "figured-bass staff"
                    )
                    part_max_staff = max(part_max_staff, fb_staff)
                    fb_onset = _snap_rational(cursor)
                    fb_dur_txt = _child_text(child, "duration")
                    fb_dur: Fraction | None = None
                    if fb_dur_txt and divisions > 0:
                        fb_dur = _snap_rational(
                            max(Fraction(0), _parse_fraction(fb_dur_txt) / (4 * divisions))
                        )
                    fb_parens = child.attrib.get("parentheses", "no").lower() == "yes"
                    figs: list[str] = []
                    for fig_el in _iter_children(child, "figure"):
                        f_pref_raw = _nfc(_child_text(fig_el, "prefix")).lower()
                        f_pref = _FB_ACC_MAP.get(f_pref_raw, f_pref_raw)
                        f_num = _nfc(_child_text(fig_el, "figure-number"))
                        f_suff_raw = _nfc(_child_text(fig_el, "suffix")).lower()
                        f_suff = _FB_ACC_MAP.get(f_suff_raw, f_suff_raw)
                        ext_el = _find_child(fig_el, "extend")
                        f_ext = (
                            ext_el.attrib.get("type", "start").lower().strip()
                            if ext_el is not None
                            else ""
                        )
                        parts_f: list[str] = []
                        if f_pref:
                            parts_f.append(f_pref)
                        if f_num:
                            parts_f.append(f_num)
                        if f_suff:
                            parts_f.append(f_suff)
                        if f_ext:
                            parts_f.append(f"ext-{f_ext}")
                        if parts_f:
                            figs.append(":".join(parts_f))
                    if figs:
                        figured_bass_list.append(
                            CERFiguredBass(
                                staff=fb_staff,
                                onset=fb_onset,
                                figures=tuple(figs),
                                duration=fb_dur,
                                parentheses=fb_parens,
                            )
                        )

                elif tag == "harmony":
                    if _is_print_object_no(child):
                        continue
                    h_staff = _validate_staff_number(
                        _parse_int(_child_text(child, "staff", "1"), 1), "harmony staff"
                    )
                    part_max_staff = max(part_max_staff, h_staff)
                    h_offset_txt = _child_text(child, "offset")
                    h_onset = _snap_rational(cursor)
                    if h_offset_txt and divisions > 0:
                        h_onset = _snap_rational(
                            max(
                                Fraction(0),
                                cursor + _parse_fraction(h_offset_txt) / (4 * divisions),
                            )
                        )
                    root_str = _parse_harmony_pitch_part(
                        _find_child(child, "root"),
                        "root-step",
                        "root-alter",
                        "root-alter",
                    )
                    kind_el = _find_child(child, "kind")
                    kind_raw = (
                        _nfc((kind_el.text or "").strip()).lower()
                        if kind_el is not None and (kind_el.text or "").strip()
                        else "major"
                    )
                    kind_text_attr = (
                        _nfc(" ".join(kind_el.attrib.get("text", "").split()))
                        if kind_el is not None
                        else ""
                    )
                    degrees: list[tuple[str, int, int | float]] = []
                    for deg_el in _iter_children(child, "degree"):
                        d_type = _nfc(_child_text(deg_el, "degree-type")).lower()
                        if d_type not in ("add", "alter", "subtract"):
                            continue
                        d_val_txt = _nfc(_child_text(deg_el, "degree-value"))
                        if not d_val_txt:
                            continue
                        d_val = _parse_int(d_val_txt, 0)
                        if d_val <= 0:
                            continue
                        d_alt_txt = _nfc(_child_text(deg_el, "degree-alter", "0"))
                        d_alt_frac = _parse_fraction(d_alt_txt) if d_alt_txt else _FRAC_ZERO
                        d_alt: int | float = (
                            int(d_alt_frac)
                            if d_alt_frac.denominator == 1
                            else float(d_alt_frac)
                        )
                        degrees.append((d_type, d_val, d_alt))

                    if kind_text_attr.lower() in ("n.c.", "n.c", "nc", "no chord") or (
                        kind_raw == "none" and not degrees and not kind_text_attr
                    ):
                        directions.append(
                            CERDirection("harmony", "N.C.", h_staff, h_onset)
                        )
                    elif root_str:
                        kind_norm = kind_raw
                        if kind_norm in ("other", "none") and not degrees and kind_text_attr:
                            kind_norm = kind_text_attr.lower()
                        if kind_norm == "dominant-seventh":
                            kind_norm = "dominant"
                        elif kind_norm == "sus4":
                            kind_norm = "suspended-fourth"
                        deg_set = set(degrees)
                        if kind_norm == "minor-seventh" and ("alter", 5, -1) in deg_set:
                            kind_norm = "half-diminished"
                            deg_set.discard(("alter", 5, -1))
                        if kind_norm == "major" and ("add", 6, 0) in deg_set:
                            kind_norm = "major-sixth"
                            deg_set.discard(("add", 6, 0))
                        if kind_norm == "minor" and ("add", 6, 0) in deg_set:
                            kind_norm = "minor-sixth"
                            deg_set.discard(("add", 6, 0))
                        if kind_norm == "major" and ("add", 7, 0) in deg_set:
                            kind_norm = "major-seventh"
                            deg_set.discard(("add", 7, 0))
                        if kind_norm == "diminished" and ("add", 7, -1) in deg_set:
                            kind_norm = "diminished-seventh"
                            deg_set.discard(("add", 7, -1))
                        if kind_norm == "dominant" and ("add", 9, 0) in deg_set:
                            kind_norm = "dominant-ninth"
                            deg_set.discard(("add", 9, 0))

                        deg_strs: list[str] = []
                        for d_type, d_val, d_alt in sorted(deg_set):
                            if d_alt == 0:
                                deg_strs.append(f"{d_type}({d_val})")
                            else:
                                deg_strs.append(f"{d_type}({d_val},{d_alt})")
                        kind_full = (
                            f"{kind_norm}+{'+'.join(deg_strs)}" if deg_strs else kind_norm
                        )
                        bass_str = _parse_harmony_pitch_part(
                            _find_child(child, "bass"),
                            "bass-step",
                            "bass-alter",
                            "bass-alter",
                        )
                        h_val = (
                            f"{root_str}:{kind_full}/{bass_str}"
                            if bass_str
                            else f"{root_str}:{kind_full}"
                        )
                        directions.append(
                            CERDirection("harmony", h_val, h_staff, h_onset)
                        )

                elif tag == "note":
                    initialized_context = True
                    is_grace = False
                    is_chord = False
                    is_cue = False
                    rest_el: ET.Element | None = None
                    pitch_el: ET.Element | None = None
                    unpitched_el: ET.Element | None = None
                    voice_el: ET.Element | None = None
                    staff_el: ET.Element | None = None
                    dur_el: ET.Element | None = None
                    nh_el: ET.Element | None = None
                    tm_el: ET.Element | None = None
                    tie_start = False
                    tie_stop = False
                    notations_els: list[ET.Element] | None = None
                    lyric_els: list[ET.Element] | None = None

                    for sub in child:
                        stag = sub.tag
                        if "}" in stag:
                            stag = stag.rsplit("}", 1)[1]
                        if stag == "pitch":
                            if pitch_el is None:
                                pitch_el = sub
                        elif stag == "duration":
                            if dur_el is None:
                                dur_el = sub
                        elif stag == "voice":
                            if voice_el is None:
                                voice_el = sub
                        elif stag == "staff":
                            if staff_el is None:
                                staff_el = sub
                        elif stag == "rest":
                            if rest_el is None:
                                rest_el = sub
                        elif stag == "chord":
                            is_chord = True
                        elif stag == "notations":
                            if notations_els is None:
                                notations_els = [sub]
                            else:
                                notations_els.append(sub)
                        elif stag == "tie":
                            t_type = sub.attrib.get("type", "").lower()
                            if t_type == "start":
                                tie_start = True
                            elif t_type == "stop":
                                tie_stop = True
                        elif stag == "lyric":
                            if lyric_els is None:
                                lyric_els = [sub]
                            else:
                                lyric_els.append(sub)
                        elif stag == "grace":
                            is_grace = True
                        elif stag == "cue":
                            is_cue = True
                        elif stag == "time-modification":
                            if tm_el is None:
                                tm_el = sub
                        elif stag == "notehead":
                            if nh_el is None:
                                nh_el = sub
                        elif stag == "unpitched":
                            if unpitched_el is None:
                                unpitched_el = sub

                    if voice_el is not None and voice_el.text is not None:
                        v_stripped = voice_el.text.strip()
                        voice = v_stripped if v_stripped else "1"
                    else:
                        voice = "1"
                    if staff_el is not None and staff_el.text is not None:
                        s_stripped = staff_el.text.strip()
                        staff_raw = _parse_int(s_stripped, 1) if s_stripped else 1
                    else:
                        staff_raw = 1
                    staff = 1 if staff_raw == 1 else _validate_staff_number(staff_raw, "note staff")
                    if staff > part_max_staff:
                        part_max_staff = staff
                    if staff not in staff_clefs:
                        staff_clefs[staff] = "F4" if staff == 2 else "G2"
                        staff_key_fifths.setdefault(staff, part_key_fifths)
                        staff_ottava.setdefault(staff, 0)
                        staff_time.setdefault(staff, part_time)
                        staff_senza_misura.setdefault(staff, part_senza_misura)

                    cur_time_num, cur_time_den = staff_time[staff]

                    if dur_el is not None and dur_el.text is not None:
                        dur_txt = dur_el.text.strip()
                    else:
                        dur_txt = ""
                    if is_grace:
                        raw_dur = _FRAC_ZERO
                        dur = _FRAC_ZERO
                    elif dur_txt and divisions > 0:
                        cached_d = dur_cache.get(dur_txt)
                        if cached_d is not None:
                            raw_dur, dur = cached_d
                        else:
                            raw_dur = max(_FRAC_ZERO, _parse_fraction(dur_txt) / four_divisions)
                            dur = _snap_rational(raw_dur)
                            dur_cache[dur_txt] = (raw_dur, dur)
                    else:
                        raw_dur = _duration_from_type(child)
                        dur = _snap_rational(raw_dur)

                    onset = (
                        _snap_rational(cursor)
                        if is_grace
                        else (last_note_onset if is_chord else _snap_rational(cursor))
                    )
                    seg_voices[seg_idx].add(voice)
                    seg_voice_staves[(seg_idx, voice)].add(staff)
                    measure_voice_staves[voice].add(staff)

                    if rest_el is not None:
                        is_full = rest_el.attrib.get("measure", "no").lower() == "yes"
                        if is_full and (dur == 0 or dur == Fraction(1, 1)):
                            expected_m_dur = Fraction(cur_time_num, cur_time_den)
                            dur = expected_m_dur
                            raw_dur = expected_m_dur
                        if notations_els:
                            rest_artics: list[str] = []
                            for not_el in notations_els:
                                for sub_not in not_el:
                                    if _local_tag(sub_not.tag) == "fermata":
                                        rest_artics.append("fermata")
                            rest_artics_t = tuple(sorted(rest_artics)) if rest_artics else ()
                        else:
                            rest_artics_t = ()
                        rests.append(
                            CERRest(
                                staff=staff,
                                voice=voice,
                                onset=onset,
                                duration=dur,
                                is_full_measure=is_full,
                                articulations=rest_artics_t,
                            )
                        )
                    elif pitch_el is not None or unpitched_el is not None:
                        if pitch_el is not None:
                            step_el: ET.Element | None = None
                            alter_el: ET.Element | None = None
                            oct_el: ET.Element | None = None
                            for p_sub in pitch_el:
                                ptag = p_sub.tag
                                if "}" in ptag:
                                    ptag = ptag.rsplit("}", 1)[1]
                                if ptag == "step":
                                    if step_el is None:
                                        step_el = p_sub
                                elif ptag == "octave":
                                    if oct_el is None:
                                        oct_el = p_sub
                                elif ptag == "alter":
                                    if alter_el is None:
                                        alter_el = p_sub
                            if step_el is not None and step_el.text is not None:
                                st_s = step_el.text.strip()
                                step = st_s.upper() if st_s else "C"
                            else:
                                step = "C"
                            semi = STEP_TO_SEMITONE.get(step)
                            if semi is None:
                                raise ValueError(f"Invalid pitch step {step!r}.")
                            if alter_el is not None and alter_el.text is not None:
                                alt_s = alter_el.text.strip()
                                if alt_s:
                                    alt_frac = _parse_fraction(alt_s)
                                    try:
                                        alt_float = float(alt_frac)
                                    except ArithmeticError as exc:
                                        raise ValueError(
                                            f"Invalid pitch alter {alt_frac!r}: {exc}"
                                        ) from exc
                                    alter: int | float = (
                                        int(alt_frac) if alt_frac.denominator == 1 else alt_float
                                    )
                                else:
                                    alter = 0
                                    alt_float = 0.0
                            else:
                                alter = 0
                                alt_float = 0.0
                            if oct_el is not None and oct_el.text is not None:
                                oct_s = oct_el.text.strip()
                                octave = _parse_int(oct_s, 4) if oct_s else 4
                            else:
                                octave = 4
                            tr_shift = staff_transpose.get(staff, part_transpose)
                            try:
                                if isinstance(alter, int) and -1000000 <= octave <= 1000000:
                                    midi = (octave + 1) * 12 + semi + alter + tr_shift
                                else:
                                    midi = (
                                        int(round((octave + 1) * 12 + semi + alt_float))
                                        + tr_shift
                                    )
                            except ArithmeticError as exc:
                                raise ValueError(
                                    f"Overflow computing MIDI pitch: {exc}"
                                ) from exc
                        else:
                            assert unpitched_el is not None
                            step = _child_text(unpitched_el, "display-step", "C").upper()
                            if step not in STEP_TO_SEMITONE:
                                step = "C"
                            alter = 0
                            octave = _parse_int(_child_text(unpitched_el, "display-octave", "4"), 4)
                            midi = (octave + 1) * 12 + STEP_TO_SEMITONE[step]

                        tuplet: tuple[int, int] | None = None
                        if tm_el is not None:
                            act_txt = _child_text(tm_el, "actual-notes")
                            norm_txt = _child_text(tm_el, "normal-notes")
                            if act_txt and norm_txt:
                                tuplet = (_parse_int(act_txt, 1), _parse_int(norm_txt, 1))

                        artics_t: tuple[str, ...] = ()
                        slur_starts = 0
                        slur_stops = 0
                        tremolo: tuple[str, int] | None = None
                        if notations_els:
                            artics: list[str] = []
                            for not_el in notations_els:
                                for sub_not in not_el:
                                    sn_tag = _local_tag(sub_not.tag)
                                    if sn_tag in ("articulations", "ornaments", "technical"):
                                        for item in sub_not:
                                            item_tag = _local_tag(item.tag)
                                            artics.append(item_tag)
                                            if sn_tag == "ornaments" and item_tag == "tremolo":
                                                t_kind = item.attrib.get("type", "single").lower().strip() or "single"
                                                t_marks = _parse_int(item.text or "", 0)
                                                tremolo = (t_kind, t_marks)
                                    elif sn_tag in ("fermata", "arpeggiate"):
                                        artics.append(sn_tag)
                                    elif sn_tag == "slur":
                                        s_type = sub_not.attrib.get("type", "").lower()
                                        if s_type == "start":
                                            slur_starts += 1
                                        elif s_type == "stop":
                                            slur_stops += 1
                                    elif sn_tag == "tied":
                                        t_type = sub_not.attrib.get("type", "").lower()
                                        if t_type == "start":
                                            tie_start = True
                                        elif t_type == "stop":
                                            tie_stop = True
                                        elif t_type == "continue":
                                            tie_start = True
                                            tie_stop = True
                            if artics:
                                artics_t = tuple(sorted(artics))

                        if nh_el is not None and nh_el.text is not None:
                            nh_raw = nh_el.text.strip().lower()
                            notehead: str | None = (
                                nh_raw if (nh_raw and nh_raw != "normal") else None
                            )
                        else:
                            notehead = None

                        if lyric_els:
                            lyrics_list: list[str] = []
                            for lyr_el in lyric_els:
                                if _is_print_object_no(lyr_el):
                                    continue
                                text_parts: list[str] = []
                                syllabic_vals: set[str] = set()
                                for lsub in lyr_el:
                                    ltag = _local_tag(lsub.tag)
                                    if ltag == "text":
                                        if lsub.text:
                                            text_parts.append(lsub.text)
                                    elif ltag == "elision":
                                        el_txt = (lsub.text or "").replace("\u203f", " ").replace("_", " ")
                                        text_parts.append(f" {el_txt} ")
                                    elif ltag == "syllabic":
                                        sv = (lsub.text or "").strip().lower()
                                        if sv:
                                            syllabic_vals.add(sv)
                                raw_syl = "".join(text_parts)
                                syl = _clean_music_text(raw_syl)
                                if syl:
                                    if syllabic_vals & {"begin", "middle", "end"}:
                                        if "begin" in syllabic_vals or "middle" in syllabic_vals:
                                            syl = syl.rstrip("-")
                                        if "end" in syllabic_vals or "middle" in syllabic_vals:
                                            syl = syl.lstrip("-")
                                    else:
                                        syl = syl.strip("-")
                                    syl = syl.strip()
                                if syl:
                                    lyrics_list.append(syl)
                            lyrics_t = tuple(lyrics_list)
                        else:
                            lyrics_t = ()

                        ctx = staff_ctx_cache.get(staff)
                        if ctx is None:
                            ctx = CERContext(
                                clef=staff_clefs[staff],
                                key_fifths=staff_key_fifths.get(staff, part_key_fifths),
                                time_num=cur_time_num,
                                time_den=cur_time_den,
                                ottava=staff_ottava[staff],
                            )
                            staff_ctx_cache[staff] = ctx
                        notes.append(
                            CERNote(
                                staff=staff,
                                voice=voice,
                                onset=onset,
                                duration=dur,
                                step=step,
                                alter=alter,
                                octave=octave,
                                midi=midi,
                                tie_start=tie_start,
                                tie_stop=tie_stop,
                                grace=is_grace,
                                tuplet=tuplet,
                                is_chord=is_chord,
                                cue=is_cue,
                                articulations=artics_t,
                                lyrics=lyrics_t,
                                slur_starts=slur_starts,
                                slur_stops=slur_stops,
                                notehead=notehead,
                                tremolo=tremolo,
                            )
                        )
                        note_contexts.append(ctx)

                    if not is_chord and not is_grace:
                        last_note_onset = onset
                        cursor += raw_dur
                        snapped_cur = _snap_rational(cursor)
                        if snapped_cur > measure_max_cursor:
                            measure_max_cursor = snapped_cur

            part_measure_max_cursors.append(measure_max_cursor)

            # Resolve <forward> voice and staff attribution within <backup>-delimited segments
            resolved_forwards: list[CERForward] = []
            for f_seg, f_onset, f_dur, f_voice, f_staff in raw_forwards:
                voice_res = f_voice
                if voice_res is None:
                    s_voices = seg_voices.get(f_seg, set())
                    if len(s_voices) == 1:
                        voice_res = next(iter(s_voices))
                staff_res = f_staff
                if staff_res is None:
                    if voice_res is not None:
                        sv_staves = seg_voice_staves.get((f_seg, voice_res)) or measure_voice_staves.get(voice_res)
                        if sv_staves and len(sv_staves) == 1:
                            staff_res = next(iter(sv_staves))
                        else:
                            staff_res = 1
                    else:
                        staff_res = 1
                resolved_forwards.append(
                    CERForward(
                        staff=staff_res,
                        voice=voice_res,
                        onset=f_onset,
                        duration=f_dur,
                    )
                )

            measure_contexts = {
                s_i: CERContext(
                    clef=staff_clefs.get(s_i, "F4" if s_i == 2 else "G2"),
                    key_fifths=staff_key_fifths.get(s_i, part_key_fifths),
                    time_num=staff_time.get(s_i, part_time)[0],
                    time_den=staff_time.get(s_i, part_time)[1],
                    ottava=staff_ottava.get(s_i, 0),
                )
                for s_i in range(1, max(num_staves, part_max_staff) + 1)
            }
            measure_transposes = {
                s_i: staff_transpose_spec.get(s_i, part_transpose_spec)
                for s_i in range(1, max(num_staves, part_max_staff) + 1)
            }
            any_senza = part_senza_misura or any(
                staff_senza_misura.get(s_i, False)
                for s_i in range(1, max(num_staves, part_max_staff) + 1)
            )
            part_measures.append(
                CERMeasure(
                    part_id=part_id,
                    number=m_num,
                    index=m_idx,
                    barline_left=barline_left,
                    barline_right=barline_right,
                    repeat_start=repeat_start,
                    repeat_end=repeat_end,
                    volta=volta,
                    is_implicit=is_implicit,
                    contexts=measure_contexts,
                    context_changes=tuple(context_changes),
                    notes=tuple(notes),
                    note_contexts=tuple(note_contexts),
                    rests=tuple(rests),
                    forwards=tuple(resolved_forwards),
                    directions=tuple(directions),
                    is_senza_misura=any_senza,
                    figured_bass=tuple(figured_bass_list),
                    pedals=tuple(pedals_list),
                    measure_repeats=tuple(measure_repeats_list),
                    slashes=tuple(slashes_list),
                    transposes=measure_transposes,
                    transpose_changes=tuple(transpose_changes_list),
                )
            )

        # Flush any wedges still open at the end of the part using measure_max_cursor
        for (w_staff, _w_num), (w_kind, start_m_idx, w_start) in open_wedges.items():
            end_cur = max(part_measure_max_cursors[start_m_idx], w_start)
            pm = part_measures[start_m_idx]
            part_measures[start_m_idx] = replace(
                pm,
                directions=pm.directions
                + (CERDirection("wedge", w_kind, w_staff, w_start, end_cur),),
            )

        s_parts, s_measures, s_breaks = _split_multistaff_part(
            part_id=part_id,
            part_measures=part_measures,
            part_max_staff=part_max_staff,
            part_system_breaks=part_system_breaks,
            base_measure_offset=len(all_measures),
        )
        p_info = raw_part_info.get(part_id)
        if p_info is not None:
            for sp_id in s_parts:
                part_info_map[sp_id] = p_info
        parts.extend(s_parts)
        all_measures.extend(s_measures)
        system_breaks.extend(s_breaks)

    return CERScore(
        parts=tuple(parts),
        measures=tuple(all_measures),
        num_staves=max(1, len(parts)),
        system_breaks=tuple(sorted(set(system_breaks))),
        part_info=part_info_map,
        page_metadata=page_metadata,
    )


MAX_MXL_UNCOMPRESSED_BYTES: int = 32 * 1024 * 1024  # 32 MiB anti-zip-bomb cap


def _read_zip_member_capped(
    zf: zipfile.ZipFile,
    name: str,
    max_bytes: int = MAX_MXL_UNCOMPRESSED_BYTES,
) -> bytes:
    """Read a zip member with both header and streaming uncompressed-size caps."""
    info = zf.getinfo(name)
    if info.file_size > max_bytes:
        raise ValueError(
            f"MXL entry {name!r} uncompressed size ({info.file_size} bytes) "
            f"exceeds limit ({max_bytes} bytes)."
        )
    with zf.open(info, "r") as fh:
        data = fh.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise ValueError(
            f"MXL entry {name!r} decompressed payload exceeds limit ({max_bytes} bytes)."
        )
    return data


def read_musicxml_text(path: str | Path) -> str:
    """Read raw MusicXML text from a .musicxml, .xml, or compressed .mxl file safely."""
    p = Path(path)
    raw = p.read_bytes()
    if b"PK\x05\x06" in raw:
        buf = io.BytesIO(raw)
        if zipfile.is_zipfile(buf):
            buf.seek(0)
            with zipfile.ZipFile(buf, "r") as zf:
                target: str | None = None
                names = zf.namelist()
                if "META-INF/container.xml" in names:
                    try:
                        c_bytes = _read_zip_member_capped(zf, "META-INF/container.xml")
                        c_root = ET.fromstring(c_bytes.decode("utf-8-sig"))
                        for elem in c_root.iter():
                            if _local_tag(elem.tag) == "rootfile":
                                fp = elem.attrib.get("full-path", "").strip()
                                if fp and fp in names:
                                    target = fp
                                    break
                    except (ET.ParseError, UnicodeDecodeError):
                        target = None
                if target is None:
                    for name in names:
                        low = name.lower()
                        if not low.startswith("meta-inf/") and (
                            low.endswith(".musicxml") or low.endswith(".xml")
                        ):
                            target = name
                            break
                if target is None:
                    raise ValueError(f"No MusicXML rootfile found inside archive {p}.")
                return _read_zip_member_capped(zf, target).decode("utf-8-sig")
    text = raw.decode("utf-8-sig")
    if "\r" in text:
        text = text.replace("\r\n", "\n").replace("\r", "\n")
    return text


def parse_musicxml_file(path: str | Path) -> CERScore:
    """Parse a MusicXML (.xml, .musicxml) or compressed (.mxl) file into a CERScore."""
    return parse_musicxml(read_musicxml_text(path))


def _measure_similarity(m_pred: CERMeasure, m_gt: CERMeasure) -> float:
    """Measure similarity: 0.7 * Dice(multiset(p, d)) + 0.3 * barline_match when Dice > 0."""
    n_p = len(m_pred.notes)
    n_g = len(m_gt.notes)
    total = n_p + n_g
    if total == 0:
        r_p = len(m_pred.rests)
        r_g = len(m_gt.rests)
        r_total = r_p + r_g
        if r_total == 0:
            dice = 1.0
        elif r_p == 0 or r_g == 0:
            return 0.0
        else:
            r_pred: dict[tuple[int, int], int] = {}
            for r in m_pred.rests:
                rk = (r.duration.numerator, r.duration.denominator)
                r_pred[rk] = r_pred.get(rk, 0) + 1
            r_gt: dict[tuple[int, int], int] = {}
            for r in m_gt.rests:
                rk = (r.duration.numerator, r.duration.denominator)
                r_gt[rk] = r_gt.get(rk, 0) + 1
            inter = _multiset_intersection_size(r_pred, r_gt)
            if inter == 0:
                return 0.0
            dice = (2.0 * inter) / r_total
    elif n_p == 0 or n_g == 0:
        return 0.0
    else:
        c_pred: dict[tuple[int, int, int], int] = {}
        for n in m_pred.notes:
            nk = (n.midi, n.duration.numerator, n.duration.denominator)
            c_pred[nk] = c_pred.get(nk, 0) + 1
        c_gt: dict[tuple[int, int, int], int] = {}
        for n in m_gt.notes:
            nk = (n.midi, n.duration.numerator, n.duration.denominator)
            c_gt[nk] = c_gt.get(nk, 0) + 1
        inter = _multiset_intersection_size(c_pred, c_gt)
        if inter == 0:
            return 0.0
        dice = (2.0 * inter) / total
    if dice <= 0.0:
        return 0.0
    bar_match = (
        0.3
        if (
            m_pred.barline_left == m_gt.barline_left
            and m_pred.barline_right == m_gt.barline_right
            and m_pred.repeat_start == m_gt.repeat_start
            and m_pred.repeat_end == m_gt.repeat_end
            and m_pred.volta == m_gt.volta
        )
        else 0.0
    )
    return 0.7 * dice + bar_match


def _precompute_measure_align_sigs(
    measures: Sequence[CERMeasure],
) -> list[
    tuple[
        dict[tuple[int, int, int], int],
        int,
        dict[tuple[int, int], int] | None,
        int,
        tuple[str, str, bool, bool, str | None],
    ]
]:
    sigs = []
    for m in measures:
        n_len = len(m.notes)
        if n_len > 0:
            nc: dict[tuple[int, int, int], int] = {}
            for n in m.notes:
                nk = (n.midi, n.duration.numerator, n.duration.denominator)
                nc[nk] = nc.get(nk, 0) + 1
            rc = None
            r_len = 0
        else:
            nc = {}
            r_len = len(m.rests)
            if r_len > 0:
                rc = {}
                for r in m.rests:
                    rk = (r.duration.numerator, r.duration.denominator)
                    rc[rk] = rc.get(rk, 0) + 1
            else:
                rc = None
        bar = (m.barline_left, m.barline_right, m.repeat_start, m.repeat_end, m.volta)
        sigs.append((nc, n_len, rc, r_len, bar))
    return sigs


def align_measures(
    pred_measures: Sequence[CERMeasure],
    gt_measures: Sequence[CERMeasure],
    gap_penalty: float = 0.25,
) -> list[tuple[int | None, int | None]]:
    """Stage 1: Needleman-Wunsch DP alignment over measures."""
    n = len(pred_measures)
    m = len(gt_measures)
    if n == 0 and m == 0:
        return []
    if n == 0:
        return [(None, j) for j in range(m)]
    if m == 0:
        return [(i, None) for i in range(n)]

    p_sigs = _precompute_measure_align_sigs(pred_measures)
    g_sigs = _precompute_measure_align_sigs(gt_measures)
    inter_fn = _multiset_intersection_size

    dp = [[0.0] * (m + 1) for _ in range(n + 1)]
    bt = [[0] * (m + 1) for _ in range(n + 1)]  # 0=diag, 1=up (pred gap), 2=left (gt gap)

    for i in range(1, n + 1):
        dp[i][0] = -gap_penalty * i
        bt[i][0] = 1
    dp0 = dp[0]
    bt0 = bt[0]
    for j in range(1, m + 1):
        dp0[j] = -gap_penalty * j
        bt0[j] = 2

    for i in range(1, n + 1):
        p_nc, p_nlen, p_rc, p_rlen, p_bar = p_sigs[i - 1]
        dp_prev = dp[i - 1]
        dp_curr = dp[i]
        bt_curr = bt[i]
        for j in range(1, m + 1):
            g_nc, g_nlen, g_rc, g_rlen, g_bar = g_sigs[j - 1]
            tot_n = p_nlen + g_nlen
            if tot_n == 0:
                tot_r = p_rlen + g_rlen
                if tot_r == 0:
                    sim = 0.7 + (0.3 if p_bar == g_bar else 0.0)
                elif p_rlen == 0 or g_rlen == 0:
                    sim = 0.0
                else:
                    inter = inter_fn(p_rc, g_rc)  # type: ignore[arg-type]
                    if inter == 0:
                        sim = 0.0
                    else:
                        sim = 0.7 * ((2.0 * inter) / tot_r) + (0.3 if p_bar == g_bar else 0.0)
            elif p_nlen == 0 or g_nlen == 0:
                sim = 0.0
            else:
                inter = inter_fn(p_nc, g_nc)
                if inter == 0:
                    sim = 0.0
                else:
                    sim = 0.7 * ((2.0 * inter) / tot_n) + (0.3 if p_bar == g_bar else 0.0)

            diag = dp_prev[j - 1] + sim
            up = dp_prev[j] - gap_penalty
            left = dp_curr[j - 1] - gap_penalty
            if diag >= up and diag >= left:
                dp_curr[j] = diag
                bt_curr[j] = 0
            elif up >= left:
                dp_curr[j] = up
                bt_curr[j] = 1
            else:
                dp_curr[j] = left
                bt_curr[j] = 2

    aligned: list[tuple[int | None, int | None]] = []
    i, j = n, m
    while i > 0 or j > 0:
        move = bt[i][j]
        if i > 0 and j > 0 and move == 0:
            aligned.append((i - 1, j - 1))
            i -= 1
            j -= 1
        elif i > 0 and (j == 0 or move == 1):
            aligned.append((i - 1, None))
            i -= 1
        else:
            aligned.append((None, j - 1))
            j -= 1
    aligned.reverse()
    return aligned


def _hungarian_max_weight(weights: list[list[int]]) -> list[int]:
    """Exact Kuhn-Munkres (Hungarian) algorithm for maximum-weight assignment.

    Given an R x C non-negative integer matrix, returns assignment[r] = c
    (or -1 if row r is unmatched when R > C).
    """
    n_rows = len(weights)
    if n_rows == 0:
        return []
    n_cols = len(weights[0])
    if n_cols == 0:
        return [-1] * n_rows

    size = max(n_rows, n_cols)
    max_w = max((w for row in weights for w in row), default=0)

    # Convert to square minimization matrix of size x size
    cost = [[max_w] * size for _ in range(size)]
    for r in range(n_rows):
        for c in range(n_cols):
            cost[r][c] = max_w - weights[r][c]

    u = [0] * (size + 1)
    v = [0] * (size + 1)
    p = [0] * (size + 1)
    way = [0] * (size + 1)

    for i in range(1, size + 1):
        p[0] = i
        j0 = 0
        minv = [10**18] * (size + 1)
        used = [False] * (size + 1)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = 10**18
            j1 = 0
            for j in range(1, size + 1):
                if not used[j]:
                    cur = cost[i0 - 1][j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            for j in range(size + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break

    row_to_col = [-1] * n_rows
    for j in range(1, size + 1):
        if p[j] != 0 and p[j] <= n_rows and j <= n_cols:
            row_to_col[p[j] - 1] = j - 1
    return row_to_col


def _optimal_voice_bijection(
    pred_notes: Sequence[CERNote],
    gt_notes: Sequence[CERNote],
    pred_rests: Sequence[CERRest],
    gt_rests: Sequence[CERRest],
) -> dict[str, str]:
    """Solve optimal voice-ID bijection pi: V_pred <-> V_gt maximizing matched events."""
    v_pred_set = {n.voice for n in pred_notes}
    if pred_rests:
        v_pred_set.update(r.voice for r in pred_rests)
    if not v_pred_set:
        return {}
    v_gt_set = {n.voice for n in gt_notes}
    if gt_rests:
        v_gt_set.update(r.voice for r in gt_rests)
    if not v_gt_set:
        return {}
    if len(v_pred_set) == 1 and len(v_gt_set) == 1:
        return {next(iter(v_pred_set)): next(iter(v_gt_set))}

    v_pred = sorted(v_pred_set)
    v_gt = sorted(v_gt_set)

    pred_by_v: dict[str, dict[Hashable, int]] = {v: {} for v in v_pred}
    for n in pred_notes:
        d = pred_by_v[n.voice]
        sig = (
            n.onset.numerator,
            n.onset.denominator,
            n.duration.numerator,
            n.duration.denominator,
            n.step,
            n.alter,
            n.octave,
            n.grace,
            n.tuplet,
            n.cue,
        )
        d[sig] = d.get(sig, 0) + 1
    for r in pred_rests:
        d = pred_by_v[r.voice]
        sig = ("R", r.onset.numerator, r.onset.denominator, r.duration.numerator, r.duration.denominator)
        d[sig] = d.get(sig, 0) + 1

    gt_by_v: dict[str, dict[Hashable, int]] = {v: {} for v in v_gt}
    for n in gt_notes:
        d = gt_by_v[n.voice]
        sig = (
            n.onset.numerator,
            n.onset.denominator,
            n.duration.numerator,
            n.duration.denominator,
            n.step,
            n.alter,
            n.octave,
            n.grace,
            n.tuplet,
            n.cue,
        )
        d[sig] = d.get(sig, 0) + 1
    for r in gt_rests:
        d = gt_by_v[r.voice]
        sig = ("R", r.onset.numerator, r.onset.denominator, r.duration.numerator, r.duration.denominator)
        d[sig] = d.get(sig, 0) + 1

    weights = [
        [_multiset_intersection_size(pred_by_v[vp], gt_by_v[vg]) for vg in v_gt]
        for vp in v_pred
    ]
    assignment = _hungarian_max_weight(weights)
    mapping: dict[str, str] = {}
    for idx, col in enumerate(assignment):
        if col >= 0:
            mapping[v_pred[idx]] = v_gt[col]
        else:
            mapping[v_pred[idx]] = f"__unmatched_pred_{v_pred[idx]}"
    return mapping


def _measure_stream_sums(m: CERMeasure) -> dict[tuple[int, str], Fraction]:
    """Compute beat sums per (staff, voice) stream in a measure."""
    by_sv: dict[tuple[int, str], Fraction] = defaultdict(Fraction)
    for n in m.notes:
        if not n.is_chord and not n.grace:
            by_sv[(n.staff, n.voice)] += n.duration
    for r in m.rests:
        by_sv[(r.staff, r.voice)] += r.duration
    for f in m.forwards:
        if f.voice is not None and (f.staff, f.voice) in by_sv:
            by_sv[(f.staff, f.voice)] += f.duration
    return by_sv


def _is_gt_bsvr_exempt(mg: CERMeasure, gt_part_len: int = 1) -> bool:
    """Return True if a GT measure is legitimately exempt from full-measure beat-sum checks."""
    if mg.is_implicit or mg.is_senza_misura:
        return True
    if gt_part_len >= 2 and mg.index in (0, gt_part_len - 1):
        gt_by_sv = _measure_stream_sums(mg)
        non_zero = [(staff, dur_sum) for (staff, _v), dur_sum in gt_by_sv.items() if dur_sum > 0]
        if non_zero:
            all_partial = True
            for staff, dur_sum in non_zero:
                ctx = mg.contexts.get(staff) or next(iter(mg.contexts.values()), CERContext())
                expected = Fraction(ctx.time_num, ctx.time_den)
                if dur_sum >= expected:
                    all_partial = False
                    break
            if all_partial:
                return True
    return False


def _measure_bsvr_counts(
    mp: CERMeasure,
    mg: CERMeasure | None = None,
    *,
    gt_part_len: int = 1,
    standalone: bool = False,
) -> tuple[int, int]:
    """Return (valid_streams, total_streams) for one predicted measure.

    When aligned to GT (standalone=False), exemption is determined strictly by
    the aligned GT measure (preventing gaming via spurious implicit="yes").
    Non-exempt completely empty predicted measures count as invalid (0/1)
    unless the aligned GT measure is also empty.
    """
    if standalone:
        if mp.is_implicit or mp.is_senza_misura:
            return 0, 0
    else:
        if mg is not None and _is_gt_bsvr_exempt(mg, gt_part_len=gt_part_len):
            return 0, 0

    if len(mp.notes) == 0 and len(mp.rests) == 0:
        if not standalone and mg is not None and len(mg.notes) == 0 and len(mg.rests) == 0:
            return 0, 0
        if standalone:
            return 0, 1
        return 0, 1

    by_sv = _measure_stream_sums(mp)
    valid = 0
    total = 0
    for (staff, _voice), dur_sum in by_sv.items():
        if dur_sum == 0:
            continue
        ctx = mp.contexts.get(staff) or next(iter(mp.contexts.values()), CERContext())
        expected = Fraction(ctx.time_num, ctx.time_den)
        total += 1
        if dur_sum == expected:
            valid += 1
    if total == 0:
        if not standalone and mg is not None and len(mg.notes) == 0 and len(mg.rests) == 0:
            return 0, 0
        return 0, 1
    return valid, total


def _compute_bsvr_counts(measures: Sequence[CERMeasure]) -> tuple[int, int]:
    """Return (valid_streams, total_streams) for standalone Beat-Sum Validity Rate."""
    valid = 0
    total = 0
    for m in measures:
        v_i, t_i = _measure_bsvr_counts(m, standalone=True)
        valid += v_i
        total += t_i
    return valid, total


def _compute_bsvr(measures: Sequence[CERMeasure]) -> float:
    """Beat-Sum Validity Rate across predicted (measure, staff, voice) streams."""
    valid, total = _compute_bsvr_counts(measures)
    if total == 0:
        return 1.0
    return valid / total


def _measure_end_and_pad_flag(m: CERMeasure, nom_len: Fraction) -> tuple[Fraction, bool]:
    """Return ``(max_end, is_empty_or_full_rest_pad)`` for a measure."""
    has_non_grace_notes = False
    max_end = _FRAC_ZERO
    for n in m.notes:
        if not n.grace:
            has_non_grace_notes = True
            end = n.onset + n.duration
            if end > max_end:
                max_end = end
    for r in m.rests:
        end = r.onset + r.duration
        if end > max_end:
            max_end = end
    for f in m.forwards:
        end = f.onset + f.duration
        if end > max_end:
            max_end = end
    if max_end <= _FRAC_ZERO:
        return _FRAC_ZERO, True
    is_full_rest_pad = (
        not has_non_grace_notes
        and not m.forwards
        and bool(m.rests)
        and (any(r.is_full_measure for r in m.rests) or max_end >= nom_len)
    )
    return max_end, is_full_rest_pad


def _compute_synchronized_measure_timing(
    score: CERScore,
) -> tuple[
    dict[tuple[str, int], Fraction],
    dict[tuple[str, int], Fraction],
    dict[tuple[str, int], Fraction],
    dict[tuple[str, int], bool],
    dict[str, int],
    dict[int, Fraction],
    dict[int, bool],
]:
    """Precompute per-(base_part, m_idx) and score-wide synchronized measure timing."""
    base_m_nominal: dict[tuple[str, int], Fraction] = {}
    base_m_actual: dict[tuple[str, int], Fraction] = {}
    base_m_nonpad_actual: dict[tuple[str, int], Fraction] = {}
    base_m_partial_flag: dict[tuple[str, int], bool] = {}
    base_m_max_idx: dict[str, int] = {}
    idx_nonpad_actual: dict[int, Fraction] = {}
    idx_partial_flag: dict[int, bool] = {}

    for m in score.measures:
        bpid = _base_part_id(m.part_id)
        key_bm = (bpid, m.index)
        if m.index > base_m_max_idx.get(bpid, -1):
            base_m_max_idx[bpid] = m.index
        if key_bm not in base_m_nominal:
            ctx0 = m.contexts.get(1) or next(iter(m.contexts.values()), CERContext())
            base_m_nominal[key_bm] = Fraction(ctx0.time_num, ctx0.time_den)
        if m.is_implicit or m.is_senza_misura:
            base_m_partial_flag[key_bm] = True
            idx_partial_flag[m.index] = True
        max_end, is_pad = _measure_end_and_pad_flag(m, base_m_nominal[key_bm])
        prev_act = base_m_actual.get(key_bm)
        if prev_act is None or max_end > prev_act:
            base_m_actual[key_bm] = max_end
        if not is_pad:
            prev_np = base_m_nonpad_actual.get(key_bm)
            if prev_np is None or max_end > prev_np:
                base_m_nonpad_actual[key_bm] = max_end
            prev_idx_np = idx_nonpad_actual.get(m.index)
            if prev_idx_np is None or max_end > prev_idx_np:
                idx_nonpad_actual[m.index] = max_end

    return (
        base_m_nominal,
        base_m_actual,
        base_m_nonpad_actual,
        base_m_partial_flag,
        base_m_max_idx,
        idx_nonpad_actual,
        idx_partial_flag,
    )


def _resolve_effective_measure_length(
    m: CERMeasure,
    bpid: str,
    base_m_nominal: Mapping[tuple[str, int], Fraction],
    base_m_actual: Mapping[tuple[str, int], Fraction],
    base_m_nonpad_actual: Mapping[tuple[str, int], Fraction],
    base_m_partial_flag: Mapping[tuple[str, int], bool],
    base_m_max_idx: Mapping[str, int],
    idx_nonpad_actual: Mapping[int, Fraction],
    idx_partial_flag: Mapping[int, bool],
) -> tuple[Fraction, bool, Fraction]:
    """Return ``(m_len, is_partial_bar, eff_act)`` for measure ``m``."""
    key_bm = (bpid, m.index)
    nom_len = base_m_nominal[key_bm]
    part_act = base_m_actual.get(key_bm, _FRAC_ZERO)
    base_np = base_m_nonpad_actual.get(key_bm, _FRAC_ZERO)
    shared_act = idx_nonpad_actual.get(m.index, _FRAC_ZERO)

    if m.index == 0:
        eff_act = shared_act if shared_act > _FRAC_ZERO else part_act
        is_partial_bar = (
            idx_partial_flag.get(0, False)
            or base_m_partial_flag.get(key_bm, False)
            or (base_m_max_idx.get(bpid, 0) >= 1 and _FRAC_ZERO < eff_act < nom_len)
        )
    else:
        _, m_is_pad = _measure_end_and_pad_flag(m, nom_len)
        if base_np > _FRAC_ZERO:
            eff_act = base_np
        elif m_is_pad and shared_act > _FRAC_ZERO:
            eff_act = shared_act
        else:
            eff_act = part_act
        is_partial_bar = (
            base_m_partial_flag.get(key_bm, False)
            or (m_is_pad and idx_partial_flag.get(m.index, False))
            or (
                base_m_max_idx.get(bpid, 0) >= 1
                and m.index == base_m_max_idx[bpid]
                and _FRAC_ZERO < eff_act < nom_len
            )
        )
    m_len = eff_act if (is_partial_bar and eff_act > _FRAC_ZERO) else nom_len
    return m_len, is_partial_bar, eff_act


def _extract_sounding_event_counts(
    score: CERScore,
    forced_measure_lens: Mapping[tuple[str, int], Fraction] | None = None,
    timing: tuple[
        dict[tuple[str, int], Fraction],
        dict[tuple[str, int], Fraction],
        dict[tuple[str, int], Fraction],
        dict[tuple[str, int], bool],
        dict[str, int],
        dict[int, Fraction],
        dict[int, bool],
    ]
    | None = None,
) -> tuple[dict[tuple[int, int, int, int, int], int], int]:
    """Fast internal variant of _extract_sounding_events using 5-int tuple keys."""
    events: dict[tuple[int, int, int, int, int], int] = {}
    total_events = 0

    if timing is None:
        timing = _compute_synchronized_measure_timing(score)

    part_offset: dict[str, Fraction] = {}
    notes_by_base: dict[str, list[tuple[Fraction, int, CERNote]]] = defaultdict(list)

    for m in score.measures:
        bpid = _base_part_id(m.part_id)
        m_start = part_offset.get(m.part_id, _FRAC_ZERO)
        m_len, _, _ = _resolve_effective_measure_length(m, bpid, *timing)
        if forced_measure_lens is not None:
            fl = forced_measure_lens.get((m.part_id, m.index))
            if fl is not None:
                m_len = fl

        if m.notes:
            nb = notes_by_base[bpid]
            m_idx = m.index
            for n in m.notes:
                if not n.grace:
                    nb.append((m_start + n.onset, m_idx, n))

        part_offset[m.part_id] = m_start + m_len

    for bpid, note_entries in notes_by_base.items():
        note_entries.sort(key=lambda item: (item[0], item[1], 0 if item[2].tie_stop else 1))
        active_ties: dict[tuple[str, str, int], tuple[Fraction, Fraction]] = {}

        for abs_onset, _m_idx, n in note_entries:
            key = (bpid, n.voice, n.midi)
            if n.tie_stop and key in active_ties:
                start_on, acc_dur = active_ties[key]
                end_on = start_on + acc_dur
                if end_on == abs_onset:
                    active_ties.pop(key)
                    total_dur = acc_dur + n.duration
                    if n.tie_start:
                        active_ties[key] = (start_on, total_dur)
                    else:
                        ek = (n.midi, start_on.numerator, start_on.denominator, total_dur.numerator, total_dur.denominator)
                        events[ek] = events.get(ek, 0) + 1
                        total_events += 1
                    continue
                if end_on < abs_onset:
                    active_ties.pop(key)
                    ek = (n.midi, start_on.numerator, start_on.denominator, acc_dur.numerator, acc_dur.denominator)
                    events[ek] = events.get(ek, 0) + 1
                    total_events += 1

            if n.tie_start:
                if key in active_ties:
                    old_start, old_dur = active_ties.pop(key)
                    ek = (n.midi, old_start.numerator, old_start.denominator, old_dur.numerator, old_dur.denominator)
                    events[ek] = events.get(ek, 0) + 1
                    total_events += 1
                active_ties[key] = (abs_onset, n.duration)
            else:
                ek = (n.midi, abs_onset.numerator, abs_onset.denominator, n.duration.numerator, n.duration.denominator)
                events[ek] = events.get(ek, 0) + 1
                total_events += 1

        for (_, _, midi), (start_on, acc_dur) in active_ties.items():
            ek = (midi, start_on.numerator, start_on.denominator, acc_dur.numerator, acc_dur.denominator)
            events[ek] = events.get(ek, 0) + 1
            total_events += 1

    return events, total_events


def _extract_sounding_events(
    score: CERScore,
    forced_measure_lens: Mapping[tuple[str, int], Fraction] | None = None,
) -> Counter[Hashable]:
    """Resolve ties and unroll measure onsets into sounding MIDI events.

    - Uses actual duration for implicit/senza-misura/partial measures.
    - Keys cross-staff ties by canonical base part_id (stripping '_sN') so
      cross-staff ties in grand-staff parts chain cleanly.
    - Requires contiguous onset (start_on + acc_dur == abs_onset) to chain tie_stop.
    - Flushes overwritten active ties instead of dropping the earlier note.
    """
    events: Counter[Hashable] = Counter()

    # Compute synchronized measure durations per (base_part_id, measure_index) and score-wide
    timing = _compute_synchronized_measure_timing(score)

    # Compute cumulative measure start offsets per part_id
    part_offset: dict[str, Fraction] = defaultdict(Fraction)
    notes_by_base: dict[str, list[tuple[Fraction, int, CERNote]]] = defaultdict(list)

    for m in score.measures:
        bpid = _base_part_id(m.part_id)
        m_start = part_offset[m.part_id]
        m_len, _, _ = _resolve_effective_measure_length(m, bpid, *timing)
        if forced_measure_lens is not None and (m.part_id, m.index) in forced_measure_lens:
            m_len = forced_measure_lens[(m.part_id, m.index)]

        for n in m.notes:
            if n.grace:
                continue
            notes_by_base[bpid].append((m_start + n.onset, m.index, n))

        part_offset[m.part_id] = m_start + m_len

    # Process notes per base part in chronological order so cross-staff ties chain in any direction
    for bpid, note_entries in notes_by_base.items():
        note_entries.sort(key=lambda item: (item[0], item[1], 0 if item[2].tie_stop else 1))
        active_ties: dict[tuple[str, str, int], tuple[Fraction, Fraction]] = {}

        for abs_onset, _m_idx, n in note_entries:
            key = (bpid, n.voice, n.midi)
            if n.tie_stop and key in active_ties:
                start_on, acc_dur = active_ties[key]
                if start_on + acc_dur == abs_onset:
                    active_ties.pop(key)
                    total_dur = acc_dur + n.duration
                    if n.tie_start:
                        active_ties[key] = (start_on, total_dur)
                    else:
                        events[(n.midi, start_on, total_dur)] += 1
                    continue
                # Non-contiguous tie_stop: flush stale active tie if it ended earlier
                if start_on + acc_dur < abs_onset:
                    active_ties.pop(key)
                    events[(n.midi, start_on, acc_dur)] += 1

            if n.tie_start:
                if key in active_ties:
                    old_start, old_dur = active_ties.pop(key)
                    events[(n.midi, old_start, old_dur)] += 1
                active_ties[key] = (abs_onset, n.duration)
            else:
                events[(n.midi, abs_onset, n.duration)] += 1

        for (_, _, midi), (start_on, acc_dur) in active_ties.items():
            events[(midi, start_on, acc_dur)] += 1

    return events


def _has_repetition_loop(
    pred_measures: Sequence[CERMeasure],
    gt_measures: Sequence[CERMeasure],
    alignment: Sequence[tuple[int | None, int | None]] | None = None,
    part_match_map: dict[str, str] | None = None,
) -> bool:
    """Detect runaway decoder repetition loops while sparing genuine musical ostinatos.

    Flags a predicted part stream when a non-empty measure n-gram
    (2 <= n <= min(8, len // 3)) repeats >= 3x consecutively and either:
      - extends beyond the corresponding GT repetition with runaway length inflation, or
      - is absent in GT and is NOT explained by a genuine GT ostinato (either high
        aligned measure similarity >= 0.70 or a matching >= 3x consecutive n-gram
        ostinato structure in GT without runaway measure inflation).
    """
    def _sig(m: CERMeasure) -> tuple[tuple[int, Fraction], ...]:
        return tuple(sorted((n.midi, n.duration) for n in m.notes))

    def _group_by_part(
        measures: Sequence[CERMeasure],
    ) -> list[tuple[str, list[tuple[int, CERMeasure]]]]:
        grouped: dict[str, list[tuple[int, CERMeasure]]] = {}
        order: list[str] = []
        for idx, m in enumerate(measures):
            if m.part_id not in grouped:
                grouped[m.part_id] = []
                order.append(m.part_id)
            grouped[m.part_id].append((idx, m))
        return [(pid, grouped[pid]) for pid in order]

    def _has_any_triple(sigs: Sequence[tuple[tuple[int, Fraction], ...]], n_gram: int) -> bool:
        if len(sigs) < 3 * n_gram:
            return False
        for i in range(len(sigs) - 3 * n_gram + 1):
            chunk = tuple(sigs[i : i + n_gram])
            if not any(chunk):
                continue
            if (
                tuple(sigs[i + n_gram : i + 2 * n_gram]) == chunk
                and tuple(sigs[i + 2 * n_gram : i + 3 * n_gram]) == chunk
            ):
                return True
        return False

    def _max_chunk_run(
        sigs: Sequence[tuple[tuple[int, Fraction], ...]],
        chunk: tuple[tuple[tuple[int, Fraction], ...], ...],
        n_gram: int,
    ) -> int:
        best = 0
        for i in range(len(sigs) - n_gram + 1):
            if tuple(sigs[i : i + n_gram]) == chunk:
                reps = 1
                while (
                    i + (reps + 1) * n_gram <= len(sigs)
                    and tuple(sigs[i + reps * n_gram : i + (reps + 1) * n_gram]) == chunk
                ):
                    reps += 1
                if reps > best:
                    best = reps
        return best

    pred_parts = _group_by_part(pred_measures)
    gt_parts = _group_by_part(gt_measures)
    gt_parts_by_id: dict[str, list[tuple[int, CERMeasure]]] = dict(gt_parts)

    # Map global pred measure index -> aligned global gt measure index (or None)
    pred_to_gt: dict[int, int | None] = {}
    if alignment is not None:
        for p_idx, g_idx in alignment:
            if p_idx is not None:
                pred_to_gt[p_idx] = g_idx

    all_gt_sigs = [_sig(m) for m in gt_measures]

    for p_part_idx, (pid, p_items) in enumerate(pred_parts):
        if len(p_items) < 6:
            continue
        p_sigs = [_sig(m) for _, m in p_items]
        if part_match_map is not None and pid in part_match_map:
            matched_gid = part_match_map[pid]
            g_items = gt_parts_by_id.get(matched_gid, [])
            g_sigs = [_sig(m) for _, m in g_items]
        elif part_match_map is not None:
            g_items = []
            g_sigs = []
        elif p_part_idx < len(gt_parts):
            g_items = gt_parts[p_part_idx][1]
            g_sigs = [_sig(m) for _, m in g_items]
        else:
            g_items = []
            g_sigs = all_gt_sigs
        gt_part_len = len(g_sigs)

        max_n = min(8, len(p_sigs) // 3)
        for n_gram in range(2, max_n + 1):
            if len(p_sigs) < 3 * n_gram:
                continue
            gt_triples = {
                tuple(g_sigs[k : k + 3 * n_gram])
                for k in range(max(0, len(g_sigs) - 3 * n_gram + 1))
            }
            gt_has_ostinato = _has_any_triple(g_sigs, n_gram)
            runaway_len = (
                gt_part_len > 0
                and len(p_sigs) > max(gt_part_len + 1, int(1.25 * gt_part_len))
            )

            for i in range(len(p_sigs) - 3 * n_gram + 1):
                chunk = tuple(p_sigs[i : i + n_gram])
                if not any(chunk):  # ignore all-empty measures
                    continue
                if not (
                    tuple(p_sigs[i + n_gram : i + 2 * n_gram]) == chunk
                    and tuple(p_sigs[i + 2 * n_gram : i + 3 * n_gram]) == chunk
                ):
                    continue

                triple = tuple(p_sigs[i : i + 3 * n_gram])
                if triple in gt_triples:
                    # Exact GT ostinato; only flag if pred runs away far beyond GT's run
                    if runaway_len:
                        pred_reps = 3
                        while (
                            i + (pred_reps + 1) * n_gram <= len(p_sigs)
                            and tuple(
                                p_sigs[i + pred_reps * n_gram : i + (pred_reps + 1) * n_gram]
                            )
                            == chunk
                        ):
                            pred_reps += 1
                        gt_reps = _max_chunk_run(g_sigs, chunk, n_gram)
                        if pred_reps > gt_reps:
                            return True
                    continue

                # Candidate loop not verbatim in GT: distinguish genuine ostinato from loop
                span_len = 3 * n_gram
                no_measure_inflation = gt_part_len > 0 and len(p_sigs) <= max(
                    gt_part_len, int(1.25 * gt_part_len)
                )

                aligned_count = 0
                sim_sum = 0.0
                for offset in range(span_len):
                    p_global_idx, p_meas = p_items[i + offset]
                    if alignment is not None:
                        g_global_idx = pred_to_gt.get(p_global_idx)
                        g_meas = gt_measures[g_global_idx] if g_global_idx is not None else None
                    elif i + offset < len(g_items):
                        g_meas = g_items[i + offset][1]
                    else:
                        g_meas = None
                    if g_meas is not None:
                        aligned_count += 1
                        sim_sum += _measure_similarity(p_meas, g_meas)

                aligned_frac = aligned_count / span_len
                mean_sim = sim_sum / span_len

                # Genuine ostinato with minor read error or subtle GT variation
                if aligned_frac >= (5.0 / 6.0) and (
                    (mean_sim >= 0.70 and no_measure_inflation)
                    or (gt_has_ostinato and no_measure_inflation)
                ):
                    continue

                return True
    return False


def _measure_transcribe_cost(m: CERMeasure) -> float:
    """Baseline manual transcription cost in NEU for a single GT measure."""
    n_notes = len(m.notes)
    n_rests = len(m.rests)
    n_expr = len(m.directions) + sum(len(n.articulations) + len(n.lyrics) for n in m.notes)
    if n_notes == 0 and n_rests == 0 and n_expr == 0:
        return 0.0
    return 2.5 * n_notes + 1.0 * n_rests + 0.5 * n_expr


_SYSTEM_LEVEL_DIRECTION_KINDS: tuple[str, ...] = ("tempo", "rehearsal", "words")


def _prune_empty_gt_parts(gt: CERScore) -> CERScore:
    """Prune completely empty GT parts (0 notes across all measures) when GT has notes.

    Prevents hidden/tacet empty staves from inflating m_gt, MER, wFPP, or
    triggering false structural_collapse while preserving empty/negative control pages.
    Hoists system-level directions (tempo, rehearsal, and system-level words on
    measure 1 or matching measure numbers) from pruned parts onto the first
    surviving non-empty part without duplication.
    """
    if gt.total_notes == 0:
        return gt

    part_has_notes: dict[str, bool] = {}
    for m in gt.measures:
        if m.part_id not in part_has_notes:
            part_has_notes[m.part_id] = False
        if len(m.notes) > 0:
            part_has_notes[m.part_id] = True

    if all(part_has_notes.values()):
        return gt

    kept_parts = tuple(pid for pid in gt.parts if part_has_notes.get(pid, False))
    kept_set = set(kept_parts)
    first_kept_pid = kept_parts[0]

    first_kept_measures = [m for m in gt.measures if m.part_id == first_kept_pid]
    first_kept_by_num_idx: dict[tuple[str, int], int] = {}
    first_kept_by_num: dict[str, int] = {}
    first_kept_by_idx: dict[int, int] = {}
    for k_pos, km in enumerate(first_kept_measures):
        first_kept_by_num_idx.setdefault((km.number, km.index), k_pos)
        first_kept_by_num.setdefault(km.number, k_pos)
        first_kept_by_idx.setdefault(km.index, k_pos)

    def _dir_dedup_key(
        d: CERDirection, staff: int
    ) -> tuple[str, str, int, Fraction, Fraction | None]:
        norm_val = _norm_text_for_cer(d.value, is_words=(d.kind == "words"))
        return (d.kind, norm_val, staff, d.onset, d.end_onset)

    hoisted_by_pos: dict[int, list[CERDirection]] = defaultdict(list)
    seen_by_pos: dict[int, set[tuple[str, str, int, Fraction, Fraction | None]]] = {
        k_pos: {_dir_dedup_key(d, d.staff) for d in km.directions}
        for k_pos, km in enumerate(first_kept_measures)
    }

    for m in gt.measures:
        if m.part_id in kept_set or not m.directions:
            continue
        for d in m.directions:
            if d.kind not in _SYSTEM_LEVEL_DIRECTION_KINDS or not _is_system_direction(d):
                continue
            target_pos: int | None = None
            if (m.number, m.index) in first_kept_by_num_idx:
                target_pos = first_kept_by_num_idx[(m.number, m.index)]
            elif m.number in first_kept_by_num:
                target_pos = first_kept_by_num[m.number]
            elif (
                d.kind in ("tempo", "rehearsal") or m.index == 0 or m.number == "1"
            ) and m.index in first_kept_by_idx:
                target_pos = first_kept_by_idx[m.index]
            if target_pos is None:
                continue

            target_m = first_kept_measures[target_pos]
            target_staff = (
                1
                if (1 in target_m.contexts or not target_m.contexts)
                else min(target_m.contexts)
            )
            hoisted_dir = d if d.staff == target_staff else replace(d, staff=target_staff)
            dk = _dir_dedup_key(hoisted_dir, target_staff)
            if dk not in seen_by_pos[target_pos]:
                seen_by_pos[target_pos].add(dk)
                hoisted_by_pos[target_pos].append(hoisted_dir)

    # Preserve local visual system break measure indices even if they were annotated on a pruned part
    break_local_indices = {
        gt.measures[b].index
        for b in gt.system_breaks
        if 0 <= b < len(gt.measures) and gt.measures[b].index > 0
    }

    new_measures: list[CERMeasure] = []
    new_breaks: list[int] = []
    first_kept_pos = 0
    for m in gt.measures:
        if m.part_id in kept_set:
            if m.index in break_local_indices:
                new_breaks.append(len(new_measures))
            if m.part_id == first_kept_pid:
                extra_dirs = hoisted_by_pos.get(first_kept_pos)
                if extra_dirs:
                    m = replace(m, directions=m.directions + tuple(extra_dirs))
                first_kept_pos += 1
            new_measures.append(m)

    return CERScore(
        parts=kept_parts,
        measures=tuple(new_measures),
        num_staves=max(1, len(kept_parts)),
        system_breaks=tuple(sorted(set(new_breaks))),
        part_info={pid: gt.part_info[pid] for pid in kept_parts if pid in gt.part_info},
        page_metadata=gt.page_metadata,
    )


def _align_parts_and_measures(
    pred_measures: Sequence[CERMeasure],
    gt_measures: Sequence[CERMeasure],
    gap_penalty: float = 0.25,
) -> tuple[list[tuple[int | None, int | None]], dict[str, str]]:
    """Stage 1: Hungarian part-level bijection + per-part Needleman-Wunsch measure DP."""
    def _group(measures: Sequence[CERMeasure]) -> list[tuple[str, list[tuple[int, CERMeasure]]]]:
        grouped: dict[str, list[tuple[int, CERMeasure]]] = {}
        order: list[str] = []
        for idx, m in enumerate(measures):
            if m.part_id not in grouped:
                grouped[m.part_id] = []
                order.append(m.part_id)
            grouped[m.part_id].append((idx, m))
        return [(pid, grouped[pid]) for pid in order]

    pred_parts = _group(pred_measures)
    gt_parts = _group(gt_measures)

    if not pred_parts and not gt_parts:
        return [], {}
    if not pred_parts:
        return [(None, g_idx) for g_idx in range(len(gt_measures))], {}
    if not gt_parts:
        return [(p_idx, None) for p_idx in range(len(pred_measures))], {}

    def _part_note_counter(items: list[tuple[int, CERMeasure]]) -> tuple[dict[tuple[int, int, int], int], int]:
        c: dict[tuple[int, int, int], int] = {}
        tot = 0
        for _, m in items:
            tot += len(m.notes)
            for n in m.notes:
                k = (n.midi, n.duration.numerator, n.duration.denominator)
                c[k] = c.get(k, 0) + 1
        return c, tot

    def _part_rest_counter(items: list[tuple[int, CERMeasure]]) -> tuple[dict[tuple[int, int], int], int]:
        c: dict[tuple[int, int], int] = {}
        tot = 0
        for _, m in items:
            tot += len(m.rests)
            for r in m.rests:
                k = (r.duration.numerator, r.duration.denominator)
                c[k] = c.get(k, 0) + 1
        return c, tot

    def _part_initial_clef(items: list[tuple[int, CERMeasure]]) -> str:
        if not items:
            return ""
        m0 = items[0][1]
        ctx0 = m0.contexts.get(1) or next(iter(m0.contexts.values()), CERContext())
        return ctx0.clef

    p_notes_t = [_part_note_counter(items) for _, items in pred_parts]
    g_notes_t = [_part_note_counter(items) for _, items in gt_parts]
    p_rests_t = [_part_rest_counter(items) for _, items in pred_parts]
    g_rests_t = [_part_rest_counter(items) for _, items in gt_parts]
    p_clefs = [_part_initial_clef(items) for _, items in pred_parts]
    g_clefs = [_part_initial_clef(items) for _, items in gt_parts]

    weights: list[list[int]] = []
    for pi in range(len(pred_parts)):
        p_nc, p_nt = p_notes_t[pi]
        p_rc, p_rt = p_rests_t[pi]
        p_cl = p_clefs[pi]
        row: list[int] = []
        for gi in range(len(gt_parts)):
            g_nc, g_nt = g_notes_t[gi]
            tot_n = p_nt + g_nt
            if tot_n > 0:
                sim = (2.0 * _multiset_intersection_size(p_nc, g_nc)) / tot_n
            else:
                g_rc, g_rt = g_rests_t[gi]
                tot_r = p_rt + g_rt
                if tot_r > 0:
                    sim = (2.0 * _multiset_intersection_size(p_rc, g_rc)) / tot_r
                else:
                    sim = 1.0
            clef_bonus = 0.05 if p_cl == g_clefs[gi] else 0.0
            pos_bonus = 0.001 if pi == gi else 0.0
            row.append(int(round((0.949 * sim + clef_bonus + pos_bonus) * 10000)))
        weights.append(row)

    assignment = _hungarian_max_weight(weights)
    matched_gt_indices: set[int] = set()
    part_match_map: dict[str, str] = {}
    alignment: list[tuple[int | None, int | None]] = []

    for pi, gi in enumerate(assignment):
        p_pid, p_items = pred_parts[pi]
        if gi >= 0:
            g_pid, g_items = gt_parts[gi]
            matched_gt_indices.add(gi)
            part_match_map[p_pid] = g_pid
            local_aln = align_measures(
                [m for _, m in p_items],
                [m for _, m in g_items],
                gap_penalty=gap_penalty,
            )
            for li, lj in local_aln:
                p_global = p_items[li][0] if li is not None else None
                g_global = g_items[lj][0] if lj is not None else None
                alignment.append((p_global, g_global))
        else:
            for p_global, _ in p_items:
                alignment.append((p_global, None))

    for gi, (_g_pid, g_items) in enumerate(gt_parts):
        if gi not in matched_gt_indices:
            for g_global, _ in g_items:
                alignment.append((None, g_global))

    return alignment, part_match_map


def _soft_match_text_lists(
    pred_items: Sequence[tuple[int, Fraction, str]],
    gt_items: Sequence[tuple[int, Fraction, str]],
    *,
    require_same_staff: bool,
    shifted_onset_factor: float,
) -> float:
    """Max-weight bipartite soft matching for textual items within an aligned measure."""
    if not pred_items or not gt_items:
        return 0.0
    n_p = len(pred_items)
    n_g = len(gt_items)
    if max(n_p, n_g) > 64:
        edges: list[tuple[float, int, int]] = []
        for i, (ps, po, pt) in enumerate(pred_items):
            for j, (gs, go, gt) in enumerate(gt_items):
                if require_same_staff and ps != gs:
                    continue
                sim = _char_sim(pt, gt)
                if sim < 0.50:
                    continue
                onset_factor = 1.0 if po == go else shifted_onset_factor
                w = onset_factor * sim
                if w > 0.0:
                    edges.append((w, i, j))
        if not edges:
            return 0.0
        edges.sort(key=lambda e: (-e[0], e[1], e[2]))
        used_p = [False] * n_p
        used_g = [False] * n_g
        soft_tp = 0.0
        matched = 0
        limit = min(n_p, n_g)
        for w, i, j in edges:
            if not used_p[i] and not used_g[j]:
                used_p[i] = True
                used_g[j] = True
                soft_tp += w
                matched += 1
                if matched >= limit:
                    break
        return soft_tp
    scale = 1_000_000
    float_w: list[list[float]] = [[0.0] * n_g for _ in range(n_p)]
    int_w: list[list[int]] = [[0] * n_g for _ in range(n_p)]
    has_any = False
    for i, (ps, po, pt) in enumerate(pred_items):
        for j, (gs, go, gt) in enumerate(gt_items):
            if require_same_staff and ps != gs:
                continue
            sim = _char_sim(pt, gt)
            if sim < 0.50:
                continue
            onset_factor = 1.0 if po == go else shifted_onset_factor
            w = onset_factor * sim
            if w > 0.0:
                float_w[i][j] = w
                int_w[i][j] = int(round(w * scale))
                has_any = True
    if not has_any:
        return 0.0
    assign = _hungarian_max_weight(int_w)
    soft_tp = 0.0
    for i, j in enumerate(assign):
        if j >= 0 and float_w[i][j] > 0.0:
            soft_tp += float_w[i][j]
    return soft_tp


def _soft_match_meta_lists(
    pred_norms: Sequence[str],
    gt_norms: Sequence[str],
) -> float:
    """Max-weight bipartite soft-CER matching (char_sim >= 0.50) for page/header metadata."""
    if not pred_norms or not gt_norms:
        return 0.0
    return _soft_match_text_lists(
        [(1, _FRAC_ZERO, s) for s in pred_norms],
        [(1, _FRAC_ZERO, s) for s in gt_norms],
        require_same_staff=False,
        shifted_onset_factor=1.0,
    )


def _collect_score_metadata_buckets(
    score: CERScore,
) -> tuple[list[str], list[str], list[str], list[str]]:
    """Extract normalized (titles, authors, copyrights, part_names) for fair grading."""
    def _clean_bucket(kind: str, raw_items: Sequence[str]) -> list[str]:
        out: list[str] = []
        seen: set[str] = set()
        for item in raw_items:
            norm = _norm_text_for_cer(item, is_words=False)
            if _is_boilerplate_metadata(kind, norm) or norm in seen:
                continue
            seen.add(norm)
            out.append(norm)
        return out

    titles = _clean_bucket("title", score.page_metadata.titles)
    authors = _clean_bucket("author", score.page_metadata.authors)
    copyrights = _clean_bucket("copyright", score.page_metadata.copyrights)

    part_names: list[str] = []
    seen_base_parts: set[str] = set()
    for pid in score.parts:
        bp = _base_part_id(pid)
        if bp in seen_base_parts:
            continue
        p_inf = score.part_info.get(pid)
        if p_inf is None:
            continue
        seen_base_parts.add(bp)
        pn = _norm_label(p_inf.part_name)
        if pn:
            part_names.append(pn)

    return titles, authors, copyrights, part_names


def _group_figured_bass_by_onset(
    fb_list: Sequence[CERFiguredBass],
) -> dict[Hashable, int]:
    """Group figured-bass events by (staff, onset) and sort figures for order/split parity."""
    grouped: dict[tuple[int, int, int], list[str]] = defaultdict(list)
    for fb in fb_list:
        key = (fb.staff, fb.onset.numerator, fb.onset.denominator)
        grouped[key].extend(fb.figures)
    out: dict[Hashable, int] = {}
    for (st, on_n, on_d), figs in grouped.items():
        fk = (st, on_n, on_d, tuple(sorted(figs)))
        out[fk] = out.get(fk, 0) + 1
    return out


def align_and_score_cer(pred: CERScore, gt: CERScore) -> CERAlignmentResult:
    """Run full 2-stage hierarchical alignment and compute all 4 OMR-NS axes."""
    gt_eff = _prune_empty_gt_parts(gt)
    # Symmetrically prune all-rest tacet parts from pred whenever GT has notes,
    # matching _prune_empty_gt_parts so rest-only tacet staves do not inflate
    # m_pred or trigger false structural_collapse (negative-control & tacet GT
    # pages with gt_eff.total_notes == 0 keep pred unpruned).
    pred_eff = _prune_empty_gt_parts(pred) if gt_eff.total_notes > 0 else pred
    n_pred_base_parts = len({_base_part_id(pid) for pid in pred_eff.parts})
    n_gt_base_parts = len({_base_part_id(pid) for pid in gt_eff.parts})
    is_runaway_explosion = (
        n_pred_base_parts > max(64, 6 * max(1, n_gt_base_parts))
        or len(pred_eff.measures) > max(600, 8 * max(1, len(gt_eff.measures)))
    )
    if is_runaway_explosion:
        alignment = [(i, None) for i in range(len(pred_eff.measures))] + [
            (None, j) for j in range(len(gt_eff.measures))
        ]
        part_match_map = {}
    else:
        alignment, part_match_map = _align_parts_and_measures(
            pred_eff.measures, gt_eff.measures, gap_penalty=0.25
        )

    gt_total_notes = gt_eff.total_notes
    gt_part_lengths: dict[str, int] = Counter(m.part_id for m in gt_eff.measures)

    matched_t1a = 0
    matched_t1b = 0
    matched_t1c = 0
    matched_rests = 0
    matched_barlines = 0
    exact_measures = 0
    ctx_matched = 0
    ctx_total = 0
    measure_ctx_mismatches = 0
    bsvr_valid = 0
    bsvr_total = 0
    volta_matched = 0
    volta_pred = 0
    volta_gt = 0
    tuplet_matched = 0
    tuplet_pred = 0
    tuplet_gt = 0
    harm_exact_matched = 0
    harm_bar_matched = 0
    harm_pred_count = 0
    harm_gt_count = 0
    c_p_harm_bag: dict[str, int] = {}
    c_g_harm_bag: dict[str, int] = {}

    # Expressive layer counters: (matched, n_pred, n_gt)
    expr_counts: dict[str, list[Any]] = {
        "ctx": [0, 0, 0],
        "art": [0, 0, 0],
        "dyn": [0, 0, 0],
        "tie_slur": [0, 0, 0],
        "text": [0.0, 0, 0],
    }

    # Per-subtype textual counters: (soft_matched, n_pred, n_gt)
    text_sub_counts: dict[str, list[Any]] = {
        "lyric": [0.0, 0, 0],
        "words": [0.0, 0, 0],
        "tempo": [0.0, 0, 0],
        "rehearsal": [0.0, 0, 0],
        "harmony": [0.0, 0, 0],
    }

    # NorthStar v0.3 extended sub-metric counters: (matched, n_pred, n_gt)
    v03_counts: dict[str, list[int]] = {
        "fb": [0, 0, 0],
        "pedal": [0, 0, 0],
        "mrep": [0, 0, 0],
        "trem": [0, 0, 0],
        "nh": [0, 0, 0],
        "slash": [0, 0, 0],
        "tr": [0, 0, 0],
    }

    def _measure_transpose(m: CERMeasure) -> CERTranspose:
        return m.transposes.get(1) or next(iter(m.transposes.values()), CERTranspose())

    total_wfpp = 0.0
    total_transcribe = 0.0
    gt_measure_matched_notes: dict[int, int] = {}

    # System-level direction buckets keyed by system-measure slot ("sys", gt_idx) or ("pred_only", mp_idx)
    sys_p_wrd: dict[tuple[str, int], list[tuple[int, Fraction, str]]] = defaultdict(list)
    sys_g_wrd: dict[tuple[str, int], list[tuple[int, Fraction, str]]] = defaultdict(list)
    sys_p_reh: dict[tuple[str, int], list[tuple[int, Fraction, str]]] = defaultdict(list)
    sys_g_reh: dict[tuple[str, int], list[tuple[int, Fraction, str]]] = defaultdict(list)
    sys_p_tmp: dict[tuple[str, int], dict[Hashable, int]] = defaultdict(dict)
    sys_g_tmp: dict[tuple[str, int], dict[Hashable, int]] = defaultdict(dict)
    sys_p_seen: dict[tuple[str, int], set[tuple[str, str, Fraction | None]]] = defaultdict(set)
    sys_g_seen: dict[tuple[str, int], set[tuple[str, str, Fraction | None]]] = defaultdict(set)
    sys_matched_slots: set[tuple[str, int]] = set()

    def _record_sys_dir(slot: tuple[str, int], d: CERDirection, *, is_pred: bool) -> None:
        seen = sys_p_seen[slot] if is_pred else sys_g_seen[slot]
        if d.kind == "words":
            norm = _norm_text_for_cer(d.value, is_words=True)
            dk: tuple[str, str, Fraction | None] = ("words", norm, d.onset)
            if dk not in seen:
                seen.add(dk)
                target = sys_p_wrd[slot] if is_pred else sys_g_wrd[slot]
                target.append((1, d.onset, norm))
        elif d.kind == "rehearsal":
            norm = _norm_text_for_cer(d.value, is_words=False)
            dk = ("rehearsal", norm, d.onset)
            if dk not in seen:
                seen.add(dk)
                target = sys_p_reh[slot] if is_pred else sys_g_reh[slot]
                target.append((1, d.onset, norm))
        elif d.kind == "tempo":
            norm = _norm_text_for_cer(d.value, is_words=False)
            dk = ("tempo", norm, None)
            if dk not in seen:
                seen.add(dk)
                tmp_map = sys_p_tmp[slot] if is_pred else sys_g_tmp[slot]
                tmp_map[norm] = 1

    # Layer 3 raw error-bucket accumulators
    err_layout = 0.0
    err_pitch = 0.0
    err_rhythm = 0.0
    err_poly = 0.0
    err_halluc = 0.0

    for p_idx, g_idx in alignment:
        mp = pred_eff.measures[p_idx] if p_idx is not None else None
        mg = gt_eff.measures[g_idx] if g_idx is not None else None

        if mg is None and mp is not None:
            # Extra hallucinated predicted measure
            if mp.volta is not None:
                volta_pred += 1
            v_m, t_m = _measure_bsvr_counts(mp, None)
            bsvr_valid += v_m
            bsvr_total += t_m
            n_local_dirs = sum(
                1
                for d in mp.directions
                if not (_is_system_direction(d) and d.kind in ("tempo", "rehearsal", "words"))
            )
            extra_edit = (
                5.0
                + 2.5 * len(mp.notes)
                + 1.0 * len(mp.rests)
                + 0.5 * (n_local_dirs + sum(len(n.lyrics) for n in mp.notes))
            )
            total_wfpp += extra_edit
            err_halluc += 1.0 + len(mp.notes) + len(mp.rests)
            expr_counts["ctx"][1] += len(mp.context_changes)
            expr_counts["art"][1] += sum(len(n.articulations) for n in mp.notes) + sum(
                len(r.articulations) for r in mp.rests
            )
            expr_counts["dyn"][1] += sum(1 for d in mp.directions if d.kind in ("dynamic", "wedge"))
            expr_counts["tie_slur"][1] += sum(
                (1 if n.tie_start else 0) + n.slur_starts for n in mp.notes
            )
            n_p_lyr_extra = sum(len(n.lyrics) for n in mp.notes)
            text_sub_counts["lyric"][1] += n_p_lyr_extra
            expr_counts["text"][1] += n_p_lyr_extra
            p_slot = ("sys", mp.index) if mp.part_id not in part_match_map else ("pred_only", mp.index)
            for d in mp.directions:
                if _is_system_direction(d) and d.kind in ("tempo", "rehearsal", "words"):
                    _record_sys_dir(p_slot, d, is_pred=True)
                    continue
                if d.kind in ("harmony", "words"):
                    text_sub_counts[d.kind][1] += 1
                    expr_counts["text"][1] += 1
                if d.kind == "harmony":
                    harm_pred_count += 1
                    c_p_harm_bag[d.value] = c_p_harm_bag.get(d.value, 0) + 1
            v03_counts["fb"][1] += sum(_group_figured_bass_by_onset(mp.figured_bass).values())
            v03_counts["pedal"][1] += len(mp.pedals)
            v03_counts["mrep"][1] += len(mp.measure_repeats)
            v03_counts["slash"][1] += len(mp.slashes)
            v03_counts["trem"][1] += sum(1 for n in mp.notes if n.tremolo is not None)
            v03_counts["nh"][1] += sum(1 for n in mp.notes if n.notehead is not None)
            tuplet_pred += sum(1 for n in mp.notes if n.tuplet is not None)
            if not _measure_transpose(mp).is_concert:
                v03_counts["tr"][1] += 1
            v03_counts["tr"][1] += sum(1 for _, t_on, _ in mp.transpose_changes if t_on > 0)
            continue

        if mg is not None and mp is None:
            # Missing GT measure
            if mg.volta is not None:
                volta_gt += 1
            m_tc = _measure_transcribe_cost(mg)
            total_transcribe += m_tc
            total_wfpp += compute_effective_measure_cost(5.0 + m_tc, m_tc)
            err_layout += 1.0 + len(mg.notes) + len(mg.rests)
            gt_measure_matched_notes[g_idx] = 0  # type: ignore[index]
            expr_counts["ctx"][2] += len(mg.context_changes)
            expr_counts["art"][2] += sum(len(n.articulations) for n in mg.notes) + sum(
                len(r.articulations) for r in mg.rests
            )
            expr_counts["dyn"][2] += sum(1 for d in mg.directions if d.kind in ("dynamic", "wedge"))
            expr_counts["tie_slur"][2] += sum(
                (1 if n.tie_start else 0) + n.slur_starts for n in mg.notes
            )
            n_g_lyr_miss = sum(len(n.lyrics) for n in mg.notes)
            text_sub_counts["lyric"][2] += n_g_lyr_miss
            expr_counts["text"][2] += n_g_lyr_miss
            g_slot = ("sys", mg.index)
            for d in mg.directions:
                if _is_system_direction(d) and d.kind in ("tempo", "rehearsal", "words"):
                    _record_sys_dir(g_slot, d, is_pred=False)
                    continue
                if d.kind in ("harmony", "words"):
                    text_sub_counts[d.kind][2] += 1
                    expr_counts["text"][2] += 1
                if d.kind == "harmony":
                    harm_gt_count += 1
                    c_g_harm_bag[d.value] = c_g_harm_bag.get(d.value, 0) + 1
            v03_counts["fb"][2] += sum(_group_figured_bass_by_onset(mg.figured_bass).values())
            v03_counts["pedal"][2] += len(mg.pedals)
            v03_counts["mrep"][2] += len(mg.measure_repeats)
            v03_counts["slash"][2] += len(mg.slashes)
            v03_counts["trem"][2] += sum(1 for n in mg.notes if n.tremolo is not None)
            v03_counts["nh"][2] += sum(1 for n in mg.notes if n.notehead is not None)
            tuplet_gt += sum(1 for n in mg.notes if n.tuplet is not None)
            if not _measure_transpose(mg).is_concert:
                v03_counts["tr"][2] += 1
            v03_counts["tr"][2] += sum(1 for _, t_on, _ in mg.transpose_changes if t_on > 0)
            continue

        assert mp is not None and mg is not None and g_idx is not None
        m_tc = _measure_transcribe_cost(mg)
        total_transcribe += m_tc

        # Barline match
        if mp.volta is not None:
            volta_pred += 1
        if mg.volta is not None:
            volta_gt += 1
        if mp.volta is not None and mp.volta == mg.volta:
            volta_matched += 1
        bar_ok = (
            mp.barline_left == mg.barline_left
            and mp.barline_right == mg.barline_right
            and mp.repeat_start == mg.repeat_start
            and mp.repeat_end == mg.repeat_end
            and mp.volta == mg.volta
        )
        if bar_ok:
            matched_barlines += 1
        else:
            err_layout += 1.0

        # Measure-level active context check (independent of pitch match)
        p_mctx = mp.contexts.get(1) or next(iter(mp.contexts.values()), CERContext())
        g_mctx = mg.contexts.get(1) or next(iter(mg.contexts.values()), CERContext())
        if p_mctx != g_mctx:
            measure_ctx_mismatches += 1

        # Stage 2: per-staff optimal voice bijection
        mp_notes = mp.notes
        mg_notes = mg.notes
        mp_rests = mp.rests
        mg_rests = mg.rests
        all_staff_1 = (
            all(n.staff == 1 for n in mp_notes)
            and all(n.staff == 1 for n in mg_notes)
            and all(r.staff == 1 for r in mp_rests)
            and all(r.staff == 1 for r in mg_rests)
        )
        if all_staff_1:
            vm1 = _optimal_voice_bijection(mp_notes, mg_notes, mp_rests, mg_rests)
            voice_map_by_staff: dict[int, dict[str, str]] = {1: vm1} if vm1 else {}
        else:
            staves = sorted(
                {n.staff for n in mp_notes}
                | {n.staff for n in mg_notes}
                | {r.staff for r in mp_rests}
                | {r.staff for r in mg_rests}
            )
            voice_map_by_staff = {}
            for s in staves:
                p_sn = [n for n in mp_notes if n.staff == s]
                g_sn = [n for n in mg_notes if n.staff == s]
                p_sr = [r for r in mp_rests if r.staff == s]
                g_sr = [r for r in mg_rests if r.staff == s]
                voice_map_by_staff[s] = _optimal_voice_bijection(p_sn, g_sn, p_sr, g_sr)

        # Tiers L1a, L1b, L1c, and spelling in a single pass over pred & gt notes
        c_p_t1a: dict[Hashable, int] = {}
        c_p_t1b: dict[Hashable, int] = {}
        c_p_spell: dict[Hashable, int] = {}
        c_p_t1c: dict[Hashable, int] = {}
        c_p_tup: dict[Hashable, int] = {}
        p_strict_with_ctx: dict[Hashable, list[CERContext]] = defaultdict(list)

        for n, ctx in zip(mp_notes, mp.note_contexts):
            on_n = n.onset.numerator
            on_d = n.onset.denominator
            du_n = n.duration.numerator
            du_d = n.duration.denominator
            ka = (n.midi, on_n, on_d)
            c_p_t1a[ka] = c_p_t1a.get(ka, 0) + 1
            kb = (n.midi, on_n, on_d, du_n, du_d, n.grace, n.tuplet)
            c_p_t1b[kb] = c_p_t1b.get(kb, 0) + 1
            ks = (n.midi, on_n, on_d, du_n, du_d, n.grace, n.tuplet, n.step, n.alter, n.octave)
            c_p_spell[ks] = c_p_spell.get(ks, 0) + 1
            mv = voice_map_by_staff.get(n.staff, {}).get(n.voice, n.voice)
            kc = (n.midi, on_n, on_d, du_n, du_d, n.grace, n.tuplet, n.step, n.alter, n.octave, n.staff, mv, n.cue)
            c_p_t1c[kc] = c_p_t1c.get(kc, 0) + 1
            if n.tuplet is not None:
                c_p_tup[kc] = c_p_tup.get(kc, 0) + 1
                tuplet_pred += 1
            p_strict_with_ctx[kc].append(ctx)

        c_g_t1a: dict[Hashable, int] = {}
        c_g_t1b: dict[Hashable, int] = {}
        c_g_spell: dict[Hashable, int] = {}
        c_g_t1c: dict[Hashable, int] = {}
        c_g_tup: dict[Hashable, int] = {}
        g_strict_with_ctx: dict[Hashable, list[CERContext]] = defaultdict(list)

        for n, ctx in zip(mg_notes, mg.note_contexts):
            on_n = n.onset.numerator
            on_d = n.onset.denominator
            du_n = n.duration.numerator
            du_d = n.duration.denominator
            ka = (n.midi, on_n, on_d)
            c_g_t1a[ka] = c_g_t1a.get(ka, 0) + 1
            kb = (n.midi, on_n, on_d, du_n, du_d, n.grace, n.tuplet)
            c_g_t1b[kb] = c_g_t1b.get(kb, 0) + 1
            ks = (n.midi, on_n, on_d, du_n, du_d, n.grace, n.tuplet, n.step, n.alter, n.octave)
            c_g_spell[ks] = c_g_spell.get(ks, 0) + 1
            kc = (n.midi, on_n, on_d, du_n, du_d, n.grace, n.tuplet, n.step, n.alter, n.octave, n.staff, n.voice, n.cue)
            c_g_t1c[kc] = c_g_t1c.get(kc, 0) + 1
            if n.tuplet is not None:
                c_g_tup[kc] = c_g_tup.get(kc, 0) + 1
                tuplet_gt += 1
            g_strict_with_ctx[kc].append(ctx)

        m_t1a = _multiset_intersection_size(c_p_t1a, c_g_t1a)
        matched_t1a += m_t1a
        m_t1b = _multiset_intersection_size(c_p_t1b, c_g_t1b)
        matched_t1b += m_t1b
        m_t1c = _multiset_intersection_size(c_p_t1c, c_g_t1c)
        matched_t1c += m_t1c
        if c_p_tup and c_g_tup:
            tuplet_matched += _multiset_intersection_size(c_p_tup, c_g_tup)
        gt_measure_matched_notes[g_idx] = m_t1c

        # Separate enharmonic spelling mismatches from polyphony/voice routing mismatches
        m_spell = _multiset_intersection_size(c_p_spell, c_g_spell)
        spell_err = max(0, m_t1b - m_spell)
        poly_err = max(0, m_spell - m_t1c)
        if gt_total_notes == 0 and len(mp_notes) > 0:
            err_halluc += float(len(mp_notes))
        else:
            err_pitch += max(0, (len(mp_notes) - m_t1a) + (len(mg_notes) - m_t1a)) + spell_err
        err_rhythm += max(0, m_t1a - m_t1b)
        err_poly += poly_err

        # Active Context State Accuracy (A_state) at every matched strict note onset
        if m_t1c > 0:
            for k, p_cnt in c_p_t1c.items():
                g_cnt = c_g_t1c.get(k)
                if g_cnt:
                    cnt = p_cnt if p_cnt < g_cnt else g_cnt
                    p_ctxs = p_strict_with_ctx[k]
                    g_ctxs = g_strict_with_ctx[k]
                    ctx_total += cnt
                    for idx_c in range(cnt):
                        if p_ctxs[idx_c] == g_ctxs[idx_c]:
                            ctx_matched += 1

        # Rest matching (Bucket A: full-measure rest canonicalized to equal-duration rest)
        if mp_rests and mg_rests:
            c_p_rest: dict[Hashable, int] = {}
            for r in mp_rests:
                rk = (r.staff, voice_map_by_staff.get(r.staff, {}).get(r.voice, r.voice), r.onset.numerator, r.onset.denominator, r.duration.numerator, r.duration.denominator)
                c_p_rest[rk] = c_p_rest.get(rk, 0) + 1
            c_g_rest: dict[Hashable, int] = {}
            for r in mg_rests:
                rk = (r.staff, r.voice, r.onset.numerator, r.onset.denominator, r.duration.numerator, r.duration.denominator)
                c_g_rest[rk] = c_g_rest.get(rk, 0) + 1
            m_rest = _multiset_intersection_size(c_p_rest, c_g_rest)
        else:
            m_rest = 0
        matched_rests += m_rest
        err_rhythm += max(0, (len(mp_rests) - m_rest) + (len(mg_rests) - m_rest))

        # Measure-Exact Rate (MER) & Aligned-GT-aware BSVR
        v_m, t_m = _measure_bsvr_counts(
            mp, mg, gt_part_len=gt_part_lengths.get(mg.part_id, 1)
        )
        bsvr_valid += v_m
        bsvr_total += t_m
        m_bsvr = (v_m / t_m) if t_m > 0 else 1.0
        if (
            bar_ok
            and m_t1c == len(mp_notes) == len(mg_notes)
            and m_rest == len(mp_rests) == len(mg_rests)
            and m_bsvr == 1.0
        ):
            exact_measures += 1

        # Expressive layers
        # 1. Mid-piece context changes
        if mp.context_changes or mg.context_changes:
            if mp.context_changes and mg.context_changes:
                c_p_ctx: dict[Hashable, int] = {}
                for cc in mp.context_changes:
                    c_p_ctx[cc] = c_p_ctx.get(cc, 0) + 1
                c_g_ctx: dict[Hashable, int] = {}
                for cc in mg.context_changes:
                    c_g_ctx[cc] = c_g_ctx.get(cc, 0) + 1
                expr_counts["ctx"][0] += _multiset_intersection_size(c_p_ctx, c_g_ctx)
            expr_counts["ctx"][1] += len(mp.context_changes)
            expr_counts["ctx"][2] += len(mg.context_changes)

        # 2. Articulations & ornaments (Bucket-A chord-member invariant: keyed on staff, mapped voice, onset, artic)
        c_p_art: dict[Hashable, int] = {}
        n_p_art = 0
        for n in mp_notes:
            if n.articulations:
                mv = voice_map_by_staff.get(n.staff, {}).get(n.voice, n.voice)
                on_n = n.onset.numerator
                on_d = n.onset.denominator
                for a in n.articulations:
                    ak = (n.staff, mv, on_n, on_d, a)
                    c_p_art[ak] = c_p_art.get(ak, 0) + 1
                    n_p_art += 1
        for r in mp_rests:
            if r.articulations:
                mv = voice_map_by_staff.get(r.staff, {}).get(r.voice, r.voice)
                on_n = r.onset.numerator
                on_d = r.onset.denominator
                for a in r.articulations:
                    ak = (r.staff, mv, on_n, on_d, a)
                    c_p_art[ak] = c_p_art.get(ak, 0) + 1
                    n_p_art += 1
        c_g_art: dict[Hashable, int] = {}
        n_g_art = 0
        for n in mg_notes:
            if n.articulations:
                on_n = n.onset.numerator
                on_d = n.onset.denominator
                for a in n.articulations:
                    ak = (n.staff, n.voice, on_n, on_d, a)
                    c_g_art[ak] = c_g_art.get(ak, 0) + 1
                    n_g_art += 1
        for r in mg_rests:
            if r.articulations:
                on_n = r.onset.numerator
                on_d = r.onset.denominator
                for a in r.articulations:
                    ak = (r.staff, r.voice, on_n, on_d, a)
                    c_g_art[ak] = c_g_art.get(ak, 0) + 1
                    n_g_art += 1
        m_art = _multiset_intersection_size(c_p_art, c_g_art) if (n_p_art and n_g_art) else 0
        expr_counts["art"][0] += m_art
        expr_counts["art"][1] += n_p_art
        expr_counts["art"][2] += n_g_art

        # 3. Dynamics & hairpins
        c_p_dyn: dict[Hashable, int] = {}
        n_p_dyn = 0
        for d in mp.directions:
            if d.kind == "dynamic" or d.kind == "wedge":
                dk = (d.kind, d.value, d.staff, d.onset.numerator, d.onset.denominator)
                c_p_dyn[dk] = c_p_dyn.get(dk, 0) + 1
                n_p_dyn += 1
        c_g_dyn: dict[Hashable, int] = {}
        n_g_dyn = 0
        for d in mg.directions:
            if d.kind == "dynamic" or d.kind == "wedge":
                dk = (d.kind, d.value, d.staff, d.onset.numerator, d.onset.denominator)
                c_g_dyn[dk] = c_g_dyn.get(dk, 0) + 1
                n_g_dyn += 1
        m_dyn = _multiset_intersection_size(c_p_dyn, c_g_dyn) if (n_p_dyn and n_g_dyn) else 0
        expr_counts["dyn"][0] += m_dyn
        expr_counts["dyn"][1] += n_p_dyn
        expr_counts["dyn"][2] += n_g_dyn

        # 4. Ties & slurs
        c_p_ts: dict[Hashable, int] = {}
        n_p_ts = 0
        for n in mp_notes:
            if n.tie_start:
                tk = ("tie", n.staff, n.onset.numerator, n.onset.denominator, n.midi)
                c_p_ts[tk] = c_p_ts.get(tk, 0) + 1
                n_p_ts += 1
            if n.slur_starts > 0:
                sk = ("slur", n.staff, n.onset.numerator, n.onset.denominator)
                c_p_ts[sk] = c_p_ts.get(sk, 0) + n.slur_starts
                n_p_ts += n.slur_starts
        c_g_ts: dict[Hashable, int] = {}
        n_g_ts = 0
        for n in mg_notes:
            if n.tie_start:
                tk = ("tie", n.staff, n.onset.numerator, n.onset.denominator, n.midi)
                c_g_ts[tk] = c_g_ts.get(tk, 0) + 1
                n_g_ts += 1
            if n.slur_starts > 0:
                sk = ("slur", n.staff, n.onset.numerator, n.onset.denominator)
                c_g_ts[sk] = c_g_ts.get(sk, 0) + n.slur_starts
                n_g_ts += n.slur_starts
        m_ts = _multiset_intersection_size(c_p_ts, c_g_ts) if (n_p_ts and n_g_ts) else 0
        expr_counts["tie_slur"][0] += m_ts
        expr_counts["tie_slur"][1] += n_p_ts
        expr_counts["tie_slur"][2] += n_g_ts

        # 5. Textual & symbolic layers (lyrics, words, rehearsal: fair soft-CER;
        #    tempo: measure-level normalized string equality; harmony: strict identity)
        p_lyr: list[tuple[int, Fraction, str]] = [
            (n.staff, n.onset, _norm_text_for_cer(syl, is_words=False))
            for n in mp_notes
            for syl in n.lyrics
        ]
        g_lyr: list[tuple[int, Fraction, str]] = [
            (n.staff, n.onset, _norm_text_for_cer(syl, is_words=False))
            for n in mg_notes
            for syl in n.lyrics
        ]
        p_wrd: list[tuple[int, Fraction, str]] = []
        c_p_harm_exact: dict[Hashable, int] = {}
        c_p_harm_bar: dict[Hashable, int] = {}
        n_p_harm_m = 0
        sys_slot = ("sys", mg.index)
        sys_matched_slots.add(sys_slot)
        for d in mp.directions:
            if _is_system_direction(d) and d.kind in ("tempo", "rehearsal", "words"):
                _record_sys_dir(sys_slot, d, is_pred=True)
            elif d.kind == "words":
                p_wrd.append((d.staff, d.onset, _norm_text_for_cer(d.value, is_words=True)))
            elif d.kind == "harmony":
                hek = (d.staff, d.onset.numerator, d.onset.denominator, d.value)
                c_p_harm_exact[hek] = c_p_harm_exact.get(hek, 0) + 1
                hbk = (d.staff, d.value)
                c_p_harm_bar[hbk] = c_p_harm_bar.get(hbk, 0) + 1
                c_p_harm_bag[d.value] = c_p_harm_bag.get(d.value, 0) + 1
                n_p_harm_m += 1

        g_wrd: list[tuple[int, Fraction, str]] = []
        c_g_harm_exact: dict[Hashable, int] = {}
        c_g_harm_bar: dict[Hashable, int] = {}
        n_g_harm_m = 0
        for d in mg.directions:
            if _is_system_direction(d) and d.kind in ("tempo", "rehearsal", "words"):
                _record_sys_dir(sys_slot, d, is_pred=False)
            elif d.kind == "words":
                g_wrd.append((d.staff, d.onset, _norm_text_for_cer(d.value, is_words=True)))
            elif d.kind == "harmony":
                hek = (d.staff, d.onset.numerator, d.onset.denominator, d.value)
                c_g_harm_exact[hek] = c_g_harm_exact.get(hek, 0) + 1
                hbk = (d.staff, d.value)
                c_g_harm_bar[hbk] = c_g_harm_bar.get(hbk, 0) + 1
                c_g_harm_bag[d.value] = c_g_harm_bag.get(d.value, 0) + 1
                n_g_harm_m += 1

        m_lyr = _soft_match_text_lists(
            p_lyr, g_lyr, require_same_staff=True, shifted_onset_factor=0.5
        )
        m_wrd = _soft_match_text_lists(
            p_wrd, g_wrd, require_same_staff=False, shifted_onset_factor=0.7
        )
        m_hrm_int = (
            _multiset_intersection_size(c_p_harm_exact, c_g_harm_exact)
            if (n_p_harm_m and n_g_harm_m)
            else 0
        )
        m_hrm = float(m_hrm_int)

        if n_p_harm_m and n_g_harm_m:
            harm_exact_matched += m_hrm_int
            harm_bar_matched += _multiset_intersection_size(c_p_harm_bar, c_g_harm_bar)
        harm_pred_count += n_p_harm_m
        harm_gt_count += n_g_harm_m

        text_sub_counts["lyric"][0] += m_lyr
        text_sub_counts["lyric"][1] += len(p_lyr)
        text_sub_counts["lyric"][2] += len(g_lyr)
        text_sub_counts["words"][0] += m_wrd
        text_sub_counts["words"][1] += len(p_wrd)
        text_sub_counts["words"][2] += len(g_wrd)
        text_sub_counts["harmony"][0] += m_hrm
        text_sub_counts["harmony"][1] += n_p_harm_m
        text_sub_counts["harmony"][2] += n_g_harm_m

        m_txt_soft = m_lyr + m_wrd + m_hrm
        n_p_txt = len(p_lyr) + len(p_wrd) + n_p_harm_m
        n_g_txt = len(g_lyr) + len(g_wrd) + n_g_harm_m
        expr_counts["text"][0] += m_txt_soft
        expr_counts["text"][1] += n_p_txt
        expr_counts["text"][2] += n_g_txt

        # NorthStar v0.3 extended sub-metrics (additive; v0.2 headline metrics untouched)
        if mp.figured_bass or mg.figured_bass:
            c_p_fb = _group_figured_bass_by_onset(mp.figured_bass) if mp.figured_bass else {}
            c_g_fb = _group_figured_bass_by_onset(mg.figured_bass) if mg.figured_bass else {}
            if c_p_fb and c_g_fb:
                v03_counts["fb"][0] += _multiset_intersection_size(c_p_fb, c_g_fb)
            v03_counts["fb"][1] += sum(c_p_fb.values())
            v03_counts["fb"][2] += sum(c_g_fb.values())

        if mp.pedals or mg.pedals:
            if mp.pedals and mg.pedals:
                c_p_ped: dict[Hashable, int] = {}
                for p in mp.pedals:
                    pk = (p.staff, p.onset.numerator, p.onset.denominator, p.pedal_type)
                    c_p_ped[pk] = c_p_ped.get(pk, 0) + 1
                c_g_ped: dict[Hashable, int] = {}
                for p in mg.pedals:
                    pk = (p.staff, p.onset.numerator, p.onset.denominator, p.pedal_type)
                    c_g_ped[pk] = c_g_ped.get(pk, 0) + 1
                v03_counts["pedal"][0] += _multiset_intersection_size(c_p_ped, c_g_ped)
            v03_counts["pedal"][1] += len(mp.pedals)
            v03_counts["pedal"][2] += len(mg.pedals)

        if mp.measure_repeats or mg.measure_repeats:
            if mp.measure_repeats and mg.measure_repeats:
                c_p_mrep: dict[Hashable, int] = {}
                for mr in mp.measure_repeats:
                    mk = (mr.staff, mr.onset.numerator, mr.onset.denominator, mr.repeat_type, mr.num_measures)
                    c_p_mrep[mk] = c_p_mrep.get(mk, 0) + 1
                c_g_mrep: dict[Hashable, int] = {}
                for mr in mg.measure_repeats:
                    mk = (mr.staff, mr.onset.numerator, mr.onset.denominator, mr.repeat_type, mr.num_measures)
                    c_g_mrep[mk] = c_g_mrep.get(mk, 0) + 1
                v03_counts["mrep"][0] += _multiset_intersection_size(c_p_mrep, c_g_mrep)
            v03_counts["mrep"][1] += len(mp.measure_repeats)
            v03_counts["mrep"][2] += len(mg.measure_repeats)

        if mp.slashes or mg.slashes:
            if mp.slashes and mg.slashes:
                c_p_sl: dict[Hashable, int] = {}
                for sl in mp.slashes:
                    sk = (sl.staff, sl.onset.numerator, sl.onset.denominator, sl.slash_type, sl.use_stems)
                    c_p_sl[sk] = c_p_sl.get(sk, 0) + 1
                c_g_sl: dict[Hashable, int] = {}
                for sl in mg.slashes:
                    sk = (sl.staff, sl.onset.numerator, sl.onset.denominator, sl.slash_type, sl.use_stems)
                    c_g_sl[sk] = c_g_sl.get(sk, 0) + 1
                v03_counts["slash"][0] += _multiset_intersection_size(c_p_sl, c_g_sl)
            v03_counts["slash"][1] += len(mp.slashes)
            v03_counts["slash"][2] += len(mg.slashes)

        c_p_trem: dict[Hashable, int] = {}
        n_p_trem = 0
        c_p_nh: dict[Hashable, int] = {}
        n_p_nh = 0
        for n in mp_notes:
            if n.tremolo is not None:
                mv = voice_map_by_staff.get(n.staff, {}).get(n.voice, n.voice)
                tk = (n.staff, mv, n.onset.numerator, n.onset.denominator, n.tremolo)
                c_p_trem[tk] = c_p_trem.get(tk, 0) + 1
                n_p_trem += 1
            if n.notehead is not None:
                mv = voice_map_by_staff.get(n.staff, {}).get(n.voice, n.voice)
                nk = (n.staff, mv, n.onset.numerator, n.onset.denominator, n.midi, n.notehead)
                c_p_nh[nk] = c_p_nh.get(nk, 0) + 1
                n_p_nh += 1
        c_g_trem: dict[Hashable, int] = {}
        n_g_trem = 0
        c_g_nh: dict[Hashable, int] = {}
        n_g_nh = 0
        for n in mg_notes:
            if n.tremolo is not None:
                tk = (n.staff, n.voice, n.onset.numerator, n.onset.denominator, n.tremolo)
                c_g_trem[tk] = c_g_trem.get(tk, 0) + 1
                n_g_trem += 1
            if n.notehead is not None:
                nk = (n.staff, n.voice, n.onset.numerator, n.onset.denominator, n.midi, n.notehead)
                c_g_nh[nk] = c_g_nh.get(nk, 0) + 1
                n_g_nh += 1
        if n_p_trem and n_g_trem:
            v03_counts["trem"][0] += _multiset_intersection_size(c_p_trem, c_g_trem)
        v03_counts["trem"][1] += n_p_trem
        v03_counts["trem"][2] += n_g_trem
        if n_p_nh and n_g_nh:
            v03_counts["nh"][0] += _multiset_intersection_size(c_p_nh, c_g_nh)
        v03_counts["nh"][1] += n_p_nh
        v03_counts["nh"][2] += n_g_nh

        p_tr = _measure_transpose(mp)
        g_tr = _measure_transpose(mg)
        if (not p_tr.is_concert) or (not g_tr.is_concert) or mp.transpose_changes or mg.transpose_changes:
            c_p_tr: dict[Hashable, int] = {}
            n_p_tr = 0
            if not p_tr.is_concert:
                c_p_tr[("active", p_tr)] = 1
                n_p_tr += 1
            for t_s, t_on, t_sp in mp.transpose_changes:
                if t_on > 0:
                    tk = ("chg", t_s, t_on.numerator, t_on.denominator, t_sp)
                    c_p_tr[tk] = c_p_tr.get(tk, 0) + 1
                    n_p_tr += 1
            c_g_tr: dict[Hashable, int] = {}
            n_g_tr = 0
            if not g_tr.is_concert:
                c_g_tr[("active", g_tr)] = 1
                n_g_tr += 1
            for t_s, t_on, t_sp in mg.transpose_changes:
                if t_on > 0:
                    tk = ("chg", t_s, t_on.numerator, t_on.denominator, t_sp)
                    c_g_tr[tk] = c_g_tr.get(tk, 0) + 1
                    n_g_tr += 1
            if n_p_tr and n_g_tr:
                v03_counts["tr"][0] += _multiset_intersection_size(c_p_tr, c_g_tr)
            v03_counts["tr"][1] += n_p_tr
            v03_counts["tr"][2] += n_g_tr

        # Per-measure edit cost (NEU) capped by Rational Musician Re-Entry Cap
        respell_edits = max(0, m_t1b - m_t1c)
        dur_edits = max(0, m_t1a - m_t1b)
        ins_del_notes = (len(mp_notes) - m_t1a) + (len(mg_notes) - m_t1a)
        ins_del_rests = (len(mp_rests) - m_rest) + (len(mg_rests) - m_rest)
        bar_edits = 0.0 if bar_ok else 5.0
        text_err_raw = max(0.0, (n_p_txt - m_txt_soft) + (n_g_txt - m_txt_soft))
        expr_err = (
            (n_p_art + n_g_art - 2 * m_art)
            + (n_p_dyn + n_g_dyn - 2 * m_dyn)
            + (n_p_ts + n_g_ts - 2 * m_ts)
            + text_err_raw
        )
        raw_edit_cost = (
            1.0 * respell_edits
            + 1.0 * dur_edits
            + 2.5 * max(0, ins_del_notes)
            + 2.5 * max(0, ins_del_rests)
            + bar_edits
            + 0.5 * max(0.0, expr_err)
        )
        total_wfpp += compute_effective_measure_cost(raw_edit_cost, m_tc)

    # System-wide matching for tempo, rehearsal, navigation, and tempo/directive words
    all_sys_slots = sorted(
        set(sys_p_wrd)
        | set(sys_g_wrd)
        | set(sys_p_reh)
        | set(sys_g_reh)
        | set(sys_p_tmp)
        | set(sys_g_tmp)
    )
    for slot in all_sys_slots:
        pw = sys_p_wrd.get(slot, ())
        gw = sys_g_wrd.get(slot, ())
        pr = sys_p_reh.get(slot, ())
        gr = sys_g_reh.get(slot, ())
        pt = sys_p_tmp.get(slot, {})
        gt_t = sys_g_tmp.get(slot, {})
        mw = _soft_match_text_lists(
            pw, gw, require_same_staff=False, shifted_onset_factor=0.7
        )
        mr = _soft_match_text_lists(
            pr, gr, require_same_staff=False, shifted_onset_factor=0.7
        )
        mt = float(_multiset_intersection_size(pt, gt_t)) if (pt and gt_t) else 0.0

        text_sub_counts["words"][0] += mw
        text_sub_counts["words"][1] += len(pw)
        text_sub_counts["words"][2] += len(gw)
        text_sub_counts["rehearsal"][0] += mr
        text_sub_counts["rehearsal"][1] += len(pr)
        text_sub_counts["rehearsal"][2] += len(gr)
        text_sub_counts["tempo"][0] += mt
        text_sub_counts["tempo"][1] += len(pt)
        text_sub_counts["tempo"][2] += len(gt_t)

        m_sys = mw + mr + mt
        n_p_sys = len(pw) + len(pr) + len(pt)
        n_g_sys = len(gw) + len(gr) + len(gt_t)
        expr_counts["text"][0] += m_sys
        expr_counts["text"][1] += n_p_sys
        expr_counts["text"][2] += n_g_sys
        if slot in sys_matched_slots or slot[0] == "pred_only" or n_g_sys == 0:
            total_wfpp += 0.5 * max(0.0, (n_p_sys - m_sys) + (n_g_sys - m_sys))

    n_pred = pred_eff.total_notes
    n_gt = gt_total_notes
    m_pred = pred_eff.total_measures
    m_gt = gt_eff.total_measures

    f1_t1a = _f1_from_counts(matched_t1a, n_pred, n_gt)
    f1_t1b = _f1_from_counts(matched_t1b, n_pred, n_gt)
    f1_t1c = _f1_from_counts(matched_t1c, n_pred, n_gt)
    total_pred_rests = sum(len(m.rests) for m in pred_eff.measures)
    total_gt_rests = sum(len(m.rests) for m in gt_eff.measures)
    f1_rest = _f1_from_counts(matched_rests, total_pred_rests, total_gt_rests)

    mer = (exact_measures / m_gt) if m_gt > 0 else (1.0 if m_pred == 0 else 0.0)
    f1_bar = _f1_from_counts(matched_barlines, m_pred, m_gt)
    f1_volta = _f1_from_counts(volta_matched, volta_pred, volta_gt)
    tuplet_f1: float | None = (
        _f1_from_counts(tuplet_matched, tuplet_pred, tuplet_gt)
        if (tuplet_pred > 0 or tuplet_gt > 0)
        else None
    )
    has_harm = harm_pred_count > 0 or harm_gt_count > 0
    harm_f1: float | None = (
        _f1_from_counts(harm_exact_matched, harm_pred_count, harm_gt_count)
        if has_harm
        else None
    )
    harm_bar_f1: float | None = (
        _f1_from_counts(harm_bar_matched, harm_pred_count, harm_gt_count)
        if has_harm
        else None
    )
    harm_bag_matched = (
        _multiset_intersection_size(c_p_harm_bag, c_g_harm_bag)
        if (harm_pred_count and harm_gt_count)
        else 0
    )
    harm_bag_f1: float | None = (
        _f1_from_counts(harm_bag_matched, harm_pred_count, harm_gt_count)
        if has_harm
        else None
    )
    f1_figured_bass = _f1_from_counts(*v03_counts["fb"])
    f1_pedal = _f1_from_counts(*v03_counts["pedal"])
    f1_measure_repeat = _f1_from_counts(*v03_counts["mrep"])
    f1_tremolo = _f1_from_counts(*v03_counts["trem"])
    f1_notehead = _f1_from_counts(*v03_counts["nh"])
    f1_slash = _f1_from_counts(*v03_counts["slash"])
    f1_transpose = _f1_from_counts(*v03_counts["tr"])

    # Part-name, instrument-name, and page/header metadata fidelity
    # (part names deduplicated by _base_part_id to avoid multi-staff grand-staff double counting;
    # titles, authors, copyrights, and part names graded fairly via soft-CER >= 0.50)
    p_titles, p_authors, p_rights, p_part_names = _collect_score_metadata_buckets(pred_eff)
    g_titles, g_authors, g_rights, g_part_names = _collect_score_metadata_buckets(gt_eff)

    m_title = _soft_match_meta_lists(p_titles, g_titles)
    m_author = _soft_match_meta_lists(p_authors, g_authors)
    m_copyright = _soft_match_meta_lists(p_rights, g_rights)
    m_pn = _soft_match_meta_lists(p_part_names, g_part_names)

    n_p_title, n_g_title = len(p_titles), len(g_titles)
    n_p_author, n_g_author = len(p_authors), len(g_authors)
    n_p_copyright, n_g_copyright = len(p_rights), len(g_rights)
    n_p_pn, n_g_pn = len(p_part_names), len(g_part_names)

    meta_title_f1: float | None = (
        _f1_from_counts(m_title, n_p_title, n_g_title)
        if (n_p_title > 0 or n_g_title > 0)
        else None
    )
    meta_author_f1: float | None = (
        _f1_from_counts(m_author, n_p_author, n_g_author)
        if (n_p_author > 0 or n_g_author > 0)
        else None
    )
    meta_copyright_f1: float | None = (
        _f1_from_counts(m_copyright, n_p_copyright, n_g_copyright)
        if (n_p_copyright > 0 or n_g_copyright > 0)
        else None
    )
    part_name_f1: float | None = (
        _f1_from_counts(m_pn, n_p_pn, n_g_pn)
        if (n_p_pn > 0 or n_g_pn > 0)
        else None
    )
    f1_part_name = part_name_f1 if part_name_f1 is not None else 1.0

    m_meta_soft = m_title + m_author + m_copyright + m_pn
    n_p_meta = n_p_title + n_p_author + n_p_copyright + n_p_pn
    n_g_meta = n_g_title + n_g_author + n_g_copyright + n_g_pn
    meta_f1: float | None = (
        _f1_from_counts(m_meta_soft, n_p_meta, n_g_meta)
        if (n_p_meta > 0 or n_g_meta > 0)
        else None
    )

    # Fold visible page/header metadata (titles, authors, copyrights, part_names) into s_expr_text,
    # TranscribeCost, and wFPP fairly alongside inline score text.
    expr_counts["text"][0] += m_meta_soft
    expr_counts["text"][1] += n_p_meta
    expr_counts["text"][2] += n_g_meta
    total_transcribe += 0.5 * n_g_meta
    total_wfpp += 0.5 * max(0.0, (n_p_meta - m_meta_soft) + (n_g_meta - m_meta_soft))

    in_matched = 0
    in_pred = 0
    in_gt = 0
    pred_base_info: dict[str, CERPartInfo] = {}
    for p_pid in pred_eff.parts:
        bp = _base_part_id(p_pid)
        if bp not in pred_base_info:
            p_inf = pred_eff.part_info.get(p_pid)
            if p_inf is not None:
                pred_base_info[bp] = p_inf
                in_pred += sum(1 for x in p_inf.instrument_names if _norm_label(x))
    gt_base_info: dict[str, CERPartInfo] = {}
    for g_pid in gt_eff.parts:
        bg = _base_part_id(g_pid)
        if bg not in gt_base_info:
            g_inf = gt_eff.part_info.get(g_pid)
            if g_inf is not None:
                gt_base_info[bg] = g_inf
                in_gt += sum(1 for x in g_inf.instrument_names if _norm_label(x))
    matched_base_p: set[str] = set()
    matched_base_g: set[str] = set()
    for p_pid, g_pid in part_match_map.items():
        bp = _base_part_id(p_pid)
        bg = _base_part_id(g_pid)
        if bp in matched_base_p or bg in matched_base_g:
            continue
        p_inf = pred_eff.part_info.get(p_pid)
        g_inf = gt_eff.part_info.get(g_pid)
        if p_inf is not None and g_inf is not None:
            matched_base_p.add(bp)
            matched_base_g.add(bg)
            c_pi: Counter[Hashable] = Counter(
                _norm_label(x) for x in p_inf.instrument_names if _norm_label(x)
            )
            c_gi: Counter[Hashable] = Counter(
                _norm_label(x) for x in g_inf.instrument_names if _norm_label(x)
            )
            in_matched += _multiset_intersection_size(c_pi, c_gi)
    f1_instrument_name = _f1_from_counts(in_matched, in_pred, in_gt)
    bsvr = (bsvr_valid / bsvr_total) if bsvr_total > 0 else 1.0
    a_state = (ctx_matched / ctx_total) if ctx_total > 0 else (1.0 if n_gt == 0 and n_pred == 0 else 0.0)

    # S_struct: renormalize weights over active components (MER=0.25, F1_bar=0.20, BSVR=0.15, A_state=0.20)
    struct_w = 0.25 + 0.20 + 0.15 + 0.20
    s_struct = (0.25 * mer + 0.20 * f1_bar + 0.15 * bsvr + 0.20 * a_state) / struct_w

    # S_expr: sqrt(n)-weighted average F1 over active expressive layers, plus music-vs-text split
    layer_f1s: dict[str, float] = {}
    layer_weights: dict[str, float] = {}
    for layer_name, (matched_e, np_e, ng_e) in expr_counts.items():
        if np_e > 0 or ng_e > 0:
            layer_f1s[layer_name] = _f1_from_counts(matched_e, np_e, ng_e)
            layer_weights[layer_name] = math.sqrt(max(1, int(np_e) + int(ng_e)))
    if layer_f1s:
        total_ew = sum(layer_weights[k] for k in layer_f1s)
        s_expr = sum(layer_weights[k] * layer_f1s[k] for k in layer_f1s) / total_ew
    else:
        s_expr = 1.0
    music_keys = [k for k in ("tie_slur", "ctx", "dyn", "art") if k in layer_f1s]
    if music_keys:
        total_mw = sum(layer_weights[k] for k in music_keys)
        s_expr_music = sum(layer_weights[k] * layer_f1s[k] for k in music_keys) / total_mw
    else:
        s_expr_music = 1.0
    s_expr_text = layer_f1s.get("text", 1.0)

    # S_play: unrolled sounding MIDI-event F1 (resolving ties).
    # For Bucket-A parity on GT-implicit/partial pickup or split bars where a
    # prediction pads the partial bar with trailing rests to full nominal
    # length (or symmetrically, GT pads a split/partial bar with rests while
    # prediction emits an implicit partial bar), align the predicted bar's
    # unrolled length to GT when all sounding notes finish within the shorter
    # partial duration.
    gt_timing = _compute_synchronized_measure_timing(gt_eff)
    pred_timing = _compute_synchronized_measure_timing(pred_eff)
    pred_staves_by_base_idx: dict[tuple[str, int], list[str]] = defaultdict(list)
    for m in pred_eff.measures:
        pred_staves_by_base_idx[(_base_part_id(m.part_id), m.index)].append(m.part_id)
    forced_cands_by_base_idx: dict[tuple[str, int], list[Fraction | None]] = defaultdict(list)
    for p_i, g_i in alignment:
        if p_i is None or g_i is None:
            continue
        mp = pred_eff.measures[p_i]
        mg = gt_eff.measures[g_i]
        g_bpid = _base_part_id(mg.part_id)
        g_nom = gt_timing[0][(g_bpid, mg.index)]
        g_len, g_is_partial, g_eff_act = _resolve_effective_measure_length(mg, g_bpid, *gt_timing)
        p_bpid = _base_part_id(mp.part_id)
        _, p_is_partial, p_eff_act = _resolve_effective_measure_length(mp, p_bpid, *pred_timing)
        cand_len: Fraction | None = None
        if g_is_partial and _FRAC_ZERO < g_eff_act < g_nom:
            p_note_end = max(
                (n.onset + n.duration for n in mp.notes if not n.grace),
                default=_FRAC_ZERO,
            )
            if p_note_end <= g_eff_act:
                cand_len = g_eff_act
        elif p_is_partial and _FRAC_ZERO < p_eff_act < g_len and bool(mg.rests):
            g_note_end = max(
                (n.onset + n.duration for n in mg.notes if not n.grace),
                default=_FRAC_ZERO,
            )
            if g_note_end <= p_eff_act:
                cand_len = g_len
        forced_cands_by_base_idx[(p_bpid, mp.index)].append(cand_len)

    forced_pred_lens: dict[tuple[str, int], Fraction] = {}
    for (p_bpid, m_idx), cands in forced_cands_by_base_idx.items():
        staves = pred_staves_by_base_idx.get((p_bpid, m_idx), ())
        if staves and len(cands) == len(staves) and all(c is not None for c in cands):
            unique_lens = {c for c in cands if c is not None}
            if len(unique_lens) == 1:
                forced_len = next(iter(unique_lens))
                for pid in staves:
                    forced_pred_lens[(pid, m_idx)] = forced_len

    play_pred, n_play_pred = _extract_sounding_event_counts(
        pred_eff, forced_measure_lens=forced_pred_lens or None, timing=pred_timing
    )
    play_gt, n_play_gt = _extract_sounding_event_counts(gt_eff, timing=gt_timing)
    play_matched = _multiset_intersection_size(play_pred, play_gt)
    s_play = _f1_from_counts(play_matched, n_play_pred, n_play_gt)

    # Dropped visual system count (aggregated across all parts/staves by within-part measure index)
    k_dropped = 0
    max_local_idx = max((m.index for m in gt_eff.measures), default=-1)
    if max_local_idx >= 0:
        local_breaks = sorted(
            {
                gt_eff.measures[b].index
                for b in gt_eff.system_breaks
                if 0 <= b < len(gt_eff.measures) and gt_eff.measures[b].index > 0
            }
        )
        starts = [0] + local_breaks
        for idx_s, s_start in enumerate(starts):
            s_end = starts[idx_s + 1] if idx_s + 1 < len(starts) else (max_local_idx + 1)
            sys_gt_notes = 0
            sys_matched = 0
            for g_i, mg in enumerate(gt_eff.measures):
                if s_start <= mg.index < s_end:
                    sys_gt_notes += len(mg.notes)
                    sys_matched += gt_measure_matched_notes.get(g_i, 0)
            if sys_gt_notes == 0:
                continue
            if (sys_matched / sys_gt_notes) < 0.15:
                k_dropped += 1

    rep_loop = (
        True
        if is_runaway_explosion
        else _has_repetition_loop(
            pred_eff.measures,
            gt_eff.measures,
            alignment=alignment,
            part_match_map=part_match_map,
        )
    )

    # Layer 3 8-bucket error taxonomy percentages
    err_layout += 4.0 * k_dropped
    err_ctx = (
        float(ctx_total - ctx_matched)
        + float(measure_ctx_mismatches)
        + float(expr_counts["ctx"][1] + expr_counts["ctx"][2] - 2 * expr_counts["ctx"][0])
    )
    err_rhythm += float(bsvr_total - bsvr_valid)
    err_expr = float(
        sum(
            expr_counts[k][1] + expr_counts[k][2] - 2 * expr_counts[k][0]
            for k in ("art", "dyn", "tie_slur", "text")
        )
    )
    if rep_loop:
        err_halluc += 4.0

    raw_buckets = {
        "layout_segmentation_pct": max(0.0, err_layout),
        "global_context_drift_pct": max(0.0, err_ctx),
        "pitch_accidental_pct": max(0.0, err_pitch),
        "rhythm_meter_pct": max(0.0, err_rhythm),
        "polyphony_routing_pct": max(0.0, err_poly),
        "engraving_expressive_pct": max(0.0, err_expr),
        "hallucination_truncation_pct": max(0.0, err_halluc),
        "annotation_contamination_pct": 0.0,
    }
    raw_total = sum(raw_buckets.values())
    if raw_total > 0.0:
        error_buckets = {
            k: round((100.0 * raw_buckets[k]) / raw_total, 4) for k in ERROR_BUCKET_KEYS
        }
    else:
        error_buckets = {k: 0.0 for k in ERROR_BUCKET_KEYS}

    text_lyric_f1: float | None = (
        _f1_from_counts(*text_sub_counts["lyric"])
        if (text_sub_counts["lyric"][1] > 0 or text_sub_counts["lyric"][2] > 0)
        else None
    )
    text_words_f1: float | None = (
        _f1_from_counts(*text_sub_counts["words"])
        if (text_sub_counts["words"][1] > 0 or text_sub_counts["words"][2] > 0)
        else None
    )
    text_tempo_f1: float | None = (
        _f1_from_counts(*text_sub_counts["tempo"])
        if (text_sub_counts["tempo"][1] > 0 or text_sub_counts["tempo"][2] > 0)
        else None
    )
    text_rehearsal_f1: float | None = (
        _f1_from_counts(*text_sub_counts["rehearsal"])
        if (text_sub_counts["rehearsal"][1] > 0 or text_sub_counts["rehearsal"][2] > 0)
        else None
    )
    figured_bass_f1: float | None = (
        f1_figured_bass if (v03_counts["fb"][1] > 0 or v03_counts["fb"][2] > 0) else None
    )
    pedal_f1: float | None = (
        f1_pedal if (v03_counts["pedal"][1] > 0 or v03_counts["pedal"][2] > 0) else None
    )
    volta_f1: float | None = f1_volta if (volta_pred > 0 or volta_gt > 0) else None

    return CERAlignmentResult(
        f1_t1a=f1_t1a,
        f1_t1b=f1_t1b,
        f1_t1c=f1_t1c,
        f1_rest=f1_rest,
        mer=mer,
        f1_bar=f1_bar,
        bsvr=bsvr,
        a_state=a_state,
        s_note=f1_t1c,
        s_struct=s_struct,
        s_expr=s_expr,
        s_play=s_play,
        wfpp=total_wfpp,
        transcribe_cost=total_transcribe,
        n_gt=n_gt,
        n_pred=n_pred,
        m_gt=m_gt,
        m_pred=m_pred,
        k_dropped_systems=k_dropped,
        has_repetition_loop=rep_loop,
        measure_alignment=tuple(alignment),
        error_buckets=error_buckets,
        s_expr_music=s_expr_music,
        s_expr_text=s_expr_text,
        n_gt_text=int(expr_counts["text"][2]),
        f1_volta=f1_volta,
        f1_figured_bass=f1_figured_bass,
        f1_pedal=f1_pedal,
        f1_measure_repeat=f1_measure_repeat,
        f1_tremolo=f1_tremolo,
        f1_notehead=f1_notehead,
        f1_slash=f1_slash,
        f1_transpose=f1_transpose,
        f1_part_name=f1_part_name,
        f1_instrument_name=f1_instrument_name,
        tuplet_f1=tuplet_f1,
        harm_f1=harm_f1,
        harm_bar_f1=harm_bar_f1,
        harm_bag_f1=harm_bag_f1,
        n_gt_harm=harm_gt_count,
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


def _count_gt_text_direction_counts(
    measures: Sequence[CERMeasure],
) -> tuple[int, int, int, int]:
    """Count (n_harm, n_words, n_tempo, n_rehearsal) deduplicating system directions per bar."""
    n_harm = 0
    n_words = 0
    n_tempo = 0
    n_rehearsal = 0
    seen_sys: set[tuple[int, str, str, Fraction | None]] = set()
    for m in measures:
        for d in m.directions:
            if d.kind == "harmony":
                n_harm += 1
            elif d.kind in ("tempo", "rehearsal", "words"):
                if _is_system_direction(d):
                    if d.kind == "tempo":
                        sk = (m.index, "tempo", _norm_text_for_cer(d.value, is_words=False), None)
                    elif d.kind == "rehearsal":
                        sk = (m.index, "rehearsal", _norm_text_for_cer(d.value, is_words=False), d.onset)
                    else:
                        sk = (m.index, "words", _norm_text_for_cer(d.value, is_words=True), d.onset)
                    if sk in seen_sys:
                        continue
                    seen_sys.add(sk)
                if d.kind == "words":
                    n_words += 1
                elif d.kind == "tempo":
                    n_tempo += 1
                elif d.kind == "rehearsal":
                    n_rehearsal += 1
    return n_harm, n_words, n_tempo, n_rehearsal


def _filter_page_metrics_optional_kwargs(candidate: Mapping[str, Any]) -> dict[str, Any]:
    """Forward optional telemetry fields only when present on PageMetrics."""
    pm_fields = getattr(PageMetrics, "__dataclass_fields__", {})
    return {k: v for k, v in candidate.items() if k in pm_fields}


def score_musicxml_pair(
    pred_xml: str,
    gt_xml: str,
    *,
    page_id: str,
    work_id: str,
    domain: str,
    tier: str = "T1",
    paired_anchor_id: str | None = None,
    engraver: str | None = None,
    latency_s: float | None = None,
    source_type: str | None = None,
    visual_severity: str | None = None,
    is_negative_control: bool = False,
    gt_score: CERScore | None = None,
    engraving_variance: Mapping[str, Any] | None = None,
    dpi_bucket: str | None = None,
) -> PageMetrics:
    """End-to-end MusicXML pair scorer producing a PageMetrics for build_report()."""
    raw_gt = gt_score if gt_score is not None else parse_musicxml(gt_xml)

    try:
        pred_score = parse_musicxml(pred_xml)
    except (ET.ParseError, ValueError, TypeError, ArithmeticError):
        pruned_gt = _prune_empty_gt_parts(raw_gt)
        g_titles, g_authors, g_rights, g_part_names = _collect_score_metadata_buckets(pruned_gt)
        gt_n_meta = len(g_titles) + len(g_authors) + len(g_rights) + len(g_part_names)
        gt_tc = sum(_measure_transcribe_cost(m) for m in pruned_gt.measures) + 0.5 * gt_n_meta
        unparseable_buckets = {
            k: (100.0 if k == "hallucination_truncation_pct" else 0.0)
            for k in ERROR_BUCKET_KEYS
        }
        gt_n_harm, gt_n_words, gt_n_tempo, gt_n_rehearsal = _count_gt_text_direction_counts(
            pruned_gt.measures
        )
        gt_n_lyric = sum(len(n.lyrics) for m in pruned_gt.measures for n in m.notes)
        gt_n_text = gt_n_lyric + gt_n_harm + gt_n_words + gt_n_tempo + gt_n_rehearsal + gt_n_meta
        gt_has_tuplets = any(
            n.tuplet is not None for m in pruned_gt.measures for n in m.notes
        )
        gt_has_fb = any(bool(m.figured_bass) for m in pruned_gt.measures)
        gt_has_pedal = any(bool(m.pedals) for m in pruned_gt.measures)
        gt_has_volta = any(m.volta is not None for m in pruned_gt.measures)
        opt_unparseable = _filter_page_metrics_optional_kwargs(
            {
                "text_lyric_f1": 0.0 if gt_n_lyric > 0 else None,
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
            wfpp=max(1.2 * gt_tc, 1.5 if gt_tc == 0.0 else 0.0),
            transcribe_cost=gt_tc,
            parseable=False,
            n_gt=pruned_gt.total_notes,
            n_pred=0,
            k_dropped_systems=0,
            has_repetition_loop=False,
            bsvr=0.0,
            m_gt=pruned_gt.total_measures,
            m_pred=0,
            paired_anchor_id=paired_anchor_id,
            engraver=engraver,
            error_buckets=unparseable_buckets,
            latency_s=latency_s,
            s_expr_music=0.0,
            s_expr_text=0.0 if gt_n_text > 0 else 1.0,
            n_gt_text=gt_n_text,
            source_type=source_type,
            visual_severity=visual_severity,
            is_negative_control=is_negative_control,
            engraving_variance=dict(engraving_variance) if isinstance(engraving_variance, Mapping) else None,
            dpi_bucket=dpi_bucket,
            tuplet_f1=0.0 if gt_has_tuplets else None,
            harm_f1=0.0 if gt_n_harm > 0 else None,
            harm_bar_f1=0.0 if gt_n_harm > 0 else None,
            harm_bag_f1=0.0 if gt_n_harm > 0 else None,
            n_gt_harm=gt_n_harm,
            **opt_unparseable,
        )

    res = align_and_score_cer(pred_score, raw_gt)
    opt_parsed = _filter_page_metrics_optional_kwargs(
        {
            "text_lyric_f1": getattr(res, "text_lyric_f1", None),
            "text_words_f1": getattr(res, "text_words_f1", None),
            "text_tempo_f1": getattr(res, "text_tempo_f1", None),
            "text_rehearsal_f1": getattr(res, "text_rehearsal_f1", None),
            "figured_bass_f1": getattr(res, "figured_bass_f1", None),
            "pedal_f1": getattr(res, "pedal_f1", None),
            "volta_f1": getattr(res, "volta_f1", None),
            "part_name_f1": getattr(res, "part_name_f1", None),
            "meta_title_f1": getattr(res, "meta_title_f1", None),
            "meta_author_f1": getattr(res, "meta_author_f1", None),
            "meta_copyright_f1": getattr(res, "meta_copyright_f1", None),
            "meta_f1": getattr(res, "meta_f1", None),
        }
    )
    return PageMetrics(
        page_id=page_id,
        work_id=work_id,
        domain=domain,
        tier=tier,
        s_note=res.s_note,
        s_struct=res.s_struct,
        s_expr=res.s_expr,
        s_play=res.s_play,
        wfpp=res.wfpp,
        transcribe_cost=res.transcribe_cost,
        parseable=True,
        n_gt=res.n_gt,
        n_pred=res.n_pred,
        k_dropped_systems=res.k_dropped_systems,
        has_repetition_loop=res.has_repetition_loop,
        bsvr=res.bsvr,
        m_gt=res.m_gt,
        m_pred=res.m_pred,
        paired_anchor_id=paired_anchor_id,
        engraver=engraver,
        error_buckets=res.error_buckets,
        latency_s=latency_s,
        s_expr_music=res.s_expr_music,
        s_expr_text=res.s_expr_text,
        n_gt_text=res.n_gt_text,
        source_type=source_type,
        visual_severity=visual_severity,
        is_negative_control=is_negative_control,
        engraving_variance=dict(engraving_variance) if isinstance(engraving_variance, Mapping) else None,
        dpi_bucket=dpi_bucket,
        tuplet_f1=res.tuplet_f1,
        harm_f1=res.harm_f1,
        harm_bar_f1=res.harm_bar_f1,
        harm_bag_f1=res.harm_bag_f1,
        n_gt_harm=res.n_gt_harm,
        **opt_parsed,
    )

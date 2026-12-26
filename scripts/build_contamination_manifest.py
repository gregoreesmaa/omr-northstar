#!/usr/bin/env python3
"""Deterministic OMR-NorthStar Benchmark Contamination Manifest Builder.

Reads all local benchmark evaluation packs and contamination blocklists:
  - OMR-NorthStar v0.3 (D:\\tmp\\northstar-eval-pack-v0.3\\manifest.json)
  - OMR-NorthStar v0.2 (D:\\tmp\\northstar-eval-pack-v0.2\\manifest.json)
  - NorthStar-Vault-60 (D:\\tmp\\northstar-vault-60\\manifest.json)
  - suite31+hw (sheet-music-converter/data-gen/score-corpus/suite31/suite31_hw_manifest.json)
  - gate20 (sheet-music-converter/data-gen/score-corpus/gate20/gate_manifest.json)
  - pilot_dev_v0_1 (pilot_dev_v0_1/manifest.json)
  - v03_eval_blocklist.json & vault60_blocklist.json & gate20/exclusion.json

Publishes `eval_contamination_manifest.json` (schema_version "1.0") at the
`omr-northstar` repository root with 5 orthogonal, typo- & re-render-proof
matching layers (exact IDs/hashes, typo/multilingual metadata + catalog keys
+ trigrams, symbolic pd10/p12 blake2b Bottom-64 MinHash shingles, perceptual
image hashes, and top-level inverted indices).
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import re
import sys
from typing import Any, Mapping, Sequence
import unicodedata
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from omr_northstar.cer import _timewise_to_partwise, read_musicxml_text  # noqa: E402

SCHEMA_VERSION = "1.0"
MAX_SHINGLES_PER_ENTRY = 64

DEFAULT_V03_MANIFEST = Path(r"D:\tmp\northstar-eval-pack-v0.3\manifest.json")
DEFAULT_V02_MANIFEST = Path(r"D:\tmp\northstar-eval-pack-v0.2\manifest.json")
DEFAULT_VAULT60_MANIFEST = Path(r"D:\tmp\northstar-vault-60\manifest.json")
DEFAULT_SUITE31_MANIFEST = Path(
    r"C:\Users\grego\projects\sheet-music-converter\data-gen\score-corpus\suite31\suite31_hw_manifest.json"
)
DEFAULT_GATE20_MANIFEST = Path(
    r"C:\Users\grego\projects\sheet-music-converter\data-gen\score-corpus\gate20\gate_manifest.json"
)
DEFAULT_GATE20_EXCLUSION = Path(
    r"C:\Users\grego\projects\sheet-music-converter\data-gen\score-corpus\gate20\exclusion.json"
)
DEFAULT_PILOT_MANIFEST = REPO_ROOT / "pilot_dev_v0_1" / "manifest.json"
DEFAULT_V03_BLOCKLIST = Path(r"D:\tmp\northstar-eval-pack-v0.3\v03_eval_blocklist.json")
DEFAULT_VAULT60_BLOCKLIST = Path(
    r"C:\Users\grego\projects\sheet-music-converter\tmp-train\mvd\vault60_blocklist.json"
)
DEFAULT_OUT_PATH = REPO_ROOT / "eval_contamination_manifest.json"

_STEP_TO_SEMITONE: dict[str, int] = {
    "C": 0,
    "D": 2,
    "E": 4,
    "F": 5,
    "G": 7,
    "A": 9,
    "B": 11,
}

_BEKERN_DUR_TO_BEATS: dict[str, Fraction] = {
    "breve": Fraction(8),
    "whole": Fraction(4),
    "half": Fraction(2),
    "quarter": Fraction(1),
    "eighth": Fraction(1, 2),
    "16th": Fraction(1, 4),
    "32nd": Fraction(1, 8),
    "64th": Fraction(1, 16),
    "128th": Fraction(1, 32),
}

_BEKERN_ALTER_TO_INT: dict[str, int] = {
    "a-2": -2,
    "a-1": -1,
    "a0": 0,
    "a1": 1,
    "a2": 2,
}

_ROMAN_TO_INT: dict[str, int] = {
    "i": 1,
    "ii": 2,
    "iii": 3,
    "iv": 4,
    "v": 5,
    "vi": 6,
    "vii": 7,
    "viii": 8,
    "ix": 9,
    "x": 10,
    "xi": 11,
    "xii": 12,
    "xiii": 13,
    "xiv": 14,
    "xv": 15,
    "xvi": 16,
    "xvii": 17,
    "xviii": 18,
    "xix": 19,
    "xx": 20,
}

_UNICODE_PRE_FOLDS: dict[str, str] = {
    "ß": "ss",
    "ẞ": "ss",
    "ł": "l",
    "Ł": "l",
    "ø": "o",
    "Ø": "o",
    "æ": "ae",
    "Æ": "ae",
    "œ": "oe",
    "Œ": "oe",
    "đ": "d",
    "Đ": "d",
}

_PLACEHOLDER_METADATA_RE = re.compile(
    r"^(?:music21(?:\s+fragment)?|unknown|traditional|original\s+composition|"
    r"northstar\s+eval-only.*|movement\d+(?:\.mxl|\.xml)?|bwv[\d.]+\.mxl|"
    r"[a-z0-9_.-]+\.(?:mxl|xml|musicxml))$",
    re.I,
)

# Canonical composer mapping + multilingual / typo aliases
_COMPOSER_CANONICAL_RULES: list[tuple[re.Pattern[str], str, tuple[str, ...]]] = [
    (
        re.compile(r"\b(?:chopip?n|szopen)\b"),
        "frederic chopin",
        ("chopin", "chopipn", "frederic chopin", "fryderyk chopin", "szopen"),
    ),
    (
        re.compile(r"\b(?:rachmaninof+|rachmaninov)\b"),
        "sergei rachmaninoff",
        ("rachmaninoff", "rachmaninov", "sergei rachmaninoff", "sergei rachmaninov"),
    ),
    (
        re.compile(r"\b(?:tchaikovsky|tschaikowsky|chaikovsky)\b"),
        "pyotr ilyich tchaikovsky",
        ("tchaikovsky", "tschaikowsky", "chaikovsky", "pyotr ilyich tchaikovsky"),
    ),
    (
        re.compile(r"\b(?:mussorgsky|moussorgsky|musorgsky)\b"),
        "modest mussorgsky",
        ("mussorgsky", "moussorgsky", "musorgsky", "modest mussorgsky"),
    ),
    (
        re.compile(r"\bravel\b"),
        "maurice ravel",
        ("ravel", "maurice ravel"),
    ),
    (
        re.compile(r"\bbeethoven\b"),
        "ludwig van beethoven",
        ("beethoven", "ludwig van beethoven"),
    ),
    (
        re.compile(r"\bmozart\b"),
        "wolfgang amadeus mozart",
        ("mozart", "w a mozart", "wolfgang amadeus mozart"),
    ),
    (
        re.compile(r"\b(?:cpe\s*bach|c\s*p\s*e\s*bach|carl\s+philipp\s+emanuel\s+bach)\b"),
        "carl philipp emanuel bach",
        ("cpe bach", "c p e bach", "carl philipp emanuel bach"),
    ),
    (
        re.compile(r"\b(?:j\s*s\s*bach|johann\s+sebastian\s+bach|bach)\b"),
        "johann sebastian bach",
        ("bach", "j s bach", "johann sebastian bach"),
    ),
    (
        re.compile(r"\bschubert\b"),
        "franz schubert",
        ("schubert", "franz schubert"),
    ),
    (
        re.compile(r"\bhaydn\b"),
        "franz joseph haydn",
        ("haydn", "joseph haydn", "franz joseph haydn"),
    ),
    (
        re.compile(r"\bbrahms\b"),
        "johannes brahms",
        ("brahms", "johannes brahms"),
    ),
    (
        re.compile(r"\bhensel\b"),
        "fanny hensel",
        ("hensel", "fanny hensel", "fanny mendelssohn", "fanny mendelssohn hensel"),
    ),
    (
        re.compile(r"\bmendelssohn\b"),
        "felix mendelssohn",
        ("mendelssohn", "felix mendelssohn", "felix mendelssohn bartholdy"),
    ),
    (
        re.compile(r"\b(?:clara\s+schumann|clara\s+wieck|clara)\b"),
        "clara schumann",
        ("clara schumann", "clara wieck", "schumann clara"),
    ),
    (
        re.compile(r"\b(?:robert\s+schumann|schumann)\b"),
        "robert schumann",
        ("schumann", "robert schumann"),
    ),
    (
        re.compile(r"\bdebussy\b"),
        "claude debussy",
        ("debussy", "claude debussy"),
    ),
    (
        re.compile(r"\bchaminade\b"),
        "cecile chaminade",
        ("chaminade", "cecile chaminade"),
    ),
    (
        re.compile(r"\bfaure\b"),
        "gabriel faure",
        ("faure", "gabriel faure"),
    ),
    (
        re.compile(r"\bhandel|haendel\b"),
        "george frideric handel",
        ("handel", "haendel", "george frideric handel", "georg friedrich handel"),
    ),
    (
        re.compile(r"\bschoenberg|schonberg\b"),
        "arnold schoenberg",
        ("schoenberg", "schonberg", "arnold schoenberg", "arnold schonberg"),
    ),
    (
        re.compile(r"\bpalestrina\b"),
        "giovanni pierluigi da palestrina",
        ("palestrina", "giovanni pierluigi da palestrina", "giovanni perluigi da palestrina"),
    ),
    (
        re.compile(r"\bcornelius\b"),
        "peter cornelius",
        ("cornelius", "peter cornelius"),
    ),
    (
        re.compile(r"\belgar\b"),
        "edward elgar",
        ("elgar", "edward elgar"),
    ),
    (
        re.compile(r"\bholst\b"),
        "gustav holst",
        ("holst", "gustav holst"),
    ),
    (
        re.compile(r"\blully\b"),
        "jean baptiste lully",
        ("lully", "jean baptiste lully"),
    ),
    (
        re.compile(r"\bdowland\b"),
        "john dowland",
        ("dowland", "john dowland"),
    ),
    (
        re.compile(r"\bhume\b"),
        "tobias hume",
        ("hume", "tobias hume"),
    ),
    (
        re.compile(r"\bjoplin\b"),
        "scott joplin",
        ("joplin", "scott joplin"),
    ),
    (
        re.compile(r"\bweber\b"),
        "carl maria von weber",
        ("weber", "carl maria von weber"),
    ),
    (
        re.compile(r"\bverdi\b"),
        "giuseppe verdi",
        ("verdi", "giuseppe verdi"),
    ),
    (
        re.compile(r"\bbeach\b"),
        "amy beach",
        ("beach", "amy beach", "mrs h h a beach"),
    ),
    (
        re.compile(r"\bfoster\b"),
        "stephen foster",
        ("foster", "stephen foster"),
    ),
    (
        re.compile(r"\bliliuokalani\b"),
        "liliuokalani",
        ("liliuokalani", "queen liliuokalani", "h r h liliuokalani"),
    ),
    (
        re.compile(r"\bchabrier\b"),
        "emmanuel chabrier",
        ("chabrier", "emmanuel chabrier"),
    ),
    (
        re.compile(r"\bmahler\b"),
        "gustav mahler",
        ("mahler", "gustav mahler"),
    ),
    (
        re.compile(r"\bparadis\b"),
        "maria theresia von paradis",
        ("paradis", "maria theresia von paradis"),
    ),
    (
        re.compile(r"\bparry\b"),
        "hubert parry",
        ("parry", "hubert parry", "charles hubert hastings parry"),
    ),
    (
        re.compile(r"\breichardt\b"),
        "louise reichardt",
        ("reichardt", "louise reichardt"),
    ),
    (
        re.compile(r"\bschroeter|schroter\b"),
        "corona schroter",
        ("schroter", "schroeter", "corona schroter", "corona schroeter"),
    ),
    (
        re.compile(r"\bmayer\b"),
        "emilie mayer",
        ("mayer", "emilie mayer"),
    ),
    (
        re.compile(r"\bsaint\s*georges\b"),
        "joseph bologne saint georges",
        ("saint georges", "joseph bologne", "joseph bologne saint georges"),
    ),
    (
        re.compile(r"\bgreger\b"),
        "luise greger",
        ("greger", "luise greger"),
    ),
    (
        re.compile(r"\bdvorak\b"),
        "antonin dvorak",
        ("dvorak", "antonin dvorak"),
    ),
    (
        re.compile(r"\bprokofiev|prokofieff\b"),
        "sergei prokofiev",
        ("prokofiev", "prokofieff", "sergei prokofiev"),
    ),
    (
        re.compile(r"\bstravinsky|strawinsky\b"),
        "igor stravinsky",
        ("stravinsky", "strawinsky", "igor stravinsky"),
    ),
    (
        re.compile(r"\bscriabin|skryabin\b"),
        "alexander scriabin",
        ("scriabin", "skryabin", "alexander scriabin"),
    ),
]

# Multilingual / typo-tolerant title alias rules: (regex_on_folded_title, aliases)
_TITLE_ALIAS_RULES: list[tuple[re.Pattern[str], tuple[str, ...]]] = [
    (
        re.compile(r"\b(?:z?yczenie|maiden['\s]*s\s*wish)\b"),
        ("zyczenie", "yczenie", "maiden's wish", "maidens wish", "the maiden's wish"),
    ),
    (
        re.compile(r"\b(?:tableaux\s+d['\s]*une\s+exposition|pictures\s+at\s+an\s+exhibition)\b"),
        ("tableaux d'une exposition", "tableaux d une exposition", "pictures at an exhibition", "kartinki s vystavki"),
    ),
    (
        re.compile(r"\bles\s+reves\b"),
        ("les reves", "reves", "dreams"),
    ),
    (
        re.compile(r"\b(?:der\s+)?lindenbaum\b"),
        ("der lindenbaum", "lindenbaum", "the linden tree"),
    ),
    (
        re.compile(r"\bsmutna\s+rzeka\b"),
        ("smutna rzeka", "sad river"),
    ),
    (
        re.compile(r"\bgrosse\s+fuge\b"),
        ("grosse fuge", "great fugue", "grand fugue"),
    ),
    (
        re.compile(r"\b(?:death\s+and\s+the\s+maiden|der\s+tod\s+und\s+das\s+mae?dchen)\b"),
        ("death and the maiden", "der tod und das madchen", "der tod und das maedchen"),
    ),
    (
        re.compile(r"\b(?:ein\s+deutsches\s+requiem|german\s+requiem)\b"),
        ("ein deutsches requiem", "deutsches requiem", "german requiem", "a german requiem"),
    ),
    (
        re.compile(r"\b(?:wtc|well\s+tempered\s+clavier|wohltemperierte\s+klavier)\b"),
        ("wtc", "well tempered clavier", "the well tempered clavier", "das wohltemperierte klavier"),
    ),
    (
        re.compile(r"\bmars\s+the\s+bringer\s+of\s+war\b"),
        ("mars the bringer of war", "i mars the bringer of war", "mars", "the planets"),
    ),
    (
        re.compile(r"\b(?:star\s+spangled\s+banner|national\s+anthem\s+of\s+the\s+usa)\b"),
        ("the star spangled banner", "star spangled banner", "national anthem of the usa"),
    ),
    (
        re.compile(r"\bherbstlied\b"),
        ("herbstlied", "autumn song"),
    ),
    (
        re.compile(r"\bmorgengruss\b"),
        ("morgengruss", "morning greeting"),
    ),
    (
        re.compile(r"\bdas\s+bluem?chen\s+wunderhold\b"),
        ("das blumchen wunderhold", "das bluemchen wunderhold", "blumchen wunderhold"),
    ),
    (
        re.compile(r"\baus\s+meinen\s+th?ranen\s+spriessen\b"),
        ("aus meinen tranen spriessen", "aus meinen thranen spriessen", "from my tears spring"),
    ),
    (
        re.compile(r"\bla\s+plus\s+que\s+lente\b"),
        ("la plus que lente", "plus que lente"),
    ),
    (
        re.compile(r"\bberceuse\s+heroique\b"),
        ("berceuse heroique", "heroic lullaby"),
    ),
    (
        re.compile(r"\bvetement\s+du\s+blesse\b"),
        ("vetement du blesse", "piece pour l oeuvre vetement du blesse"),
    ),
    (
        re.compile(r"\bprelude\s+in\s+g\s+minor\b"),
        ("prelude in g minor", "prelude op 23 no 5"),
    ),
    (
        re.compile(r"\blascia\s+ch['\s]*io\s+pianga\b"),
        ("lascia chio pianga", "lascia ch io pianga"),
    ),
    (
        re.compile(r"\bsonana\b"),
        ("sonata", "sonana"),
    ),
    (
        re.compile(r"\bmaple\s+leaf(?:\s+rag)?\b"),
        ("maple leaf rag", "maple leaf"),
    ),
    (
        re.compile(r"\bagnus(?:\s+dei)?\b"),
        ("agnus", "agnus dei"),
    ),
]


def fold_ascii_lower(text: str) -> str:
    """NFKD-normalize and fold text to lowercase ASCII, handling umlauts/ligatures."""
    if not text:
        return ""
    s = str(text)
    for src, dst in _UNICODE_PRE_FOLDS.items():
        s = s.replace(src, dst)
    nfkd = unicodedata.normalize("NFKD", s)
    ascii_chars = [ch for ch in nfkd if not unicodedata.combining(ch)]
    return "".join(ascii_chars).encode("ascii", "ignore").decode("ascii").lower()


def clean_title_norm(text: str) -> str:
    """Produce canonical normalized lowercase ASCII title with collapsed whitespace."""
    folded = fold_ascii_lower(text)
    # Strip trailing page markers like "(p.1)" or "(mvt i p.1)"
    folded = re.sub(r"\(\s*(?:mvt\s*[ivx0-9]+\s*)?p\.?\s*\d+\s*\)", " ", folded)
    # Fix known XML typo
    folded = re.sub(r"\bsonana\b", "sonata", folded)
    cleaned = re.sub(r"[^a-z0-9']+", " ", folded)
    cleaned = re.sub(r"\s+'|'\s+", " ", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def compute_title_trigrams(title_canonical: str) -> list[str]:
    """Return sorted unique 3-character shingles for fast fuzzy title lookup."""
    norm = re.sub(r"\s+", " ", clean_title_norm(title_canonical)).strip()
    if not norm:
        return []
    if len(norm) < 3:
        return [norm]
    return sorted({norm[i : i + 3] for i in range(len(norm) - 2)})


def normalize_composer(raw_composer: str) -> tuple[str, list[str]]:
    """Return (composer_canonical, sorted composer_aliases) with typo/alias expansion."""
    raw = str(raw_composer or "").strip()
    if not raw or _PLACEHOLDER_METADATA_RE.match(raw):
        return "", []
    # Strip trailing opus/years lines inside creator tags (e.g., Amy Beach\nOp. 75, No. 4)
    first_line = raw.splitlines()[0].strip()
    # Handle "Last, First" -> "First Last"
    if "," in first_line:
        parts = [p.strip() for p in first_line.split(",", 1)]
        if parts[0] and parts[1]:
            reordered = f"{parts[1]} {parts[0]}"
        else:
            reordered = first_line
    else:
        reordered = first_line

    folded_orig = re.sub(r"[^a-z0-9]+", " ", fold_ascii_lower(first_line)).strip()
    folded_reord = re.sub(r"[^a-z0-9]+", " ", fold_ascii_lower(reordered)).strip()

    for pat, canon, aliases in _COMPOSER_CANONICAL_RULES:
        if pat.search(folded_reord) or pat.search(folded_orig):
            alias_set = {canon, *aliases}
            if folded_reord and len(folded_reord) >= 3:
                alias_set.add(folded_reord)
            if folded_orig and len(folded_orig) >= 3:
                alias_set.add(folded_orig)
            return canon, sorted(a for a in alias_set if a)

    alias_set = {a for a in (folded_reord, folded_orig) if a and len(a) >= 3}
    canon = folded_reord or folded_orig
    if canon and " " in canon:
        last_tok = canon.split()[-1]
        if len(last_tok) >= 4:
            alias_set.add(last_tok)
    return canon, sorted(alias_set)


def build_title_aliases(
    raw_titles: Sequence[str],
    composer_canonical: str = "",
) -> tuple[str, list[str]]:
    """Return (title_canonical, sorted title_aliases) from candidate title strings."""
    candidates: list[str] = []
    for t in raw_titles:
        ts = str(t or "").strip()
        if not ts or _PLACEHOLDER_METADATA_RE.match(ts):
            continue
        cn = clean_title_norm(ts)
        if cn and cn not in candidates:
            candidates.append(cn)

    title_canonical = candidates[0] if candidates else ""
    alias_set: set[str] = set(candidates)

    # Expand umlaut-ae/oe/ue variants for German/Nordic titles
    for raw in raw_titles:
        if not raw or _PLACEHOLDER_METADATA_RE.match(str(raw).strip()):
            continue
        umlaut_raw = (
            str(raw)
            .replace("ä", "ae")
            .replace("ö", "oe")
            .replace("ü", "ue")
            .replace("Ä", "ae")
            .replace("Ö", "oe")
            .replace("Ü", "ue")
        )
        unorm = clean_title_norm(umlaut_raw)
        if unorm:
            alias_set.add(unorm)

    # Add article-stripped, apostrophe-stripped, and parenthetical-stripped variants
    for base in list(alias_set):
        if "'" in base:
            alias_set.add(re.sub(r"\s+", " ", base.replace("'", " ")).strip())
        no_paren = re.sub(r"\([^)]*\)", " ", base)
        no_paren = re.sub(r"\s+", " ", no_paren).strip()
        if len(no_paren) >= 3:
            alias_set.add(no_paren)
        no_art = re.sub(r"^(?:the|a|an|der|die|das|ein|eine|la|le|les|l)\s+", "", base).strip()
        if len(no_art) >= 3:
            alias_set.add(no_art)

    # Strip composer name prefix if embedded (e.g. "claude debussy berceuse heroique")
    if composer_canonical:
        last_name = composer_canonical.split()[-1]
        for base in list(alias_set):
            if base.startswith(composer_canonical + " "):
                trimmed = base[len(composer_canonical) + 1 :].strip()
                if len(trimmed) >= 3:
                    alias_set.add(trimmed)
            elif base.startswith(last_name + " "):
                trimmed = base[len(last_name) + 1 :].strip()
                if len(trimmed) >= 3:
                    alias_set.add(trimmed)

    # Apply multilingual & benchmark-specific alias rules
    joined = " | ".join(sorted(alias_set))
    for pat, extra_aliases in _TITLE_ALIAS_RULES:
        if pat.search(joined):
            for ex in extra_aliases:
                ex_norm = clean_title_norm(ex)
                if ex_norm:
                    alias_set.add(ex_norm)
                if "'" in ex:
                    alias_set.add(ex.lower().strip())

    return title_canonical, sorted(a for a in alias_set if a)


def extract_opus_catalog_keys(texts: Sequence[str], *, composer_hint: str = "") -> list[str]:
    """Extract normalized opus/catalog identifiers (bwv846, k421/kv421, op135, d810, hob3_32, ...)."""
    keys: set[str] = set()
    joined = " ".join(fold_ascii_lower(str(t or "")) for t in texts if t)
    if not joined:
        return []

    # 1. Bach BWV
    for m in re.finditer(r"\bbwv\s*\.?\s*(\d{1,4})(?:\.(\d+))?([a-z]?)\b", joined):
        num, sub, suf = m.group(1), m.group(2), m.group(3)
        if sub:
            keys.add(f"bwv{num}_{sub}{suf}")
            keys.add(f"bwv{num}")
        else:
            keys.add(f"bwv{num}{suf}")

    # 2. Mozart K / KV (always emit both k<N> and kv<N>)
    for m in re.finditer(r"\b(?:k\.?\s*v\.?|kv|k\.?)\s*(\d{2,4}[a-z]?)(?:\s*/\s*(\d{2,4}[a-z]?))?\b", joined):
        # Avoid matching e.g. "100k" or non-Mozart stray tokens unless explicitly kv or dot/mozart
        token_full = m.group(0)
        is_explicit = "kv" in token_full or "k." in token_full or "mozart" in joined or "mozart" in composer_hint
        if not is_explicit:
            # Also allow slug patterns like "mozart-k421" or "k421" with 3 digits
            if not re.search(r"\bk\d{3}[a-z]?\b", token_full):
                continue
        k1 = m.group(1)
        keys.add(f"k{k1}")
        keys.add(f"kv{k1}")
        if m.group(2):
            k2 = m.group(2)
            keys.add(f"k{k2}")
            keys.add(f"kv{k2}")

    # 3. Schubert D.<N>
    for m in re.finditer(r"\bd\.?\s*(\d{2,4}[a-z]?)\b", joined):
        token_full = m.group(0)
        if "d." in token_full or "schubert" in joined or "schubert" in composer_hint:
            keys.add(f"d{m.group(1)}")

    # 4. Haydn Hoboken (H III:32, Hob. III:32, Hob III/36)
    for m in re.finditer(r"\b(?:hob\.?|h\.?)\s*([ivx]+|\d{1,2})\s*[:/\.]\s*(\d{1,3})\b", joined):
        grp_raw, num = m.group(1), m.group(2)
        grp_num = _ROMAN_TO_INT.get(grp_raw) if not grp_raw.isdigit() else int(grp_raw)
        if grp_num is not None:
            keys.add(f"hob{grp_num}_{num}")

    # 5. C.P.E. Bach Helm (H. 186) & Wotquenne (Wq. 55/4)
    for m in re.finditer(r"\bwq\.?\s*(\d{1,3})(?:\s*/\s*(\d{1,2}))?\b", joined):
        keys.add(f"wq{m.group(1)}")
        if m.group(2):
            keys.add(f"wq{m.group(1)}_{m.group(2)}")
    if "cpe" in joined or "philipp emanuel" in joined or "cpebach" in joined or "philipp emanuel" in composer_hint:
        for m in re.finditer(r"\bh\.?\s*(\d{2,4})\b", joined):
            keys.add(f"h{m.group(1)}")

    # 6. Opus numbers: Op. 135, Op. 74 No. 1, op18n1, op19-2, Op.73_3, Op. 10, No. 2, Opp. 32-34
    for m in re.finditer(r"\bopp\.?\s*(\d{1,3})\s*[-–]\s*(\d{1,3})\b", joined):
        a, b = int(m.group(1)), int(m.group(2))
        if a <= b and (b - a) <= 10:
            for num in range(a, b + 1):
                keys.add(f"op{num}")
    for m in re.finditer(
        r"\bop(?:us)?\.?\s*(\d{1,3})(?:\s*(?:[,/\-_]|\bno\.?|\bnr\.?|n)\s*(\d{1,2}))?(?:\s*[-_]\s*(\d{1,2}))?\b",
        joined,
    ):
        op_num = str(int(m.group(1)))
        keys.add(f"op{op_num}")
        sub = m.group(2) or m.group(3)
        if sub:
            sub_num = str(int(sub))
            keys.add(f"op{op_num}n{sub_num}")
    # Also hyphenated slug forms like "op18n1", "op74n1", "op1n1"
    for m in re.finditer(r"\bop(\d{1,3})n(\d{1,2})\b", joined):
        keys.add(f"op{int(m.group(1))}")
        keys.add(f"op{int(m.group(1))}n{int(m.group(2))}")

    # 7. Humdrum separate header lines: "!!!OPS: Opus 20" + "!!!ONM: No. 2"
    ops_m = re.search(r"!!!ops:\s*(?:opus|op\.?)?\s*(\d{1,3})", joined)
    onm_m = re.search(r"!!!onm:\s*(?:no\.?|nr\.?)?\s*(\d{1,2})", joined)
    if ops_m:
        op_num = str(int(ops_m.group(1)))
        keys.add(f"op{op_num}")
        if onm_m:
            keys.add(f"op{op_num}n{int(onm_m.group(1))}")

    # 8. Chopin NIFC filenames like "074-1-G-001", "065-1-BH-004", "014-1-KI", "008-1b-W-001"
    for m in re.finditer(r"\b0*(\d{1,3})-(\d{1,2})[a-z]?-(?:bh|br|g|ki|sm|w)\b", joined):
        op_num = str(int(m.group(1)))
        sub_num = str(int(m.group(2)))
        keys.add(f"op{op_num}")
        keys.add(f"op{op_num}n{sub_num}")

    # 9. Known benchmark work catalog equivalences (e.g., Grosse Fuge -> op133, Mazurka 06-2 -> op6n2)
    if "grosse fuge" in joined:
        keys.add("op133")
    if "mazurka06-2" in joined or "mazurka 06 2" in joined:
        keys.add("op6")
        keys.add("op6n2")

    return sorted(keys)


def sanitize_source_paths(raw_paths: Sequence[str]) -> list[str]:
    """Convert raw file/source paths to machine-independent relative stems & basenames."""
    out: set[str] = set()
    corpus_anchors = (
        "scores/",
        "data/",
        "nifc_musicxml/",
        "pdmx_pd_mxl/",
        "pdmx_xml_c1/",
        "slub_pages_clean/",
        "eval_only_cc0_xml/",
        "target_a_transposed_conductor/",
        "target_b_concert_pitch_conductor/",
        "target_c_mid_piece_swap/",
        "target_b_perc_tab_rare_clef/",
        "op20/",
        "cre_xml/",
        "suite31/",
        "gate20/",
        "pilot_dev_v0_1/",
        "images/",
        "gt/",
        "clean/",
        "photo/",
        "degraded/",
        "ground-truth/",
    )
    for raw in raw_paths:
        if not raw:
            continue
        # Split gate20 wrapper strings like "big500/ds0072.mscx (upstream scores/.../lc5033089.mscx)"
        parts = [str(raw).strip()]
        m_up = re.search(r"\(upstream\s+([^)]+)\)", str(raw))
        if m_up:
            parts = [str(raw)[: m_up.start()].strip(), m_up.group(1).strip()]
        for part in parts:
            norm = part.replace("\\", "/")
            if not norm:
                continue
            low = norm.lower()
            # Extract relative subpath from a known corpus anchor if present
            rel = None
            for anchor in corpus_anchors:
                idx = low.find(anchor)
                if idx != -1:
                    rel = norm[idx:]
                    break
            if rel:
                out.add(rel)
            p = Path(norm)
            if p.name:
                out.add(p.name)
            if p.stem:
                out.add(p.stem)
    return sorted(out)


def extract_repo_ids(
    texts: Sequence[str],
    *,
    source_sha16: str | None = None,
) -> dict[str, list[str]]:
    """Extract OpenScore, PDMX, RISM, NIFC, Gallica, and IMSLP identifiers."""
    openscore_ids: set[str] = set()
    pdmx_ids: set[str] = set()
    rism_ids: set[str] = set()
    nifc_stems: set[str] = set()
    gallica_arks: set[str] = set()
    imslp_ids: set[str] = set()

    joined = "\n".join(str(t) for t in texts if t)
    if not joined:
        return {
            "openscore_ids": [],
            "pdmx_ids": [],
            "rism_ids": [],
            "nifc_stems": [],
            "gallica_arks": [],
            "imslp_ids": [],
        }

    for m in re.findall(r"(?<![A-Za-z0-9])((?:lc|sq)\d{5,9})(?![A-Za-z0-9])", joined):
        openscore_ids.add(m)

    for m in re.findall(r"(?<![A-Za-z0-9])(Qm[1-9A-HJ-NP-Za-km-z]{44})(?![A-Za-z0-9])", joined):
        pdmx_ids.add(m)
    if ("pdmx" in joined.lower() or pdmx_ids) and source_sha16:
        pdmx_ids.add(source_sha16.lower())

    for m in re.findall(r"rism\.online/sources/(\d+)", joined, re.I):
        rism_ids.add(m)
    for m in re.findall(r"(?<![A-Za-z0-9])rism(?:_[a-z]+)?_(\d{6,12})(?![A-Za-z0-9])", joined, re.I):
        rism_ids.add(m)

    for m in re.findall(
        r"nifc_musicxml[/\\][^/\\]+[/\\]([A-Za-z0-9_-]+)\.(?:musicxml|xml|mxl)",
        joined,
        re.I,
    ):
        nifc_stems.add(m)
    for m in re.findall(r"(?<![A-Za-z0-9])(\d{3}-\d{1,2}[a-z]?-(?:BH|BR|G|KI|Sm|W)(?:-\d{3}(?:-[a-z]+)?)?)(?![A-Za-z0-9])", joined):
        nifc_stems.add(m)

    for m in re.findall(r"(?<![0-9a-z])(btv1b[0-9a-z]+)(?![0-9a-z])", joined, re.I):
        gallica_arks.add(m.lower())

    for m in re.findall(r"imslp\.org/wiki/Special:ReverseLookup/(\d+)", joined, re.I):
        imslp_ids.add(m)
    for m in re.findall(r"\bIMSLP\s*#?\s*(\d+)\b", joined, re.I):
        imslp_ids.add(m)

    return {
        "openscore_ids": sorted(openscore_ids),
        "pdmx_ids": sorted(pdmx_ids),
        "rism_ids": sorted(rism_ids),
        "nifc_stems": sorted(nifc_stems),
        "gallica_arks": sorted(gallica_arks),
        "imslp_ids": sorted(imslp_ids),
    }


# ---------------------------------------------------------------------------
# Layer 3: Symbolic Fingerprinting (MusicXML / MXL / KRN / BeKern)
# ---------------------------------------------------------------------------

def _strip_ns(tag: str) -> str:
    if "}" in tag:
        return tag.rsplit("}", 1)[1]
    return tag


def _find_child(elem: ET.Element, name: str) -> ET.Element | None:
    for child in elem:
        if _strip_ns(child.tag) == name:
            return child
    return None


def _iter_children(elem: ET.Element, name: str) -> list[ET.Element]:
    return [child for child in elem if _strip_ns(child.tag) == name]


def _parse_frac(text: str | None, *, allow_zero: bool) -> Fraction | None:
    if not text:
        return None
    s = text.strip()
    if not s:
        return None
    try:
        val = Fraction(s)
    except (ValueError, ZeroDivisionError):
        return None
    return val if (val >= 0 if allow_zero else val > 0) else None


def _parse_alter(text: str | None) -> int:
    if not text:
        return 0
    s = text.strip()
    if not s:
        return 0
    try:
        return int(round(Fraction(s)))
    except (ValueError, ZeroDivisionError):
        return 0


def extract_musicxml_note_streams(musicxml_str: str) -> list[list[tuple[int, Fraction]]]:
    """Extract skyline (midi_pitch, dur_beats) streams per (part, staff, voice) from MusicXML."""
    root = ET.fromstring(musicxml_str)
    if _strip_ns(root.tag) == "score-timewise":
        root = _timewise_to_partwise(root)
    streams: list[list[tuple[int, Fraction]]] = []

    for part in _iter_children(root, "part"):
        divisions = Fraction(1)
        cursor = Fraction(0)
        last_onset = Fraction(0)
        voice_events: dict[tuple[str, str], dict[Fraction, tuple[int, Fraction]]] = defaultdict(dict)

        for measure in _iter_children(part, "measure"):
            measure_start = cursor
            measure_end = cursor
            for child in measure:
                tag = _strip_ns(child.tag)
                if tag == "attributes":
                    div_el = _find_child(child, "divisions")
                    pdiv = _parse_frac(div_el.text if div_el is not None else None, allow_zero=False)
                    if pdiv is not None:
                        divisions = pdiv
                elif tag == "backup":
                    dur_el = _find_child(child, "duration")
                    dval = _parse_frac(dur_el.text if dur_el is not None else None, allow_zero=True)
                    if dval is not None:
                        cursor = max(measure_start, cursor - (dval / divisions))
                        last_onset = cursor
                elif tag == "forward":
                    dur_el = _find_child(child, "duration")
                    dval = _parse_frac(dur_el.text if dur_el is not None else None, allow_zero=True)
                    if dval is not None:
                        cursor += dval / divisions
                        last_onset = cursor
                        if cursor > measure_end:
                            measure_end = cursor
                elif tag == "note":
                    is_grace = _find_child(child, "grace") is not None
                    is_chord = _find_child(child, "chord") is not None
                    dur_el = _find_child(child, "duration")
                    dval = (
                        _parse_frac(dur_el.text, allow_zero=True)
                        if (dur_el is not None and not is_grace)
                        else None
                    )
                    dur = (dval / divisions) if dval is not None else Fraction(0)
                    if is_chord:
                        onset = last_onset
                    else:
                        onset = cursor
                        last_onset = cursor
                        cursor += dur
                        if cursor > measure_end:
                            measure_end = cursor

                    if is_grace or _find_child(child, "rest") is not None:
                        continue

                    pitch_el = _find_child(child, "pitch")
                    if pitch_el is not None:
                        step_el = _find_child(pitch_el, "step")
                        oct_el = _find_child(pitch_el, "octave")
                        alter_el = _find_child(pitch_el, "alter")
                    else:
                        unp_el = _find_child(child, "unpitched")
                        if unp_el is None:
                            continue
                        step_el = _find_child(unp_el, "display-step")
                        oct_el = _find_child(unp_el, "display-octave")
                        alter_el = None
                    step_text = step_el.text.strip().upper() if (step_el is not None and step_el.text) else ""
                    oct_text = oct_el.text.strip() if (oct_el is not None and oct_el.text) else ""
                    if step_text not in _STEP_TO_SEMITONE or not oct_text:
                        continue
                    try:
                        octave = int(oct_text)
                    except ValueError:
                        continue
                    alter = _parse_alter(alter_el.text if alter_el is not None else None)
                    midi = (octave + 1) * 12 + _STEP_TO_SEMITONE[step_text] + alter

                    staff_el = _find_child(child, "staff")
                    staff = staff_el.text.strip() if (staff_el is not None and staff_el.text and staff_el.text.strip()) else "1"
                    voice_el = _find_child(child, "voice")
                    voice = voice_el.text.strip() if (voice_el is not None and voice_el.text and voice_el.text.strip()) else "1"

                    onset_map = voice_events[(staff, voice)]
                    prev = onset_map.get(onset)
                    if prev is None or midi > prev[0]:
                        onset_map[onset] = (midi, dur)

            cursor = measure_end
            last_onset = measure_end

        for key in sorted(voice_events):
            onset_map = voice_events[key]
            if onset_map:
                streams.append([ev for _, ev in sorted(onset_map.items(), key=lambda kv: kv[0])])
    return streams


def _parse_kern_subtoken(subtok: str) -> tuple[int, Fraction] | None:
    """Parse a single Humdrum **kern note token into (midi_pitch, dur_beats) or None."""
    if not subtok or subtok in (".", "r") or "r" in subtok.lower():
        # Check rest carefully: 'r' only as rest marker (note letters are a-g/A-G, never r)
        if "r" in subtok or "R" in subtok:
            return None
    if "q" in subtok or "Q" in subtok:
        return None
    # Duration reciprocal + dots
    dur_m = re.search(r"(\d+)(\.*)", subtok)
    if not dur_m:
        return None
    recip = int(dur_m.group(1))
    dots = len(dur_m.group(2))
    dur = Fraction(8) if recip == 0 else Fraction(4, recip)
    if dots > 0:
        dur *= Fraction(2) - Fraction(1, 1 << dots)

    # Pitch letters (contiguous run of A-G or a-g)
    pitch_m = re.search(r"([a-g]+|[A-G]+)", subtok)
    if not pitch_m:
        return None
    letters = pitch_m.group(1)
    step = letters[0].upper()
    if step not in _STEP_TO_SEMITONE:
        return None
    if letters[0].isupper():
        octave = 4 - len(letters)
    else:
        octave = 3 + len(letters)
    # Accidentals (#, -, n)
    after_pitch = subtok[pitch_m.end() :]
    alter = 0
    for ch in after_pitch:
        if ch == "#":
            alter += 1
        elif ch == "-":
            alter -= 1
        elif ch in ("n", " "):
            continue
        else:
            break
    midi = (octave + 1) * 12 + _STEP_TO_SEMITONE[step] + alter
    return midi, dur


def extract_kern_note_streams(krn_str: str) -> list[list[tuple[int, Fraction]]]:
    """Extract skyline (midi_pitch, dur_beats) streams per **kern spine."""
    kern_cols: set[int] = set()
    spine_streams: dict[int, list[tuple[int, Fraction]]] = defaultdict(list)

    for raw_line in krn_str.splitlines():
        line = raw_line.rstrip("\r\n")
        if not line or line.startswith("!"):
            continue
        cols = line.split("\t")
        if line.startswith("**"):
            kern_cols = {
                idx
                for idx, tok in enumerate(cols)
                if tok.strip() in ("**kern", "**bekern", "**ekern")
            }
            continue
        if line.startswith("*"):
            # Maintain simple spine split/join tracking if columns shift
            if kern_cols and any(tok in ("*^", "*v", "*+", "*-") for tok in cols):
                new_cols: set[int] = set()
                out_idx = 0
                i = 0
                while i < len(cols):
                    tok = cols[i].strip()
                    is_kern = i in kern_cols
                    if tok == "*^":
                        if is_kern:
                            new_cols.add(out_idx)
                            new_cols.add(out_idx + 1)
                        out_idx += 2
                        i += 1
                    elif tok == "*v":
                        # Merge contiguous *v spines
                        merged_kern = is_kern
                        while i + 1 < len(cols) and cols[i + 1].strip() == "*v":
                            i += 1
                            merged_kern = merged_kern or (i in kern_cols)
                        if merged_kern:
                            new_cols.add(out_idx)
                        out_idx += 1
                        i += 1
                    elif tok == "*-":
                        i += 1
                    elif tok == "*+":
                        if is_kern:
                            new_cols.add(out_idx)
                        out_idx += 2
                        i += 1
                    else:
                        if is_kern:
                            new_cols.add(out_idx)
                        out_idx += 1
                        i += 1
                kern_cols = new_cols
            continue
        if line.startswith("="):
            continue

        target_cols = kern_cols if kern_cols else set(range(len(cols)))
        for idx in sorted(target_cols):
            if idx >= len(cols):
                continue
            cell = cols[idx].strip()
            if not cell or cell == ".":
                continue
            best: tuple[int, Fraction] | None = None
            for sub in cell.split():
                parsed = _parse_kern_subtoken(sub)
                if parsed is not None and (best is None or parsed[0] > best[0]):
                    best = parsed
            if best is not None:
                spine_streams[idx].append(best)

    return [spine_streams[k] for k in sorted(spine_streams) if spine_streams[k]]


def extract_bekern_note_streams(bekern_str: str) -> list[list[tuple[int, Fraction]]]:
    """Extract skyline (midi_pitch, dur_beats) streams from tokenized `bekern` text."""
    # Strip <prev_state>...</prev_state> and <score_meta>...</score_meta> and Layer-3 text spans
    cleaned = re.sub(r"<prev_state>.*?</prev_state>", " ", bekern_str, flags=re.S)
    cleaned = re.sub(r"<score_meta>.*?</score_meta>", " ", cleaned, flags=re.S)
    cleaned = re.sub(r"<(?:sys_lyr|harm|tempo|dir|reh|fb)>.*?</text_span>", " ", cleaned, flags=re.S)

    tokens = cleaned.split()
    streams: dict[tuple[str, str], list[tuple[int, Fraction]]] = defaultdict(list)
    staff_id = "1"
    voice_id = "1"
    i = 0
    n = len(tokens)
    last_was_chord_anchor = False

    while i < n:
        tok = tokens[i]
        if tok == "<sys>":
            staff_id = "1"
            voice_id = "1"
            i += 1
            continue
        if tok.startswith("staff-") and tok[6:].isdigit():
            staff_id = tok[6:]
            i += 1
            continue
        if tok.startswith("voice-") and tok[6:].isdigit():
            voice_id = tok[6:]
            i += 1
            continue
        if tok in ("grace", "grace-slash"):
            # Skip grace note head (DUR STEP OCT)
            i += 1
            if i < n and tokens[i] == "unpitched":
                i += 1
            if i + 2 < n and tokens[i] in _BEKERN_DUR_TO_BEATS:
                i += 3
            continue

        is_chord = False
        if tok in ("chord", "<chord>"):
            is_chord = True
            i += 1
            if i >= n:
                break
            tok = tokens[i]

        if tok in _BEKERN_DUR_TO_BEATS and i + 2 < n:
            step = tokens[i + 1].upper()
            oct_s = tokens[i + 2]
            if step in _STEP_TO_SEMITONE and re.fullmatch(r"-?\d+", oct_s):
                dur = _BEKERN_DUR_TO_BEATS[tok]
                octave = int(oct_s)
                alter = 0
                dots = 0
                j = i + 3
                while j < n:
                    mod = tokens[j]
                    if mod in _BEKERN_ALTER_TO_INT:
                        alter = _BEKERN_ALTER_TO_INT[mod]
                        j += 1
                    elif mod == "dot":
                        dots = max(dots, 1)
                        j += 1
                    elif mod == "dot-2":
                        dots = max(dots, 2)
                        j += 1
                    elif mod == "dot-3":
                        dots = max(dots, 3)
                        j += 1
                    else:
                        break
                if dots > 0:
                    dur *= Fraction(2) - Fraction(1, 1 << dots)
                midi = (octave + 1) * 12 + _STEP_TO_SEMITONE[step] + alter
                stream = streams[(staff_id, voice_id)]
                if is_chord and last_was_chord_anchor and stream:
                    if midi > stream[-1][0]:
                        stream[-1] = (midi, dur)
                else:
                    stream.append((midi, dur))
                    last_was_chord_anchor = True
                i = j
                continue

        if tok not in ("chord", "<chord>"):
            last_was_chord_anchor = False
        i += 1

    return [streams[k] for k in sorted(streams) if streams[k]]


def compute_symbolic_shingle_hashes(
    streams: Sequence[Sequence[tuple[int, Fraction]]],
    *,
    max_hashes: int = MAX_SHINGLES_PER_ENTRY,
) -> tuple[list[str], list[str]]:
    """Compute Bottom-K MinHash 64-bit blake2b digests for pd10 and p12 shingles."""
    pd10_set: set[str] = set()
    p12_set: set[str] = set()

    for stream in streams:
        m = len(stream)
        if m >= 10:
            for i in range(m - 9):
                payload = "pd10|v1|" + "|".join(f"{p}:{d}" for p, d in stream[i : i + 10])
                pd10_set.add(hashlib.blake2b(payload.encode("utf-8"), digest_size=8).hexdigest())
        if m >= 12:
            dp = [stream[j + 1][0] - stream[j][0] for j in range(m - 1)]
            for i in range(m - 11):
                payload = "p12|v1|" + ",".join(str(x) for x in dp[i : i + 11])
                p12_set.add(hashlib.blake2b(payload.encode("utf-8"), digest_size=8).hexdigest())

    return sorted(pd10_set)[:max_hashes], sorted(p12_set)[:max_hashes]


def inspect_symbolic_file(path: Path) -> dict[str, Any]:
    """Read GT MusicXML/MXL/KRN/BeKern file and extract SHA-256, XML/KRN metadata, and shingles."""
    empty = {
        "sha256": None,
        "titles": [],
        "composers": [],
        "catalog_texts": [],
        "repo_text": "",
        "pd10_hashes": [],
        "p12_hashes": [],
    }
    if not path.is_file():
        return empty

    raw_bytes = path.read_bytes()
    sha_full = hashlib.sha256(raw_bytes).hexdigest()
    suf = path.suffix.lower()
    titles: list[str] = []
    composers: list[str] = []
    catalog_texts: list[str] = []
    repo_text = ""
    streams: list[list[tuple[int, Fraction]]] = []

    try:
        if suf == ".krn":
            txt = raw_bytes.decode("utf-8-sig", errors="replace")
            header_lines: list[str] = []
            for line in txt.splitlines()[:50]:
                if line.startswith("!!!"):
                    header_lines.append(line)
                if line.startswith("!!!COM:"):
                    composers.append(line[7:].strip())
                elif line.startswith("!!!OTL:"):
                    titles.append(line[7:].strip())
                elif line.startswith(("!!!SCT:", "!!!OPS:", "!!!ONM:")):
                    catalog_texts.append(line)
            repo_text = "\n".join(header_lines)
            streams = extract_kern_note_streams(txt)
        elif suf == ".bekern":
            txt = raw_bytes.decode("utf-8-sig", errors="replace")
            streams = extract_bekern_note_streams(txt)
        else:
            xml_txt = read_musicxml_text(path)
            repo_text = xml_txt[:12000]
            root = ET.fromstring(xml_txt)
            wt = root.findtext(".//work-title")
            mt = root.findtext(".//movement-title")
            if wt and wt.strip():
                titles.append(wt.strip())
            if mt and mt.strip():
                titles.append(mt.strip())
            for cr in root.findall(".//creator"):
                ctype = (cr.attrib.get("type") or "").strip().lower()
                if cr.text and cr.text.strip():
                    if ctype == "composer":
                        composers.append(cr.text.strip())
                    repo_text += "\n" + cr.text.strip()
            streams = extract_musicxml_note_streams(xml_txt)
    except Exception:
        pass

    pd10, p12 = compute_symbolic_shingle_hashes(streams)
    return {
        "sha256": sha_full,
        "titles": titles,
        "composers": composers,
        "catalog_texts": catalog_texts,
        "repo_text": repo_text,
        "pd10_hashes": pd10,
        "p12_hashes": p12,
    }


# ---------------------------------------------------------------------------
# Layer 4: Perceptual Image Hashes
# ---------------------------------------------------------------------------

def _dct_1d_matrix(n: int) -> np.ndarray:
    """Orthonormal Type-II DCT basis matrix of size (n, n)."""
    k = np.arange(n, dtype=np.float64)[:, None]
    i = np.arange(n, dtype=np.float64)[None, :]
    mat = np.cos(math.pi * (2.0 * i + 1.0) * k / (2.0 * n))
    mat[0, :] *= math.sqrt(1.0 / n)
    mat[1:, :] *= math.sqrt(2.0 / n)
    return mat


_DCT32 = _dct_1d_matrix(32)


def compute_image_hashes_from_pil(im: Image.Image) -> dict[str, str]:
    """Compute dhash64_art4, dhash_bilin_lr, dhash_bilin_rl, and phash_dct (16-hex each)."""
    gray = im.convert("L")

    # 1. dhash64_art4 (audit_hw_variance.py: Pillow default BICUBIC resize(9, 8), left > right)
    g_art4 = np.asarray(gray.resize((9, 8)), dtype=np.int16)
    diff_art4 = (g_art4[:, :-1] > g_art4[:, 1:]).reshape(-1)
    bits_art4 = 0
    for b in diff_art4:
        bits_art4 = (bits_art4 << 1) | int(bool(b))

    # 2 & 3. dhash_bilin_lr / dhash_bilin_rl (BILINEAR resize(9, 8))
    g_bilin = np.asarray(gray.resize((9, 8), Image.Resampling.BILINEAR), dtype=np.int16)
    bits_lr = 0
    for b in (g_bilin[:, :-1] > g_bilin[:, 1:]).reshape(-1):
        bits_lr = (bits_lr << 1) | int(bool(b))
    bits_rl = 0
    for b in (g_bilin[:, 1:] > g_bilin[:, :-1]).reshape(-1):
        bits_rl = (bits_rl << 1) | int(bool(b))

    # 4. phash_dct (32x32 grayscale -> 2D DCT-II -> top-left 8x8 > median)
    g_32 = np.asarray(gray.resize((32, 32), Image.Resampling.BILINEAR), dtype=np.float64)
    dct_low = (_DCT32 @ g_32 @ _DCT32.T)[:8, :8]
    med = float(np.median(dct_low))
    bits_phash = 0
    for b in (dct_low > med).reshape(-1):
        bits_phash = (bits_phash << 1) | int(bool(b))

    return {
        "dhash64_art4": f"{bits_art4:016x}",
        "dhash_bilin_lr": f"{bits_lr:016x}",
        "dhash_bilin_rl": f"{bits_rl:016x}",
        "phash_dct": f"{bits_phash:016x}",
    }


def inspect_image_file(path: Path) -> dict[str, Any] | None:
    """Return image SHA-256 and Layer 4 perceptual hashes, or None if missing/unreadable."""
    if not path.is_file():
        return None
    try:
        raw_bytes = path.read_bytes()
        sha_full = hashlib.sha256(raw_bytes).hexdigest()
        with Image.open(path) as im:
            im.load()
            phashes = compute_image_hashes_from_pil(im)
        return {"sha256": sha_full, **phashes}
    except Exception:
        return None


def _sha_pair(full_hex: str | None) -> dict[str, str | None]:
    if not full_hex:
        return {"full": None, "sha16": None}
    h = str(full_hex).strip().lower()
    if len(h) < 16:
        return {"full": None, "sha16": None}
    return {"full": h, "sha16": h[:16]}


# ---------------------------------------------------------------------------
# Entry Assembly Across All Benchmark Packs
# ---------------------------------------------------------------------------

def _normalize_category(domain: str | None, is_nc: bool) -> str:
    if is_nc or str(domain or "").upper() == "NC":
        return "NC"
    d = str(domain or "").upper()
    if d in ("HWM", "CDR", "RWP", "ALS"):
        return d
    return d or "CDR"


def _slug_to_title_composer_hints(slug: str) -> tuple[str, str]:
    """Infer fallback composer/title text from slugs like `beethoven-op18n1-1`."""
    s = slug.strip()
    for pfx in ("work-v03-rep-", "work-hw-", "work-", "hw-"):
        if s.startswith(pfx):
            s = s[len(pfx) :]
    return "", s.replace("-", " ").replace("_", " ")


def build_contamination_manifest(
    *,
    v03_manifest: Path = DEFAULT_V03_MANIFEST,
    v02_manifest: Path = DEFAULT_V02_MANIFEST,
    vault60_manifest: Path = DEFAULT_VAULT60_MANIFEST,
    suite31_manifest: Path = DEFAULT_SUITE31_MANIFEST,
    gate20_manifest: Path = DEFAULT_GATE20_MANIFEST,
    gate20_exclusion: Path = DEFAULT_GATE20_EXCLUSION,
    pilot_manifest: Path = DEFAULT_PILOT_MANIFEST,
    v03_blocklist: Path = DEFAULT_V03_BLOCKLIST,
    vault60_blocklist: Path = DEFAULT_VAULT60_BLOCKLIST,
    generated_at: str | None = None,
) -> dict[str, Any]:
    """Assemble the complete 5-layer contamination manifest across all benchmark packs."""
    file_sha_cache: dict[Path, str | None] = {}
    image_cache: dict[Path, dict[str, Any] | None] = {}
    symbolic_cache: dict[Path, dict[str, Any]] = {}

    def get_file_sha(p: Path) -> str | None:
        rp = p.resolve()
        if rp not in file_sha_cache:
            if rp.is_file():
                file_sha_cache[rp] = hashlib.sha256(rp.read_bytes()).hexdigest()
            else:
                file_sha_cache[rp] = None
        return file_sha_cache[rp]

    def get_image_info(p: Path) -> dict[str, Any] | None:
        rp = p.resolve()
        if rp not in image_cache:
            image_cache[rp] = inspect_image_file(rp)
        return image_cache[rp]

    def get_symbolic_info(p: Path) -> dict[str, Any]:
        rp = p.resolve()
        if rp not in symbolic_cache:
            symbolic_cache[rp] = inspect_symbolic_file(rp)
        return symbolic_cache[rp]

    # Index suite31 piece metadata by slug so v0.3 / v0.2 pages inherit RISM/Gallica/composer/work
    suite31_by_slug: dict[str, dict[str, Any]] = {}
    if suite31_manifest.is_file():
        s31_data = json.loads(suite31_manifest.read_text(encoding="utf-8"))
        for piece in s31_data.get("pieces", []):
            suite31_by_slug[str(piece.get("slug") or "")] = piece

    entries: list[dict[str, Any]] = []
    sources_loaded: list[str] = []

    def make_entry(
        *,
        eval_pack: str,
        page_id: str,
        work_id: str,
        category: str,
        raw_source_paths: Sequence[str],
        source_sha_full: str | None,
        image_path: Path | None,
        manifest_image_sha: str | None,
        manifest_image_phash: str | None,
        gt_path: Path | None,
        is_nc: bool,
        raw_composers: Sequence[str],
        raw_titles: Sequence[str],
        extra_repo_texts: Sequence[str],
        extra_catalog_texts: Sequence[str],
    ) -> dict[str, Any]:
        img_info = get_image_info(image_path) if image_path is not None else None
        img_sha_full = (img_info or {}).get("sha256") or manifest_image_sha

        sym_info = (
            get_symbolic_info(gt_path)
            if (gt_path is not None and gt_path.is_file() and not is_nc)
            else None
        )
        gt_sha_full = (sym_info or {}).get("sha256")
        if source_sha_full is None and sym_info is not None:
            # If gt_path is the primary score file when no separate source_sha was given
            pass

        all_composers = list(raw_composers)
        all_titles = list(raw_titles)
        repo_texts = list(extra_repo_texts)
        cat_texts = list(extra_catalog_texts)
        if sym_info:
            all_composers.extend(sym_info.get("composers", []))
            all_titles.extend(sym_info.get("titles", []))
            cat_texts.extend(sym_info.get("catalog_texts", []))
            if sym_info.get("repo_text"):
                repo_texts.append(sym_info["repo_text"])

        # Add slug fallback for titles and known composer rules only (not arbitrary title words)
        _, slug_hint = _slug_to_title_composer_hints(work_id or page_id)
        if not any(t and not _PLACEHOLDER_METADATA_RE.match(t) for t in all_titles):
            if slug_hint:
                all_titles.append(slug_hint)

        comp_canon, comp_aliases = ("", [])
        for rc in all_composers:
            cc, ca = normalize_composer(rc)
            if cc:
                comp_canon, comp_aliases = cc, ca
                break
        if not comp_canon and slug_hint:
            # Only infer composer from slug if it matches a known composer rule
            folded_slug = re.sub(r"[^a-z0-9]+", " ", fold_ascii_lower(slug_hint)).strip()
            for pat, canon, aliases in _COMPOSER_CANONICAL_RULES:
                if pat.search(folded_slug):
                    comp_canon = canon
                    comp_aliases = sorted({canon, *aliases})
                    break

        title_canon, title_aliases = build_title_aliases(
            all_titles, composer_canonical=comp_canon
        )
        trigrams = compute_title_trigrams(title_canon)
        cat_keys = extract_opus_catalog_keys(
            [*all_titles, *cat_texts, work_id, page_id, *raw_source_paths],
            composer_hint=comp_canon,
        )

        src_sha_pair = _sha_pair(source_sha_full)
        img_sha_pair = _sha_pair(img_sha_full)
        gt_sha_pair = _sha_pair(gt_sha_full)

        repo_ids = extract_repo_ids(
            [*raw_source_paths, work_id, page_id, *repo_texts],
            source_sha16=src_sha_pair["sha16"],
        )

        # Layer 4 perceptual hashes
        if img_info is not None:
            dhash64_art4 = img_info["dhash64_art4"]
            dhash_bilin_lr = img_info["dhash_bilin_lr"]
            dhash_bilin_rl = img_info["dhash_bilin_rl"]
            phash_dct = img_info["phash_dct"]
        elif manifest_image_phash and len(str(manifest_image_phash).strip()) == 16:
            dhash64_art4 = None
            dhash_bilin_lr = str(manifest_image_phash).strip().lower()
            dhash_bilin_rl = None
            phash_dct = None
        else:
            dhash64_art4 = None
            dhash_bilin_lr = None
            dhash_bilin_rl = None
            phash_dct = None

        return {
            # Layer 1: Exact IDs & Hashes
            "eval_pack": eval_pack,
            "page_id": page_id,
            "work_id": work_id,
            "category": category,
            "source_paths": sanitize_source_paths(raw_source_paths),
            "source_sha256": src_sha_pair,
            "image_sha256": img_sha_pair,
            "gt_sha256": gt_sha_pair,
            "openscore_ids": repo_ids["openscore_ids"],
            "pdmx_ids": repo_ids["pdmx_ids"],
            "rism_ids": repo_ids["rism_ids"],
            "nifc_stems": repo_ids["nifc_stems"],
            "gallica_arks": repo_ids["gallica_arks"],
            "imslp_ids": repo_ids["imslp_ids"],
            # Layer 2: Typo-Tolerant & Multilingual Metadata Keys
            "composer_canonical": comp_canon,
            "composer_aliases": comp_aliases,
            "title_canonical": title_canon,
            "title_aliases": title_aliases,
            "opus_catalog_keys": cat_keys,
            "title_trigrams": trigrams,
            # Layer 3: Symbolic Musical Fingerprints
            "pd10_hashes": (sym_info or {}).get("pd10_hashes", []) if not is_nc else [],
            "p12_hashes": (sym_info or {}).get("p12_hashes", []) if not is_nc else [],
            # Layer 4: Perceptual Image Hashes
            "dhash64_art4": dhash64_art4,
            "dhash_bilin_lr": dhash_bilin_lr,
            "dhash_bilin_rl": dhash_bilin_rl,
            "phash_dct": phash_dct,
        }

    # 1 & 2. OMR-NorthStar v0.3 and v0.2
    for pack_name, mf_path in (
        ("northstar_v0.3", v03_manifest),
        ("northstar_v0.2", v02_manifest),
    ):
        if not mf_path.is_file():
            continue
        sources_loaded.append(f"{pack_name}:{mf_path.name}")
        mf = json.loads(mf_path.read_text(encoding="utf-8"))
        for p in mf.get("pages", []):
            is_nc = bool(p.get("is_negative_control"))
            cat = _normalize_category(p.get("domain"), is_nc)
            wid = str(p.get("work_id") or "")
            pid = str(p.get("page_id") or "")
            prov = p.get("provenance") if isinstance(p.get("provenance"), dict) else {}

            raw_paths = []
            for cand in (prov.get("source_path"), p.get("image_path"), p.get("gt_musicxml")):
                if cand:
                    raw_paths.append(str(cand))

            src_sha = prov.get("source_sha256") or prov.get("source_image_sha256")
            if not src_sha and prov.get("source_path"):
                src_sha = get_file_sha(Path(str(prov["source_path"])))

            composers: list[str] = []
            titles: list[str] = []
            extra_repo: list[str] = []
            extra_cat: list[str] = []
            if prov.get("composer"):
                composers.append(str(prov["composer"]))
            if prov.get("title"):
                titles.append(str(prov["title"]))

            # Enrich from suite31 manifest when work matches a suite31 slug
            slug_cand = wid.removeprefix("work-")
            s31_piece = suite31_by_slug.get(slug_cand)
            if s31_piece:
                if s31_piece.get("composer"):
                    composers.append(str(s31_piece["composer"]))
                if s31_piece.get("work"):
                    titles.append(str(s31_piece["work"]))
                for k in ("rism_url", "document_id", "iiif_manifest"):
                    if s31_piece.get(k):
                        extra_repo.append(str(s31_piece[k]))
                if s31_piece.get("source"):
                    raw_paths.append(str(s31_piece["source"]))

            img_p = Path(str(p["image_path"])) if p.get("image_path") else None
            gt_p = Path(str(p["gt_musicxml"])) if p.get("gt_musicxml") else None

            entries.append(
                make_entry(
                    eval_pack=pack_name,
                    page_id=pid,
                    work_id=wid,
                    category=cat,
                    raw_source_paths=raw_paths,
                    source_sha_full=src_sha,
                    image_path=img_p,
                    manifest_image_sha=p.get("image_sha256"),
                    manifest_image_phash=prov.get("image_phash"),
                    gt_path=gt_p,
                    is_nc=is_nc,
                    raw_composers=composers,
                    raw_titles=titles,
                    extra_repo_texts=extra_repo,
                    extra_catalog_texts=extra_cat,
                )
            )

    # 3. NorthStar-Vault-60
    if vault60_manifest.is_file():
        sources_loaded.append(f"northstar_vault60:{vault60_manifest.name}")
        v60 = json.loads(vault60_manifest.read_text(encoding="utf-8"))
        for p in v60.get("pages", []):
            is_nc = bool(p.get("is_negative_control"))
            cat = _normalize_category(p.get("domain"), is_nc)
            wid = str(p.get("work_id") or "")
            pid = str(p.get("page_id") or "")
            ms_id = str(p.get("manuscript_id") or "")

            raw_paths = []
            for cand in (p.get("source_score_path"), p.get("image_path"), p.get("gt_musicxml")):
                if cand:
                    raw_paths.append(str(cand))

            src_path = Path(str(p["source_score_path"])) if p.get("source_score_path") else None
            gt_path = Path(str(p["gt_musicxml"])) if p.get("gt_musicxml") else None
            # For vault60 HWM / Haydn .krn, gt_musicxml is empty while source_score_path holds the score
            sym_path = gt_path if (gt_path is not None and gt_path.is_file()) else src_path

            src_sha = p.get("source_sha256")
            if not src_sha and src_path is not None:
                src_sha = get_file_sha(src_path)

            composers = [str(p["composer"])] if p.get("composer") else []
            titles = [str(p["title"])] if p.get("title") else []
            if p.get("composer_title_norm"):
                titles.append(str(p["composer_title_norm"]).replace("--", " ").replace("-", " "))

            extra_repo = [ms_id] if ms_id else []
            img_p = Path(str(p["image_path"])) if p.get("image_path") else None

            entries.append(
                make_entry(
                    eval_pack="northstar_vault60",
                    page_id=pid,
                    work_id=wid,
                    category=cat,
                    raw_source_paths=raw_paths,
                    source_sha_full=src_sha,
                    image_path=img_p,
                    manifest_image_sha=p.get("image_sha256"),
                    manifest_image_phash=p.get("image_phash"),
                    gt_path=sym_path,
                    is_nc=is_nc,
                    raw_composers=composers,
                    raw_titles=titles,
                    extra_repo_texts=extra_repo,
                    extra_catalog_texts=[ms_id] if ms_id else [],
                )
            )

    # 4. suite31+hw
    if suite31_manifest.is_file():
        sources_loaded.append(f"suite31:{suite31_manifest.name}")
        s31_dir = suite31_manifest.parent
        s31 = json.loads(suite31_manifest.read_text(encoding="utf-8"))
        for piece in s31.get("pieces", []):
            slug = str(piece.get("slug") or "")
            wid = str(piece.get("work_id") or f"work-{slug}")
            is_hw = bool(piece.get("handwritten"))
            gt_obj = piece.get("gt") or {}
            gt_rel = gt_obj.get("file")
            gt_path = (s31_dir / str(gt_rel)) if gt_rel else None
            gt_sha = gt_obj.get("sha256")

            composers = [str(piece["composer"])] if piece.get("composer") else []
            titles = [str(piece["work"])] if piece.get("work") else []
            extra_repo = [
                str(piece[k])
                for k in ("rism_url", "document_id", "iiif_manifest", "source")
                if piece.get(k)
            ]

            for variant, default_cat in (("clean", "CDR"), ("photo", "RWP")):
                v_obj = piece.get(variant)
                if not isinstance(v_obj, dict) or not v_obj.get("file"):
                    continue
                img_path = s31_dir / str(v_obj["file"])
                cat = "HWM" if is_hw else default_cat
                raw_paths = [str(v_obj["file"])]
                if gt_rel:
                    raw_paths.append(str(gt_rel))
                entries.append(
                    make_entry(
                        eval_pack="suite31",
                        page_id=f"{slug}-{variant}",
                        work_id=wid,
                        category=cat,
                        raw_source_paths=raw_paths,
                        source_sha_full=gt_sha,
                        image_path=img_path,
                        manifest_image_sha=v_obj.get("sha256"),
                        manifest_image_phash=None,
                        gt_path=gt_path,
                        is_nc=False,
                        raw_composers=composers,
                        raw_titles=titles,
                        extra_repo_texts=extra_repo,
                        extra_catalog_texts=[slug],
                    )
                )

    # 5. gate20
    if gate20_manifest.is_file():
        sources_loaded.append(f"gate20:{gate20_manifest.name}")
        g20_dir = gate20_manifest.parent
        g20 = json.loads(gate20_manifest.read_text(encoding="utf-8"))
        for p in g20.get("pages", []):
            pid_base = str(p.get("id") or "")
            wid = str(p.get("score") or "")
            src_str = str(p.get("source") or "")
            gt_rel = str(p.get("ground_truth_musicxml") or "")
            gt_path = (g20_dir / gt_rel) if gt_rel else None

            # Parse composer & title hints from upstream path:
            # e.g. "scores/Brahms,_Johannes/9_Lieder_und_Gesänge,_Op.32/7_Bitteres_zu_sagen_denkst_du/lc5033089.mscx"
            composers: list[str] = []
            titles: list[str] = []
            m_up = re.search(r"scores/([^/]+)/(.+)/[^/]+\.mscx", src_str)
            if m_up:
                composers.append(m_up.group(1).replace("_", " "))
                work_seg = m_up.group(2).replace("_", " ").replace("/", " ")
                work_seg = re.sub(r"^\s*\d+\s+", "", work_seg)
                titles.append(work_seg)

            for variant, img_key, sha_key, cat in (
                ("clean", "clean", "clean_sha256", "CDR"),
                ("degraded", "degraded", "degraded_sha256", "RWP"),
            ):
                img_rel = p.get(img_key)
                if not img_rel:
                    continue
                img_path = g20_dir / str(img_rel)
                raw_paths = [src_str, str(img_rel), gt_rel]
                entries.append(
                    make_entry(
                        eval_pack="gate20",
                        page_id=f"{pid_base}-{variant}",
                        work_id=wid,
                        category=cat,
                        raw_source_paths=raw_paths,
                        source_sha_full=p.get("ground_truth_musicxml_sha256"),
                        image_path=img_path,
                        manifest_image_sha=p.get(sha_key),
                        manifest_image_phash=None,
                        gt_path=gt_path,
                        is_nc=False,
                        raw_composers=composers,
                        raw_titles=titles,
                        extra_repo_texts=[src_str],
                        extra_catalog_texts=[src_str],
                    )
                )

    # 6. pilot_dev_v0_1
    if pilot_manifest.is_file():
        sources_loaded.append(f"pilot_dev_v0_1:{pilot_manifest.name}")
        pilot_dir = pilot_manifest.parent
        pilot = json.loads(pilot_manifest.read_text(encoding="utf-8"))
        gt_map = pilot.get("ground_truth_files") or {}
        for p in pilot.get("pages", []):
            is_nc = bool(p.get("is_negative_control"))
            cat = _normalize_category(p.get("domain"), is_nc)
            pid = str(p.get("page_id") or "")
            wid = str(p.get("work_id") or "")
            prov = p.get("provenance") if isinstance(p.get("provenance"), dict) else {}
            gt_rel = gt_map.get(pid)
            gt_path = (pilot_dir / str(gt_rel)) if gt_rel else None
            raw_paths = [str(gt_rel)] if gt_rel else []
            entries.append(
                make_entry(
                    eval_pack="pilot_dev_v0_1",
                    page_id=pid,
                    work_id=wid,
                    category=cat,
                    raw_source_paths=raw_paths,
                    source_sha_full=None,
                    image_path=None,
                    manifest_image_sha=None,
                    manifest_image_phash=prov.get("image_phash"),
                    gt_path=gt_path,
                    is_nc=is_nc,
                    raw_composers=[],
                    raw_titles=[],
                    extra_repo_texts=[],
                    extra_catalog_texts=[],
                )
            )

    # Deterministically sort entries by (eval_pack, page_id)
    entries.sort(key=lambda e: (e["eval_pack"], e["page_id"]))

    # Layer 5: Top-Level Inverted Indices (including supplementary blocklist items)
    all_sha16s: set[str] = set()
    all_openscore_ids: set[str] = set()
    all_rism_ids: set[str] = set()
    all_opus_catalog_keys: set[str] = set()
    all_pdmx_ids: set[str] = set()
    all_gallica_arks: set[str] = set()
    all_imslp_ids: set[str] = set()
    all_nifc_stems: set[str] = set()
    all_work_ids: set[str] = set()

    for e in entries:
        all_work_ids.add(e["work_id"])
        for sha_obj in (e["source_sha256"], e["image_sha256"], e["gt_sha256"]):
            if sha_obj.get("sha16"):
                all_sha16s.add(sha_obj["sha16"])
        all_openscore_ids.update(e["openscore_ids"])
        all_rism_ids.update(e["rism_ids"])
        all_opus_catalog_keys.update(e["opus_catalog_keys"])
        all_pdmx_ids.update(e["pdmx_ids"])
        all_gallica_arks.update(e["gallica_arks"])
        all_imslp_ids.update(e["imslp_ids"])
        all_nifc_stems.update(e["nifc_stems"])

    # Ingest explicit blocklist supplements into top-level indices
    for bl_name, bl_path in (
        ("v03_eval_blocklist", v03_blocklist),
        ("vault60_blocklist", vault60_blocklist),
    ):
        if not bl_path.is_file():
            continue
        sources_loaded.append(f"{bl_name}:{bl_path.name}")
        bl = json.loads(bl_path.read_text(encoding="utf-8"))
        for k in ("source_sha256s", "image_sha256s", "gt_sha256s"):
            for h in bl.get(k, []):
                hs = str(h or "").strip().lower()
                if len(hs) >= 16:
                    all_sha16s.add(hs[:16])
        for wid in bl.get("work_ids", []):
            if wid:
                all_work_ids.add(str(wid))
        for sp in bl.get("source_paths", []):
            ids = extract_repo_ids([str(sp)])
            all_openscore_ids.update(ids["openscore_ids"])
            all_pdmx_ids.update(ids["pdmx_ids"])
            all_nifc_stems.update(ids["nifc_stems"])

    if gate20_exclusion.is_file():
        sources_loaded.append(f"gate20_exclusion:{gate20_exclusion.name}")
        gex = json.loads(gate20_exclusion.read_text(encoding="utf-8"))
        for pid in gex.get("do_not_train", []):
            all_work_ids.add(str(pid).split("-")[0])
        for pid in gex.get("held_out_4page_gate", []):
            all_work_ids.add(str(pid).split("-")[0])

    # Summary counts
    by_pack = Counter(e["eval_pack"] for e in entries)
    by_cat = Counter(e["category"] for e in entries)
    by_pack_cat: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for e in entries:
        by_pack_cat[e["eval_pack"]][e["category"]] += 1

    ts = generated_at or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    return {
        "schema_version": SCHEMA_VERSION,
        "generated_at": ts,
        "sources": sources_loaded,
        "summary_counts": {
            "total_entries": len(entries),
            "unique_work_ids": len(all_work_ids),
            "by_eval_pack": dict(sorted(by_pack.items())),
            "by_category": dict(sorted(by_cat.items())),
            "by_eval_pack_and_category": {
                k: dict(sorted(v.items())) for k, v in sorted(by_pack_cat.items())
            },
            "with_pd10_hashes": sum(1 for e in entries if e["pd10_hashes"]),
            "with_p12_hashes": sum(1 for e in entries if e["p12_hashes"]),
            "with_perceptual_hashes": sum(
                1 for e in entries if any(e[k] for k in ("dhash64_art4", "dhash_bilin_lr", "dhash_bilin_rl", "phash_dct"))
            ),
            "with_opus_catalog_keys": sum(1 for e in entries if e["opus_catalog_keys"]),
            "inverted_index_counts": {
                "all_sha16s": len(all_sha16s),
                "all_openscore_ids": len(all_openscore_ids),
                "all_rism_ids": len(all_rism_ids),
                "all_opus_catalog_keys": len(all_opus_catalog_keys),
                "all_pdmx_ids": len(all_pdmx_ids),
                "all_gallica_arks": len(all_gallica_arks),
                "all_imslp_ids": len(all_imslp_ids),
                "all_nifc_stems": len(all_nifc_stems),
            },
        },
        "all_sha16s": sorted(all_sha16s),
        "all_openscore_ids": sorted(all_openscore_ids),
        "all_rism_ids": sorted(all_rism_ids),
        "all_opus_catalog_keys": sorted(all_opus_catalog_keys),
        "all_pdmx_ids": sorted(all_pdmx_ids),
        "all_gallica_arks": sorted(all_gallica_arks),
        "all_imslp_ids": sorted(all_imslp_ids),
        "all_nifc_stems": sorted(all_nifc_stems),
        "entries": entries,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build OMR-NorthStar canonical 5-layer eval_contamination_manifest.json."
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUT_PATH,
        help="Output path for eval_contamination_manifest.json",
    )
    parser.add_argument(
        "--generated-at",
        type=str,
        default=None,
        help="Optional deterministic ISO-8601 UTC timestamp override.",
    )
    args = parser.parse_args(argv)

    manifest = build_contamination_manifest(generated_at=args.generated_at)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    size_kb = args.out.stat().st_size / 1024.0
    print(f"Wrote {args.out} ({size_kb:.1f} KB)")
    print(json.dumps(manifest["summary_counts"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

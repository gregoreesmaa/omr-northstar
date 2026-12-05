# 04 — Metrics, Ground-Truth Equivalence & Human-Utility Specification

## 0. Canonical Evaluation Representation (CER) & Two-Stage Alignment

Raw token Sequence Error Rate (SER) is sensitive to serialization order, XML verbosity, and arbitrary voice/ID numbering; conversely, forgiving MIDI-only F1 hides spelling, notation, structural, and expressive errors. All evaluation operates on a **Canonical Evaluation Representation (CER)** extracted deterministically from standard digital notation output (MusicXML / MEI), never on raw internal tokens.

### 0.1 CER Data Model

Each page/piece is parsed into an ordered sequence of **measures** $m \in \{1, \dots, M\}$, where each measure contains:
- **Context state** per staff: `(clef, key_sig, time_sig, ottava, barline_left, barline_right, repeat_markers, volta_bracket)`.
- **Note events:** $e = (\text{staff}, \text{voice}, t, d, \text{step}, \text{alter}, \text{octave}, \text{tie\_start}, \text{tie\_stop}, \text{grace}, \text{tuplet}, \text{cue})$, where onset $t \in \mathbb{Q}_{\ge 0}$ and written duration $d \in \mathbb{Q}_{>0}$ are exact rational fractions of a whole note.
- **Rest events:** $r = (\text{staff}, \text{voice}, t, d, \text{is\_full\_measure})$.
- **Expressive attachments:** point symbols anchored at `(staff, t)` (or note-attached) and spanners anchored at `(staff, t_start, t_end)`.
- **System/Page graph:** mapping of staves to logical parts/instruments across system and page breaks.

### 0.2 Two-Stage Hierarchical Alignment (Prevents Cascade Collapse)

1. **Measure-Level Sequence Alignment:** Align predicted measures $\hat{\mathcal{M}}$ to ground-truth measures $\mathcal{M}$ via Needleman–Wunsch dynamic programming with measure similarity:
   $$\text{sim}(\hat{m}, m) = 0.7 \cdot \text{Dice}\big(\text{multiset}(p, d)_{\hat{m}},\; \text{multiset}(p, d)_m\big) + 0.3 \cdot \mathbb{I}[\text{barline\_type}(\hat{m}) = \text{barline\_type}(m)]$$
   and gap penalty $\gamma = 0.25$. Unaligned GT measures count as 100% false negatives; unaligned predicted measures count as 100% false positives.
2. **Optimal Voice-Bijection + Bipartite Event Matching:** Within each aligned system/measure and staff, solve the linear sum assignment (Hungarian algorithm) over voice-ID bijections $\pi: \hat{V} \leftrightarrow V$ maximizing matched notes, then perform exact bipartite matching over notes/rests. This eliminates arbitrary voice-numbering penalties (`v1`/`v2` swapped) while strictly penalizing voice merging or splitting.

---

## 1. Four-Axis Scoring Hierarchy

### Axis 1: Core Note Accuracy (`S_note`)

Evaluated across a 3-level diagnostic ladder:

| Match Level | Match Criteria (Exact Rational Time) | Diagnostic Purpose |
|---|---|---|
| **L1a: Sounding** | MIDI pitch $p \in [0, 127]$ + measure-relative onset $t$ | Basic pitch/onset detection |
| **L1b: Rhythmic** | L1a + written duration $d$ (plus grace/tuplet flag) | Rhythm & duration fidelity |
| **L1c: Strict Engraving (Headline)** | L1b + exact diatonic spelling `(step, alter, octave)` + staff assignment + voice class under optimal $\pi$ + chord/cue flags | True engraving-grade note accuracy |

$$S_{\text{note}}(P) = F1_{\text{strict}}(P) = \frac{2\,|M_{\text{strict}}|}{|N_{\text{pred}}| + |N_{\text{gt}}|}$$

Secondary diagnostics logged alongside `S_note`: Conditional Spelling Accuracy ($\text{Acc}_{\text{spell}}$), Conditional Duration Accuracy ($\text{Acc}_{\text{dur}}$), and Rest F1 ($F1_{\text{rest}}$).

### Axis 2: Structural & Rhythmic Integrity (`S_struct`)

1. **Measure-Exact Rate (`MER`):** Fraction of GT measures with 100% match on strict notes, rests, barlines, and beat sum.
2. **Barline Alignment F1 (`F1_bar`):** Exact match on measure boundary alignment and barline subtype (`regular`, `double`, `final`, `repeat_start`, `repeat_end`, `volta`, `dashed`).
3. **Beat-Sum Validity Rate (`BSVR`):** Fraction of predicted `(measure, staff, voice)` streams whose rational duration sum equals the active time signature (exempting GT-annotated anacruses, cadenzas, and mid-measure repeats).
4. **Active Context State Accuracy (`A_state`):** Evaluated at *every matched note onset* for exact equality of active `(clef, key_sig, time_sig, ottava)`.
5. **Repeat / Volta Roadmap Similarity (`A_road`):** Unroll GT and predicted repeat roadmaps into measure sequences $R_{\text{gt}}, R_{\text{pred}}$; score via $1 - \frac{\text{Lev}(R_{\text{pred}}, R_{\text{gt}})}{\max(|R_{\text{pred}}|, |R_{\text{gt}}|)}$.
6. **Multi-System / Multi-Page Continuity (`S_cont`):** F1 over part-to-staff grouping and cross-system/cross-page ties, slurs, hairpins, and ottavas.

$$S_{\text{struct}}(P) = 0.25\,\text{MER} + 0.20\,F1_{\text{bar}} + 0.15\,\text{BSVR} + 0.20\,A_{\text{state}} + 0.10\,A_{\text{road}} + 0.10\,S_{\text{cont}}$$

*(Components not present on a page have their weights renormalized across active components.)*

### Axis 3: Expressive & Non-Note Fidelity (`S_expr`)

Category-macro-averaged F1 across 5 non-note layers:
1. **Mid-Piece Context Changes (`F1_ctx`):** Explicit mid-piece clef, key, time, and ottava markers.
2. **Articulations & Ornaments (`F1_art`):** Staccato, accent, tenuto, marcato, fermata, trill, mordent, turn, arpeggio, breath mark.
3. **Dynamics & Hairpins (`F1_dyn`):** Point dynamics within $\pm \frac{1}{8}$ beat; hairpins matched on type + span $\text{IoU} \ge 0.70$.
4. **Slurs & Ties (`F1_slur`):** Ties matched strictly on `(start_note, end_note)`; slurs matched on `(staff, start_onset, end_onset)` with span $\text{IoU} \ge 0.75$.
5. **Textual & Symbolic Layers (`F1_text`):** Lyrics (Unicode NFC-normalized syllable $1 - \text{CER}$ across Latin, Cyrillic, CJK, Greek, and RTL Hebrew), chord symbols & Nashville numerals `(root, quality, extensions, bass)`, harp pedaling, and tempo/metronome/rehearsal marks.

$$S_{\text{expr}}(P) = \frac{1}{|\mathcal{C}_{\text{active}}(P)|} \sum_{c \in \mathcal{C}_{\text{active}}(P)} F1_c(P)$$

### Axis 4: Playability vs. Engraving Fidelity (`S_play` vs. `S_eng`)

- **Playability Score (`S_play`):** Render both GT and prediction through a deterministic reference performance engine (expanding repeats/voltas, resolving ties, applying key signatures, accidentals, and ottavas) and compute unrolled sounding MIDI-event F1 on `(midi_pitch, unrolled_beat_onset, sounding_duration)`.
- **Engraving–Playability Gap ($\Delta_{\text{play-eng}} = S_{\text{play}} - S_{\text{eng}}$, where $S_{\text{eng}} \equiv S_{\text{note}}$):** Exposes models that sound acceptable in MIDI while producing unusable notation (wrong enharmonic spelling, merged voices, omitted key signatures).

---

## 2. Human-Utility, Catastrophic Failure & Negative-Control Metrics

### 2.1 Weighted Fixes Per Page (`wFPP`) & Root-Cause Bulk-Repair Factoring

We compute a **minimum-cost editor script** transforming prediction → GT in a standard notation editor, measured in **Normalized Edit Units (`NEU`)** where $1.0\text{ NEU} \approx 1$ atomic symbol edit ($\approx 2.5\text{–}3.0\text{ s}$ for a proficient engraver).

**Root-Cause Bulk-Repair Factoring:** Before counting per-note edits, the scorer evaluates bulk structural repairs (fixing a wrong clef + diatonic span shift; fixing a key signature + respelling accidentals; inserting/deleting a barline + re-barring) and takes the minimum of `(bulk structural fix + residual note fixes)` vs. `(individual note fixes)`.

| Edit Cost Level | `NEU` | Representative Notation-Editor Operations |
|---|---:|---|
| **E0: Micro** | 0.5 | Add/delete/change staccato, accent, tenuto, fermata, dynamic mark, tie toggle |
| **E1: Atomic** | 1.0 | Fix single note pitch, accidental/enharmonic respell, duration tweak (no reflow), slur endpoint adjust, lyric syllable edit, chord symbol edit |
| **E2: Local Structural** | 2.5 | Insert/delete note or rest (cursor + rhythm + pitch), reassign note voice/staff, fix tuplet bracket |
| **E3: Measure/Context Structural** | 5.0 | Insert/delete barline + re-bar, fix clef/key/time change (+ bulk span shift), fix repeat/volta bracket |
| **E4: System Structural** | 12.0 | Fix merged/split grand staff, repair part/instrument bracket across system break |

### 2.2 Rational Musician Re-Entry Cap & Net Time Saved Ratio (`NTSR`)

For every measure $m$, edit cost is capped at full manual re-entry:

$$\text{Cost}_{\text{eff}}(m) = \min\!\Big(\text{EditCost}(\hat{m} \to m),\; c_{\text{clear}} + \text{TranscribeCost}(m)\Big), \qquad c_{\text{clear}} = 1.5\text{ NEU}$$

Summed over page $P$ (for music pages with $\text{TranscribeCost}(P) > 0$):
- **Weighted Fixes Per Page:** $\text{wFPP}(P) = \sum_{m \in P} \text{Cost}_{\text{eff}}(m)$ (plus density-normalized `wFP100N` = NEU per 100 GT notes).
- **Net Time Saved Ratio:**
  $$\text{NTSR}(P) = 1 - \frac{\text{wFPP}(P)}{\text{TranscribeCost}(P)} \in (-\infty, 1]$$
  - `NTSR = 1.0`: Zero-touch perfection.
  - `NTSR >= 0.70`: High-utility product bar (`>= 70%` manual engraving time saved).
  - `NTSR <= 0`: Worse than starting from a blank page. Report **Negative-Utility Page Rate (`NUPR`)** = fraction of pages with `NTSR <= 0`.

### 2.3 Catastrophic Failure Penalties & Rate (`CFR`)

A core music page ($N_{\text{gt}} > 0$) triggers a **Catastrophic Failure** flag (`CF = 1`) if *any* of the following occur:
1. **Unparseable / Schema-Invalid Output:** Fails reference MusicXML/MEI parser $\implies Q(P) = 0$, $\text{wFPP}(P) = 1.2 \cdot \text{TranscribeCost}(P)$.
2. **Skipped / Empty Page:** $N_{\text{pred}} = 0$ when $N_{\text{gt}} > 0 \implies Q(P) = 0$.
3. **Dropped System(s):** Any GT system has note recall `< 15%`. Applies multiplicative penalty $0.85^{k_{\text{dropped}}}$ to $Q(P)$.
4. **Hallucination / Repetition Loop:** $N_{\text{pred}} > 1.5 \cdot N_{\text{gt}}$ on a page, OR a predicted measure $n$-gram ($n \ge 2$) repeats $\ge 3\times$ consecutively when absent in GT. Applies penalty $\text{LoopPen}(P) = \min\!\big(1,\, \frac{1.5\,N_{\text{gt}}}{\max(N_{\text{pred}}, 1)}\big)$.
5. **Structural Collapse:** Page $\text{BSVR} < 0.50$ OR $|M_{\text{pred}} - M_{\text{gt}}| / M_{\text{gt}} > 0.25$.

Report $\text{CFR}_s$ per domain stratum, $\text{CFR}_{\max} = \max_s \text{CFR}_s$, and $\text{CFR}_t$ per complexity tier.

### 2.4 Negative-Control Gate (`NC-Gate`) — Handling `n_gt = 0` Pages Without Division by Zero

The **40 negative-control pages** (`16 dev-v1 / 24 test-v1`; see `docs/05-adversarial-stress-tests.md` Family `3B`) include non-music pages (title pages, text libretti, tables/diagrams, blank manuscript staff paper) where $N_{\text{gt}} = 0$ and $\text{TranscribeCost}(P) = 0$.

- **Strict Exclusion from `Q(P)` / `NS` Averaging (`PageMetrics.is_negative_control`):** Negative-control pages are explicitly flagged via `PageMetrics.is_negative_control` (as well as `n_gt == 0` with `transcribe_cost == 0`) so blank-staff pages containing `<measure>` tags are strictly routed to `nc_gate` and **never** misclassified into music strata or fed into `compute_page_quality` / `NTSR(P)` (avoiding `0/0` undefined F1 and division by zero in `TranscribeCost`).
- **Dedicated Negative-Control Metrics:** Let $\mathcal{N}_0$ be the set of negative-control pages in the split:
  - **Total Negative-Control False-Positive Notes:** $\text{NC\_FP} = \sum_{P \in \mathcal{N}_0} N_{\text{pred}}(P)$ (recorded in `report.json` under `layer2_matrix_and_deltas.adversarial_scorecard.non_music_fp_count` and top-level `nc_gate`).
  - **Non-Music Hallucination Rate:** $\text{NMHR} = \frac{|\{P \in \mathcal{N}_0 : N_{\text{pred}}(P) > 0\}|}{|\mathcal{N}_0|}$.
  - **Two-Page Spread Ordering Accuracy:** Fraction of 2-page spread controls where left-page systems strictly precede right-page systems without horizontal cross-gutter merging.
- **Non-Vacuous Leaderboard Eligibility Gate:**
  - **PASS (`status = "PASS"`, Verified Leaderboard Status):** $|\mathcal{N}_0| > 0$, $\text{NMHR} = 0\%$ ($\text{NC\_FP} = 0$), **and** Two-Page Spread Ordering Accuracy $= 100\%$.
  - **INCONCLUSIVE (`status = "INCONCLUSIVE"`, `nc_pass = False`):** If $|\mathcal{N}_0| = 0$ (`n_pages == 0`), `compute_negative_control_metrics()` returns `nc_pass = False` and `status = "INCONCLUSIVE"` rather than passing vacuously (unless `allow_empty_nc=True` / `--allow-empty-nc` is explicitly enabled for dev subsets).
  - **FAIL (`status = "FAIL"`, `[NC-FAIL]`):** Any submission with $\text{NC\_FP} > 0$ or spread-ordering failure is flagged `[NC-FAIL]` on the public leaderboard, ineligible for Verified Leaderboard Status, and reported with an explicit penalty-adjusted diagnostic $NS_{\text{nc}} = NS \cdot (1 - 0.25 \cdot \text{NMHR})$ alongside raw $NS$. `validate_report()` enforces the exact `ns_nc == ns_score * (1 - 0.25 * nmhr)` arithmetic and `nc_pass` consistency.

---

## 3. Three-Bucket Ground-Truth Equivalence Policy

| Bucket | Rule | Examples |
|---|---|---|
| **A: Strictly Equivalent** *(Canonicalized away — 0 penalty)* | Visually/internally equivalent representations with identical musical meaning | Stem direction (unless disambiguating polyphony), beaming groupings *(auxiliary only)*, exact $x/y$ coordinates, slur Bézier points, internal voice/part IDs (matched via optimal bijection $\pi$), note order within a chord, full-measure rest vs. equal-duration rest, redundant cautionary accidentals. |
| **B: Musicologically Distinct** *(Penalized in Engraving; tolerated only in Playability)* | Changes harmonic, rhythmic, or structural reading | Enharmonic spelling (`B#3` vs `C4`, `Fx` vs `G`), within-measure tie/syncopation spelling, voice merging or splitting, wrong staff in grand-staff notation, omitting a key signature and writing inline accidentals instead. |
| **C: Genuine Ambiguity** *(Accepted via Multi-Reference `alt_set`)* | Real human disagreement in handwritten manuscripts or heavily degraded scans | Ambiguous slur endpoint ($\pm 1$ note), illegible ink blot vs. staccato dot, tie vs. slur on repeated notes, smeared accidental. |

All `ALS` and `HWM` test pieces undergo dual-independent human transcription + 3rd-party adjudication, and inter-annotator agreement (`Annotator A` vs `Annotator B` via the exact reference scorer) is published as the empirical human ceiling per stratum.

---

## 4. Canonical Composite North Star Score (`NS`) & Companion Tier-Weighted `NS_tier`

### 4.1 Per-Page Quality Score $Q(P) \in [0, 100]$ (`40 / 25 / 20 / 15` Canonical Weights)

$$Q_{\text{raw}}(P) = 100 \cdot \Big( 0.40\,S_{\text{note}}(P) + 0.25\,S_{\text{struct}}(P) + 0.20\,S_{\text{expr}}(P) + 0.15\,\max\big(0,\, \text{NTSR}(P)\big) \Big)$$

$$Q(P) = Q_{\text{raw}}(P) \cdot \mathbb{I}[\text{parseable} \land \neg\text{empty}] \cdot (0.85)^{k_{\text{dropped\_sys}}} \cdot \text{LoopPen}(P)$$

Each domain stratum score $Q_s$ ($s \in \{\text{CDR}, \text{ALS}, \text{RWP}, \text{HWM}\}$) is the **work-level macro-average** of $Q(P)$, reported with 95% work-clustered bootstrap confidence intervals (1,000 resamples).

### 4.2 Primary Headline Cross-Domain Composite (`NS`)

$$M_{\text{geom}} = \left(\prod_{s \in \mathcal{D}} \max(Q_s,\, 0.1)\right)^{1/4}$$

$$NS = \Big( 0.75\,M_{\text{geom}} + 0.25\,\min_{s \in \mathcal{D}} Q_s \Big) \cdot \Big(1 - 0.50\,\max_{s \in \mathcal{D}} \text{CFR}_s\Big)$$

### 4.3 Official Companion Tier-Weighted North Star Score (`NS_tier`)

To track frontier progress across musical complexity independently of visual domain, every evaluation also reports the **6-Tier Weighted North Star (`NS_tier`)**. Let $Q_t$ be the work-level macro-average of $Q(P)$ and $\text{CFR}_t$ the page-level Catastrophic Failure Rate for each complexity tier $t \in \mathcal{T} = \{T0, T1, T2, T3, T4, T5\}$, weighted by:

$$w_t = \big\{\, T0: 0.05,\;\; T1: 0.15,\;\; T2: 0.25,\;\; T3: 0.25,\;\; T4: 0.18,\;\; T5: 0.12 \,\big\}, \qquad \sum_{t \in \mathcal{T}} w_t = 1.00$$

$$M_{\text{tier,geom}} = \prod_{t \in \mathcal{T}} \max(Q_t,\, 0.1)^{w_t}$$

$$NS_{\text{tier}} = \Big( 0.75\,M_{\text{tier,geom}} + 0.25\,\min_{t \in \mathcal{T}} Q_t \Big) \cdot \Big(1 - 0.50\,\max_{t \in \mathcal{T}} \text{CFR}_t\Big)$$

Missing complexity tiers score $Q_t = 0.0$ and $\text{CFR}_t = 1.0$, enforcing the same full-matrix anti-gaming guarantee across musical complexity as `NS` enforces across visual domains (`strict_missing_tiers` defaults to `True` on `test*` splits in the CLI, with an explicit `--allow-missing-tiers` dev override).

### 4.4 Calibration Examples for Primary `NS` (Verified in `tests/test_scoring.py`)

| System Profile | `(CDR, ALS, RWP, HWM)` | `CFR_max` | `M_geom` | `NS` |
|---|---|---:|---:|---:|
| Clean-only specialist | `(98, 92, 35, 10)` | `0.60` | `42.15` | **`23.88`** (~23.9) |
| Printed+Photo strong, HW weak | `(95, 88, 80, 30)` | `0.25` | `66.93` | **`50.48`** (~50.5) |
| Balanced universal system | `(90, 84, 76, 68)` | `0.04` | `79.06` | **`74.77`** (~74.8) |

---

## 5. v0.3 Forensic Telemetry & Provenance Extensions

To diagnose *why* a system loses points without perturbing the headline `NS` formula, v0.3 reports surface additive diagnostic telemetry across Layers 1, 2, 4, and top-level `provenance`:

- **Expressive Split (`layer1_headline.axes_macro`):**
  - `s_expr_music` — Macro-average F1 over musical expressive layers (`tie_slur`, mid-piece `ctx` changes, `dyn`, `art`), isolating musical expression from OCR text.
  - `s_expr_text` — Macro-average F1 over textual/symbolic layers (`lyrics`, `harmony`, `tempo`, `rehearsal`, `words`) across all music pages.
  - `s_expr_text_nonempty` — Same as `s_expr_text`, restricted strictly to non-NC pages containing `>= 1` ground-truth text item (`n_gt_text >= 1`), avoiding dilution by text-free instrumental pages.
- **Paired HWM Photo Robustness Delta (`layer2_matrix_and_deltas.paired_deltas.delta_hwm_photo`):**
  - Mean `Q(HWM_photo) - Q(HWM_clean)` across paired handwritten manuscript pages sharing a `paired_anchor_id`, partitioned by `source_type` (e.g., phone/camera/degraded vs archival scan) or `visual_severity` (`V1`/`V2` vs `V3`/`V4`).
- **Catastrophic Failure Attribution (`layer4_forensic_pack.cfr_by_reason`):**
  - Fraction of evaluated music pages triggering each of the 5 CF triggers (`unparseable`, `empty_output`, `dropped_system`, `hallucination_loop`, `structural_collapse`).
- **Era & Capture-Artifact Slices (`layer4_forensic_pack.metadata_slices`):**
  - Optional per-`era` (`<=18c`, `19c`, `20c_21c`) and per-`capture_artifacts` slice summaries (`count`, `mean_q`, `mean_s_note`, `mean_s_struct`, `mean_s_expr`, `cfr`) aligned with `page_metadata.schema.json`.
- **Evaluation Provenance (`provenance`):**
  - Optional top-level object recording `manifest_sha256`, `scorer_version`, `git_sha`, `seed`, `export_backend`, `py_fallback_count`, and `rust_pages` for reproducible and honest reporting of export pipelines.

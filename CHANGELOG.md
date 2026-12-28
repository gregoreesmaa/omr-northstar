# Changelog

All notable changes to **OMR-NorthStar** are documented in this file.
This project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.0.1] - 2026-12-28

### Fixed
- **Symmetric split-bar `s_play` parity (`cer.py`)**: Added the symmetric branch in `align_and_score_cer()` so when a prediction emits a partial `implicit="yes"` bar (`p_is_partial` with `0 < p_eff_act < g_len`) matching a rest-padded GT bar (`bool(mg.rests)` and all non-grace GT notes ending within `p_eff_act`), `forced_pred_lens` aligns the predicted measure's unrolled length to `g_len` instead of phase-shifting all subsequent bars. `Oracle GT == 1.0` remains strictly invariant.
- **Non-visible XML provenance `<creator type="...">` filter (`cer.py`)**: Skipped non-visible MusicXML/MEI provenance `<creator>` types (`electronicEditor`, `electronicEncoder`, `originalDocumentOwner`, `firstPublisher`, `engraver`, `encoder`, `software`, `transcriber`), while preserving visible author roles (`""`, `composer`, `lyricist`, `arranger`, `poet`, `translator`) and procedural attribution (`NorthStar Eval-Only Procedural (CC0-1.0)` with `type="composer"`).

### Notes
- **Historical comparison note**: `scorer_version` is bumped from `1.0.0` to `1.0.1`. Because `1.0.1` fixes split-bar `s_play` phase-shift penalties and removes non-visible XML provenance `<creator>` penalties in `meta_author_f1`, `1.0.1` scores on pages with rest-padded split bars or XML encoder/engraver tags are not strictly comparable to `1.0.0` runs; re-score baselines with `1.0.1` for apples-to-apples comparisons.

## [0.3.1-local-pack] - 2026-12-18

### Changed
- **Local v0.3 eval-pack errata (`261 -> 256` pages = `232` music + `24` NC)**: Excluded 5 confirmed-corrupted or information-theoretically impossible pages from `D:\tmp\northstar-eval-pack-v0.3\manifest.json` (bumped `benchmark_version` to `"0.3.1-local-pack"` with `"errata_excluded_pages"` metadata):
  - `cdr-lilypond-aloha-oe`: broken `musicxml2ly` render (35 staves, System 5 SATB staves cut off 25% across the page, title/tempo/lyrics/copyright drawn directly inside staff lines).
  - `cdr-v03-rep-tab-02-love-s-farewell-for-viol` & `rwp-v03-rep-tab-02-love-s-farewell-for-viol`: GT has `<stem>none</stem>` on 100% of notes; rendered PNG/JPGs contain zero stems, flags, beams, or dots (bare fret numbers only; rhythm cannot be inferred from pixels) plus 7-course tuning on 6 lines.
  - `cdr-v03-rep-tab-03-dowland-can-she-excuse-m` & `rwp-v03-rep-tab-03-dowland-can-she-excuse-m`: identical `<stem>none</stem>` zero-rhythm bare fret numbers plus 7-course lute tuning on 6 lines.
- **Anti-contamination preservation**: All 5 works remain in `eval_contamination_manifest.json` (`261` `northstar_v0.3` contamination entries retained) so training decontamination protection is never weakened.

## [1.0.0] - 2026-12-05

### Added
- **End-to-end directory CLI (`omr-northstar eval-dir`)**: evaluate a directory of predicted `.musicxml`, `.xml`, `.mxl`, `.empty.json`, or `.abstain` files directly against a split manifest with per-page crash isolation (`parseable=False`, `CF=1`) and atomic `*.tmp` + `os.replace` JSON output.
- **Blind decontamination CLI (`omr-northstar decontam`)**: build salted symbolic 8-gram scrubbing indices and audit candidate training corpora for overlap without exposing sealed test notation.
- **Explicit `PageMetrics.is_negative_control` flag**: ensures blank-staff negative-control pages with `<measure>` tags (such as `ns-pilot-006.musicxml`) are routed strictly to `nc_gate` and never misclassified into music strata.
- **Optional `provenance` object in `schemas/report.schema.json` and `validate_report()`**: records `manifest_sha256`, `scorer_version`, `git_sha`, `seed`, `export_backend`, `py_fallback_count`, and `rust_pages` without violating `additionalProperties: false`.
- **v0.3 forensic telemetry**: `s_expr_music`, `s_expr_text`, `s_expr_text_nonempty`, `delta_hwm_photo`, `cfr_by_reason`, and `metadata_slices` (`by_era`, `by_capture_artifact`).
- **OSS & CI polish**: `150/150` unittest suite, GitHub Actions CI matrix (Python 3.10–3.12), `CITATION.cff`, `CHANGELOG.md`, PEP 561 `omr_northstar/py.typed`, and `[project.urls]` in `pyproject.toml`.
- **Legal & attribution clarity**: documented NIFC (`chopinscores.org`, `CC-BY-4.0`) and `PDM-1.0` upstream attributions alongside the internal-eval-only BnF Gallica ToS caveat for `debussy-omr`.

### Changed
- **Anti-gaming NC-Gate hardening**: `compute_negative_control_metrics()` returns `nc_pass=False` (`status="INCONCLUSIVE"`) when `n_pages == 0` unless `allow_empty_nc=True` is explicitly set; `validate_report()` now enforces `ns_nc == ns_score * (1 - 0.25 * nmhr)` arithmetic and `nc_pass` consistency.
- **Strict pairwise regression diffing (`compare_reports`)**: fails comparison (`passed=False`) on `nc_pass` regression (`True -> False`), `split_mismatch`, or page-set mismatch (`n_only_a > 0` / `n_only_b > 0`) in strict/default mode.
- **Strict missing-tier scoring on test splits**: `build_report(..., strict_missing_tiers=...)` defaults to `True` on `test*` splits in the CLI (`--allow-missing-tiers` dev override).
- **Normalized CDR engraver cap**: `validate_page_records()` strips trailing parenthetical font suffixes (e.g., `MuseScore 4 (Leland)` → `MuseScore 4`) before enforcing the 15% CDR engraver cap.
- **Repeat, volta & tempo matching fidelity**: `cer.py` includes `repeat_start`, `repeat_end`, and `volta` in barline matching, and matches metronome/tempo marks at the measure level regardless of sub-measure offset.

### Security
- **`.mxl` zip-bomb DoS guard**: `cer.parse_musicxml_file()` and `read_musicxml_text()` enforce a 32 MiB uncompressed size cap on both zip header metadata and streamed decompressed bytes.

## [0.3.0] - 2026-11-28

### Added
- v0.3 extended CER sub-metrics (`f1_volta`, `f1_figured_bass`, `f1_pedal`, `f1_measure_repeat`, `f1_tremolo`, `f1_notehead`, `f1_slash`, `f1_transpose`, `f1_part_name`, `f1_instrument_name`).
- `era` and `capture_artifacts` optional metadata fields in `schemas/page_metadata.schema.json`.
- R1 security and validation hardening (`ArithmeticError` guards, 256-staff cap, zero-duration BSVR anti-gaming).

## [0.1.0] - 2026-11-10

### Added
- Initial public release of OMR-NorthStar specifications, Draft 2020-12 JSON Schemas, 12-page CC0 pilot fixture pack, and zero-dependency deterministic reference scorer.

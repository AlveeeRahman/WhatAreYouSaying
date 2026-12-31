# Issue #15: build report

Branch `ways-issue-15`, from `waysV2` at dfd01e8. The code for all three items is in d1781ed, with
fixes in e96ef73 and 66dce2b. The docs are in ea81731 and 66dce2b.

| item | commits | tests that prove it | still missing |
|---|---|---|---|
| 1. Temperature fallback in long-form decoding (`decode_windows`, `transcribe_long(temperature_fallback=True, seed=)`, `ways decode`) | d1781ed, 66dce2b | `tests/test_trace.py`: `test_the_fallback_re_decodes_at_higher_temperatures_and_a_seed_repeats_it`, `test_each_decision_follows_whispers_rule_from_the_reported_numbers`, `test_without_fallback_the_decode_is_greedy_and_the_same_as_transcribe_long`, `test_windows_follow_long_form_seeking_and_carry_the_earlier_text`. `tests/test_long_form_models.py`: `test_the_long_form_report_is_transformers_decode_window_by_window`, `test_a_forced_fallback_samples_real_speech_and_repeats_with_its_seed` | The no-speech probability is reported only with the fallback on. Beam search (faster-whisper's default of 5) is not offered. The decode matches transformers' long-form generate, not OpenAI's whisper loop: for instance, transformers does not reset the earlier text the way OpenAI's whisper does after a high-temperature window. This was read in the transformers source and is not tested here |
| 2. Exact window replay (`ways explain --trace T --window N`, schema `ways-trace/1`, single-window case adapter, `FileFeatures`) | d1781ed, e96ef73, 66dce2b | `tests/test_trace.py`: `test_file_features_are_what_the_decoder_received`, `test_file_features_of_a_changed_window_match_the_whole_file_recomputed` (9 cases), `test_the_raw_log_mel_is_the_extractors_before_its_clamp`, `test_a_trace_round_trips_and_replays_the_exact_tokens`, `test_replay_is_teacher_forced_and_scores_only_the_output_tokens`, `test_text_windows_are_tokenised_and_say_so`, `test_a_malformed_trace_is_refused_with_its_reason` (13 cases), `test_a_trace_that_does_not_fit_the_model_or_the_audio_is_refused`, `test_the_single_window_case_adapter`, `test_the_cli_replays_a_trace_window_and_scans_a_trace`, `test_the_cli_replays_a_single_window_case_on_its_own_audio` | A trace from another decoder is replayed on the window's own audio (features `window`). Its log-mel normalisation and its runtime (for instance CTranslate2 in float16) can differ from what that decoder computed, and WAYS cannot check this without the whole session's audio |
| 3. Whole-file scan (`ways scan`, `ways/scan.py`, score `d_prev_text - d_audio`) | d1781ed, e96ef73 | `tests/test_trace.py`: `test_the_scan_ranks_by_the_documented_score_and_writes_both_files`. `tests/test_long_form_models.py`: `test_the_scan_ranks_planted_words_above_the_real_ones` (whisper-tiny and whisper-base, precision at k = 8 of 1.0 for both), `test_ways_scan_decodes_and_ranks_a_whole_file` | The controlled test is one constructed recording. The ranking is not evaluated on real recordings with known invented words |

## Checks run

- `make test`: 150 passed, 2 failed. The 2 failures are a test file outside this change, which need the
  git-ignored `experiments/cache` data that a fresh worktree lacks. They failed before any change too
  (4 failures in a test file outside this change on dfd01e8).
- `make lint`: all checks passed.
- `make test-default-path` on the GPU machine (CPU and CUDA, white-box and black-box): 4 passed.
- `tests/test_long_form_models.py`, `tests/test_trace.py` and the existing model tests on CUDA:
  52 passed.

## Audit

- The earlier text keeps its last 223 tokens, as transformers' long-form decoding does (the window's
  prompt is checked against the earlier windows' segments cut to 223 tokens, and the longest prompt of
  the 92 s test file holds exactly 223). Prompt tokens are never scored.
- One seed gives identical fallback output on two runs, on the CPU and on CUDA.
- Window boundaries follow transformers' long-form seeking.
- Timestamp tokens stay in the replayed sequence, are not scored, and are listed with their times.
- A malformed trace is refused with its reason.
- No new dependency.
- The CHANGELOG notes are under a level-3 `Unreleased` heading, because
  `tests/test_packaging.py::test_one_version_everywhere` requires the first level-2 heading to be the
  version. The test was not changed.

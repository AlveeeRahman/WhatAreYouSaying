# Made-up words in long pauses

## whisper-base, long-form transcription of 60 recordings

| earlier-text conditioning | mean WER | recordings with made-up words in pause segments | made-up words there | recordings with copied 4-grams | copied 4-grams |
|---|---|---|---|---|---|
| on | 0.045 | 7 of 60 | 27 | 1 | 18 |
| off | 0.047 | 3 of 60 | 3 | 0 | 0 |

By pause and fill, conditioning on (off): recordings with made-up words in pause segments.

| pause | silence | room | bursts |
|---|---|---|---|
| 12 s | 1 (1) | 1 (1) | 1 (1) |
| 20 s | 1 (0) | 1 (0) | 2 (0) |

## whisper-large-v3, long-form transcription of 60 recordings

| earlier-text conditioning | mean WER | recordings with made-up words in pause segments | made-up words there | recordings with copied 4-grams | copied 4-grams |
|---|---|---|---|---|---|
| on | 0.278 | 6 of 60 | 151 | 8 | 742 |
| off | 0.016 | 0 of 60 | 0 | 0 | 0 |

By pause and fill, conditioning on (off): recordings with made-up words in pause segments.

| pause | silence | room | bursts |
|---|---|---|---|
| 12 s | 0 (0) | 2 (0) | 1 (0) |
| 20 s | 0 (0) | 1 (0) | 2 (0) |

## whisper-base, WAYS on 8230-279154_bursts_20s, the recording with the most made-up words in pause segments (pause 8.80 to 28.80 s, 0.1 s patches, 8 bands)

Window 1, 9.00 to 39.00 s, 23 tokens (0 made up against the reference), earlier text 28 decoder tokens.
Re-decoded with `--prev-text-auto`: the same words as the long-form run.

| tokens | n | median surprisal with earlier text | without | median rise without | top patch in the pause | top patch inside the token's long-form segment | median distance top patch to the teacher-forced timestamp |
|---|---|---|---|---|---|---|---|
| placed in the pause | 23 | 0.03 | 0.03 | +0.00 | 4% | 4% | 0.11 s |

Window 2, 22.00 to 52.00 s, 43 tokens (22 made up against the reference), earlier text 51 decoder tokens.
Re-decoded with `--prev-text-auto`: different words from the long-form run.

| tokens | n | median surprisal with earlier text | without | median rise without | top patch in the pause | top patch inside the token's long-form segment | median distance top patch to the teacher-forced timestamp |
|---|---|---|---|---|---|---|---|
| copied from the earlier text | 22 | 0.01 | 0.02 | +0.00 | 0% | 95% | 0.12 s |
| other | 21 | 0.01 | 0.01 | -0.00 | 0% | 95% | 0.09 s |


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

| tokens | n | Whisper placed them in the pause | copied from the earlier text | median surprisal with earlier text | without | rise of more than 0.5 nats without | a patch erasure flips the token | top patch in the pause | top patch inside the token's long-form segment |
|---|---|---|---|---|---|---|---|---|---|
| spoken | 23 | 100% | 0% | 0.03 | 0.03 | 4% | 22% | 4% | 4% |

Window 2, 22.00 to 52.00 s, 43 tokens (22 made up against the reference), earlier text 51 decoder tokens.
Re-decoded with `--prev-text-auto`: different words from the long-form run.

| tokens | n | Whisper placed them in the pause | copied from the earlier text | median surprisal with earlier text | without | rise of more than 0.5 nats without | a patch erasure flips the token | top patch in the pause | top patch inside the token's long-form segment |
|---|---|---|---|---|---|---|---|---|---|
| made up | 22 | 0% | 100% | 0.01 | 0.02 | 0% | 5% | 0% | 95% |
| spoken | 21 | 0% | 0% | 0.01 | 0.01 | 0% | 10% | 0% | 95% |

## whisper-large-v3, WAYS on 8555-292519_room_12s, the recording with the most made-up words in pause segments (pause 36.32 to 48.32 s, 0.2 s patches, 4 bands)

Window 1, 36.32 to 66.32 s, 86 tokens (71 made up against the reference), earlier text 90 decoder tokens.
Re-decoded with `--prev-text-auto`: different words from the long-form run.

| tokens | n | Whisper placed them in the pause | copied from the earlier text | median surprisal with earlier text | without | rise of more than 0.5 nats without | a patch erasure flips the token | top patch in the pause | top patch inside the token's long-form segment |
|---|---|---|---|---|---|---|---|---|---|
| made up | 71 | 72% | 0% | 0.15 | 0.19 | 0% | 0% | 0% | 1% |
| spoken | 15 | 100% | 0% | 0.43 | 0.52 | 0% | 20% | 0% | 0% |

Window 2, 45.36 to 67.31 s, 97 tokens (72 made up against the reference), earlier text 91 decoder tokens.
Re-decoded with `--prev-text-auto`: different words from the long-form run.

| tokens | n | Whisper placed them in the pause | copied from the earlier text | median surprisal with earlier text | without | rise of more than 0.5 nats without | a patch erasure flips the token | top patch in the pause | top patch inside the token's long-form segment |
|---|---|---|---|---|---|---|---|---|---|
| made up | 72 | 71% | 0% | 0.09 | 0.09 | 0% | 0% | 0% | 1% |
| spoken | 25 | 56% | 0% | 0.27 | 0.30 | 4% | 12% | 0% | 0% |

## whisper-large-v3, WAYS on 8224-274384_bursts_20s, the recording with the most copied text (pause 28.53 to 48.53 s, 0.2 s patches, 4 bands)

Window 1, 29.30 to 59.30 s, 207 tokens (184 made up against the reference), earlier text 73 decoder tokens.
Re-decoded with `--prev-text-auto`: different words from the long-form run.

| tokens | n | Whisper placed them in the pause | copied from the earlier text | median surprisal with earlier text | without | rise of more than 0.5 nats without | a patch erasure flips the token | top patch in the pause | top patch inside the token's long-form segment |
|---|---|---|---|---|---|---|---|---|---|
| made up | 184 | 0% | 0% | 0.00 | 0.01 | 0% | 5% | 2% | 0% |
| spoken | 23 | 100% | 0% | 0.00 | 0.00 | 9% | 0% | 0% | 100% |

Window 2, 58.94 to 64.82 s, 207 tokens (207 made up against the reference), earlier text 96 decoder tokens.
Re-decoded with `--prev-text-auto`: different words from the long-form run.

| tokens | n | Whisper placed them in the pause | copied from the earlier text | median surprisal with earlier text | without | rise of more than 0.5 nats without | a patch erasure flips the token | top patch in the pause | top patch inside the token's long-form segment |
|---|---|---|---|---|---|---|---|---|---|
| made up | 207 | 0% | 100% | 0.01 | 0.01 | 14% | 2% | 0% | 0% |

## whisper-large-v3, WAYS on 8230-279154_silence_20s, the recording with the longest invented passage (pause 8.80 to 28.80 s, 0.2 s patches, 4 bands)

Window 1, 8.10 to 38.10 s, 43 tokens (24 made up against the reference), earlier text 28 decoder tokens.
Re-decoded with `--prev-text-auto`: different words from the long-form run.

| tokens | n | Whisper placed them in the pause | copied from the earlier text | median surprisal with earlier text | without | rise of more than 0.5 nats without | a patch erasure flips the token | top patch in the pause | top patch inside the token's long-form segment |
|---|---|---|---|---|---|---|---|---|---|
| made up | 24 | 0% | 0% | 0.45 | 0.53 | 12% | 33% | 0% | 4% |
| spoken | 19 | 100% | 0% | 0.01 | 0.01 | 0% | 0% | 0% | 95% |

Window 2, 37.40 to 65.26 s, 97 tokens (24 made up against the reference), earlier text 47 decoder tokens.
Re-decoded with `--prev-text-auto`: different words from the long-form run.

| tokens | n | Whisper placed them in the pause | copied from the earlier text | median surprisal with earlier text | without | rise of more than 0.5 nats without | a patch erasure flips the token | top patch in the pause | top patch inside the token's long-form segment |
|---|---|---|---|---|---|---|---|---|---|
| made up | 24 | 0% | 0% | 0.68 | 0.74 | 12% | 25% | 0% | 17% |
| spoken | 73 | 0% | 0% | 0.00 | 0.00 | 1% | 7% | 0% | 86% |

## whisper-large-v3, word sources on the long-form windows as Whisper saw them

Every word of every window of the recordings above, replayed: 8555-292519_room_12s (3 windows, replay matches the saved transcript), 8224-274384_bursts_20s (5 windows, replay matches the saved transcript), 8230-279154_silence_20s (3 windows, replay matches the saved transcript). The d columns are medians of the rise in surprisal (nats) when the source is taken away. A word leans on the source with the largest rise.

| recording | class | words | median surprisal | d audio | d earlier text | d earlier words | lean audio | lean earlier text | lean earlier words | lean none |
|---|---|---|---|---|---|---|---|---|---|---|
| 8555-292519_room_12s | spoken | 106 | 0.02 | 5.03 | 0.00 | 10.29 | 4% | 4% | 92% | 0% |
| 8555-292519_room_12s | loop | 72 | 0.06 | 0.01 | 0.01 | 1.74 | 0% | 0% | 100% | 0% |
| 8555-292519_room_12s | dropped | 19 | 0.19 | -0.05 | -0.05 | 8.09 | 0% | 0% | 100% | 0% |
| 8224-274384_bursts_20s | spoken | 92 | 0.00 | 4.74 | 0.00 | 11.48 | 4% | 0% | 96% | 0% |
| 8224-274384_bursts_20s | copy | 752 | 0.00 | -0.00 | 0.00 | 7.89 | 0% | 4% | 96% | 0% |
| 8224-274384_bursts_20s | dropped | 40 | 0.00 | -0.00 | 0.00 | 7.88 | 0% | 0% | 100% | 0% |
| 8230-279154_silence_20s | spoken | 99 | 0.00 | 4.27 | 0.01 | 11.44 | 8% | 0% | 92% | 0% |
| 8230-279154_silence_20s | invented | 20 | 0.38 | 0.31 | 0.05 | 10.63 | 0% | 10% | 90% | 0% |
| all three | spoken | 297 | 0.01 | 4.76 | 0.00 | 11.02 | 5% | 1% | 93% | 0% |
| all three | invented | 20 | 0.38 | 0.31 | 0.05 | 10.63 | 0% | 10% | 90% | 0% |
| all three | loop | 72 | 0.06 | 0.01 | 0.01 | 1.74 | 0% | 0% | 100% | 0% |
| all three | copy | 752 | 0.00 | -0.00 | 0.00 | 7.89 | 0% | 4% | 96% | 0% |
| all three | dropped | 59 | 0.00 | -0.00 | 0.00 | 8.09 | 0% | 0% | 100% | 0% |


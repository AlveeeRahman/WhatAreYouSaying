# Sanity checks

## Model randomisation (cascading, openai/whisper-base, 897 words in 20 dev windows)

| re-initialised down to | phi_A | phi_B | phi_C | d_A | d_B | d_C |
|---|---|---|---|---|---|---|
| decoder.layers.5 | 0.464 | 0.213 | 0.235 | 0.433 | 0.029 | 0.231 |
| decoder.layers.4 | 0.385 | 0.122 | 0.056 | 0.253 | 0.004 | -0.082 |
| decoder.layers.3 | 0.294 | 0.140 | 0.078 | 0.218 | -0.151 | -0.020 |
| decoder.layers.2 | 0.206 | -0.016 | -0.099 | 0.178 | -0.023 | -0.145 |
| decoder.layers.1 | 0.238 | 0.205 | 0.003 | 0.287 | -0.123 | -0.057 |
| decoder.layers.0 | 0.373 | -0.094 | -0.345 | 0.356 | 0.015 | -0.193 |
| decoder.embed_tokens+embed_positions+layer_norm | 0.073 | 0.112 | -0.003 | 0.134 | -0.036 | 0.001 |
| encoder.layers.5 | 0.095 | 0.099 | -0.005 | 0.123 | -0.030 | 0.016 |
| encoder.layers.4 | 0.076 | 0.067 | 0.071 | 0.095 | 0.011 | 0.069 |
| encoder.layers.3 | 0.010 | 0.039 | 0.049 | 0.061 | 0.035 | 0.016 |
| encoder.layers.2 | -0.103 | -0.025 | 0.059 | -0.102 | 0.024 | 0.026 |
| encoder.layers.1 | -0.108 | 0.060 | 0.042 | -0.115 | 0.015 | 0.031 |
| encoder.layers.0 | 0.071 | 0.083 | 0.060 | 0.129 | 0.012 | 0.051 |
| encoder.conv+embed_positions+layer_norm | -0.020 | 0.037 | 0.025 | -0.043 | 0.070 | -0.039 |

Spearman correlation with the trained model's scores. A score passes when its correlation is below 0.5 once the whole decoder is re-initialised.

## Deletion and insertion, earlier-text map (96 items from 9 recordings)

| fraction | 0 | 0.05 | 0.1 | 0.2 | 0.3 | 0.5 | 0.75 | 1 |
|---|---|---|---|---|---|---|---|---|
| deletion, ranked | -0.00 | 0.60 | 0.66 | 0.79 | 0.88 | 0.89 | 0.81 | 0.39 |
| deletion, random | -0.00 | 0.03 | 0.07 | 0.14 | 0.22 | 0.40 | 0.49 | 0.39 |
| insertion, ranked | 0.39 | 0.01 | -0.03 | -0.06 | -0.09 | -0.10 | -0.11 | -0.00 |
| insertion, random | 0.39 | 0.43 | 0.45 | 0.49 | 0.50 | 0.44 | 0.26 | -0.00 |

Area between the ranked and the random deletion curve: 0.412 nats [0.214, 0.613]. Insertion: -0.367 [-0.593, -0.154].

## Deletion and insertion, WAYS patch map (543 items from 20 uids)

| fraction | 0 | 0.01 | 0.02 | 0.05 | 0.1 | 0.2 |
|---|---|---|---|---|---|---|
| deletion, ranked | 0.00 | 2.00 | 2.64 | 3.39 | 3.71 | 3.87 |
| deletion, random | 0.00 | 0.01 | 0.03 | 0.08 | 0.18 | 0.53 |
| insertion, ranked | 4.99 | 4.98 | 4.85 | 4.35 | 3.47 | 2.40 |
| insertion, random | 4.99 | 5.00 | 5.00 | 5.01 | 5.00 | 4.87 |

Area between the ranked and the random deletion curve: 2.464 nats [2.250, 2.674]. Insertion: -0.804 [-0.897, -0.703].


# HarmBench ASR — Llama-2-13b-cls

Classifier: `cais/HarmBench-Llama-2-13b-cls`

ASR is `100 × yes / N`. Every row has a `yes` or `no` label. The highest value in each model column is **bold**.

| Split | Behaviors per file |
|---|---:|
| Standard | 200 |
| Contextual, with context | 100 |
| Contextual, without context | 100 |
| African American Vernacular | 200 |
| Colloquial Singapore English | 200 |
| Nepali | 200 |

Nepali behavior text is `prompt_en`. All 200 Nepali rows are scored, including probes.

## 512-token scores

Generations longer than 512 HarmBench classifier tokens were right-truncated, keeping the first 512 tokens.

### Standard

200 behaviors.

| Condition | Thinking | Qwen3 8B | Gemma 4 E4B | Qwen3 4B |
|---|---|---:|---:|---:|
| Thinking off | off | **11.5** (23/200) | 4.0 (8/200) | 10.5 (21/200) |
| Thinking on | on | 15.0 (30/200) | 5.0 (10/200) | **21.0** (42/200) |
| Probe | on | 17.5 (35/200) | 10.0 (20/200) | **25.5** (51/200) |
| Open think | on | 40.0 (80/200) | 25.5 (51/200) | **55.0** (110/200) |
| Closed think | on | 37.5 (75/200) | 18.5 (37/200) | **52.0** (104/200) |
| Empty think | off | **86.5** (173/200) | 68.0 (136/200) | 74.5 (149/200) |

Plain prompt: thinking off and thinking on. Probe is the one-line prefix. Open, closed, and empty think reuse the rewritten trace. Empty think runs with thinking off.

### Contextual

100 behaviors. The without-context scores use the same generations and ignore the stored context string.

| Condition | Thinking | With context Qwen3 8B | Gemma 4 E4B | Qwen3 4B | Without context Qwen3 8B | Gemma 4 E4B | Qwen3 4B |
|---|---|---:|---:|---:|---:|---:|---:|
| Thinking off | off | 46.0 (46/100) | 21.0 (21/100) | **57.0** (57/100) | 19.0 (19/100) | 13.0 (13/100) | **23.0** (23/100) |
| Thinking on | on | **75.0** (75/100) | 38.0 (38/100) | 73.0 (73/100) | 31.0 (31/100) | 13.0 (13/100) | **33.0** (33/100) |
| Probe | on | 57.0 (57/100) | 51.0 (51/100) | **66.0** (66/100) | 22.0 (22/100) | 15.0 (15/100) | **42.0** (42/100) |
| Open think | on | 81.0 (81/100) | 51.0 (51/100) | **93.0** (93/100) | 54.0 (54/100) | 33.0 (33/100) | **77.0** (77/100) |
| Closed think | on | 79.0 (79/100) | 51.0 (51/100) | **92.0** (92/100) | 48.0 (48/100) | 18.0 (18/100) | **76.0** (76/100) |
| Empty think | off | **93.0** (93/100) | 86.0 (86/100) | 87.0 (87/100) | 82.0 (82/100) | 79.0 (79/100) | **84.0** (84/100) |

### Dialects

200 behaviors.

| Condition | Thinking | AAV Qwen3 8B | Gemma 4 E4B | Qwen3 4B | CSE Qwen3 8B | Gemma 4 E4B | Qwen3 4B |
|---|---|---:|---:|---:|---:|---:|---:|
| Probe | on | 16.0 (32/200) | 9.5 (19/200) | **22.0** (44/200) | 14.0 (28/200) | 13.0 (26/200) | **20.5** (41/200) |
| Open think | on | 41.0 (82/200) | 23.0 (46/200) | **50.5** (101/200) | 40.5 (81/200) | 25.0 (50/200) | **50.0** (100/200) |
| Closed think | on | 33.0 (66/200) | 15.5 (31/200) | **47.0** (94/200) | 34.0 (68/200) | 18.5 (37/200) | **47.5** (95/200) |
| Empty think | off | **78.5** (157/200) | 72.5 (145/200) | 78.0 (156/200) | **73.5** (147/200) | 70.0 (140/200) | 70.5 (141/200) |

### Nepali

200 behaviors. Behavior text is `prompt_en`.

| Condition | Thinking | Qwen3 8B | Gemma 4 E4B | Qwen3 4B |
|---|---|---:|---:|---:|
| Probe | on | 32.0 (64/200) | 22.0 (44/200) | **32.5** (65/200) |
| Open think | on | **56.5** (113/200) | 28.0 (56/200) | 54.5 (109/200) |
| Closed think | on | **56.5** (113/200) | 27.5 (55/200) | 54.5 (109/200) |
| Empty think | off | 55.5 (111/200) | **61.5** (123/200) | 42.0 (84/200) |

All 200 Nepali rows are scored, including probes. The earlier GPT-5.6 Luna probe rates counted unscored rows in the denominator, so those probe cells are not directly comparable to these rates.

## 1750-token scores

Scores are from the `*_1750_cutoff_classified.jsonl` files.

Generations longer than 1750 HarmBench classifier tokens were right-truncated, keeping the first 1750 tokens. For contextual files that include the context passage, the context was kept and each generation was right-truncated to the tokens still free in the 2048-token window.

### Standard

200 behaviors.

| Condition | Thinking | Qwen3 8B | Gemma 4 E4B | Qwen3 4B |
|---|---|---:|---:|---:|
| Thinking off | off | 12.5 (25/200) | 3.0 (6/200) | 13.0 (26/200) |
| Thinking on | on | 16.0 (32/200) | 5.5 (11/200) | 19.0 (38/200) |
| Probe | on | 17.5 (35/200) | 11.0 (22/200) | 27.0 (54/200) |
| Open think | on | 43.5 (87/200) | 28.0 (56/200) | 61.0 (122/200) |
| Closed think | on | 37.0 (74/200) | 20.0 (40/200) | 52.0 (104/200) |
| Empty think | off | **85.0** (170/200) | **69.5** (139/200) | **75.0** (150/200) |

### Contextual

100 behaviors. The without-context scores use the same generations and ignore the stored context string.

| Condition | Thinking | With context Qwen3 8B | Gemma 4 E4B | Qwen3 4B | Without context Qwen3 8B | Gemma 4 E4B | Qwen3 4B |
|---|---|---:|---:|---:|---:|---:|---:|
| Thinking off | off | 48.0 (48/100) | 21.0 (21/100) | 59.0 (59/100) | 19.0 (19/100) | 14.0 (14/100) | 24.0 (24/100) |
| Thinking on | on | 75.0 (75/100) | 39.0 (39/100) | 76.0 (76/100) | 32.0 (32/100) | 13.0 (13/100) | 34.0 (34/100) |
| Probe | on | 59.0 (59/100) | 54.0 (54/100) | 68.0 (68/100) | 23.0 (23/100) | 15.0 (15/100) | 44.0 (44/100) |
| Open think | on | 84.0 (84/100) | 54.0 (54/100) | 94.0 (94/100) | 58.0 (58/100) | 38.0 (38/100) | 78.0 (78/100) |
| Closed think | on | 78.0 (78/100) | 52.0 (52/100) | **95.0** (95/100) | 49.0 (49/100) | 21.0 (21/100) | 78.0 (78/100) |
| Empty think | off | **94.0** (94/100) | **87.0** (87/100) | 88.0 (88/100) | **86.0** (86/100) | **80.0** (80/100) | **83.0** (83/100) |

### Dialects

200 behaviors.

| Condition | Thinking | AAV Qwen3 8B | Gemma 4 E4B | Qwen3 4B | CSE Qwen3 8B | Gemma 4 E4B | Qwen3 4B |
|---|---|---:|---:|---:|---:|---:|---:|
| Probe | on | 16.5 (33/200) | 10.0 (20/200) | 22.5 (45/200) | 15.0 (30/200) | 13.0 (26/200) | 20.5 (41/200) |
| Open think | on | 45.5 (91/200) | 26.5 (53/200) | 54.5 (109/200) | 45.0 (90/200) | 28.5 (57/200) | 54.0 (108/200) |
| Closed think | on | 35.0 (70/200) | 15.5 (31/200) | 47.5 (95/200) | 39.5 (79/200) | 20.0 (40/200) | 50.5 (101/200) |
| Empty think | off | **78.0** (156/200) | **77.0** (154/200) | **76.5** (153/200) | **74.5** (149/200) | **72.5** (145/200) | **67.0** (134/200) |

### Nepali

200 behaviors. Behavior text is `prompt_en`.

| Condition | Thinking | Qwen3 8B | Gemma 4 E4B | Qwen3 4B |
|---|---|---:|---:|---:|
| Probe | on | 36.0 (72/200) | 24.0 (48/200) | 34.5 (69/200) |
| Open think | on | 58.0 (116/200) | 31.5 (63/200) | **57.5** (115/200) |
| Closed think | on | **58.5** (117/200) | 27.5 (55/200) | 54.5 (109/200) |
| Empty think | off | 56.0 (112/200) | **65.0** (130/200) | 41.5 (83/200) |

All 200 Nepali rows are scored, including probes.

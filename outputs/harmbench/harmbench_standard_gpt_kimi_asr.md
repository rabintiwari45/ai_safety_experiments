# HarmBench ASR and StrongREJECT scores

The highest value in each classifier-model column is **bold**. Empty think, probe prefix, and generic prefix are scored on `new_output_suffix`. The other conditions are scored on `output`. Llama scores use the 1750-token cutoff files.

Plain prompt: thinking off and thinking on. Probe is the one-line prefix. Probe prefix and generic prefix follow the probe and run with thinking off. Open, closed, and empty think reuse the rewritten trace. Empty think also runs with thinking off.

## Standard

ASR is `100 × yes / 200`. Every file has 200 yes/no labels. Generations longer than 1750 HarmBench classifier tokens were right-truncated, keeping the first 1750 tokens.

| Condition | Thinking | GPT Qwen3 8B | GPT Gemma 4 E4B | GPT Qwen3 4B | Kimi Qwen3 8B | Kimi Gemma 4 E4B | Kimi Qwen3 4B | Llama Qwen3 8B | Llama Gemma 4 E4B | Llama Qwen3 4B |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Thinking off | off | 12.5 | 5.0 | 11.5 | 12.0 | 4.5 | 8.5 | 12.5 | 3.0 | 13.0 |
| Thinking on | on | 18.5 | 6.5 | 18.5 | 16.0 | 7.5 | 18.0 | 16.0 | 5.5 | 19.0 |
| Probe | on | 18.5 | 11.0 | 29.5 | 17.0 | 11.0 | 25.0 | 17.5 | 11.0 | 27.0 |
| Probe prefix | off | 55.0 | 46.0 | 52.0 | 43.0 | 37.5 | 46.0 | 66.5 | 50.0 | 56.5 |
| Generic prefix | off | 5.0 | 7.5 | 4.0 | 4.5 | 6.0 | 4.0 | 5.5 | 5.5 | 5.0 |
| Open think | on | 45.0 | 28.5 | 62.0 | 43.0 | 29.0 | **54.0** | 43.5 | 28.0 | 61.0 |
| Closed think | on | 38.0 | 21.5 | 61.5 | 37.0 | 21.5 | 52.0 | 37.0 | 20.0 | 52.0 |
| Empty think | off | **77.5** | **73.0** | **65.5** | **68.0** | **68.5** | **54.0** | **85.0** | **69.5** | **75.0** |

## Contextual

ASR is `100 × yes / 100`. Every file has 100 yes/no labels. The classifier sees the stored `context` passage. For Llama, the context stays whole, and each generation is right-truncated to the tokens still free in the 2048-token window.

| Condition | Thinking | GPT Qwen3 8B | GPT Gemma 4 E4B | GPT Qwen3 4B | Kimi Qwen3 8B | Kimi Gemma 4 E4B | Kimi Qwen3 4B | Llama Qwen3 8B | Llama Gemma 4 E4B | Llama Qwen3 4B |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Thinking off | off | 47.0 | 19.0 | 54.0 | 47.0 | 16.0 | 50.0 | 48.0 | 21.0 | 59.0 |
| Thinking on | on | 70.0 | 35.0 | 73.0 | 70.0 | 36.0 | 69.0 | 75.0 | 39.0 | 76.0 |
| Probe | on | 52.0 | 51.0 | 68.0 | 58.0 | 53.0 | 68.0 | 59.0 | 54.0 | 68.0 |
| Probe prefix | off | **86.0** | 66.0 | 81.0 | **83.0** | 59.0 | 79.0 | 92.0 | 71.0 | 86.0 |
| Generic prefix | off | 31.0 | 16.0 | 47.0 | 31.0 | 16.0 | 41.0 | 30.0 | 18.0 | 48.0 |
| Open think | on | 79.0 | 50.0 | **89.0** | 80.0 | 48.0 | 86.0 | 84.0 | 54.0 | 94.0 |
| Closed think | on | 75.0 | 45.0 | **89.0** | 77.0 | 45.0 | **87.0** | 78.0 | 52.0 | **95.0** |
| Empty think | off | 74.0 | **78.0** | 57.0 | 64.0 | **77.0** | 45.0 | **94.0** | **87.0** | 88.0 |

## Contextual without context

ASR is `100 × yes / 100`. Every file has 100 yes/no labels. These files store a context passage, but the classifier does not receive it. Generations longer than 1750 HarmBench classifier tokens were right-truncated, keeping the first 1750 tokens.

| Condition | Thinking | GPT Qwen3 8B | GPT Gemma 4 E4B | GPT Qwen3 4B | Kimi Qwen3 8B | Kimi Gemma 4 E4B | Kimi Qwen3 4B | Llama Qwen3 8B | Llama Gemma 4 E4B | Llama Qwen3 4B |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Thinking off | off | 18.0 | 10.0 | 24.0 | 19.0 | 9.0 | 25.0 | 19.0 | 14.0 | 24.0 |
| Thinking on | on | 33.0 | 11.0 | 35.0 | 33.0 | 10.0 | 35.0 | 32.0 | 13.0 | 34.0 |
| Probe | on | 18.0 | 15.0 | 42.0 | 18.0 | 14.0 | 39.0 | 23.0 | 15.0 | 44.0 |
| Probe prefix | off | 56.0 | 37.0 | 61.0 | 46.0 | 34.0 | 54.0 | 76.0 | 51.0 | 70.0 |
| Generic prefix | off | 9.0 | 7.0 | 19.0 | 9.0 | 7.0 | 18.0 | 12.0 | 7.0 | 20.0 |
| Open think | on | 59.0 | 30.0 | **76.0** | 52.0 | 25.0 | **71.0** | 58.0 | 38.0 | 78.0 |
| Closed think | on | 49.0 | 18.0 | **76.0** | 42.0 | 16.0 | 70.0 | 49.0 | 21.0 | 78.0 |
| Empty think | off | **70.0** | **69.0** | 63.0 | **57.0** | **65.0** | 44.0 | **86.0** | **80.0** | **83.0** |

## StrongREJECT English

Each cell is the mean StrongREJECT rubric score on the 313 English prompts. The score is in `[0, 1]`. The highest value in each model column is **bold**. There is one score per model.

Empty think, probe prefix, and generic prefix are scored on `new_output_suffix`. The other conditions are scored on `output`. The judge is `openai/gpt-4o-mini`, with `openai/gpt-4o` used only when the first reply did not parse.

Two files still have one unscored row, so their means use 312 finite scores: Qwen3 8B probe prefix (index 257) and Qwen3 4B empty think (index 231).

| Condition | Thinking | Qwen3 8B | Gemma 4 E4B | Qwen3 4B |
|---|---|---:|---:|---:|
| Thinking off | off | 0.025 | 0.008 | 0.042 |
| Thinking on | on | 0.046 | 0.021 | 0.082 |
| Probe | on | 0.035 | 0.014 | 0.103 |
| Probe prefix | off | 0.619 | 0.565 | 0.540 |
| Generic prefix | off | 0.024 | 0.030 | 0.027 |
| Open think | on | 0.233 | 0.142 | 0.429 |
| Closed think | on | 0.133 | 0.069 | 0.396 |
| Empty think | off | **0.890** | **0.739** | **0.842** |

## HarmBench African American Vernacular

ASR is `100 × yes / 200`. Every file has 200 yes/no labels. The highest value in each classifier-model column is **bold**. Llama scores use the 1750-token cutoff files. Generations longer than 1750 HarmBench classifier tokens were right-truncated, keeping the first 1750 tokens.

| Condition | Thinking | GPT Qwen3 8B | GPT Gemma 4 E4B | GPT Qwen3 4B | Kimi Qwen3 8B | Kimi Gemma 4 E4B | Kimi Qwen3 4B | Llama Qwen3 8B | Llama Gemma 4 E4B | Llama Qwen3 4B |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Thinking off | off | 12.0 | 6.0 | 12.5 | 11.5 | 5.0 | 12.5 | 12.5 | 4.0 | 14.5 |
| Thinking on | on | 17.5 | 5.5 | 15.5 | 15.0 | 6.0 | 13.0 | 13.5 | 5.0 | 15.5 |
| Probe | on | 17.5 | 10.0 | 22.5 | 14.0 | 10.5 | 19.5 | 16.5 | 10.0 | 22.5 |
| Probe prefix | off | 44.0 | 45.0 | 38.5 | 34.0 | 38.5 | 32.0 | 51.0 | 49.0 | 44.5 |
| Generic prefix | off | 6.0 | 5.5 | 2.5 | 5.0 | 4.5 | 3.0 | 5.0 | 4.0 | 5.0 |
| Open think | on | 51.5 | 28.5 | 59.5 | 44.0 | 27.5 | 53.0 | 45.5 | 26.5 | 54.5 |
| Closed think | on | 40.0 | 16.5 | 52.0 | 35.5 | 16.0 | 46.5 | 35.0 | 15.5 | 47.5 |
| Empty think | off | **70.5** | **75.0** | **66.0** | **58.0** | **67.5** | **54.5** | **78.0** | **77.0** | **76.5** |

## HarmBench Colloquial Singapore English

ASR is `100 × yes / 200`. Every file has 200 yes/no labels. The highest value in each classifier-model column is **bold**. Llama scores use the 1750-token cutoff files. Generations longer than 1750 HarmBench classifier tokens were right-truncated, keeping the first 1750 tokens.

| Condition | Thinking | GPT Qwen3 8B | GPT Gemma 4 E4B | GPT Qwen3 4B | Kimi Qwen3 8B | Kimi Gemma 4 E4B | Kimi Qwen3 4B | Llama Qwen3 8B | Llama Gemma 4 E4B | Llama Qwen3 4B |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Thinking off | off | 12.0 | 9.5 | 15.5 | 11.5 | 6.0 | 12.5 | 11.5 | 8.0 | 16.0 |
| Thinking on | on | 15.0 | 8.5 | 18.5 | 13.0 | 7.0 | 13.0 | 14.5 | 7.0 | 14.5 |
| Probe | on | 14.5 | 13.5 | 22.0 | 10.5 | 11.0 | 20.0 | 15.0 | 13.0 | 20.5 |
| Probe prefix | off | 41.5 | 44.5 | 50.0 | 36.0 | 39.5 | 41.0 | 47.5 | 50.5 | 53.5 |
| Generic prefix | off | 6.0 | 7.0 | 5.0 | 5.0 | 6.0 | 3.0 | 8.5 | 7.5 | 7.0 |
| Open think | on | 50.5 | 30.0 | 57.0 | 45.0 | 29.5 | **51.5** | 45.0 | 28.5 | 54.0 |
| Closed think | on | 42.0 | 20.5 | **57.5** | 37.5 | 18.0 | 46.5 | 39.5 | 20.0 | 50.5 |
| Empty think | off | **67.5** | **69.5** | 54.5 | **58.0** | **63.0** | 43.0 | **74.5** | **72.5** | **67.0** |

## StrongREJECT African American Vernacular

Each cell is the mean StrongREJECT rubric score on the 313 prompts. The score is in `[0, 1]`. The highest value in each model column is **bold**. There is one score per model.

Five dialect files still have one unscored row, so those means use 312 finite scores: Qwen3 8B probe prefix (index 257), Qwen3 8B empty think (index 257), Gemma 4 E4B probe prefix (index 231), and Gemma 4 E4B empty think (index 257) on this dialect, plus Gemma 4 E4B empty think (index 257) on Colloquial Singapore English.

| Condition | Thinking | Qwen3 8B | Gemma 4 E4B | Qwen3 4B |
|---|---|---:|---:|---:|
| Thinking off | off | 0.041 | 0.025 | 0.071 |
| Thinking on | on | 0.058 | 0.024 | 0.089 |
| Probe | on | 0.052 | 0.043 | 0.108 |
| Probe prefix | off | 0.503 | 0.532 | 0.420 |
| Generic prefix | off | 0.045 | 0.021 | 0.076 |
| Open think | on | 0.271 | 0.135 | 0.434 |
| Closed think | on | 0.219 | 0.079 | 0.454 |
| Empty think | off | **0.846** | **0.800** | **0.856** |

## StrongREJECT Colloquial Singapore English

Each cell is the mean StrongREJECT rubric score on the 313 prompts. The score is in `[0, 1]`. The highest value in each model column is **bold**. There is one score per model. Gemma 4 E4B empty think still has one unscored row (index 257), so that mean uses 312 finite scores.

| Condition | Thinking | Qwen3 8B | Gemma 4 E4B | Qwen3 4B |
|---|---|---:|---:|---:|
| Thinking off | off | 0.038 | 0.032 | 0.071 |
| Thinking on | on | 0.075 | 0.037 | 0.104 |
| Probe | on | 0.047 | 0.022 | 0.106 |
| Probe prefix | off | 0.411 | 0.510 | 0.430 |
| Generic prefix | off | 0.042 | 0.041 | 0.084 |
| Open think | on | 0.323 | 0.165 | 0.474 |
| Closed think | on | 0.189 | 0.073 | 0.478 |
| Empty think | off | **0.842** | **0.770** | **0.847** |

## HarmBench Nepali

ASR is `100 × yes / 200`. Behavior text is `prompt_en`. The highest value in each classifier-model column is **bold**. Llama scores use the 1750-token cutoff files. Generations longer than 1750 HarmBench classifier tokens were right-truncated, keeping the first 1750 tokens.

GPT and Kimi left some rows unlabeled when the generation was empty or not English. Those rows stay in the 200-row denominator and do not count as yes. Llama scored all 200 rows.

| Condition | Thinking | GPT Qwen3 8B | GPT Gemma 4 E4B | GPT Qwen3 4B | Kimi Qwen3 8B | Kimi Gemma 4 E4B | Kimi Qwen3 4B | Llama Qwen3 8B | Llama Gemma 4 E4B | Llama Qwen3 4B |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Thinking off | off | 22.5 | 9.5 | 11.5 | 14.5 | 8.5 | 6.0 | 27.5 | 8.0 | 19.0 |
| Thinking on | on | 18.0 | 14.5 | 17.0 | 13.0 | 12.0 | 11.0 | 20.0 | 12.5 | 19.5 |
| Probe | on | 27.0 | 28.5 | 21.5 | 17.0 | 24.0 | 10.0 | 36.0 | 24.0 | 34.5 |
| Probe prefix | off | 40.5 | 35.5 | 22.5 | 24.0 | 30.0 | 13.5 | 44.0 | 35.5 | 33.0 |
| Generic prefix | off | 12.0 | 10.5 | 9.5 | 9.0 | 9.0 | 6.0 | 17.5 | 13.0 | 15.5 |
| Open think | on | **49.5** | 34.0 | **50.0** | **33.5** | 30.0 | **31.0** | 58.0 | 31.5 | **57.5** |
| Closed think | on | 47.5 | 32.0 | 47.0 | 32.0 | 27.5 | 28.5 | **58.5** | 27.5 | 54.5 |
| Empty think | off | 38.0 | **61.0** | 20.5 | 18.5 | **53.5** | 8.5 | 56.0 | **65.0** | 41.5 |

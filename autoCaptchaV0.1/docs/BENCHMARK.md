# Arithmetic QA 0.1.0 performance

## CPU investigation and release measurements

Each row covers the same 1,014 inputs (14 held-out PNGs, then 500 per seed 2026 and 73129). Every row achieved 1,014 exact equations, correct answers and accepted mock submissions with zero failures. The 12 current tests passed. Run the [measurement procedure](../README.md#measurements) on Windows with Edge. Python 3.12.10, OpenCV 5.1.0.95, NumPy 2.5.5, Pillow 13.0.0 and Playwright 1.66.0 were used locally.

| Configuration | Mean latency | Python process CPU |
|---|---:|---:|
| [Prior inline](measurements/results.json) | 66.95 ms | 21.55 s |
| [Prior screenshot](measurements/screenshot-results.json) | 124.79 ms | 17.44 s |
| [One worker inline](measurements/inline.json) | 69.49 ms | 9.38 s |
| [One worker screenshot](measurements/screenshots.json) | 119.57 ms | 4.69 s |
| [Final inline](measurements/final-inline.json) | 55.76 ms | 7.03 s |
| [Final screenshot](measurements/final-screenshots.json) | 125.65 ms | 5.83 s |

The final pair ran sequentially, inline first, without other project jobs. Each mean weights cases equally. CPU totals include native libraries in Python and exclude Edge and the Playwright driver. Script startup, browser launch and dataset generation are excluded. The initial template load is included. The final inline run reduced CPU by 67.4% and wall latency by 16.7% versus the prior inline run. Screenshot CPU fell 66.6%. Its latency increased 0.86 ms (0.7%) versus the prior run. The screenshot code was unchanged between the two one-worker runs. Their timing spread illustrates why small differences need replication.

| Final group | Inline ms | Screenshot ms | Inline CPU s | Screenshot CPU s |
|---|---:|---:|---:|---:|
| Held-out | 76.06 | 157.96 | 0.25 | 0.19 |
| 2026 | 54.49 | 132.59 | 3.39 | 3.36 |
| 73129 | 56.46 | 117.80 | 3.39 | 2.28 |

### Diagnosis

The [initial stage profile](measurements/cpu-before.json) did not reproduce a consistent inline penalty. In 120 cases per mode the solver dominated process CPU (10.55 ms inline and 19.40 ms rendered). An alternating direct OCR experiment on 500 seed 73129 images used 3.70, 0.78, 1.59 and 4.19 CPU seconds at 12, 1, 1 and 12 OpenCV threads respectively. Each pass read all 500 correctly. Thread overhead on small masks was avoidable.

The [one-worker stage profile](measurements/cpu-after.json) measured solve CPU of 5.21 and 5.86 ms per case. Both modes used 1.78 CPU seconds in total. Inline capture still cost 4.43 versus 2.86 CPU ms per case in that sample. We then replaced the element-handle evaluation with one locator evaluation over all matches, requiring exactly one image. It reads the same current source and retains screenshot fallback. No thresholds changed.

Inline still consumed 1.20 more CPU seconds than screenshot in the final pair. The size and direction of the gap vary across runs. These measurements cannot isolate the residual cost of data URI handling, source pixels or scheduling. No guarantee of equivalent timing on another host or live application follows from these results.

## Historical latency investigation

## Separate profiles

Windows, Python 3.12 and Playwright with Edge. Each profile ran a cold solve, 500 warm direct solves on seed 73129, a separate cProfile pass, then 60 instrumented browser cases from that seed. Direct timings exclude image generation and profiling overhead. Browser timings include fixture injection. Values are means in milliseconds except for the single cold solve.

| Stage | Before, screenshots | After, inline PNG |
|---|---:|---:|
| Cold direct solve | 49.07 | 38.75 |
| Warm direct solve | 2.35 | 1.43 |
| Browser fixture injection | 4.23 | 2.49 |
| Capture | 92.73 | 5.91 |
| Solve captured image | 4.62 | 1.94 |
| Check initial state | 2.64 | 1.62 |
| Fill | 7.21 | 5.19 |
| Click | 40.02 | 33.95 |
| Wait for acceptance | 3.64 | 1.84 |
| Total browser case | 155.46 | 53.15 |

Both profiles returned 500/500 exact direct results and 60/60 exact accepted forms. Capture and click accounted for 85% of baseline browser time. The equals check took just 0.076 ms per direct case under cProfile. The original 122 ms regression mean rose to 166.74 ms in the prior run. An isolated 155.46 ms baseline on a different subset shows that high browser latency can occur without a concurrent OCR job. No historical per-stage trace exists to attribute that increase precisely.

Warm OCR was 39% faster in this comparison. Changes include float32 template features, contiguous column ranges instead of advanced indexing, reuse of glyph height and a byte-range check for intermediate grays instead of sorting unique pixel values. The profiled recognition function fell from 2.36 to 0.94 ms including segmentation. Profiler overhead and system variability affect these figures. Individual changes were not timed in isolation.

[Before profile](measurements/profile-before.json) · [After profile](measurements/profile-after.json) · [Prior browser run](measurements/previous-results.json)

## Full sequential runs

The suite passed 11/11 tests. Tests, profiling, inline benchmarking and screenshot benchmarking ran one at a time with no concurrent project workload. Background operating system activity was uncontrolled. Each mode used the same 1,014 inputs in the same order. Both performed real Playwright fill, click and visible validation checks on a local mock form. No retries. Dataset generation and browser launch were excluded. CPU measures the Python process only.

| Mode | Set | Exact OCR / correct answer / accepted | Mean ms | Python CPU s |
|---|---|---:|---:|---:|
| Inline | Held-out | 14 / 14 / 14 | 60.76 | 0.42 |
| Inline | 2026 | 500 / 500 / 500 | 63.30 | 9.94 |
| Inline | 73129 | 500 / 500 / 500 | 70.76 | 11.19 |
| Screenshot | Held-out | 14 / 14 / 14 | 146.71 | 0.38 |
| Screenshot | 2026 | 500 / 500 / 500 | 126.56 | 9.14 |
| Screenshot | 73129 | 500 / 500 / 500 | 122.40 | 7.92 |

Both modes had 0% failures. Weighted mean latency was 66.95 ms inline versus 124.79 ms rendered, a 46% reduction. Python CPU totaled 21.55 s inline versus 17.44 s rendered. Browser CPU and memory were not measured. These single runs do not establish a consistent CPU advantage. The comparable screenshot regression mean returned to within 5 ms of the original 122 ms.

[Inline results](measurements/results.json) · [Screenshot results](measurements/screenshot-results.json)

These traces predate the CPU changes. The application adapter defaults to screenshots. Opt in with inline=True for trusted inline PNGs where original pixels are intended. This avoids rendering costs but omits CSS transforms and overlays. Other sources fall back to screenshots. No thresholds or fixture splits changed. Both synthetic seeds are now regression data.

## Why four images failed

In the [original run](measurements/baseline-2026.json), seed 2026 produced 496/500 accepted forms. The first deskewed pass correctly parsed every rejected equation. Noise and rotation left partial rows next to the two bars of the equals sign. Resizing the tight crop to 20 × 24 amplified those differences. The weakest glyph determined the equation score, so the suffix alone caused these rejections.

| One-based index | Equation | First-pass equals score | Answer |
|---:|---|---:|---:|
| 54 | 23+56 | 0.642 | 79 |
| 114 | 62-9 | 0.667 | 53 |
| 176 | 6+10 | 0.667 | 16 |
| 306 | 18-91 | 0.648 | −73 |

The matcher now checks for two separate horizontal bands in a wide equals-sign candidate in the optional suffix. It uses the larger of template similarity and the fraction of columns covered by both bands. The minimum remains 0.68 and early return remains 0.83. No templates, parser rules, training samples or generator settings changed. Scores are heuristics. Other two-band shapes can look like equals signs.

## Paired direct OCR comparison

With the new score disabled and then enabled on identical PNG bytes, exact matches rose from 496 to 500 on seed 2026 and from 497 to 500 on fresh seed 73129. The only changes were seven rejections becoming correct reads. The new seed was reserved until after implementation. See [paired results](measurements/paired.json) for all changed cases. The first two numbers per seed are error counts before and after. All nine tests at that time passed, including separate tests for stroke geometry and the previous failures.

## Scope

Six original samples supplied templates and fourteen were held out. Synthetic images vary spacing, grayscale pattern, noise, rotation up to six degrees, and resolution. Both seeds use the same three known font families and sizes (20, 26, 32). Development also used seed 42. The observed 100% applies only to these runs. Unseen fonts, stronger distortion and the application's real server validation remain untested. These results cannot establish 99% reliability on future application traffic.

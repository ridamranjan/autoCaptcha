# Tiny CNN measurements

Windows, Intel Core i7-1255U, Python 3.12.10, NumPy 2.5.5 and Pillow 13.0.0. Serial CPU execution. The benchmark times imports through closing and replacing the output, excluding interpreter startup and subsequent CSV verification. Peak Windows working set includes Python and NumPy.

| Run | Correct equations | Seconds | Peak bytes |
| --- | ---: | ---: | ---: |
| 0.1.1 previous recorded run | 10000/10000 | 10.690 | 25706496 |
| Initial hybrid | 10000/10000 | 13.731 | 36233216 |
| Initial repeat | 10000/10000 | 10.940 | 36315136 |
| Final hybrid | 10000/10000 | 10.382 | 36081664 |

The two initial runs were slower than the prior release. The final timing is close to baseline and the 10 MiB additional memory is a cost. Single-run differences do not establish a speedup. Raw measurements are in initial.txt, repeat.txt and final.txt. All 100 smaller keyed fixtures passed too. Both keyed sets previously informed template tuning. The six-template and fourteen-held-out legacy split was untouched.

Batch 2 contained 1167 readable images, one zero-byte PNG and no key. Agreement with 0.1.1 was 1166/1167. Visual review of the one disagreement confirmed the new answer. No accuracy estimate follows from agreement. No real fixtures were used for fitting. There were insufficient labeled examples for a 15000/5100 split.

## Model and validation

A 16 by 24 input feeds 24 learned 4 by 4 stride-four filters, ReLU and a dense ten-class layer. There are 6178 float32 parameters. Inference batches only the digits of one equation. The template recognizer handles top-two logit gaps below six except for 1 and 7. Those classes stayed with the CNN after validation found template confusion. Segmentation and template thresholds follow 0.1.1, including grayscale cutoff 128, minimum minus height boundary 9 and plus width/height ratio 0.9.

Training seed 1729, 20 epochs of Adam with batches of 128 and learning rate 0.003. Twelve Windows font faces listed in tests/train.py at 23 through 32 pixels. Thresholds 80 through 179. The first 15600 synthetic glyphs used even angles from -12 through 12 degrees. The final run used 30720 freshly generated glyphs with continuous rotations from -13 through 13 degrees, oversampling 1 and 7. Training logs give epoch and online misclassifications. No CSV was used in training.

Validation seed 1730 used 5100 glyphs with odd angles from -11 through 11 degrees. The first hybrid missed eight, the revision missed zero. The separate check with python tests/validate.py 1731 missed two of 5100 (CNN alone missed one). These are single glyphs from the same font families, not full equations or unseen font families. The fallback can introduce errors. Raw counts are in validation.txt, validation-revised.txt and holdout.txt.

## Linux QA port

The 0.1.2 wheel built and installed in a Debian-based x86-64 Docker container
on Windows with WSL2, an Intel Core i7-1255U, Python 3.12.16, NumPy 2.5.5 and
Pillow 13.0.0. Ruff passed. Four tests passed and the original Arial Bold
synthetic test skipped because the font was absent. The bundled template bank
matches all 400 templates in the standalone script in their original order.

With one OpenBLAS thread, the keyed batch scored 10000/10000 in 54.152 seconds
and used 38,891,520 bytes of peak RSS. The Windows-hosted fixture directory was
mounted read-only into the container. This was slower than the historical
10.382-second Windows run. The OS and fixture I/O path differ, so the timings
do not isolate an OCR regression. Seven standalone launches with Pillow
installed had a median of 83.71 ms and a median peak RSS of 24,723,456 bytes.
The standalone output matched the existing key for that fixture.
See [raw Linux results](linux-qa.txt).

Training and font-based validation were not rerun. The model, training fonts,
thresholds, seeds and legacy fixture split were preserved.

A Windows smoke run with Python 3.12.10 passed all five tests, including the
Arial Bold fixture. Its keyed batch scored 10000/10000. This single run also
took longer than the historical Windows result.

```text
Ran 5 tests in 0.085s
OK
seconds=15.388751099999354 peak_working_set_bytes=34283520
total=10000 errors=0
```

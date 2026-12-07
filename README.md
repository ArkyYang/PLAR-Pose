# PLAR-Pose

Minimal geometry code for *Plane-Constrained Monocular Pose Measurement of Container Locks with Shared-Evidence Hypothesis Selection*. It runs registered multi-template pose estimation from prepared image crops, evaluates the five paper pose metrics, and exposes the A0–A7 ablations.

## Run without paper data

Use Python 3.10. The registered release was checked with NumPy 2.1.2, OpenCV 4.12.0, SciPy 1.15.2 and PyYAML 6.0.2.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

The tests synthesize reference and query images locally and exercise metric pose recovery, planar descriptor support, shared-query ranking and joint refinement without a detector checkpoint.

## Run on prepared crops

Obtain the crop manifest, calibration, shell geometry, the registered and fallback template banks, and offline ground truth from the paper's corresponding author. Place local inputs under `private_inputs/`. The estimator reads unresized and unrotated crops with their offsets on the calibrated sensor grid.

```sh
mkdir -p results
python run.py estimate --inputs private_inputs/online_inputs.json \
  --camera private_inputs/camera.json --shell private_inputs/shell.yaml \
  --templates private_inputs/registered/template_bank.yaml \
  --fallback-templates private_inputs/fallback/template_bank.yaml \
  --variant A0 --output results/A0.json
python run.py evaluate --predictions results/A0.json \
  --ground-truth private_inputs/gt.json --camera private_inputs/camera.json \
  --output results/A0_metrics.json
```

- The input JSON uses `plar_online_crop_manifest_v1` with a `samples` list. Each crop record supplies `image_id`, `image_path`, `image_sha256`, `roi_origin_raw_px`, and the Boolean `isolation_verified`. Relative crop paths are resolved against the manifest. A record with `detection_failed: true` records an explicit detector failure. The ground-truth manifest includes the complete cohort, including images without crops, to preserve the output-coverage denominator.
- Each template manifest stores a camera model and a normalized-image-to-metric-plane mapping for each view. Template image paths can be relative to that manifest. The estimator checks the template and crop image hashes.
- A0 is the complete method. A1 keeps the frontal template, A2 uses candidate-specific reprojection ranking, A3 removes the contour term, A4 removes the line term, A5 removes both, A6 disables nonlinear refinement, and A7 disables the fallback. A0–A6 require the original fallback bank. The offline evaluation reports the metrics for each run's evaluable set. Cross-method results in the paper use the intersection of evaluable image IDs.
- The public code covers geometry, starting from the detector's prepared crops. End-to-end reproduction requires the authors' raw images, detector configuration and checkpoint, and frozen preprocessing and evaluation artifacts. The synthetic tests report implementation checks and do not estimate accuracy on the paper cohorts.

## Provenance

The estimator, fallback wrapper, synthetic tests, and offline metric functions were extracted from `lock_detector` revision `6a14367313cb5add836b6a501b6ba030d04e74d2`. The algorithm settings come from the hash-verified release `PLAR-Pose-registered-20261026-v1` with geometry regime B4. The portable configuration takes asset paths from command-line arguments. This repository's entry point is for replay from prepared crops. Acquisition and full-release hash checks remain part of the authors' original end-to-end protocol.

A local replay covered the 16 prepared inputs in session T03. Its 15 valid poses match the saved rotations and translations to an absolute tolerance of 1e-9. Offline evaluation counts all 20 originals and reports 14 evaluable poses.

## Dependency licenses

Dependencies are installed separately from `requirements.txt`. This repository distributes project source and synthetic tests. The dependency publishers provide their own license notices with their packages.

| Dependency | Upstream license notices |
| --- | --- |
| NumPy | [BSD 3-Clause](https://numpy.org/doc/2.1/license.html) |
| SciPy | [BSD 3-Clause and bundled components](https://github.com/scipy/scipy/blob/v1.15.2/LICENSE.txt) |
| PyYAML | [MIT](https://github.com/yaml/pyyaml/blob/6.0.2/LICENSE) |
| OpenCV headless wheel | [MIT packaging scripts, Apache 2.0 OpenCV, and wheel component notices](https://pypi.org/project/opencv-contrib-python-headless/4.12.0.88/#licensing) |

## Project license

The original project code is released under the [MIT License](LICENSE).

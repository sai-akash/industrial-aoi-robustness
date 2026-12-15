# Planning and validating an acquisition setup

## 1. Describe the job

![Requirements screen](requirements.png)

Replace the example JSON with the inspection brief. Download the generated schema for accepted values. The operating controls override their corresponding JSON fields. Keep estimated fields in `assumed` and remove them only after verification. The report treats other supplied fields as known. Use null for unknown optional inputs. Missing mandatory fields stop planning. For unknown contrast use `unknown`. Reference uploads are visual aids only.

- `part_mm` is length, width, height. Top and bottom use length × width, front and back length × height, ends width × height. `faces` lists requested surfaces. `accessible` lists faces with clear mounting and line of sight. `mount_limit_mm` is usable axial distance after reserving camera and fixture clearance.
- `defect_mm` contains two in-plane dimensions. Use the narrower dimension for sampling. Enter orientation relative to the part. Set the target with process engineers. For a critical scratch, check multiple orientations and subpixel offsets.
- `margin` is a fraction per edge. `overlap` is a fraction of a tile. `max_tiles` bounds cameras per face. Provide active pixel and sensor dimensions for square pixels, sustained full-frame fps and installed cost per camera including optics and lighting. Use one currency throughout. Omit unknown prices. Assumed prices support what-if comparisons only. Obtain quotes before purchasing.
- Measure trigger-to-decision overhead excluding exposure and model processing. Include readout, transfer, synchronization and controller time. Enter serial processing time per view at the planned pipeline resolution. These common estimates must cover every camera under comparison.

## 2. Screen the options

For each camera and grid, use both ends of the allowed working-distance interval clipped to available clearance. Identical normal views cover each accessible plane. For an axis with part extent D, n tiles and overlap o, the required field per tile is D × (1 + 2 × margin) / [1 + (n − 1)(1 − o)]. The larger of the two ratios of required field to available pixels sets the actual mm/px. Multiply by each pixel dimension to get the aspect-correct field. Required pixel counts round up. Maximum field is pixels × smallest defect / target. These checks assume in-plane features and uniform sampling.

For the example B, 120 mm / 3072 = 0.0390625 mm/px. Its 80 mm vertical field exceeds the 72 mm requirement. A 0.2 mm feature spans 5.12 pixels. At 200 mm/s and 50 µs, travel is 0.01 mm, or 0.256 px. A 0.5 px limit allows 97.66 µs. Shorter exposure reduces collected photons. Test brighter illumination or a synchronized pulse before adding gain.

Magnification m = active sensor width / field width. The thin-lens equation gives f ≈ WD × m / (1 + m) for distance from the object-side principal plane. Real working distance is often specified to the housing. Verify principal planes, image circle, distortion, minimum focus, aperture, diffraction, MTF, depth of field, shutter type and actual mounting envelopes. Plotly shows a face-local plan and side projection. Source locations are schematic. Alignment tolerances, parallax, lens stocks and ray paths are outside the model.

Coverage is accessible requested area divided by total requested area, assuming each visible plane is fully tiled. Check the hidden list even for a passing partial-coverage target. Cylinder and complex bounding planes are exploratory only. Obtain CAD, rotary measurements or physical occlusion trials. A single grid and camera type are shared across faces. A rejection applies only to the searched designs.

Simultaneous exposure and serial processing give a latency estimate of exposure + overhead + camera count × processing time. Missing terms produce a lower bound and pending status. Independently check 1000 / fps ≤ cycle in ms. Motion assumes worst-case transverse speed. Verify the trigger window, rolling shutter, frame readout, bandwidth, worst-case latency and part spacing physically.

Hard failures precede ranking. Equal sampling from redundant tiles is collapsed for the shortlist. Reserve the lowest installed total (camera count if any price is missing), then highest minimum defect sampling, then fewest cameras with lower blur and smaller pixel load among remaining options. The radio selects the leading preference. With fewer than three distinct choices it ranks directly by that preference. WD ties are illustrative. Compare both endpoint focal lengths in the full table. MP is millions of acquired pixels per cycle, a workload proxy only.

### Pretrained inspection

Install `requirements-advisor-ai.txt` under Python 3.12. On Linux CPU machines install the official PyTorch CPU wheels for torch 2.8.0 and torchvision 0.23.0 first. Launch from the repository root. In **04 Captures**, choose the model before uploading photos. The alternate upload uses the existing Streamlit session and accepts 20 MiB per file group. Use square surface crops with matching framing. Resizing changes aspect ratio and may erase small defects.

| Detector | Input | Interpretation |
|---|---|---|
| WinCLIP | Component name and one inspection image, 240 px | Abnormal vs normal prompt ensemble with the repository's window fix. The 0.5 alert boundary is exploratory. |
| PatchCore | 1–16 distinct good references and a separate query, 256 px | ImageNet ResNet-18 layer 2 and 3 features. Maximum nearest-patch Euclidean distance across the full bank. |
| AnomalyDINO | 1–16 good references and a separate query, 448 px | DINOv2-S/14 with PCA masking and top 1% mean nearest-patch cosine distance. Requires access to the timm model on Hugging Face. |

The adapters call the feature and scoring functions in [experiment 09](../notebooks/09_foundation_models_fewshot.py). There is no rotation augmentation during interactive scoring. Keep reference parts distinct from test parts. Fix the model, prompt, references and imaging setup before selecting a threshold from a held-out labelled validation set. Evaluate the fixed threshold on separate parts. Until calibrated, reference-based models return scores for review. A threshold entered for one setup may be invalid after changing the setup. General anomaly scores cannot identify a specific defect type. The OpenCV scratch check runs separately and may disagree.

Heatmap colors span the minimum to maximum response within each image. Do not compare colors across images. A constant map is displayed without highlighting. Times exclude initial weight loading and include any reference encoding and prompt updates performed for that query. The relative map, clipping measurements and timing inform bench experiments. Recheck a hotspot under rotated lighting and test an independently verified defect before accepting a new setup.

To export, open **Inspect measurements or add to report**, enter capture settings and confirm regions. The ZIP includes the inspection images, heatmap overlays and JSON with raw scores, decision rules, model names, reference hashes and measurements. Retain the original good references separately. The optional LLM receives derived notes only.

Run `AOI_SMOKE=PatchCore,WinCLIP python -m pytest -q tests` for real checkpoint plumbing checks using synthetic inputs. Add AnomalyDINO to the comma-separated list when its weights are available. These checks do not measure industrial detection accuracy.

### Automatic scratch screening

For scratch tasks, upload a cropped surface photo under **Captures**. No label is required. The OpenCV screen estimates the dominant grain direction from gradients, traces line segments and checks contrast on both sides of each potential groove. It requires stronger evidence for marks parallel to recurring grain, which can hide real aligned scratches. It suppresses overlapping traces. The widespread warning requires at least eight traces spanning four cells of a 4 × 4 grid and three orientation bins. The red overlay shows candidate segments. One scratch can break into multiple segments at crossings, so the display cannot establish an exact count. The thresholds in `advisor/screen.py` are heuristic. No labeled industrial training set or validated decision threshold is available. Glare, grain and panel edges can trigger false alarms. Small, curved or faint marks may be missed. Other defect types, clipped images and ambiguous textures may require review. A negative result cannot certify a good part.

Choose **Inspect measurements or add to report** to refine measurement rectangles. The initial mark box uses the longest candidate when available. Manual measurements leave the screening result unchanged. Confirmed records include the method, status, reason, segment endpoints and proposed rectangles in original pixel coordinates.

## 3. Run a physical trial — pending

1. Clamp a smartphone, webcam or inspection camera normal to a fixed part. Lock exposure, gain, focus, white balance and image processing where possible. Record any automatic settings. Place a ruler or calibration target in the defect plane. Record two marks' known separation and pixel distance. Check both axes and corners for distortion.
2. Photograph the same known scratch and a matched good part with direct light, a diffuser and low-angle light at perpendicular azimuths. Keep framing and ambient light fixed. Record source position, power, camera, distance, exposure and gain for each repeat. Randomize trial order. Repeat at least three times. Change distance separately, refocus and recalibrate each time.
3. In **Captures**, supply original PNG or JPEG files and settings. Mark the defect, adjacent unaffected material and a uniform patch using the colored rectangles. Enter calibration as e.g. `10,256` for 10 mm over 256 pixels. Confirm each capture and export the ZIP from **Review & export**. It contains originals keyed by SHA-256 and a JSON record of settings, coordinates, measurements, candidates, assumptions and tool calls. Keep private captures outside Git.
4. Compare matched regions using grey-level difference, signed Weber contrast and difference divided by sample SD in the uniform patch. Undefined ratios return null. Check highlight and shadow fractions. Laplacian variance and Canny edge density depend on texture, scale and processing. The 1% highlight and 5% shadow prompts are exploratory heuristics. Neither global sharpness nor contrast proves detection. Review each repeat before accepting a revised light trial.
5. Predefine acceptance limits for missed defects, false calls and cycle time. Validate on held-out parts across production variation. Keep separate lots and avoid views of the same physical part crossing splits.

### Optional registered-image anomaly experiment

Run `python -m advisor.baseline data/trial_A` separately per lighting setup. Supply aligned, equal-size grayscale PNGs in `train/good`, `test/good` and `test/defect` beneath that folder. Two distinct files per group is a software minimum only. Match part identities across lighting trials and use many independent examples. The baseline fits a per-pixel median and robust deviation with a 1 DN floor. The 99.9th percentile absolute standardized residual is the anomaly score. Pose shifts, illumination drift and very small defects can invalidate this baseline.

Compare image AUROC and median scoring time for clean images and seed-42 severity-1 corruptions from [the existing module](../src/augmentations.py). Timing excludes decoding and corruption. The app displays historical screw robustness and CPU measurements separately. For compatible MVTec data see the [original model workflow](../results/TECHNICAL_REPORT.md). No transfer to unrelated parts is established.

## 4. Evaluate the advisor

```bash
python -m pytest -q tests
python -m advisor.evaluate
```

[Recorded deterministic runs](scenarios.jsonl) cover seven manually defined scenarios repeated three times. Metal scratches, plastic cracks, holes and two faces produced candidates. High speed and insufficient resolution produced none. The missing defect dimension blocked planning. All 21 decisions matched the scenario expectations with stable IDs or abstentions. The evaluator's numerical and violation checks reuse the engine and measure internal agreement. The tests separately check hand-derived values. No physical ground truth was available.

For optional local or cloud inference set `ADVISOR_URL` to a trusted OpenAI-compatible chat completions endpoint, `ADVISOR_MODEL` to the served model name and, if required, `ADVISOR_KEY` through a secret manager. Use HTTPS or loopback HTTP. JSON object response mode is required. The model selects a passing ID and lighting trial with a constrained rationale. It cannot change inputs, optical values or veto failures. Task data and derived notes may leave the machine on explicit request. Image bytes stay out of prompts.

Run `python -m advisor.evaluate --live` only when authorized to incur API charges. Compare rules, unaided JSON proposals and validated selection. The assisted path skips inference on invalid or infeasible tasks and falls back on invalid replies. Inspect tool failures alongside decision correctness. A numerical match requires absolute error below 0.01 px. Usage is recorded when returned. Apply the provider's actual token rates for cost. No live model results or pricing are claimed here.

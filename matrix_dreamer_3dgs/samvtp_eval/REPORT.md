# SAM-VTP validation on ATEC 3DGS trail frames

Run date: 2026-11-27. Started approximately 08:56 UTC. All eight requested clips completed: **1,214 frames**. This is an offline plausibility and resource test on the existing policy trajectories; it does not measure a change in navigation success.

## Decision

**(a) Extra policy observation: conditional GO for a controlled DreamerV3 ablation.** The maps contain useful trail-versus-bank structure, and inference fits comfortably within the memory limit. Supply the continuous map as an additional feature while retaining RGB and the existing observations. Reset SAM-VTP memory on episode boundaries and keep station/lateral/route metadata out of its inputs. This result does **not** justify treating the map as a calibrated M1 traversability probability, a route-centre signal, or a proven policy improvement. A default training integration or real-robot deployment remains unvalidated.

**(b) Direct reward term: NO-GO.** Near stair treads are often assigned marginal scores, whereas some adjacent ground is scored higher. The score does not consistently fall before failures, and its image-side preference often points away from the route centre near termination. Maximizing it directly could discourage the required stairs or reward leaving them. The model has no direct robot dynamics or contact input to distinguish many causes of stuck/low-body/overturn outcomes.

The main risks are the reference wheeled-platform label assumptions, pitched-camera geometry, expected splat depth rather than sensor/surface depth, different memory cadence, and lack of Gemini validation. Off-route termination is not itself ground truth of physical non-traversability: a model with no route input can legitimately consider off-route ground drivable. That limitation still makes this output unsuitable as a route-following reward.

## Control and per-leg scores

At 512×512, the corridor is `P[341:512,170:341]`; left is `P[256:512,0:170]`; right is `P[256:512,341:512]`. All are means over fixed image regions. `SD(P)` is population standard deviation over frames; `SD(ΔP)` is population standard deviation of consecutive corridor differences. These combine viewpoint/terrain changes and prediction variation; they are not an isolated flicker metric.

The clean control averages **0.720**, with **SD(P)=0.112** and **SD(ΔP)=0.052**. Its range is **0.406–0.861**, and **9/151 frames (6.0%)** score below 0.5. Excluding the first seven frames gives mean **0.720**, SD(P) **0.111**, and SD(ΔP) **0.045**. The first prediction is a memory-empty transient. The other low frames occur around steps 180–202, where the trail moves left of the fixed corridor and the bank enters it. The visual map still identifies the trail. Thus “high and steady” is a **partial pass**, with meaningful caveats about this ROI proxy.

| Leg | End reason / selection | Frames | Station first → last (m) | Mean corridor | SD(P) | SD(ΔP) | First 3 → last 3 |
|---|---|---:|---:|---:|---:|---:|---:|
| leg-0000 | stuck | 145 | 0.68 → 3.34 | 0.402 | 0.134 | 0.043 | 0.408 → 0.346 |
| leg-0001 | off_route | 59 | 4.54 → 3.72 | 0.574 | 0.104 | 0.057 | 0.363 → 0.702 |
| leg-0011 | off_route | 280 | 500.51 → 539.82 | 0.577 | 0.095 | 0.048 | 0.640 → 0.509 |
| leg-0015 | overturned_or_low | 215 | 650.21 → 676.10 | 0.564 | 0.141 | 0.052 | 0.695 → 0.406 |
| leg-0016 | stuck | 160 | 683.31 → 693.26 | 0.573 | 0.108 | 0.037 | 0.609 → 0.483 |
| leg-0017 | overturned_or_low | 170 | 695.80 → 706.90 | 0.423 | 0.130 | 0.046 | 0.457 → 0.285 |
| leg-0018 | overturned_or_low | 34 | 709.08 → 710.77 | 0.387 | 0.092 | 0.052 | 0.276 → 0.559 |
| leg-0006 | control, steps 0–299 | 151 | 251.63 → 276.27 | 0.720 | 0.112 | 0.052 | 0.647 → 0.777 |

Actual data coverage differs slightly from the prompt: the control prefix ends at **276.27 m**; leg 0001 starts at 4.54 m and ends at 3.72 m; the descending-stair clips cover **695.80–710.77 m**. The selected trajectories do not provide the remainder from 710.77 to 721.8 m. The stored failure code is `overturned_or_low`; these files alone do not distinguish those two causes.

### Do scores fall before failure?

Use the final recorded pose as t=0. Baseline is [−20,−10) s; pre-failure is [−10,−2) s; terminal is [−2,0] s. A negative pre-minus-baseline means a drop. The short leg 0018 has only 13.2 s of data, so its baseline is just the available initial 3.2 s and includes memory startup. These windows are descriptive, not a trained alarm or a statistical detection test.

| Leg | Baseline | Pre-failure | Pre − baseline | Terminal | Assessment |
|---|---:|---:|---:|---:|---|
| leg-0000 | 0.358 | 0.323 | -0.035 | 0.330 | Small drop; already low while stuck at the rail/bank. |
| leg-0001 | 0.593 | 0.562 | -0.031 | 0.688 | Small earlier drop, then rises to 0.688 at off-route end. |
| leg-0011 | 0.515 | 0.567 | 0.052 | 0.571 | Rises in the pre-failure window; no consistent warning. |
| leg-0015 | 0.381 | 0.405 | 0.024 | 0.414 | Already fell earlier; no further pre-terminal drop. |
| leg-0016 | 0.519 | 0.517 | -0.002 | 0.488 | Essentially flat before termination; modest final reduction. |
| leg-0017 | 0.320 | 0.248 | -0.072 | 0.281 | Clearer reduction into the bank/occlusion, but not a calibrated hazard cue. |
| leg-0018 | 0.349 | 0.355 | 0.006 | 0.542 | No anticipatory drop; terminal score rises strongly off the stairs. |

There is **no consistent pre-failure decrease across these seven failures**. A single corridor threshold would also trigger on the successful control. See the full [score time series](out/score_timeseries.png) and videos rather than reading only the last frame.

### Does the side preference point back to the centre?

Let `D=right−left`. With positive lateral meaning left of the centre line, `sign(lateral)*D>0` is the desired sign **if the camera faces along the trail**. The agreement percentages below use frames with |lateral|≥0.1 m and |D|≥0.02; denominators are shown. The CSVs and JSON also retain the version without the |D| filter. This is a heading-dependent image proxy, not a steering command.

| Leg | Final lateral (m) | Terminal mean D | Terminal mean direction | Whole-clip agreement | Last-2-s agreement |
|---|---:|---:|---|---:|---:|
| leg-0000 | +0.783 | +0.051 | back toward centre | 63.8% / 127 | 80.0% / 5 |
| leg-0001 | +3.244 | +0.094 | back toward centre | 88.9% / 54 | 83.3% / 6 |
| leg-0011 | -3.207 | +0.092 | away from centre | 77.8% / 216 | 33.3% / 6 |
| leg-0015 | -1.283 | +0.094 | away from centre | 83.9% / 137 | 20.0% / 5 |
| leg-0016 | -0.324 | -0.103 | back toward centre | 97.9% / 142 | 100.0% / 6 |
| leg-0017 | -2.465 | +0.071 | away from centre | 48.2% / 85 | 0.0% / 6 |
| leg-0018 | -2.297 | +0.142 | away from centre | 24.0% / 25 | 0.0% / 6 |

The terminal mean has the desired sign in **3/7** failure clips and the opposite sign in **4/7**. Whole-clip agreement can look good while the terminal cue fails. Camera orientation and route-independent drivable ground limit what this check can establish; no route information was supplied to the network.

## Stair treads and edges

Six illustrative frames were inspected and polygons placed on visible RGB surfaces. These are small, manually selected regions, **not a representative labelled dataset or M1 feasibility ground truth**. Their exact polygons, counts and scores are in [roi_annotations.json](out/roi_annotations.json) and [roi_metrics.csv](out/roi_metrics.csv); the [ROI overview](out/roi_overview.jpg) shows the selections. ROI values use saved float16 probability maps; frame CSV statistics were calculated before that storage conversion. All selected ROI pixels have valid rendered depth under the alpha/range rule.

| Leg / source step / station | Region | Mean score | Pixels ≥0.5 |
|---|---|---:|---:|
| leg-0000 / 0 / 0.68 m | start_near_tread | 0.438 | 32.4% |
| leg-0000 / 0 / 0.68 m | start_upper_tread | 0.511 | 63.8% |
| leg-0000 / 0 / 0.68 m | right_leaf_bank | 0.346 | 4.8% |
| leg-0017 / 84 / 699.52 m | descending_tread | 0.431 | 16.3% |
| leg-0017 / 84 / 699.52 m | right_moss_bank | 0.452 | 26.1% |
| leg-0018 / 0 / 709.08 m | descending_tread | 0.272 | 0.5% |
| leg-0018 / 0 / 709.08 m | right_leaf_bank | 0.319 | 4.3% |
| leg-0006 / 148 / 267.18 m | control_trail | 0.868 | 100.0% |
| leg-0006 / 148 / 267.18 m | right_soil_bank | 0.352 | 8.8% |
| leg-0011 / 68 / 506.09 m | trail | 0.681 | 94.1% |
| leg-0011 / 68 / 506.09 m | left_vegetated_edge | 0.491 | 36.1% |
| leg-0015 / 106 / 658.61 m | trail | 0.716 | 95.8% |
| leg-0015 / 106 / 658.61 m | right_soil_bank | 0.377 | 4.3% |

**Stairs:** scores are mixed and often marginal. At the start, two treads score 0.438 and 0.511. A descending tread at 699.52 m scores 0.431, with only 16.3% of its pixels above 0.5, even after memory has filled. At 709.08 m the sampled tread scores 0.272. The start and 709.08 m samples are first frames after reset, so their startup behavior must be considered; the 699.52 m example is not a startup frame. Distant steps and flatter landings sometimes score much higher. This is not a reliable “M1 can negotiate these stairs” signal.

**Trail edges/banks:** the three ordinary-trail comparisons show useful separation: 0.868 versus 0.352 (control), 0.681 versus 0.491 (leg 0011), and 0.716 versus 0.377 (leg 0015). The descending-stair comparisons do not preserve that ordering: tread 0.431 versus mossy bank 0.452, and tread 0.272 versus leaf-covered bank 0.319. Some off-trail soil/leaf areas become highly scored in the failure videos. These examples support using the spatial map as a feature, while rejecting a universal threshold or monotonic reward interpretation.

## Runtime, GPU budget, and verification

- L4, batch 1, eager execution with bfloat16 autocast: **35.97 ms mean**, **27.80 FPS**, median **35.21 ms**, p95 **43.30 ms** over 1214 frames. After removing the first seven frames of every clip: 35.95 ms / 27.81 FPS over 1158 frames. Eighteen synthetic frames warmed kernels before real sequences; banks were then reset. Timing includes synchronized forward, geometry, memory write and sigmoid, and excludes image loading/transfers, rendering and media generation. The concurrent evaluation remained active. This is not the paper’s CUDA-graph Jetson benchmark.
- Model process: 600 MiB maximum sampled by nvidia-smi; PyTorch peak allocated 290.1 MiB and peak reserved 358.0 MiB. Renderer: 2206 MiB maximum sampled (2.31 decimal GB), with peak reserved 1990 MiB. The GPU jobs were sequential; the 5 GB limit was respected with a 3.5-billion-byte allocator cap and substantial driver headroom.
- Separate warm-cache RGB-D render benchmark on 40 control poses: first call 377.85 ms; remaining 39 calls mean 15.10 ms, median 15.33 ms, p95 17.59 ms. The original batch’s first call also compiled gsplat for roughly 11 minutes; its raw first-leg average includes that setup time and should not be read as steady rendering latency. No combined online renderer-plus-model benchmark was run.
- The RGB+ED subclass matches the unmodified renderer’s RGB **exactly** at the first pose of each of the eight clips (mean and maximum uint8 difference both zero). No independent ground-truth depth exists here, so this verifies camera/RGB consistency, not metric-depth accuracy.
- All 1,214 model outputs passed finite-value checks. All eight JPEG sheets are 2304×1176; each has 12 tiles with the last three equal to the final three sampled indices. MP4s are 512×560 at 10 FPS, contain every sampled frame, and are 0.30–2.26 MB each. The videos play at approximately four times capture speed.
- The first bulk mux/tar download was interrupted with exit code 143. The missing/incomplete files were recovered in a smaller transfer. **All 79 files in the VM manifest match local SHA256 checks.** Local-only plots/overview and this report were generated afterwards. See [LOCAL_VERIFICATION.txt](LOCAL_VERIFICATION.txt) and [VM verification manifest](out/verification.json).

## Main limits before a broader integration

1. The published label code explicitly gives stairs a 0.35 prior and describes a roughly 0.15 m negotiable step/0.20 m clearance reference platform. That is not an M1 wheel-legged capability envelope. A 0.5 threshold rejects many intended stair pixels.
2. The inference geometry uses camera y as vertical, while this camera is mounted at −14° and the body pitches/rolls. The final leg-0018 body pitch is about 32.7°; terminal views can also be occluded or dominated by a nearby bank. No gravity correction was added to the released model.
3. Expected Gaussian depth can average surfaces across rails, stair lips and foliage. Alpha/range validity does not prove surface correctness. This test does not reproduce Gemini stereo holes, outdoor lighting effects, depth/RGB alignment errors or sensor latency.
4. At 2.5 Hz, six recent memory entries span about 2.4 s rather than the training stream’s roughly 1.2 s, with the first conditioning frame retained separately. The synthetic-kernel warmup does not remove the semantic cold-bank transient at each new leg.
5. Eight selected clips, one successful prefix, manually selected ROI examples and no counterfactual policy rollout cannot establish calibration, generalization, or improved success rate. Keep any observation-channel trial isolated and compare with the RGB baseline using the existing task rewards. Do not derive a reward coefficient or a safety threshold from these data.
6. The Orin was unreachable within the allowed connection attempt; real-camera depth availability and real-camera predictions remain unknown. The section below records the exact timeout and installation errors.

## Output files

All delivered files are under `/home/hpf/ATEC_NAV/research/samvtp_eval/`.

| Clip | Contact sheet | Full overlay video | Per-frame CSV |
|---|---|---|---|
| leg-0000 | [leg-0000_contact.jpg](out/leg-0000_contact.jpg) | [leg-0000_overlay.mp4](out/leg-0000_overlay.mp4) | [leg-0000_metrics.csv](out/leg-0000_metrics.csv) |
| leg-0001 | [leg-0001_contact.jpg](out/leg-0001_contact.jpg) | [leg-0001_overlay.mp4](out/leg-0001_overlay.mp4) | [leg-0001_metrics.csv](out/leg-0001_metrics.csv) |
| leg-0011 | [leg-0011_contact.jpg](out/leg-0011_contact.jpg) | [leg-0011_overlay.mp4](out/leg-0011_overlay.mp4) | [leg-0011_metrics.csv](out/leg-0011_metrics.csv) |
| leg-0015 | [leg-0015_contact.jpg](out/leg-0015_contact.jpg) | [leg-0015_overlay.mp4](out/leg-0015_overlay.mp4) | [leg-0015_metrics.csv](out/leg-0015_metrics.csv) |
| leg-0016 | [leg-0016_contact.jpg](out/leg-0016_contact.jpg) | [leg-0016_overlay.mp4](out/leg-0016_overlay.mp4) | [leg-0016_metrics.csv](out/leg-0016_metrics.csv) |
| leg-0017 | [leg-0017_contact.jpg](out/leg-0017_contact.jpg) | [leg-0017_overlay.mp4](out/leg-0017_overlay.mp4) | [leg-0017_metrics.csv](out/leg-0017_metrics.csv) |
| leg-0018 | [leg-0018_contact.jpg](out/leg-0018_contact.jpg) | [leg-0018_overlay.mp4](out/leg-0018_overlay.mp4) | [leg-0018_metrics.csv](out/leg-0018_metrics.csv) |
| leg-0006 | [leg-0006_contact.jpg](out/leg-0006_contact.jpg) | [leg-0006_overlay.mp4](out/leg-0006_overlay.mp4) | [leg-0006_metrics.csv](out/leg-0006_metrics.csv) |

- Plots/annotations: `out/score_timeseries.png`, `out/roi_overview.jpg`, `out/roi_metrics.csv`, `out/roi_annotations.json`, and six `out/*_rois.jpg` annotated examples. Additional full-resolution triptychs and their index are in `out/review/` (29 JPEGs and `manifest.json`).
- Machine-readable results: `out/summary.json`, `out/runtime.json`, `out/render_summary.json`, `out/render_benchmark.json`, `out/inference_memory.json`, `out/checkpoint_config.json`, `out/versions.txt`, `out/verification.json`, and `LOCAL_VERIFICATION.txt`. Logs include `out/render.log`, `out/inference.log`, `out/setup_probe.log`, `out/setup_probe_missing_iopath.log`, `out/verify.log`, `out/gpu_final.txt`; initial setup logs and the Orin timeout are retained at the local root.
- Reproduction scripts: `remote_env.sh`, `render_rgbd.py`, `inspect_setup.py`, `benchmark_render.py`, `infer_sequences.py`, `make_review.py`, `score_rois.py`, `roi_annotations.json`, `verify_outputs.py`, `download_remaining.py`, `plot_metrics.py`, and `build_report.py`. Source excerpts are retained in `sam_vtp/` and `sam_vtp_jetacker/`; these are reference snapshots, not full local clones.
- Large arrays remain on the VM only: `/content/samvtp/frames/leg-XXXX.npz` and `/content/samvtp/predictions/leg-XXXX.npz` for 0000, 0001, 0006, 0011, 0015, 0016, 0017, 0018. The frame files contain compressed RGB, float32 metre depth, alpha, poses, K and trajectory metadata. No raw arrays were downloaded.

## Verified setup and method details

SAM-VTP validation setup, 2026-11-27

The released SAM-VTP checkpoint was used without fine-tuning. Repository commits: `sam_vtp` = `be669c71f122b6cd922f1c20e29709c081a84143`; `sam_vtp_jetacker` = `b0bee5da50fb72c43cc531bbd193a529d80bc426`; pinned SAM2 = `2b90b9f5ceec907a1c18123530e92e794ad901a4`. Weights: `https://huggingface.co/lucashoefs/sam-vtp/resolve/main/sam_vtp.pt`, SHA256 `28341288ceb107415766bc9bb9d0abbd5520a175c3f7c32e41c52be3fda7bdcc`.

Input and model facts verified from the cloned code:

- The checkpoint configuration specifies 512×512 RGB, 10 Hz source sequences with stride 2 (5 Hz effective), 24-frame training clips, seven memory slots, geometry and refinement enabled, and multimask disabled. The loaded model reports 41.2 million parameters. The API supports other compatible sizes and resamples learned prompt embeddings; 512×512 is the checkpoint/deployment size used here.
- Input RGB is `(1,3,H,W)`, RGB channel order, float32 values 0–255, with `normalization_mode='0_255'`. The model divides by 255, clamps to [0,1], then applies ImageNet mean `(0.485,0.456,0.406)` and standard deviation `(0.229,0.224,0.225)`. No extra external normalization was applied.
- Depth is aligned optical-axis z-depth in metres, `(1,1,H,W)`, float32. It is not Euclidean ray range or normalized depth. Geometry accepts finite `0 < depth <= 100 m`; zero, negative, NaN, infinity and values over 100 m are invalid. A separate validity mask can further restrict support. Uint16 millimetre images require multiplication by 0.001; float NPY metres and packed float depth PNGs are also supported by the folder loader.
- Explicit intrinsics are required for correct geometry. The default is TartanGround's 640×640, 90° square camera with fx=fy=cx=cy=320. `CameraIntrinsics.from_K` takes a flattened nine-value K and its calibrated width/height. The implementation scales intrinsics using pixel-centre offsets.
- The five geometry channels are log depth, slope, roughness, height below the optical centre, and validity; they are calculated on a 256×256 grid. The inference branch uses the camera y-axis as its vertical direction. It has no extrinsic-pitch, gravity-vector, pose, robot-height, or clearance input. Offline label generation can gravity-align using recorded poses, which differs from the deployed inference calculation. The camera tilt mismatch remains in this unmodified-model test.
- `reset_memory()` clears both frame-output dictionaries and frame counters. The first frame is passed with `is_init_frame=True`, receives the learned no-memory embedding, and becomes the conditioning frame. The implementation keeps that first conditioning frame plus six recent non-conditioning entries; it does not simply keep seven equally recent frames. Memory writes occur every input frame in this test. At 2.5 Hz the recent temporal span is twice that of the checkpoint's effective 5 Hz training stream. No station, lateral, route, pose or outcome information is passed to SAM-VTP.
- There is no single fixed required camera height at inference. Offline label generation estimates a trajectory camera height from near-field ground, with a metadata fallback; the accepted height-estimate sanity interval is 0.05–5 m, not a certified operating envelope. The source documents a reference wheeled/tracked platform with roughly 0.15 m wheel radius, 0.20 m clearance, 30° stable slope and 0.15 m negotiable step. These are not an M1 capability model.
- Label constants: slope attenuation from 12° to 35° (floor 0.30); roughness attenuation from 0.03 to 0.20 m (floor 0.40); local obstacle cutoff 0.55 m; absolute height band −1.0 to +2.5 m. The taxonomy assigns stairs/steps a **0.35 semantic prior**, deliberately below 0.5. That is relevant to using the output on a wheel-legged robot capable of stairs.
- The JetAcker deployment is a different chassis and RealSense camera. Its planner has a separate depth obstacle veto at 0.20 m and treats probability <=0.25 as impassable. This evaluation runs the perception model only; it does not reproduce that planner or its veto. The reported Jetson FPS uses CUDA graph replay; our measured mode is stated separately.

Source files retained locally under `sam_vtp/src/sam_vtp/` and `sam_vtp_jetacker/`: `build.py`, `checkpoint.py`, `inference.py`, `modeling/sam_vtp.py`, `modeling/sam_vtp_base.py`, `modeling/geometry.py`, `labels/generate.py`, `labels/taxonomy.py`, and `jetacker_planner.yaml`. Public sources: [SAM-VTP code](https://github.com/lucashoefs/sam_vtp), [deployment code](https://github.com/lucashoefs/sam_vtp_jetacker), [paper](https://arxiv.org/abs/2611.12099), [weights](https://huggingface.co/lucashoefs/sam-vtp).

Rendering and sequence method:

- `/content/m3dgs/src/gs3d_renderer.py` and `gs3d_server.py` were read first. A copy of the renderer and a subclass under `/content/samvtp/` add `render_mode='RGB+ED'`. The live renderer's 28 m local-cache radius was verified from its process arguments. No request was made to the live render socket.
- Matrix poses are `(x,y,z,qx,qy,qz,qw)`; the original shared map shift and quaternion rotation are retained. Camera mounting in the body is `(0.34,0,0.14)` metres, body +X forward/+Y left/+Z up. The camera uses +X right/+Y down/+Z forward, pitch −14°, and square 95° horizontal/vertical FOV. Near/far planes remain 0.12/80 m and rasterization is packed/classic. RGB uses the original background compositing.
- Render resolution is 512×512, preserving the square policy-camera view rather than changing aspect ratio. K is computed by the original renderer: `fx=fy=256/tan(47.5°)`, `cx=cy=256`; numeric K is saved with every sequence.
- Expected depth is the opacity-weighted z-depth from 3D Gaussian splatting, not a first-hit surface measurement. Pixels with alpha <0.5, nonfinite depth, depth <=0.12 m or depth >80 m are saved as invalid zero. Alpha is retained as uint8; raw depth remains float32 metres. This confidence rule was chosen before inspecting model outputs.
- Every second source pose is rendered. When the source length is even, the final pose is also appended so the terminal image is not lost; that last interval is 0.2 s rather than 0.4 s. Control leg 0006 is limited to source steps 0–299 inclusive. Compressed per-leg NPZ files retain RGB, depth, alpha, pose, step, station, lateral, reason, K and metadata on the VM.
- Inference is batch size one, sequential per leg, with bfloat16 autocast and float32 sigmoid. Eighteen synthetic warmup frames pay initialization costs; memory is then reset before every real sequence. All released components remain enabled. Synchronized latency covers forward inference, geometry, memory update and sigmoid; it excludes rendering, file loading, CPU conversion and video encoding. Results are measured while the existing evaluation shares the L4, not on an otherwise idle GPU.
- Per-process PyTorch allocation is capped at 3.5 billion bytes to leave driver/workspace headroom below the requested 5 GB total. Rendering, smoke testing and model inference run sequentially as separate GPU jobs. `nvidia-smi` samples include before/after loads and per-sequence progress; PyTorch allocated/reserved peaks are recorded. CPU-heavy jobs use `nice -n 10` and two CPU threads. CUDA extension, pip, torch, temporary and other caches are redirected under `/content/samvtp/`.

Metric definitions, fixed before viewing outputs:

- At 512×512 the forward corridor is `P[341:512,170:341]` (171×171 pixels). The left region is `P[256:512,0:170]`; the right region is `P[256:512,341:512]`. Coordinates use half-open Python slices. Scores include all region pixels; depth validity is reported separately. These regions are image-space proxies, not projected wheel-contact footprints.
- Population standard deviation over corridor scores is reported, plus population standard deviation of consecutive score differences (frame-to-frame variation). The short appended final interval is retained.
- Relative to the final recorded frame, the baseline is [−20,−10) s, anticipatory window [−10,−2) s, terminal window [−2,0] s. Window statistics use only available data and are marked unavailable when empty. A decrease is descriptive, not evidence of predictive accuracy from eight selected clips. Very short sequences can have baseline windows contaminated by initial memory filling.
- `D=right-left`. Positive lateral means robot left of centre, so `sign(lateral)*D > 0` agrees with the direction back to centre **assuming the camera faces along the trail**. Report sign agreement for |lateral|>=0.1 m and the more informative subset also requiring |D|>=0.02. Near-zero differences are weak cues. Neither metric accounts for heading reversal, roll or perspective; body roll/pitch are included in CSVs for inspection.
- Contact sheets have nine evenly distributed early/middle frames followed by the last three recorded sampled frames, in reading order. Each tile is RGB | depth | traversability overlay. Depth has a fixed log scale to 30 m with invalid black; traversability uses TURBO, blue low/red high, fixed [0,1]. The last three control tiles are the end of its selected 300-step prefix, not a failure. Videos contain every sampled overlay at 10 FPS (roughly 4× speed) and are constrained to <6 MB each.

Installation issues and resolutions:

1. `python3 -m venv --system-site-packages /content/samvtp/venv` failed because this Python 3.13 image lacks `ensurepip`: `No module named ensurepip`. Recreating that same venv with `--without-pip --system-site-packages` allowed its Python to use the installed system pip module while pip installed packages into the venv.
2. SAM2 and SAM-VTP installed editable with `--no-deps --no-build-isolation` and `SAM2_BUILD_CUDA=0`. Initial import failed with `ModuleNotFoundError: No module named 'hydra'`; installing `hydra-core omegaconf` in the venv fixed it. The resolver installed venv-local OmegaConf 2.3.1 and left system 2.4.0 untouched.
3. The first model construction failed with `ModuleNotFoundError: No module named 'iopath'`, wrapped by Hydra as `Error locating target 'sam_vtp.modeling.patches.CachedHiera'`. Installing `iopath` resolved it. Full error logs are retained.
4. System torch `2.14.1+cu130`, torchvision `0.29.1+cu130`, and gsplat `1.5.3` were retained. No protected evaluation process was signalled, restarted or modified; no commit or push was made.
5. Optional Orin access: `ssh nvidia@100.68.24.27` with BatchMode, 8-second connect timeout and a 10-second outer timeout returned `ssh: connect to host 100.68.24.27 port 22: Connection timed out`. Real-camera evidence was skipped. Whether recordings contain depth is unknown; no claim of absent depth is made.


## Commands

Commands used (run the mux commands on hpf from `/home/hpf/wang-sm/ATEC_NAV_WSM/research/matrix_dreamer_3dgs`). The VM commands execute as root. All generated VM files are under `/content/samvtp/`.

```bash
# Read-only initial inspection.
MV4_SESSION=mx3dgs4 bash ops/mux.sh "nvidia-smi; sed -n '1,280p' /content/m3dgs/src/gs3d_renderer.py; sed -n '1,260p' /content/m3dgs/src/gs3d_server.py"

# Repository preparation. The initial venv command failed; see REPORT.md.
MV4_SESSION=mx3dgs4 bash ops/mux.sh "mkdir -p /content/samvtp/tmp /content/samvtp/cache /content/samvtp/out /content/samvtp/frames; export TMPDIR=/content/samvtp/tmp XDG_CACHE_HOME=/content/samvtp/cache PIP_CACHE_DIR=/content/samvtp/cache/pip PYTHONDONTWRITEBYTECODE=1; cd /content/samvtp; nice -n 10 git clone --recurse-submodules https://github.com/lucashoefs/sam_vtp.git; nice -n 10 git clone https://github.com/lucashoefs/sam_vtp_jetacker.git"

# Successful venv and editable install. No dependency resolution for either model repo.
MV4_SESSION=mx3dgs4 bash ops/mux.sh "export TMPDIR=/content/samvtp/tmp XDG_CACHE_HOME=/content/samvtp/cache PIP_CACHE_DIR=/content/samvtp/cache/pip PYTHONDONTWRITEBYTECODE=1 SAM2_BUILD_CUDA=0; cd /content/samvtp; python3 -m venv --without-pip --system-site-packages venv; nice -n 10 venv/bin/python -m pip install --no-deps --no-build-isolation -e sam_vtp/third_party/sam2 -e sam_vtp"

# Missing dependencies only; these do not depend on torch, torchvision or gsplat.
MV4_SESSION=mx3dgs4 bash ops/mux.sh "export TMPDIR=/content/samvtp/tmp XDG_CACHE_HOME=/content/samvtp/cache PIP_CACHE_DIR=/content/samvtp/cache/pip PYTHONDONTWRITEBYTECODE=1; nice -n 10 /content/samvtp/venv/bin/python -m pip install hydra-core omegaconf"

# Download released weights directly to the task directory.
MV4_SESSION=mx3dgs4 bash ops/mux.sh "cd /content/samvtp; nice -n 10 curl -L --fail --retry 2 https://huggingface.co/lucashoefs/sam-vtp/resolve/main/sam_vtp.pt -o /content/samvtp/sam_vtp.pt"

# Upload scripts. Repeat this pattern for the other delivered Python files.
MV4_SESSION=mx3dgs4 bash ops/mux.sh "cat > /content/samvtp/remote_env.sh" < /home/hpf/ATEC_NAV/research/samvtp_eval/remote_env.sh
MV4_SESSION=mx3dgs4 bash ops/mux.sh "cat > /content/samvtp/inspect_setup.py" < /home/hpf/ATEC_NAV/research/samvtp_eval/inspect_setup.py
MV4_SESSION=mx3dgs4 bash ops/mux.sh "source /content/samvtp/remote_env.sh; nice -n 10 venv/bin/python -m pip install iopath > out/install_iopath.log 2>&1; nice -n 10 venv/bin/python inspect_setup.py > out/setup_probe.log 2>&1"

# Own renderer copy; the original is never edited.
MV4_SESSION=mx3dgs4 bash ops/mux.sh "cp /content/m3dgs/src/gs3d_renderer.py /content/samvtp/renderer_original.py"
MV4_SESSION=mx3dgs4 bash ops/mux.sh "cat > /content/samvtp/render_rgbd.py" < /home/hpf/ATEC_NAV/research/samvtp_eval/render_rgbd.py
MV4_SESSION=mx3dgs4 bash ops/mux.sh "source /content/samvtp/remote_env.sh; nice -n 10 venv/bin/python render_rgbd.py > out/render.log 2>&1"

# Run only after the renderer process has exited, keeping GPU jobs sequential.
MV4_SESSION=mx3dgs4 bash ops/mux.sh "cat > /content/samvtp/infer_sequences.py" < /home/hpf/ATEC_NAV/research/samvtp_eval/infer_sequences.py
MV4_SESSION=mx3dgs4 bash ops/mux.sh "source /content/samvtp/remote_env.sh; nice -n 10 venv/bin/python infer_sequences.py > out/inference.log 2>&1"
```

`remote_env.sh` records all cache redirections and CPU thread limits. The complete scripts record render settings, masks, memory reset behavior, timing boundaries, metrics, and media encoding settings. Additional inspection/analysis/export commands are described with their resulting files in the report.


Additional commands that completed successfully:

```bash
# Run through the same mux from the operations directory.
MV4_SESSION=mx3dgs4 bash ops/mux.sh "source /content/samvtp/remote_env.sh; nice -n 10 venv/bin/python benchmark_render.py > out/render_benchmark.log 2>&1 && nice -n 10 venv/bin/python infer_sequences.py > out/inference.log 2>&1 && nice -n 10 venv/bin/python make_review.py > out/review.log 2>&1"
MV4_SESSION=mx3dgs4 bash ops/mux.sh "source /content/samvtp/remote_env.sh; nice -n 10 venv/bin/python score_rois.py > out/rois.log 2>&1"
MV4_SESSION=mx3dgs4 bash ops/mux.sh "source /content/samvtp/remote_env.sh; nice -n 10 venv/bin/python verify_outputs.py > out/verify.log 2>&1"

# On hpf, after the bulk-transfer interruption:
nice -n 10 python3 /home/hpf/ATEC_NAV/research/samvtp_eval/download_remaining.py
nice -n 10 python3 /home/hpf/ATEC_NAV/research/samvtp_eval/plot_metrics.py
nice -n 10 python3 /home/hpf/ATEC_NAV/research/samvtp_eval/build_report.py
```

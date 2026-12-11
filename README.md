# Intrusion Detection and Evidence Capture (Raspberry Pi 5 Ready)

> **Raspberry Pi 5 + CSI Camera Deployment:** See [PI5_DEPLOYMENT_GUIDE.md](PI5_DEPLOYMENT_GUIDE.md) for complete setup instructions (`./scripts/install_dependencies.sh`, `./run --pi`, `./run --export-ncnn`, and systemd boot setup).

## Quickstart on Raspberry Pi 5

```bash
chmod +x run run.sh intrusion_detector start_siyi_surveillance picam3_preview.py scripts/*.sh
./scripts/install_dependencies.sh
./run --pi                # CSI Camera CAM0 live surveillance + Web Dashboard (:8080)
./run --pi --sensor-id 1  # Use CSI Camera CAM1 port
./run --test              # Run automated pytest verification suite
```

This project processes camera or recorded video, detects configured object classes, tracks observations, applies temporal and zone rules, and saves event evidence to images, video clips, metadata and SQLite. This working copy contains the reliability improvements verified on **2 November 2026**. Original project source and historical evidence remain in the parent directory.

**Current validation:** 83 automated tests pass on Windows with Python 3.11.9. A real YOLOv8n / GTX 1650 benchmark processed 100 supplied-video frames at **22.10 FPS**. This is a short offline throughput measurement, not detection accuracy or Jetson certification. See [IMPROVEMENTS.md](IMPROVEMENTS.md) for evidence, reasoning, limitations and the change inventory.

## Run on this Windows computer

Use the tested Python 3.11 installation, which already contains PyTorch and Ultralytics. The default `python` executable points to a different environment.

```powershell
Set-Location C:\Intrusion_detection\improved_project
py -3.11 -m pytest intrusion_system/tests -q
py -3.11 scripts/replay_video.py --video video.mp4 --max-frames 100 --save-annotated
py -3.11 scripts/benchmark.py --video video.mp4 --frames 100
```

Replay creates a new directory for every run under `data/evaluations/`. It contains `results.json`, `effective_config.json`, logs, metrics, its own database, evidence and gallery. It never uses the configured live evidence/database paths. Benchmark runs use `data/benchmarks/`. Timing excludes model initialization, which is reported separately, and includes the processing and shutdown work actually triggered by that input.

The optional PowerShell launcher offers the same workflows:

```powershell
.\run.ps1 -Mode Help
.\run.ps1 -Mode Test
.\run.ps1 -Mode Replay -Video video.mp4 -MaxFrames 100
.\run.ps1 -Mode Benchmark -Video video.mp4 -MaxFrames 100
```

To export the full HUD overlay through the same pipeline:

```powershell
py -3.11 scripts/process_video_pipeline.py --video video.mp4 --out data/exports/annotated.mp4 --max-frames 100
```

`--start-frame` is supported for replay/export. Event times remain relative to the original video's beginning. File timestamps use nominal FPS; variable-frame-rate presentation timestamps are not implemented.

## Live operation

Review `config/config.yaml` before using real hardware. Run from this project directory because relative configuration paths resolve against the current directory.

```powershell
# Use a webcam chosen explicitly:
py -3.11 intrusion_system/main.py --cam 0 --gui

# Use the configured SIYI camera and control connection:
py -3.11 intrusion_system/main.py --config config/config.yaml --headless

# Generic RTSP input, without SIYI control:
py -3.11 intrusion_system/main.py --source rtsp://CAMERA_ADDRESS/stream --headless
```

Failed camera connections remain visible as errors/reconnect activity. The launchers do not silently switch to synthetic footage or another webcam. With the GUI, Q/Esc quits, S saves a manual snapshot, Z toggles zones, and H toggles the HUD. Manual snapshots are independent gallery items rather than intrusion database records.

The capture path saves an unmodified overview and an annotated, resized digital crop. It does not claim an independently acquired optical zoom frame. SIYI packet and mock communication tests pass; physical camera control, zoom feedback, field-of-view calibration and target Jetson deployments require hardware validation.

## Implemented pipeline

```text
RTSP / USB / file / synthetic input
    -> image-quality assessment and optional low-light enhancement
    -> MOG2/KNN motion analysis and optional inference gating
    -> YOLO detection (or explicitly selected HOG/mock)
    -> class-aware IoU + centroid association with elapsed-time prediction
    -> confirmation from fresh detections
    -> exclusion masks / zone dwell policy
    -> evidence files + SQLite + local gallery
```

| Setting | Actual behavior |
| --- | --- |
| `detection.detector_backend` | `auto`, `yolo`, `pytorch`, `hog`/`opencv_hog`, or `mock`. `auto` attempts YOLO; HOG fallback requires `allow_hog_fallback: true`. |
| `detection.model_path` | Existing local model file. Missing weights fail explicitly; startup does not download weights. |
| `detection.target_classes` | Class names present in the selected model; default is `person`. Filtering and final NMS respect class identity. |
| `detection.max_motion_slices` | At most this many additional ROI inference calls per processed frame. `0` disables slicing. All calls use configured confidence and image size. |
| `detection.enable_motion_gating` | Quiet frames may skip inference, but recently observed tracks and periodic scans still run. Skips are counted separately from inference calls. |
| `tracking.tracker_type` | `iou_centroid`, the implemented greedy tracker. This is not an implementation of ByteTrack, SORT or a Kalman filter. |
| `temporal_confirmation.require_movement` | Default YAML is `true`, preserving the deployment's movement policy. Set to `false` to allow stationary detections to confirm. |
| `temporal_confirmation.require_motion_overlap` | Requires some spatially overlapping motion during the candidate's current lifecycle. Stationary targets present from startup may never meet it. |
| `zones.mode` | `perimeter_only` applies restricted-zone dwell thresholds. `general` can immediately alert on a confirmed target regardless of restricted-zone dwell, except exclusion areas. |
| `zones.enabled: false` | Disables configured polygons/exclusions and uses general-scene confirmation. |
| `motion.enabled: false` | Also requires motion gating and temporal motion-overlap requirements to be false. |
| `motion.warmup_frames` | Background-learning interval; default YAML is 35 frames. |

If stationary-person detection is required, set both `require_movement: false` and `require_motion_overlap: false`, then evaluate false alarms on representative footage. Movement heuristics use pixel thresholds and therefore depend on resolution and perspective.

TensorRT/ONNX-specific backend selectors are rejected instead of silently selecting HOG. Hardware profiles remain historical reference material and are not automatically applied by the application. The Python 3.11/OpenCV 5 build on this computer supports YOLO; its HOG capability should not be assumed.

## Evidence and retention

Operational defaults are `data/events/YYYY-MM-DD/EVENT_ID/`, `data/database/events.db`, and `detected_intruder/`. Event IDs include randomness. Primary images and metadata must save successfully, and the database insertion must succeed, before an event is acknowledged and its success cooldown starts. Failed persistence can be retried by the zone logic.

| Status | Meaning |
| --- | --- |
| `RECORDING` | Primary evidence is saved; a post-event clip is still being collected. |
| `EVIDENCE_CAPTURED` | Requested writes completed; media flags describe files actually saved. This is not a claim that every requested second was available before startup or under frame loss. |
| `PARTIAL_EVIDENCE` | Primary evidence exists, but a post-event recording was shortened, exceeded a budget, or failed to encode. |
| `EVIDENCE_FAILED` | Required media or metadata could not be saved. No successful capture acknowledgement. |
| `DATABASE_FAILED` | Metadata records an unacknowledged capture whose database insertion failed. It may require reconciliation. |
| `PRUNED_EMERGENCY` | Evidence removed to recover disk space; its audit row remains. |

Pre-event and aggregate post-event raw-frame buffers each default to 128 MiB, with at most four active post-event recordings. These limits cover stored frame payloads, not the entire application's RAM or GPU allocation. Codec buffers, model memory, temporary images and tracking state are additional. Video-disabled operation avoids copying pre-event frames.

Retention runs periodically and before event capture when disk space is constrained. It pages through oldest eligible records, validates evidence paths, excludes active recordings and already-pruned evidence, and removes database rows only after filesystem cleanup succeeds. Gallery copies linked to expired events are removed too. Manual snapshots, orphaned files after interrupted database writes, and abnormal-termination `RECORDING` rows need operator review. Run only one application writer per database/gallery. Atomic file replacement and SQLite commits are separate operations; they are not a single cross-filesystem transaction or a power-loss guarantee.

## Gallery and diagnostics

```powershell
py -3.11 scripts/serve_dashboard.py
```

Open `http://127.0.0.1:8080/`. Only the gallery directory is served by default, with no directory listing, wildcard CORS or database access. Single byte-range requests are supported for videos placed inside that gallery. To inspect a replay gallery, provide its path through `--directory`. The page shows saved captures and refreshes every three seconds; it does not establish camera health. Remote exposure requires a separate authenticated deployment, which is outside this local server's scope.

Runtime logs report scene/storage/source health. `data/diagnostics/metrics.json` contains processing and ingestion rates, rolling mean latency, inference call/skip counts, processed frames, dropped frames, events and reconnect counts. Acquisition FPS here measures frames accepted by the pipeline, not an independent sensor FPS measurement. The last 50 samples determine rolling rates/latencies; replay's overall `avg_fps` uses total processed frames divided by measured run time.

## Evaluation

```powershell
py -3.11 scripts/evaluate_dataset.py --footage-dir PATH_TO_SCENARIOS
py -3.11 scripts/evaluate_dataset.py --footage-dir PATH_TO_SCENARIOS --annotations labels.json
```

The seven named scenarios are acceptance checks. Every positive scenario, including night, requires at least one event; `multiple_people.mp4` requires two. Missing files are reported and excluded from the tested denominator. False alarms per hour use the duration of evaluated negative videos. Undefined ratios are `null`.

Event metrics require independent interval annotations. For example:

```json
{
  "walking_person.mp4": [
    {"start_seconds": 1.0, "end_seconds": 4.0, "class_name": "person"}
  ],
  "wind_blown_trees.mp4": []
}
```

An alarm can match at most one annotated interval, and an interval can match at most one alarm. Optional `class_name` and `zone_name` fields constrain matches. This measures temporal event matching, not detection mAP or identity tracking accuracy. Videos missing from the annotation JSON are excluded from event metrics, and the scored video names are reported.

`scripts/generate_synthetic_footage.py` produces composited development fixtures using a locally installed example asset or `--person-image`. It fails if the asset is unavailable instead of silently using a rectangle as a person. Such fixtures cannot establish field performance.

## Environment and deployment boundaries

For a new workstation, create a Python 3.11 virtual environment and install `requirements.txt`. Select a compatible PyTorch GPU build for the machine; the existing Python installation and drivers were not changed; an isolated CPU-only PyTorch runtime was added under `.runtime_cpu/` for the full-HD export. Do not install both headless and GUI OpenCV wheels in the same environment. Preserve NVIDIA-provided OpenCV/CUDA dependencies when preparing a Jetson environment.

Linux launchers, installation scripts and the systemd template are retained, with corrected startup behavior. Their shell syntax was checked; they were not executed on a Linux target or installed as services. Use `./run --help` for explicit workflows. JetPack 4 / Python 3.6 compatibility is not claimed. Historical deployment and validation documents are marked as reference material and are superseded by this README and the current validation notes.

The existing client DOCX/PDF in `../client_report/` describe the baseline assessment made before this improvement pass. Use the accompanying `IMPROVEMENTS.md` and recorded evidence when discussing the updated implementation.

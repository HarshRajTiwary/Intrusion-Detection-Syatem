# Implementation and Validation Update

**Date:** 2 November 2026, India time. **Working copy:** `C:\Intrusion_detection\improved_project`.

The improvement pass strengthens persistence, timing, bounded recording, recovery, evaluation and local access. Original source and historical evidence in the parent project were preserved. The client DOCX/PDF previously delivered in `../client_report/` remain the baseline assessment; this document describes the subsequent implementation.

## Verified outcomes

| Check | Result | Evidence |
| --- | --- | --- |
| Existing regression suite | All 24 original tests pass in the improved environment | `validation/original_tests.xml` |
| Expanded automated suite | **83 passed**, no failures/errors | `validation/regression_tests.xml` |
| Python syntax/import compilation | `compileall` completed successfully | Validation command record |
| Windows launcher | Help command completed successfully | `run.ps1` |
| Linux launch/install scripts | Syntax checked with Git Bash; no Linux deployment performed | `run`, wrapper scripts and installer scripts |
| Real YOLO benchmark | **100 frames / 4.525 s = 22.10 FPS** | `validation/benchmarks/video_deeac18e75a2/benchmark.json` |
| Backend and machine | YOLOv8n, CUDA device 0, NVIDIA GeForce GTX 1650, Python 3.11.9 | Same benchmark JSON |
| Detection observations in benchmark | Five person detections across frames; zero confirmed intrusion events | Same benchmark JSON |
| Hardware camera/Jetson acceptance | Not performed | Requires physical deployment and representative labelled footage |

The short benchmark used the first 100 frames of `video.mp4`, 854×480, nominal 30.0385 FPS. It represents 3.329 seconds of video. Model initialization took 11.677 seconds separately. The last-50-sample mean inference time was 26.26 ms, and mean pipeline time was 43.50 ms. These rolling means are not whole-run averages. The run included no event encoding because no event passed the confirmation rules. An earlier 100-frame check measured 21.98 FPS; those two short runs are not a statistical performance study.

At 22.10 processing FPS against a 30.04 FPS source, this configuration did **not** demonstrate processing every live frame in real time. Offline replay consumes all frames more slowly. A live source instead uses a bounded queue and may drop old frames. Slicing, resolution, device, image enhancement, crowd density and evidence encoding affect throughput. No speedup over historical results is claimed because the measured workloads and implementations differ.

## What changed and why

| Area | Improvement | Practical result |
| --- | --- | --- |
| Database | Every operation commits/rolls back and closes its connection in `finally` | SQLite files can be removed or reopened after tests/replay on Windows; leaked handles no longer block cleanup |
| Evidence acknowledgement | A capture is acknowledged only after required primary media/metadata and SQLite insertion succeed | Failed writes are visible, do not consume success cooldown, and can be retried |
| Event identity | Random event suffixes, primary-key checks and exclusive event-directory creation | A collision cannot overwrite an existing event directory |
| Recording lifecycle | `RECORDING`, final success, partial and failed statuses; encoder checks; metadata finalization | Post-video failures and shortened shutdown/budget recordings are distinguishable from complete writes |
| Memory | Time-, count- and byte-bounded prebuffer; aggregate post-recording byte/concurrency limits | Stored raw-frame memory is bounded even when timestamps stall or several events overlap |
| Temporal confirmation | Fresh observations alone advance hit counts, duration and last-seen time; uncertainty can recover | Predicted/coasting boxes cannot manufacture confirmation; later valid motion can confirm an uncertain target |
| Tracking | Match by class and use measured elapsed time and observed centroids for velocity | Nearby objects of different classes do not exchange track identities through these association stages |
| Stationary policy | Explicit movement requirement; configurable warmup | Stationary-person behavior is a deliberate policy instead of an unconditional hidden rejection |
| Zones | Stale observations reset dwell; failed evidence releases alert suppression; old track state is cleared | Lost targets cannot accumulate unseen zone time, and persistence failures remain retryable |
| Retention | Oldest-first keyset pagination, validated paths, delete media before database rows, linked-gallery cleanup | Events beyond the latest 500 are reachable; invalid paths and failed deletes preserve audit records |
| Acquisition/recovery | Windows camera backend handling, interruptible reconnect waits, bounded FFmpeg opening/reading, single-worker ownership | Shutdown avoids racing a still-running decoder; a blocked previous worker prevents duplicate startup |
| Watchdog | Callbacks execute outside the heartbeat lock; application recovery runs on its processing thread | Recovery callbacks can feed/stop without deadlocking or concurrently releasing camera resources |
| Detector selection | Explicit supported backends, opt-in HOG fallback, local weights and model-class checks | Configuration errors are visible instead of silently changing the algorithm |
| Inference work | Configured class filtering, class-aware NMS, bounded ROI passes, periodic static scans with gating | Extra inference work has a configured upper bound and gating still permits stationary-scene scans |
| Evaluation | Live/replay/export share one pipeline; media timestamps/FPS; isolated outputs; explicit missing files | Offline results reflect deployed rules and cannot contaminate the live database/gallery |
| Metrics | Real rolling processing intervals, separate inference-call/skip counts, source drop/reconnect counters | Skipped inference no longer lowers the reported inference mean by inserting zero-cost samples |
| Gallery | Local-only default binding, gallery-only serving, path/type restrictions, no listing/CORS wildcard, single ranges | The convenience server does not expose the project root or database by default |
| Complete exports | Premature decode failure raises an error; annotated files are staged and frame-count checked before publication | Truncated input processing cannot be labelled a completed output |
| Presentation | Escaped gallery text, safe filename labels, small-frame HUD guard, digital-crop labels | User-visible output avoids malformed overlays, injected markup and unverified optical-zoom claims |
| Launch/documentation | Explicit Windows and Linux workflows; no automatic substitution with simulation | Missing hardware/dependencies remain visible; unsupported historical claims are marked as such |

The source inventory and hashes in `validation/change_inventory.json` identify the modified/new deliverable files. Previous demo gallery content in this working copy was preserved under `validation/preexisting_demo_gallery/`; its active gallery was initialized empty so demo images are not presented as current surveillance evidence.

## Reasoning and testable invariants

These are implementation properties under stated assumptions, not proofs that a neural network recognizes every intruder. Regression tests exercise representative boundary and failure cases; they are not exhaustive formal verification.

### 1. Fresh-observation confirmation

Let `o_t = 1` when a track receives a detection on update `t`; otherwise `o_t = 0`. Its candidate hit streak is updated only when `o_t = 1` and resets to zero when an observation is absent. Therefore a transition requiring a streak of `k` implies at least `k` consecutive observed updates since the most recent break. A predicted box cannot increase the streak or last-observed timestamp.

Confirmation additionally requires observed duration `>= d` and any configured movement/motion conditions. Candidates expire after the configured coast interval and reacquisition starts a new lifecycle. The duration rule is measured from the lifecycle's first observation; it does not assert uninterrupted presence across every short earlier gap. Restricted-zone dwell begins when a confirmed observed candidate is evaluated inside the zone and resets on an unobserved evaluation.

For an ideal stream sampled at `f` FPS with no misses, one-frame processing increments and an immediately valid motion policy, earliest temporal eligibility occurs after approximately `max((k-1)/f, d)` seconds. Strict-zone dwell adds its configured duration. Motion warmup, gating intervals, actual processing latency and missing detections can increase this. General mode can alert without restricted-zone dwell and must not be presented as strict-perimeter behavior.

An independence model would assign probability `p^k` to `k` consecutive false observations if each has false-positive probability `p`. For `m` tested windows, the union bound gives at most `m p^k`, capped at one. Video errors are usually correlated, and confidence scores are not calibrated values of `p`; this expression is explanatory only and is **not** an estimated system false-alarm rate.

### 2. Frame-storage bounds

For fixed frame payload `F` bytes, pre-event capacity `C = floor(seconds × fps)` and byte budget `B_pre`, the retained frame count after an append is bounded by `min(C, floor(B_pre/F))`. The eviction loop also removes frames older than the time window. Oversized incoming frames are rejected, while stale history is still aged out. A backward timestamp clears the old prebuffer.

For active post recordings, the sum of retained frame payloads is checked against `B_post` before each copy. Each recording also has a finite frame limit and the number of recordings is bounded. At stable operation boundaries the combined retained raw payload is therefore at most `B_pre + B_post`. Temporary copies, queues, model/GPU buffers, encoders, image processing and tracker state are outside this bound. A prebuffer append may briefly allocate one extra frame before eviction.

The conservative defaults are 128 MiB for each budget. At 1280×720 BGR, a frame is 2,764,800 bytes, so one 128 MiB budget holds at most 48 frames: about **1.92 seconds of encoded video at 25 FPS**, before sharing post memory among concurrent recordings. At 1920×1080, it holds at most 21 frames. Longer configured windows can therefore be shortened by the memory budget; a shortened post recording is marked partial. Increase budgets only after checking target-device memory, or lower capture resolution/FPS. A fixed-rate clip also does not restore frames lost in acquisition.

### 3. Persistence acknowledgement and collision safety

The event path is created exclusively, so an existing directory is rejected before media writing. Random suffixes reduce collisions, and database uniqueness rejects duplicate keys. Primary file success and successful insertion precede cooldown assignment and the returned event ID. By inspection of this ordering, a failed primary save or insert cannot be acknowledged as a successful capture by that code path. Tests inject both failures and verify successful retry.

Video completion updates metadata and the database after encoding. These operations are separate transactions. A crash between them can leave disagreement; orphaned files or old `RECORDING` rows require reconciliation. Atomic file replacement reduces partially visible files but does not guarantee power-loss durability or a transaction across SQLite and all files.

### 4. Retention boundaries and ordering

Before deletion, an event must resolve to exactly `evidence_root/date/event_id`; redirected ancestors and linked event directories are rejected. A failed filesystem cleanup prevents normal-expiry database deletion. Eligible rows are selected by increasing `(timestamp_utc, event_id)` and the cursor advances after every row, including skipped failures. This reaches records beyond the first page without repeatedly selecting the newest records or already-pruned rows.

This assumes the configured storage root is trusted and local filesystem paths are not being changed concurrently by an adversary. It is not a sandbox against a privileged process racing path checks. Linked gallery cleanup uses only validated, event-associated filenames. Independently saved manual snapshots are intentionally outside event retention.

### 5. Event-metric accounting

Predicted alarms form one side of a bipartite graph and independent annotated time intervals form the other. An edge exists only when time and any supplied class/zone constraints match. Augmenting-path assignment produces a maximum one-to-one matching. Then `TP = matched pairs`, `FP = unmatched predictions`, and `FN = unmatched annotations`. Duplicate alarms cannot all claim the same annotated event. Tests include overlapping intervals where a greedy assignment would undercount matches.

Precision is `TP/(TP+FP)` and recall is `TP/(TP+FN)`; zero denominators yield `null`. These are temporal alarm metrics on annotated videos only. They do not measure box localization, per-person identity accuracy, or unannotated-video recall. Scenario threshold checks are labelled separately. Negative-video false alarms per hour are `3600 × false_alarm_events / evaluated_negative_seconds`.

## Computational cost

Let `P` be frame pixels, `T` active tracks, `D` detections after inference, `Z` zones and `V` vertices per zone. Model inference cost is denoted `C_model` because it depends on architecture, image size, backend and hardware.

| Stage | Cost and boundary |
| --- | --- |
| Image quality, resizing and fixed-window image operations | Typically linear in processed pixels for fixed filter parameters; additional OpenCV background-model work depends on that implementation/configuration |
| Detector calls | One full-frame pass plus at most `s = max_motion_slices` additional passes: call count `<= 1+s`; gating can skip calls |
| Final greedy NMS | Worst-case `O(D²)` comparisons |
| Tracker | IoU matrix `O(TD)` space; repeated matrix maxima give worst-case `O(TD × min(T,D))` association time, plus centroid fallback `O(TD)` |
| Temporal state | Linear in currently examined/retained candidates; prediction is not independent evidence |
| Zone checks | Up to `O(TZV)` point/polygon work, depending on how many confirmed candidates are evaluated |
| Video encoding | Proportional to pixels and saved frames with codec-dependent constants; synchronous work can reduce live throughput |
| Retention | Paged database scans plus filesystem deletion cost; gallery CSV rewrites scale with retained gallery rows |

The tracker is a greedy heuristic and is not guaranteed to find a globally optimal association. The pipeline is not constant-time or constant-memory as object count increases; only specified queues/buffers have explicit limits. A practical optimization must measure the whole pipeline and verify detection quality after parameter changes.

## Remaining acceptance work

- Independently label representative real footage for day/night, occlusion, distance, stationary people, weather and non-person distractors. Report event metrics, coverage and false alarms over a meaningful number of camera-hours.
- Validate SIYI hardware, RTSP interruption/recovery, gimbal calibration and fresh-frame optical zoom if required. Current evidence uses digital crops.
- Measure sustained target-device throughput, peak CPU/GPU/RAM, temperature, disk growth and simultaneous-event recording. The GTX 1650 result cannot be transferred to a Jetson.
- Choose memory budgets for the required clip duration and operating resolution. Validate encoder output and frame loss under event load.
- Reconcile files/metadata/database after abnormal termination. A permanently stuck native capture call may require process restart; the watchdog cannot safely interrupt arbitrary native code.
- If remote gallery access is required, use authenticated hosting with transport security. The included local server has no authentication.

No camera credentials, network device settings, system Python packages, drivers or deployed services were changed during this improvement pass.

## Full-HD export follow-up

The supplied `video_20261102_121253.mp4` exposed Windows virtual-memory allocation failures in the installed CUDA-enabled runtime. A CPU-only PyTorch 2.7.1 and torchvision 0.22.1 runtime was installed inside `.runtime_cpu/` without replacing base packages. This follows the [official PyTorch CPU wheel installation route](https://pytorch.org/get-started/previous-versions/#v271). The export profile limits CPU, decoder and encoder threads, uses streaming H.264 encoding, and disables separate per-event clips while retaining primary images. The oneDNN primitive cache is capped at 64 entries using its [documented runtime control](https://uxlfoundation.github.io/oneDNN/dev_guide_primitive_cache.html).

Additional regression checks reject premature end-of-file, prevent partial output publication, and prevent slow offline inference from restarting file playback. The final export runs from `validation/export_snapshot_20261102/`, whose source hashes are frozen in `snapshot_manifest.json`; this isolates it from concurrent source changes. Complete-output results are recorded separately after every frame and the audio stream are verified. Earlier incomplete exports are diagnostics only.

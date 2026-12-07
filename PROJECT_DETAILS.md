# Real-Time Multi-Person Face Recognition Attendance System — Complete Project Reference

> **Target Audience:** Developers and AI coding assistants. This document describes the verified architecture, module contracts, data models, database schema, execution flows, configuration, CLI entry points, deployment setup, and engineering invariants of the codebase as implemented.

---

## 1. Project Overview

The **Face Recognition Attendance System** (CSE 471 — Deep Learning for Computer Vision, Semester 5) is a real-time, CPU-optimized biometric attendance application written in **Python 3.12**.

### Core Capabilities
- **Decoupled Real-Time Video Pipeline:** Runs camera I/O, deep-learning inference, and OpenCV display rendering on separate threads so the UI stays responsive (25+ FPS display) even on CPU-only laptops.
- **Flexible Camera Input:** Supports laptop webcams (`cv2.CAP_DSHOW` with default fallback), USB virtual cameras, and smartphone streams via **DroidCam / IP Webcam** (`http://<ip>:4747/video`) with configurable frame rotation (`0°`, `90°`, `180°`, `270°`) for portrait-held phones.
- **Staged Face Verification:** Combines **SCRFD** face detection, **IoU** tracking, a strict **Quality Gate** (size, Laplacian blur, brightness, landmark pose), optional passive **MiniFASNet** liveness checking, **5-point Umeyama** alignment (`112×112`), **ArcFace** 512-D embeddings, cosine similarity + ambiguity margin matching, and **sliding-window temporal voting**.
- **Single-Image & Burst Enrollment:** Captures a `1.5s` burst (or single uploaded photo), validates quality and liveness, guards against duplicate face registration, saves a `64×64` thumbnail plus 5 embeddings (original + `flip`, `bright`, `dark`, `blur` augmentations).
- **Idempotent Attendance & Session Management:** SQLite database in **WAL mode** enforces `UNIQUE(session_id, student_id)` so repeat appearances never double-mark, tracks `present` vs `late` arrivals, routes unrecognized/spoof faces to a human **Review Queue**, and supports live per-student or full-session attendance resets.
- **Multi-Page Streamlit Dashboard:** Provides browser-based management for Live Attendance, Sessions, Students & Enrollment (with DroidCam IP tester), Reports (Plotly charts + CSV export), and Review Queue resolution.

### Design Boundaries (Non-Goals / Current Scope)
- Single local SQLite database (`data/attendance.db`) — no user authentication or multi-tenant server isolation implemented in runtime code (a future multi-tenant FastAPI/WebSocket design exists separately in planning docs).
- `FaceNetEmbedder` is available for offline evaluation (`scripts/evaluate.py`), while default live recognition uses `ArcFaceEmbedder` (`buffalo_s`).
- Absent students are **not** inserted into the `attendance` table at session close; absence is derived dynamically at report time by diffing active `students` against marked rows.

---

## 2. Tech Stack & Runtime Environment

### Software & Libraries (`requirements.txt` & `pyproject.toml`)
| Category | Package / Tool | Version / Spec | Purpose |
|---|---|---|---|
| **Language** | Python | `3.12.4` (`.venv\Scripts\python.exe`) | Runtime (note: system Python may differ; `.venv` is required) |
| **Numerics** | `numpy` | `>=1.26.0,<2.1.0` (`2.0.2` installed) | Vector math, similarity matrix, image buffers |
| **Computer Vision** | `opencv-python-headless` (cloud) / `opencv-python` (local) | `>=4.9.0` | Video capture, image transforms, HUD drawing (`cv2.imshow` locally) |
| **Inference Runtime** | `onnxruntime` | `>=1.17.0` (`CPUExecutionProvider`) | Running SCRFD, ArcFace, and MiniFASNet ONNX models |
| **ONNX Format** | `onnx` | `>=1.16.0,<=1.17.0` (pinned in `requirements.txt` for binary wheels) | Dependency required by InsightFace |
| **Face Analysis** | `insightface` | `>=0.7.3` (`2.1` installed locally) | `FaceAnalysis` wrapper for SCRFD detection + ArcFace recognition |
| **Config & Validation** | `pydantic`, `pyyaml` | `pydantic>=2.6.0`, `pyyaml>=6.0.1` | Strongly-typed loading of `config.yaml` |
| **Web Dashboard & Viz** | `streamlit`, `pandas`, `plotly` | `>=1.32.0`, `>=2.2.0`, `>=5.20.0` | Multi-page management portal, tables, interactive charts, CSV export |
| **Science & Evaluation** | `scikit-learn`, `matplotlib`, `scipy` | `>=1.4.0`, `>=3.8.0`, `>=1.12.0` | ROC/EER computation (`roc_curve`), plots, scientific utilities |
| **PPT Generation** | `python-pptx` (dev utility) | `1.0.2` installed in `.venv` | Used by `scripts/generate_ppt.py` |
| **Optional Baseline** | `torch`, `facenet-pytorch` | Optional (not in base `requirements.txt`) | Needed only if running `embedder: facenet` (`FaceNetEmbedder`) |
| **Quality & Testing** | `pytest`, `ruff` | `>=8.0.0`, `>=0.3.0` | 53 unit/integration tests + linting (`E`, `F`, `W`, `I`, `B`; line-length 100) |
| **Cloud OS Deps** | `packages.txt` | Debian apt packages | `libgl1`, `libglib2.0-0`, `cmake`, `build-essential`, `protobuf-compiler`, `libprotobuf-dev` |

### AI Models (`models/models/buffalo_s/`)
Downloaded via `scripts/download_models.py` (which populates both `~/.insightface/models/buffalo_s/` and `models/models/buffalo_s/`):
- `det_500m.onnx` (~2.5 MB) — SCRFD-500M face detector + 5-point landmarks.
- `w600k_mbf.onnx` (~13.6 MB) — ArcFace MobileFaceNet recognition backbone producing **512-D L2-normalized** embeddings (`model_name = "arcface_mbf"`).
- `1k3d68.onnx`, `2d106det.onnx`, `genderage.onnx` — bundled with `buffalo_s` pack.
- **Optional Anti-Spoofing Model:** `models/minifasnet.onnx` (MiniFASNet ONNX, `128×128` input). If absent, `LivenessChecker` logs a warning and gracefully runs in disabled mode (`is_real=True, score=1.0`).

---

## 3. System Architecture

### Inter-Process & Threading Topology

```text
+-----------------------------------------------------------------------------+
| Process 1: Live Recognition Desktop Runtime (scripts/run_live.py)           |
|                                                                             |
|  [Camera / DroidCam HTTP / Webcam]                                          |
|         │                                                                   |
|         ▼  (DirectShow / OpenCV VideoCapture + optional 90/180/270 rotate)  |
|  [Thread 1: LatestFrameReader] (app/camera/capture.py)                      |
|         │  Size-1 slot (FrameData); MD5 32x18 frozen-frame watchdog;        |
|         │  exponential backoff reconnect                                    |
|         ▼  reader.read()                                                    |
|  [Thread 2: InferenceWorker] (app/pipeline/inference_worker.py)             |
|         │  Every N=3 frames: ScrfdDetector ──► IoUTracker.update()          |
|         │  Other frames:     IoUTracker.predict()                           |
|         │  Per track (throttled every 0.3s):                                |
|         │    QualityGate ─► LivenessChecker ─► align_face (112x112)         |
|         │    ─► ArcFaceEmbedder (512-D) ─► Matcher ─► TrackVoter (5/8)      |
|         │                                                                   |
|         ├──► SharedState.publish(frame_id, TrackViews, status)              |
|         │          │                                                        |
|         │          ▼  shared_state.snapshot()                               |
|  [Main Thread: Display Loop] (scripts/run_live.py + app/ui/overlay.py)      |
|            enhance_if_dark ─► draw_views ─► draw_status_bar                 |
|            ─► winsound.Beep (daemon thread) + 2s draw_attendance_banner     |
|                                                                             |
|  [Thread 3: SessionManager Poller] (app/pipeline/session_manager.py)        |
|            Polls SQLite every 2.0s for active session & marked_set sync     |
+------------------------------------+----------------------------------------+
                                     │
                                     │ Reads / Writes via WAL mode
                                     ▼
                    +--------------------------------+
                    | SQLite DB: data/attendance.db  |
                    | (WAL, busy_timeout=5000ms, FK) |
                    +----------------+---------------+
                                     ▲
                                     │ Reads / Writes / Spawns Subprocesses
+------------------------------------+----------------------------------------+
| Process 2: Streamlit Web Dashboard (dashboard/streamlit_app.py & pages/*)   |
|  - 1_Live_Attendance.py (spawns/stops run_live.py, resets attendance)       |
|  - 2_Sessions.py (create/start/close sessions)                              |
|  - 3_Students_Enroll.py (DroidCam test, spawns enroll.py, photo upload)     |
|  - 4_Reports.py (Plotly charts, CSV download)                               |
|  - 5_Review_Queue.py (assign manual attendance / dismiss snapshots)         |
+-----------------------------------------------------------------------------+
```

### Vision Pipeline Flowchart

```mermaid
flowchart TD
    Cam[Camera / DroidCam Stream] --> Reader[LatestFrameReader Thread]
    Reader --> Inf[InferenceWorker Thread]
    Inf -->|frame_id % 3 == 0| Det[ScrfdDetector]
    Det --> Trk[IoUTracker]
    Inf -->|other frames| TrkPred[IoUTracker.predict]
    Trk --> QG[QualityGate]
    TrkPred --> QG
    QG -->|pass| Live[LivenessChecker MiniFASNet]
    QG -->|fail| StatePoor[TrackView: poor_quality + hint]
    Live --> Align[align_face 5-pt Umeyama 112x112]
    Align --> Emb[ArcFaceEmbedder 512-D L2]
    Emb --> Match[Matcher Cosine + Margin]
    Match --> Vote[TrackVoter 5/8 Window]
    Vote -->|confirmed| SM[SessionManager -> AttendanceRepo.mark]
    Vote -->|unknown / spoof| RQ[ReviewRepo.add + Snapshot]
    SM --> SQL[(SQLite WAL DB)]
    RQ --> SQL
    Inf --> SS[SharedState Lock]
    SS --> Disp[OpenCV Display Loop + Beep + Banner]
    SQL --> UI[Streamlit 5-Page Dashboard]
    SQL --> CSV[CSVExporter / Session Summary]
```

---

## 4. End-to-End System Flows

### 4.1 Camera Capture & Watchdog Flow (`app/camera/capture.py`)
1. `LatestFrameReader.start()` spawns daemon thread `CaptureThread`.
2. `_open_capture()` opens integer indices with `cv2.CAP_DSHOW` first on Windows and falls back to `cv2.VideoCapture(source)` if `CAP_DSHOW` fails; string URLs (e.g., `http://192.168.1.X:4747/video`) use `cv2.VideoCapture(source)` directly. Sets width, height, FPS, and `CAP_PROP_BUFFERSIZE = 1`.
3. Per captured frame:
   - Applies configured rotation (`rotate_deg` in `90/-270`, `180/-180`, `270/-90`).
   - Downsamples frame to `(32, 18)` and computes an MD5 digest (`usedforsecurity=False`). If identical to `prev_hash` for longer than `watchdog_timeout_s` (default `3.0s`), assumes frozen stream and breaks to reconnect.
   - Overwrites the single-slot `self._frame_data = FrameData(image, timestamp, frame_id)` under `self._lock`.
4. On failure/disconnect, waits `backoff` seconds (exponentially increasing by `1.5×`, capped at `10.0s`) and increments `reconnect_count`.

### 4.2 Student Enrollment Flow (`app/pipeline/enrollment.py`, `scripts/enroll.py`)
Two entry paths converge into `EnrollmentService._do_enroll()`:
- **Path A — Live Burst Capture (`process_frame()` → `enroll_best()`):**
  1. Requires `len(detections) == 1`; otherwise resets burst and returns hint `"Show exactly one face"`.
  2. Runs `QualityGate` using stricter **enroll thresholds** (`min_face_px=150`, `max_yaw_deg=15.0`, `max_pitch_deg=15.0`, `min_blur_var=80.0`, `brightness_range=[70, 190]`). Resets if quality fails.
  3. Collects frames over `burst_seconds` (`1.5s`), retaining whichever frame achieved the highest `QualityReport.score`. Once elapsed, transitions `state = "ready"`.
- **Path B — Single Image Upload (`enroll_from_image()`):**
  1. Validates exactly 1 face and passing enroll `QualityGate`.
- **Core Registration (`_do_enroll()`):**
  1. Runs `LivenessChecker.check()`; aborts if spoof detected.
  2. Warps 5 landmarks via `align_face()` to `112×112` BGR and extracts normalized `512-D` vector via `embedder.embed()`.
  3. **Duplicate Guard:** Queries `Matcher.match(embedding)`; if matched student score ≥ `duplicate_enroll_threshold` (`0.6`), rejects with `"Already enrolled as '<name>'"`.
  4. Saves a `64×64` thumbnail to `data/thumbnails/<roll_no>.jpg` and inserts row into `students` (recording UTC `consent_at`).
  5. Inserts `"original"` embedding into `embeddings`, generates augmented images via `augment_face(aligned, ["flip", "bright", "dark", "blur"])`, embeds each, and inserts 4 more rows (`5` embeddings total per student).
  6. Calls `matcher.reload_from_db()` so the in-memory gallery updates immediately.

### 4.3 Live Recognition & Attendance Flow (`app/pipeline/inference_worker.py`, `scripts/run_live.py`)
1. `run_live.py` initializes DB, builds `ScrfdDetector`, `ArcFaceEmbedder`, loads gallery into `Matcher`, starts `SessionManager`, `LatestFrameReader`, and `InferenceWorker`.
2. In `InferenceWorker.run()`:
   - Polls `reader.read()`; skips if no new `frame_id`.
   - Runs full `detector.detect(frame)` + `tracker.update(dets, frame_id)` every `detect_every_n_frames` (`3`) frames; runs `tracker.predict(frame_id)` on intermediate frames.
   - Cleans up `TrackVoter` instances for expired `track_id`s.
   - For each active track:
     - Checks `voter.decision()`.
     - If `"confirmed"`: looks up `name` and `roll_no`. If an active session exists and `session_manager.already_marked()` is False, writes attendance via `att_repo.mark(session_id, student_id, status, confidence=best_score)` where `status` is `"late"` if `(now - start_time) > late_after_min` else `"present"`.
     - If `"unknown"` or `"spoof"`: saves bounding crop to `data/review_snapshots/<reason>_<tid>_<ts>.jpg` and inserts row into `review_queue`.
     - Otherwise (still pending): enforces per-track `evaluate_interval_s` (`0.3s`), checks recognize `QualityGate` (`min_face_px=80`, `yaw<=30°`, `pitch<=25°`, `blur>=40.0`, `brightness=[50,210]`), runs `LivenessChecker`, `align_face`, `embedder.embed`, `matcher.match`, and feeds `(match, live.is_real)` to `voter.add()`.
   - Publishes `TrackView` list and camera/session status to `SharedState`.
3. In `run_live.py` display loop:
   - Fetches `(frame_id, views, status)` via `shared_state.snapshot()`.
   - Triggers a non-blocking `winsound.Beep(1200, 800)` thread and a **2-second** `draw_attendance_banner()` overlay whenever a confirmed `student_id` has not yet triggered celebration in the current mark state (automatically re-armed if reset via `not v.already_marked`).
   - Runs `enhance_if_dark()` (CLAHE + gamma `1.3` when mean gray < `70.0`), `draw_views()`, `draw_status_bar()`, and displays FPS.

### 4.4 Attendance Reset & Sync Flow
- From `dashboard/pages/1_Live_Attendance.py`, operators can reset a single student (`AttendanceRepo.delete_student_from_session`) or wipe the active session (`AttendanceRepo.clear_session_attendance`).
- Streamlit uses `importlib.reload(app.storage.repositories)` before calling reset methods to bypass Streamlit module caching.
- `SessionManager._poll_loop()` polls SQLite every `2.0s` and refreshes `self._marked_set` from DB even when the active session ID has not changed, ensuring `InferenceWorker` and `run_live.py` recognize the reset within 2 seconds and allow re-marking + beep/banner playback.

---

## 5. Complete Directory & File Reference

```text
attendance face recognitio system/
├── config.yaml                          # Central YAML configuration
├── pyproject.toml                       # Ruff & Pytest settings
├── requirements.txt                     # Python dependencies (headless OpenCV, pinned ONNX)
├── packages.txt                         # Linux apt system libs for Streamlit Cloud
├── README.md                            # User setup & usage guide
├── PROJECT_DETAILS.md                   # This technical reference
├── Face_Recognition_Attendance_Presentation.pptx  # 8-slide project deck
│
├── app/                                 # Core application package
│   ├── config.py                        # Pydantic config models & load_config()
│   ├── logging_setup.py                 # RotatingFileHandler (5MB x3) + stdout logger
│   ├── types.py                         # Dataclasses: FrameData, Detection, QualityReport, etc.
│   ├── camera/
│   │   ├── capture.py                   # LatestFrameReader (thread, rotate, MD5 watchdog)
│   │   └── health.py                    # CameraHealth (rolling FPS, online/frozen state)
│   ├── vision/
│   │   ├── detector.py                  # Detector Protocol, ScrfdDetector, YuNetDetector, MediaPipeDetector, build_detector
│   │   ├── tracker.py                   # Track dataclass, IoUTracker (greedy IoU + age-out)
│   │   ├── quality.py                   # QualityGate, _estimate_pose (yaw/pitch from 5 landmarks)
│   │   ├── liveness.py                  # LivenessChecker (MiniFASNet ONNX + graceful disable)
│   │   ├── align.py                     # ARCFACE_TEMPLATE, align_face(), _umeyama()
│   │   └── enhance.py                   # apply_clahe(), gamma_correct(), enhance_if_dark()
│   ├── recognition/
│   │   ├── embedder.py                  # Embedder Protocol, ArcFaceEmbedder, FaceNetEmbedder, build_embedder
│   │   ├── matcher.py                   # Matcher (cosine similarity, margin filter, reload_from_db)
│   │   ├── voting.py                    # TrackVoter (deque sliding window: confirmed/unknown/spoof/pending)
│   │   └── augment.py                   # augment_face() (flip, bright x1.3, dark x0.7, Gaussian blur)
│   ├── pipeline/
│   │   ├── shared_state.py              # SharedState (Lock-guarded publish/snapshot)
│   │   ├── session_manager.py           # SessionManager (2s DB polling thread, late logic, marked_set)
│   │   ├── inference_worker.py          # InferenceWorker (end-to-end thread orchestrator)
│   │   └── enrollment.py                # EnrollmentService (burst state machine & duplicate guard)
│   ├── storage/
│   │   ├── schema.sql                   # 5-table SQLite schema (WAL + FK ON)
│   │   ├── db.py                        # get_connection(), init_db()
│   │   └── repositories.py              # StudentRepo, EmbeddingRepo, SessionRepo, AttendanceRepo, ReviewRepo
│   ├── ui/
│   │   └── overlay.py                   # draw_views(), draw_attendance_banner(), draw_status_bar(), draw_enroll_guide()
│   └── reports/
│       └── exporters.py                 # export_session_csv(), compute_attendance_percentage(), session_summary_table()
│
├── dashboard/                           # Multi-page Streamlit web interface
│   ├── streamlit_app.py                 # Entry point & navigation overview
│   └── pages/
│       ├── 1_Live_Attendance.py         # Active session table, start/stop run_live.py, reset controls
│       ├── 2_Sessions.py                # Create, start, and close attendance sessions
│       ├── 3_Students_Enroll.py         # DroidCam IP/index tester, rotation UI, launch enroll.py, photo enroll, delete
│       ├── 4_Reports.py                 # Session selector, summary table, Plotly bar chart, CSV download
│       └── 5_Review_Queue.py            # View unknown/spoof snapshots, top candidates, assign/dismiss
│
├── scripts/                             # CLI utilities & evaluation tools
│   ├── download_models.py               # Downloads buffalo_s/buffalo_l ZIP (2-step GitHub redirect bypass)
│   ├── init_db.py                       # Initializes SQLite DB from schema.sql
│   ├── list_cameras.py                  # Probes camera indices 0-5 via CAP_DSHOW
│   ├── enroll.py                        # CLI / OpenCV window student enrollment (--from-image or live)
│   ├── run_live.py                      # Main 3-thread live recognition launcher
│   ├── preflight.py                     # Pre-demo diagnostic checks (PASS/WARN/FAIL)
│   ├── benchmark.py                     # NumPy matching & InsightFace latency benchmark
│   ├── dev_still_test.py                # Still-image folder-vs-folder cosine similarity matrix tool
│   ├── evaluate.py                      # ROC curve, EER, TAR@FAR evaluation + PNG/JSON output
│   ├── calibrate_threshold.py           # Recommends balanced/strict thresholds from eval JSON
│   ├── seed_demo_data.py                # Seeds 3 synthetic students + 1 closed demo session
│   └── generate_ppt.py                  # Generates Face_Recognition_Attendance_Presentation.pptx + chart
│
├── tests/                               # 53 automated pytest test cases
│   ├── conftest.py                      # Sample config & synthetic frame fixtures
│   ├── test_align.py                    # 4 tests: shape, dtype, custom size, larger frame
│   ├── test_capture.py                  # 4 tests: pre-start None, buffer=1 newest, fail None, thread stop
│   ├── test_config.py                   # 3 tests: valid YAML load, invalid raise, missing raise
│   ├── test_matcher.py                  # 5 tests: exact match, orthogonal unknown, multi-embedding max, empty, margin
│   ├── test_quality.py                  # 5 tests: tiny face, black image, blur, passing face, hint text
│   ├── test_repositories.py             # 15 tests: Student/Embedding/Session/Attendance/Review CRUD & idempotency
│   ├── test_session_logic.py            # 8 tests: present/late boundary, no session, in-memory cache, no double write
│   ├── test_tracker.py                  # 4 tests: track persistence, expiry, distinct tracks, moving box
│   └── test_voting.py                   # 5 tests: 5/8 confirmed, 8/8 unknown, spoof majority, pending, reset
│
├── docs/
│   ├── architecture.md                  # Mermaid diagram & component writeup
│   └── known_limitations.md             # Detailed academic limitations & DPDP privacy report
│
├── data/                                # Gitignored runtime storage (attendance.db, thumbnails, review_snapshots, eval)
├── models/                              # Gitignored ONNX weights (models/models/buffalo_s/*.onnx)
└── reports/                             # Evaluation PNG/JSON outputs and test coverage chart
```

---

## 6. Data Types & Configuration Reference

### Core Dataclasses (`app/types.py`)
- `FrameData(image: np.ndarray, timestamp: float, frame_id: int)`
- `Detection(box: tuple[float, float, float, float], score: float, landmarks: np.ndarray)` — `landmarks` shape `(5, 2)` float32: `[left_eye, right_eye, nose, left_mouth, right_mouth]`
- `QualityReport(passed: bool, score: float, reasons: list[str], hint: str | None = None)`
- `LivenessResult(is_real: bool, score: float)`
- `MatchResult(student_id: int | None, score: float, second_score: float, margin: float, candidates: list[tuple[int, float]] = [])`
- `TrackView(track_id: int, box: tuple[float, float, float, float], state: str, student_id: int | None = None, name: str | None = None, roll_no: str | None = None, score: float | None = None, hint: str | None = None, already_marked: bool = False)`
  - Valid `state` values: `"verifying"`, `"confirmed"`, `"unknown"`, `"spoof"`, `"poor_quality"`.
- `EnrollmentProgress(state: str, progress: float, hint: str | None = None, quality_score: float = 0.0)`
  - States emitted by `EnrollmentService`: `"waiting"`, `"capturing"`, `"ready"`.
- `EnrollmentResult(success: bool, student_id: int | None = None, message: str = "")`

### Configuration Schema (`config.yaml` & `app/config.py`)
Validated at startup by `AppConfig.model_validate()`:
- `camera`: `source: 0`, `width: 1280`, `height: 720`, `fps: 30`, `rotate_deg: 0` (Pydantic default), `reconnect_backoff_s: 1.0`, `watchdog_timeout_s: 3.0`
- `detector`: `type: "scrfd"` (`scrfd | yunet | mediapipe`), `model_pack: "buffalo_s"`, `det_size: 640`, `score_threshold: 0.5`, `detect_every_n_frames: 3`
- `tracker`: `iou_threshold: 0.3`, `max_age_frames: 15`
- `quality.enroll`: `min_face_px: 150`, `max_yaw_deg: 15.0`, `max_pitch_deg: 15.0`, `min_blur_var: 80.0`, `brightness_range: [70, 190]`
- `quality.recognize`: `min_face_px: 80`, `max_yaw_deg: 30.0`, `max_pitch_deg: 25.0`, `min_blur_var: 40.0`, `brightness_range: [50, 210]`
- `liveness`: `enabled: true`, `model_path: "models/minifasnet.onnx"`, `real_threshold: 0.7`
- `recognition`: `embedder: "arcface"` (`arcface | facenet`), `threshold: 0.45`, `margin: 0.05`, `duplicate_enroll_threshold: 0.6`, `evaluate_interval_s: 0.3`, `vote_window: 8`, `confirm_votes: 5`, `unknown_votes: 6`
- `enrollment`: `burst_seconds: 1.5`, `augmentations: ["flip", "bright", "dark", "blur"]`
- `attendance`: `default_late_after_min: 10`
- `paths`: `db: "data/attendance.db"`, `thumbnails: "data/thumbnails"`, `review_snapshots: "data/review_snapshots"`, `models: "models"`
- `display`: `window_name: "Attendance"`, `show_fps: true`, `mirror_preview: false`

---

## 7. Database Schema & Storage Contract (`app/storage/`)

Configured with `PRAGMA journal_mode = WAL`, `PRAGMA foreign_keys = ON`, and `PRAGMA busy_timeout = 5000` in `get_connection()`:

| Table | Key Columns & Constraints | Notes |
|---|---|---|
| `students` | `id` PK, `roll_no` TEXT UNIQUE, `name` TEXT, `thumbnail_path` TEXT, `active` INT DEFAULT 1, `consent_at` TEXT, `created_at` TEXT | Soft-deactivate supported (`deactivate`), hard delete cascades everywhere |
| `embeddings` | `id` PK, `student_id` FK (`ON DELETE CASCADE`), `model_name` TEXT, `kind` TEXT, `vector` BLOB, `created_at` TEXT | Indexed on `model_name` (`idx_emb_model`). `vector` = `float32.tobytes()` (2048 bytes for 512-D) |
| `sessions` | `id` PK, `name` TEXT, `start_time` TEXT, `late_after_min` INT DEFAULT 10, `end_time` TEXT, `status` TEXT DEFAULT `'scheduled'` | Status transitions: `'scheduled'` → `'active'` → `'closed'` |
| `attendance` | `id` PK, `session_id` FK CASCADE, `student_id` FK CASCADE, `marked_at` TEXT, `status` TEXT, `confidence` REAL, `source` TEXT DEFAULT `'auto'`, `note` TEXT, **`UNIQUE(session_id, student_id)`** | Duplicate insert raises `sqlite3.IntegrityError` caught by `AttendanceRepo.mark()` returning `False` |
| `review_queue` | `id` PK, `session_id` FK CASCADE, `snapshot_path` TEXT, `reason` TEXT, `top_candidates` TEXT (JSON), `created_at` TEXT, `resolved` INT DEFAULT 0, `resolution` TEXT | Holds unknown/spoof detections for manual review |

---

## 8. CLI Scripts & Verification Commands

All commands must run from the project root using the Python 3.12 virtual environment (`.venv\Scripts\python.exe`):

| Command | Purpose |
|---|---|
| `.venv\Scripts\python.exe scripts/preflight.py` | Pre-demo check (config, schema init, `buffalo_s` load, writable dirs, Python ≥ 3.11) |
| `.venv\Scripts\python.exe scripts/download_models.py` | Downloads `buffalo_s.zip` via 2-step GitHub redirect workaround & verifies offline loading |
| `.venv\Scripts\python.exe scripts/init_db.py` | Creates `data/attendance.db` tables from `schema.sql` |
| `.venv\Scripts\python.exe scripts/seed_demo_data.py` | Inserts 3 synthetic students and 1 closed demo session for offline dashboard testing |
| `.venv\Scripts\python.exe scripts/list_cameras.py` | Probes camera indices `0–5` with `CAP_DSHOW` |
| `.venv\Scripts\python.exe scripts/enroll.py --name "Name" --roll-no "ID" [--source SRC] [--rotate 90] [--from-image PATH]` | Live burst or single-photo enrollment |
| `.venv\Scripts\python.exe scripts/run_live.py [--config config.yaml] [--source SRC] [--rotate 90]` | Launches 3-thread live face recognition window |
| `.venv\Scripts\streamlit.exe run dashboard/streamlit_app.py` | Launches 5-page management dashboard on `http://localhost:8501` |
| `.venv\Scripts\python.exe scripts/evaluate.py --model arcface` | Computes ROC, EER, TAR@FAR (`0.10`, `0.01`) on `data/eval/` and outputs JSON + PNG |
| `.venv\Scripts\python.exe scripts/calibrate_threshold.py` | Reads `reports/eval_results_*.json` and recommends EER & `FAR=0.01` thresholds |
| `.venv\Scripts\python.exe scripts/benchmark.py` | Benchmarks NumPy cosine scan (500×512) and full InsightFace CPU latency |
| `.venv\Scripts\python.exe scripts/dev_still_test.py <folder_a> <folder_b>` | Prints pairwise cosine similarity matrix between two image folders |
| `.venv\Scripts\python.exe scripts/generate_ppt.py` | Generates `Face_Recognition_Attendance_Presentation.pptx` & `reports/test_coverage_chart.png` |
| `.venv\Scripts\pytest.exe tests/ -v` | Runs all 53 automated unit/integration tests |
| `.venv\Scripts\ruff.exe check . --exclude .venv` | Runs Ruff static linter across the codebase |

---

## 9. Deployment Modes & Important Engineering Invariants

### Local vs Cloud Hosting
- **Local Mode (`localhost:8501`):** Full capability — Streamlit spawns `scripts/enroll.py` and `scripts/run_live.py` as subprocesses, accesses local webcam or local Wi-Fi DroidCam IP streams (`http://<phone-ip>:4747/video`), opens OpenCV HUD windows, and plays `winsound.Beep`.
- **Streamlit Community Cloud (`dashboard/streamlit_app.py`):** Works for Sessions, Reports, CSV export, Review Queue, Student Directory, and Photo File Upload enrollment using `opencv-python-headless` + `packages.txt`. Local `cv2.imshow` windows and private hotspot DroidCam IPs (`10.x` / `192.168.x`) cannot be reached from remote cloud servers. Python version on Streamlit Cloud should be `3.11` or `3.12` so `onnx` uses prebuilt Linux wheels rather than compiling from source.

### Critical Invariants for Future Edits & AI Tools
1. **InsightFace Model Root & Modules (`detector.py`, `embedder.py`, `preflight.py`):**
   - `FaceAnalysis(name=model_pack, root="models", ...)` expects ONNX files inside `models/models/<model_pack>/`.
   - InsightFace v2.1 asserts `"detection" in self.models` inside `FaceAnalysis.__init__`. Therefore, even when instantiating `ArcFaceEmbedder` alone, `allowed_modules` **must** include `"detection"` alongside `"recognition"` (`allowed_modules=["detection", "recognition"]`), and `prepare()` takes `det_thresh=...` (not `score_threshold`).
2. **Model Embedding Isolation (`model_name`):**
   - Always pass `embedder.name` (`"arcface_mbf"` or `"facenet_vggface2"`) when calling `EmbeddingRepo.add()`, `get_all_embeddings()`, and `Matcher.reload_from_db()`. Never compare vectors produced by different models. Note: `scripts/seed_demo_data.py` writes synthetic vectors under `"arcface"`, whereas `ArcFaceEmbedder` uses `"arcface_mbf"`.
3. **Graceful Liveness Fallback (`app/vision/liveness.py`):**
   - When `models/minifasnet.onnx` is missing, `LivenessChecker` sets `self._enabled = False` and returns `LivenessResult(is_real=True, score=1.0)`. Any edits must preserve this non-crashing behavior.
4. **Thread Safety & Non-Blocking Display:**
   - Never run detection/embedding on the OpenCV `cv2.imshow` thread, and never queue old frames (`LatestFrameReader` uses size-1 replacement; `SharedState` copies under a `threading.Lock`).
5. **Repo Git Hygiene (`.gitignore`):**
   - Ignores `.venv/`, `data/`, `models/`, `*.onnx`, `reports/*.csv`, `reports/*.png`, `*.exe`, `.agent/`, `docs/0*`, `.vscode/` so biometric data, model binaries, installers, and internal planning notes are never pushed to GitHub.

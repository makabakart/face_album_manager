# Command line

Every command is available as `python -m app.tools.<tool>`; the Windows `.bat`
wrappers only set the interpreter and encoding. Run them from the repository
root.

```text
face_model.bat  <command>   → app.tools.face_model
train_faces.bat <folder>    → app.tools.labeled_train
status.bat / stop.bat       → app.tools.project_control status|stop
```

## `app.tools.face_model`

Face index, evaluation, calibration and review tooling.

### Index lifecycle

```bash
# Export confirmed faces into a reusable prototype index version
face_model.bat export

# Export from a specific labeled training run instead of the live database
face_model.bat export --source-mode training-run --source-run-id RUN_ID

# List / inspect / restore versions
face_model.bat versions --limit 10
face_model.bat version-detail --version VERSION
face_model.bat restore-version --version VERSION --dry-run
face_model.bat restore-version --version VERSION

# Operation log and inferred timeline
face_model.bat events --limit 20
face_model.bat timeline --limit 20
```

### Classification

```bash
# Classify a folder with the current index
face_model.bat classify --input D:\incoming --output exports\classified

# Modes: face-crops (default) | copy | manifest
face_model.bat classify --input D:\incoming --mode manifest --max-files 20
face_model.bat classify --input D:\incoming --threshold 0.55

# Is blind auto-classification safe right now?
face_model.bat classification-gate
```

### Evaluation

```bash
# Deterministic holdout from labeled person folders
face_model.bat holdout --input D:\labeled --max-files 100 --per-person 2

# Evaluate against folders or a holdout manifest
face_model.bat evaluate --input D:\labeled --max-files 100
face_model.bat evaluate --holdout-manifest exports\holdout_YYYYMMDD-HHMMSS.json

# Threshold / margin sweep
face_model.bat calibrate --input D:\labeled --max-files 100
face_model.bat apply-calibration --report exports\calibration_YYYYMMDD-HHMMSS.json --dry-run

# Compare two reports
face_model.bat compare-evaluations --baseline exports\evaluation_old.json --candidate exports\evaluation_new.json
```

`--max-files` samples balanced across labels, not the first N files; the report
records the sampling method and selected labels.

### Lightweight classifier

```bash
face_model.bat train-classifier --classifier-type logistic-regression --samples-per-person 128
face_model.bat classifier-versions --limit 10
face_model.bat classifier-version-detail --version CLASSIFIER_VERSION
face_model.bat restore-classifier-version --version CLASSIFIER_VERSION --dry-run
```

Classifier types: `logistic-regression`, `linear-svm`, `knn`, `sgd-logistic`.
A classifier is bound to a face-index version; restoring an index does not
silently restore a classifier.

### Readiness and review workflow

```bash
face_model.bat readiness           # private-model gate + repair plan
face_model.bat quality-plan        # next safe actions
face_model.bat repair-queue        # ordered steps
face_model.bat repair-queue-preview
face_model.bat review-todo         # human checklist
face_model.bat review-progress
```

### Confusion review

```bash
# Export an HTML/JSON review pack for risky person pairs
face_model.bat confusion-report

# Focused pack for the next review target (+ optional prefill)
face_model.bat next-review-pack
face_model.bat next-review-kit --prefill suggestions

# Editable decision template, then apply after human review
face_model.bat confusion-decisions-template --pack exports\confusion_review_YYYYMMDD-HHMMSS.json
face_model.bat apply-confusion-decisions --input exports\confusion_decisions_YYYYMMDD-HHMMSS.json --dry-run
face_model.bat apply-confusion-decisions --input exports\confusion_decisions_YYYYMMDD-HHMMSS.json --confirm-reviewed
face_model.bat validate-confusion-reviews
```

Exports are timestamped and land in `exports/`. Applying decisions always runs
a dry-run validation first and refuses when the pack was generated from a stale
database state.

## `app.tools.labeled_train`

Train from a folder tree where each subfolder name is a person label:

```text
D:\labeled\
├── Alice\
│   ├── 001.jpg
│   └── 002.jpg
└── Bob\
    └── 001.jpg
```

```bash
# Dry run: verify paths, labels and sample counts without writing state
train_faces.bat "D:\labeled" --preflight

# Real run
train_faces.bat "D:\labeled"

# Smoke run on 30 files, custom clustering for dominant-face selection
train_faces.bat "D:\labeled" --max-files 30 --eps 0.42 --min-samples 2 --min-quality 0.25

# Exclude a holdout so evaluation stays honest
train_faces.bat "D:\labeled" --exclude-holdout-manifest exports\holdout_YYYYMMDD-HHMMSS.json

# Progress and control
train_faces.bat --status
train_faces.bat --status --run-id RUN_ID
train_faces.bat --pause-run RUN_ID
train_faces.bat --cancel-run RUN_ID
train_faces.bat "D:\labeled" --resume-run RUN_ID
```

| Flag | Default | Meaning |
| --- | --- | --- |
| `--max-files` | all | Limit files for smoke tests |
| `--eps` | `0.42` | Cosine DBSCAN epsilon for dominant-face selection |
| `--min-samples` | `2` | Minimum detections for a dominant face |
| `--min-quality` | `0.25` | Detector score floor |
| `--frame-interval` | config | Video frame sampling override |
| `--progress-interval` | `5.0` | Seconds between progress lines |
| `--no-export-index` | off | Skip `data/face_model` export after training |
| `--no-apply-labels` | off | Record samples without changing face assignments |
| `--no-resume` | off | Always create a new run |
| `--exclude-holdout-manifest` | — | Skip holdout files |

Training writes `training_run`, `training_sample` and `training_event` rows and
a log under `logs/`. A pause/cancel request creates a database backup first.

## `app.tools.project_control`

```bash
status.bat            # human-readable status from data/server.json + health probe
status.bat --json
stop.bat              # stop the verified service (taskkill on Windows)
stop.bat --timeout 20 --no-force
```

It refuses to stop the process that is running the command, and only stops a
listener whose `/api/health` identifies as FaceAlbumManager.

## `app.tools.startup_doctor`

Read-only preflight: binds each candidate port, inspects existing listeners and
validates an already running instance. It never starts a server, scans media or
writes the database.

```bash
python -m app.tools.startup_doctor --host 127.0.0.1 --start-port 8765 --stop-port 8799 --limit 12
python -m app.tools.startup_doctor --json
```

## Exit codes

| Code | Meaning |
| --- | --- |
| 0 | Success |
| 1 | Validation or runtime failure (details on stderr/log) |
| 2 | Invalid CLI arguments (argparse) |

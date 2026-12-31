"""Paths, constants, task matrix and frozen identities for Study-1 G batch."""
from __future__ import annotations
import hashlib, json, os
from pathlib import Path
from src.r2_baseline import paths as r1paths
from src.r2_round5 import paths as r5paths

MODEL_ROOT = r1paths.MODEL_ROOT
S1_ROOT = MODEL_ROOT.parent
PROCESSED = r1paths.PROCESSED
T3 = PROCESSED / "T3"
ROUND5_CONFIG = MODEL_ROOT / "configs/r2_round5/round5.yaml"
ROUND5_ARCHIVE = MODEL_ROOT / "remote_artifacts/r2_round5_full_20261223/results_full.tar.gz"
P_ARCHIVE = MODEL_ROOT / "remote_artifacts/ours_study1_p_full_20261231/results_full.tar.gz"
ROUND5_ARCHIVE_SHA256 = "d821fa90cc96aae064e69123b714e8162717eefac86687ad8fbe3a1c9e34174a"
P_ARCHIVE_SHA256 = "33c0ef2639bfc20e5c260762ddc3364afaa97bfde6efaafbed895c014a11b779"
G0_TASK_ID = "r5_search_graphgps_C4_s20261117"
G0_CONFIG_SHA256 = "bf67acace2658ee632ce2946528aab3b8e2a748f4ef1d863d9ce49ae4bff9c0f"
G0_BEST_SHA256 = "e3441bbc6f1dd951323bd69b7222fdd3c0920d81da11754760e21a96e35fc3f5"
G0_BEST_EPOCH = 47
G0_EVAL_SELECTION = 0.009900786282822161
G0_N_PARAMS = 1373466
G0_SLICE_SELECTION = {
    "val_design": 0.009775233865210113,
    "val_load": 0.01004768807745535,
    "val_joint": 0.009879436905801023,
}
G0_P0_RECORD = {
    "train": 0.010958225069320633,
    "val_design": 0.00977523435444443,
    "val_load": 0.010047690056267367,
    "val_joint": 0.009879439117066874,
    "inc_disp": 0.0014946956513853715,
    "inc_force": 0.002644882781541594,
    "inc_equal": 0.002069789216463483,
}
P_RUN_ID = "study1p_graphgps_s20261117"
P_RUN_TASK_ID = "r5_search_graphgps_C4_s20261117"

G0 = "G0"
TRAIN_VARIANTS = ("G1", "G2", "G3")
ALL_VARIANTS = ("G0",) + TRAIN_VARIANTS
VARIANT_META = {
    "G0": {"variant": "unchanged", "source": "round5_graphgps_C4",
           "action": "reuse_frozen", "description": "Original frozen GraphGPS C4 reference"},
    "G1": {"variant": "no_rwse_projection", "source": "round5_graphgps_C4",
           "action": "train_from_scratch", "description": "Remove all RWSE additive contribution (including bias)"},
    "G2": {"variant": "zero_geometric_edge_inputs", "source": "round5_graphgps_C4",
           "action": "train_from_scratch", "description": "Zero the four geometry edge inputs before every GINEConv; keep edge_dim=4 mapping and bias"},
    "G3": {"variant": "local_branch_only", "source": "round5_graphgps_C4",
           "action": "train_from_scratch", "description": "Remove the entire Performer global branch including its dropout, residual and norm2"},
}
INITIAL_SEED = 20261117
RESERVED_SEEDS = (20261118, 20261119)
BATCH_ID = "ours_study1_g_batch_20261231"
TASK_PREFIX = "study1g_"
SEARCH_PREFIX = "study1g_"
TASK_IDS = {v: f"study1g_{v}_s{INITIAL_SEED}" for v in TRAIN_VARIANTS}
ALLOWED_PHYSICAL_GPUS = tuple(range(8))
TRAIN_ROLES = ("train",)
VAL_ROLES = ("val_design", "val_load", "val_joint")
ALL_ROLES = ("train",) + VAL_ROLES
ROLE_COUNTS = {"train": 4655, "val_design": 475, "val_load": 637, "val_joint": 65}
VAL_COUNTS = {"val_design": 475, "val_load": 637, "val_joint": 65}
TRAIN_DESIGNS = 49
TRAIN_FIELDS = 95
VAL_DESIGN_DESIGNS = 5
VAL_LOAD_FIELDS = 13
N_MESH = 4770
N_BEAM = 3477
N_PLATE = 1792
N_ENTITIES = 10039
N_EDGES = 32294
N_GRAPHS_PER_INSTANCE = 5832
DISP_COMPONENTS = ("dx", "dy", "dz", "rx", "ry", "rz")
DISP_UNITS = ("m", "m", "m", "rad", "rad", "rad")
FORCE_COMPONENTS = ("I_Fx", "I_Fy", "I_Fz", "I_Mx", "I_My", "I_Mz",
                    "J_Fx", "J_Fy", "J_Fz", "J_Mx", "J_My", "J_Mz")
FORCE_UNITS = ("N", "N", "N", "N*m", "N*m", "N*m",
               "N", "N", "N", "N*m", "N*m", "N*m")
COMPONENTS18 = DISP_COMPONENTS + FORCE_COMPONENTS
UNITS18 = DISP_UNITS + FORCE_UNITS
RY_INDEX = 4
RZ_INDEX = 5
EXPECTED_DATA = {
    "dataset_manifest_sha256": "19cf7dbd394fa34034d960427ab4bf93d97b5e26db08432dae52795424096e65",
    "t3_stats_sha256": "91d7ec9e2ba86b58e102999550cc51f36c77a9666786b46e3396bc8a442121df",
    "loader_sha256": "44b23bbf83f524ab1f48fcf3911263f37cffe3f0ba64b5b1cfc95d3ac9e5628b",
    "data_spec_sha256": "07e05f3845b45af16294b2b9a3a6c73eadafaa214e418989353be6223aa4bcad",
    "t3_manifest_sha256": "432ac5f8c444ac5ba96e90fc4f189d2700996201073c57109eff7fa8bf39bdb6",
    "processed_receipt_sha256": "e6c348aa71df420dded95afb2a92aaea915a6d6228bc6cb43fcc2a46d7788080",
}
T3_CSV_SHA256 = "81897e20d17ccd0a6ed16e5bb6b9c896571f7780b58eb8cc8e41a64eb8b5799c"
T3_CSV_BYTES = 4403
SUBSET_MANIFEST = MODEL_ROOT / "remote_jobs/r2_baseline/sync_manifest.json"
SUBSET_MANIFEST_SHA256 = "95f2407f60c0022492f0d387f7877964a8a8c0f7eb5393964844c48697ddd6c7"
SUBSET_COUNT = 123
TOTAL_DATA_FILES = 124
# Frozen G0 canonical P0 increment array digest derived from the verified P member.
G0_ARRAYS_SHA256 = "73c307a745040a210d1827f54c2be283c082d4b3c0be0c991e5a0e5c1c8f42e0"
# Frozen portable data identity digests (content-only; no host/absolute paths).
PORTABLE_DATA_IDENTITY_SHA256 = "340ecf053c637ba4267b4d346969f13824acf5204d31741fe473289ca7aac52e"
G_DATA_IDENTITY_SHA256 = "ae983c1aa1ae6d7faf374ce71c27dcfece8719c9f8c2f8dc12451128a116fa08"
# Frozen sorted/order-sensitive sample list identities for all development roles.
ROLE_SAMPLE_LIST_SHA256 = {
    "train": "1af0b8d0483929512f75278d5e279205bf05c137e8b968592d1909f5f2c57594",
    "val_design": "c787ab5167a8470c3217725e502b8f4b5e08bcdf50a68580416957060378c0fd",
    "val_load": "4a35f959356e524ecd653d4ac106edc3b52fb8855408a77c35779057ccd32a51",
    "val_joint": "5d7561f8c2e71f6037a97dfc1e8d0dd4c5b72aa593c9bb7215f25ceab63e0e83",
}
ROLE_SAMPLE_ORDER_SHA256 = {
    "train": "6f2cfc0f6700d11521683a49d1c16ac75fae82804c7a6e046713caf6620375de",
    "val_design": "f3a6b938a5b26228a1d89e3b90961f1a4b29195088d7037c1b2e2dc5ed97fe60",
    "val_load": "dbce3a3fb187923a74ebf8cc7408f4d6bfae567729a927261cbdd9df71749149",
    "val_joint": "882e4b7eebb1dadecc052d715a3c421716fbce0fd9cb23d14e408328965a8d01",
}
# Frozen first two train sample IDs in verified train dataset order (preflight probe pair).
TRAIN_PROBE_SAMPLE_IDS = ("T3-D00|LF01", "T3-D00|LF02")
# Verified trainable parameter tensor counts for G1/G2/G3 preflight probes.
TRAIN_PROBE_TRAINABLE_TENSORS = {"G1": 203, "G2": 205, "G3": 149}
GEOMETRY_SHA256 = "74acd92d3318a03319e1098b10a70cb23adc5816509db727f52e7745fdafe229"
G_OUT = MODEL_ROOT / "outputs/ours_study1_g"
TASK_DIR = MODEL_ROOT / "remote_jobs/ours_r1_g/tasks"
BATCH_PATH = MODEL_ROOT / "remote_jobs/ours_r1_g/batch_g.json"
SYNC_MANIFEST = MODEL_ROOT / "remote_jobs/ours_r1_g/sync_manifest.json"
G_CONFIG_YAML = MODEL_ROOT / "configs/ours_r1_g/variants.yaml"
SCHEMA_PREFLIGHT_RECEIPT = "ours-study1-g-preflight-receipt-v1"
SCHEMA_PREFLIGHT_VALIDATION = "ours-study1-g-preflight-validation-v1"
SCHEMA_TASK = "ours-study1-g-task-v1"
SCHEMA_TRAIN_RUN = "ours-study1-g-run-manifest-v1"
SCHEMA_VAL_METRICS = "ours-study1-g-val-metrics-v1"
SCHEMA_DIAGNOSTIC = "ours-study1-g-diagnostic-report-v1"
SCHEMA_INCREMENT_SUMMARY = "ours-study1-g-increment-summary-v1"
SCHEMA_AGGREGATE = "ours-study1-g-aggregate-v1"
SCHEMA_PACKAGE = "ours-study1-g-package-v1"
TEST_FIXTURE_MARKER = "TEST_FIXTURE.json"
GIT_DIRS = ("src/ours_r1_g", "configs/ours_r1_g", "server_ops/ours_r1_g", "remote_jobs/ours_r1_g")
RUNTIME_NAMES = (
    "__init__.py", "paths.py", "config.py", "models.py", "mechanisms.py", "data.py",
    "metrics.py", "training.py", "reload_check.py", "train_model.py", "run_task.py",
    "make_tasks.py", "diagnostics.py", "integrity.py", "g0_reference.py",
    "aggregate.py", "package_results.py", "verify_package.py", "preflight.py",
    "sync_manifest.py", "verify_sync.py", "local_acceptance.py",
)
REUSED_DEPENDENCIES = (
    "processed/v3_loader.py",
    "src/models/baselines/decoders.py",
    "src/r2_baseline/data.py", "src/r2_baseline/paths.py",
    "src/r2_round2/locking.py", "src/r2_round2/paths.py", "src/r2_round2/verify_sync.py",
    "src/r2_round3/reload_check.py",
    "src/r2_round4/graph.py", "src/r2_round4/paths.py",
    "src/r2_round5/config.py", "src/r2_round5/models.py", "src/r2_round5/graph.py",
    "src/r2_round5/paths.py", "src/r2_round5/rwse.py", "src/r2_round5/reload_check.py",
    "src/ours_r1_diagnostic/__init__.py", "src/ours_r1_diagnostic/paths.py",
    "src/ours_r1_diagnostic/data.py", "src/ours_r1_diagnostic/metrics.py",
    "src/ours_r1_diagnostic/diagnostics.py",
    "src/train/three_topology_v2/metrics.py",
    "configs/r2_round5/round5.yaml",
)


def sha256_file(path):
    return r1paths.sha256_file(path)


def sha256_file_bytes(data):
    return hashlib.sha256(data).hexdigest()


def sha256_lf(path):
    return r1paths.sha256_lf(path)


def sha256_json(obj):
    return r1paths.sha256_json(obj)


def sha256_ids(ids):
    return r1paths.sha256_ids(ids)


def read_json(path):
    return r1paths.read_json(path)


def write_json_atomic(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes((json.dumps(obj, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
    os.replace(tmp, path)


def task_identity(variant, seed=INITIAL_SEED):
    if variant not in TRAIN_VARIANTS:
        raise ValueError(f"not a trainable G variant: {variant}")
    if seed not in (INITIAL_SEED,) + RESERVED_SEEDS:
        raise ValueError(f"unsupported G seed: {seed}")
    if seed == INITIAL_SEED:
        if variant not in TRAIN_VARIANTS:
            raise ValueError(variant)
        task_id = TASK_IDS[variant]
    else:
        task_id = f"study1g_{variant}_s{seed}"
    return task_id


def code_identity():
    files = [MODEL_ROOT / "src/ours_r1_g" / n for n in RUNTIME_NAMES]
    files += [MODEL_ROOT / rel for rel in REUSED_DEPENDENCIES]
    # server scripts and config files participating in production identity
    for rel in ("configs/ours_r1_g/variants.yaml",) + tuple(
            f"server_ops/ours_r1_g/{n}" for n in (
                "launch_tasks.py", "launch_diagnostics.py", "run_task.sh", "preflight.sh", "check_env.sh",
                "monitor.sh", "recover.sh", "diagnose.sh", "aggregate.sh",
                "collect_results.sh", "server_config.example.sh")):
        p = MODEL_ROOT / rel
        if p.is_file():
            files.append(p)
    out = {}
    for p in sorted(set(files)):
        if not p.is_file():
            raise FileNotFoundError(f"missing G identity file: {p}")
        out[p.relative_to(MODEL_ROOT).as_posix()] = sha256_lf(p)
    return out


def code_identity_sha():
    return sha256_json(code_identity())

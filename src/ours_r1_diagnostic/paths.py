"""Paths, frozen identities and pre-registered constants for Study-1 P batch."""
from __future__ import annotations
import hashlib, json, os
from pathlib import Path

MODEL_ROOT = Path(__file__).resolve().parents[2]
S1_ROOT = MODEL_ROOT.parent
PROCESSED = MODEL_ROOT / "processed"
T3 = PROCESSED / "T3"
GEOMETRY_PATH = T3 / "shared/T3_geometry.npz"
DESIGN_MEMBERS_PATH = T3 / "shared/T3_design_members.npz"
LOADS_PATH = T3 / "fields/T3_loads.npz"
FIELDS_CSV_PATH = T3 / "fields/T3.csv"
ROUND5_CONFIG = MODEL_ROOT / "configs/r2_round5/round5.yaml"
ROUND7_CONFIG = MODEL_ROOT / "configs/r2_round7/round7.yaml"

ALLOWED_ROLES = ("train", "val_design", "val_load", "val_joint")
ROLE_COUNTS = {"train": 4655, "val_design": 475, "val_load": 637, "val_joint": 65}
TRAIN_DESIGNS = 49
TRAIN_FIELDS = 95
VAL_DESIGN_DESIGNS = 5
VAL_LOAD_FIELDS = 13
SINGLE_GRAPH_COUNTS = {"mesh_node": 4770, "beam_element": 3477, "plate_element": 1792}
DISP_COMPONENTS = ("dx", "dy", "dz", "rx", "ry", "rz")
DISP_UNITS = ("m", "m", "m", "rad", "rad", "rad")
FORCE_COMPONENTS = ("I_Fx", "I_Fy", "I_Fz", "I_Mx", "I_My", "I_Mz",
                    "J_Fx", "J_Fy", "J_Fz", "J_Mx", "J_My", "J_Mz")
FORCE_UNITS = ("N", "N", "N", "N*m", "N*m", "N*m",
               "N", "N", "N", "N*m", "N*m", "N*m")
# Frozen data identities (T3 R2 release)
GEOMETRY_SHA256 = "74acd92d3318a03319e1098b10a70cb23adc5816509db727f52e7745fdafe229"
EXPECTED_DATA = {
    "dataset_manifest_sha256": "19cf7dbd394fa34034d960427ab4bf93d97b5e26db08432dae52795424096e65",
    "t3_stats_sha256": "91d7ec9e2ba86b58e102999550cc51f36c77a9666786b46e3396bc8a442121df",
    "loader_sha256": "44b23bbf83f524ab1f48fcf3911263f37cffe3f0ba64b5b1cfc95d3ac9e5628b",
    "data_spec_sha256": "07e05f3845b45af16294b2b9a3a6c73eadafaa214e418989353be6223aa4bcad",
    "t3_manifest_sha256": "432ac5f8c444ac5ba96e90fc4f189d2700996201073c57109eff7fa8bf39bdb6",
    "processed_receipt_sha256": "e6c348aa71df420dded95afb2a92aaea915a6d6228bc6cb43fcc2a46d7788080",
}
ROUND5_CODE_IDENTITY_SHA256 = "7b7222d5fe41eeda9a015aabdffe59c73a5414854ab7db21236d26b331d9aa5d"
ROUND7_CODE_IDENTITY_SHA256 = "840b68890368dc89f9d578a60e5c580a70d094414a83ad92e9d77cf91ab98e32"

ARCHIVES = {
    "round5": {
        "path": MODEL_ROOT / "remote_artifacts/r2_round5_full_20261223/results_full.tar.gz",
        "sha256": "d821fa90cc96aae064e69123b714e8162717eefac86687ad8fbe3a1c9e34174a",
        "expected_schema": "r2-round5-package-expectation-v1",
        "package_schema": "r2-round5-package-v1",
        "model_key": "graphgps", "config_id": "C4",
        "selection_member": "selection/graphgps.json",
        "selection_schema": "r2-round5-selection-v1",
        "family": "graphgps", "display": "GraphGPS",
    },
    "round7": {
        "path": MODEL_ROOT / "remote_artifacts/r2_round7_full_20261230/results_full.tar.gz",
        "sha256": "9b373e8cc107c7621fe19920ade18d529588424b87d279e5c6f356ec66b448fa",
        "expected_schema": "r2-round7-package-expectation-v1",
        "package_schema": "r2-round7-package-v1",
        "model_key": "v3", "config_id": "C2",
        "selection_member": "selection/v3.json",
        "selection_schema": "r2-round7-selection-v1",
        "family": "ours", "display": "ours",
    },
}
SEEDS = (20261117, 20261118, 20261119)
SCHEMES = ("P0", "P1", "P2", "P3")
I_INSTANCE = {
    "ours": {
        20261117: "r7_search_v3_C2_s20261117",
        20261118: "r7_seed_v3_C2_s20261118",
        20261119: "r7_seed_v3_C2_s20261119",
    },
    "graphgps": {
        20261117: "r5_search_graphgps_C4_s20261117",
        20261118: "r5_seed_graphgps_C4_s20261118",
        20261119: "r5_seed_graphgps_C4_s20261119",
    },
}
FAMILIES = ("ours", "graphgps")
INSTANCES = []
for _family in FAMILIES:
    _archive = "round7" if _family == "ours" else "round5"
    for _seed in SEEDS:
        _run = I_INSTANCE[_family][_seed]
        INSTANCES.append({
            "instance_id": f"{_family}_s{_seed}",
            "family": _family,
            "display": "ours" if _family == "ours" else "GraphGPS",
            "seed": _seed,
            "archive": _archive,
            "run_task_id": _run,
            "model_key": ARCHIVES[_archive]["model_key"],
            "config_id": ARCHIVES[_archive]["config_id"],
            "selection_member": ARCHIVES[_archive]["selection_member"],
        })
INSTANCE_BY_ID = {x["instance_id"]: x for x in INSTANCES}
EXPECTED_INSTANCE_META = {
    "ours_s20261117": {
        "task_id": "r7_search_v3_C2_s20261117", "n_params": 974435,
        "checkpoint_best_sha256": "6b58ec53ddd0a512d5f207bdac538afa266b880d56482b65c62ece0c7cbeb5f9",
        "run_manifest_sha256": "0c46c582514fdd0cf16343808fe02aba46d290b4a56682c8dc4c57421fcd1a01",
        "config_sha256": "db6ebf93247fcb7e26e7d6272354dcf127b8336ba6b487198e01d598942d0898"},
    "ours_s20261118": {
        "task_id": "r7_seed_v3_C2_s20261118", "n_params": 974435,
        "checkpoint_best_sha256": "29c9998ccabd9c71c093915d1aa41a49fdc6a94d247ae9f1fe3dcaa4ab75b4e8",
        "run_manifest_sha256": "5a5b7d2a030da61edc9326a02409fa4a0e11121ae6004ed672d664a32d95c162",
        "config_sha256": "db6ebf93247fcb7e26e7d6272354dcf127b8336ba6b487198e01d598942d0898"},
    "ours_s20261119": {
        "task_id": "r7_seed_v3_C2_s20261119", "n_params": 974435,
        "checkpoint_best_sha256": "97271395c4f5a6419377f6226ac810b98fbd3e4018ad952fb0340b43dd5aba8f",
        "run_manifest_sha256": "44a6c065319f74fc653f01760a63d45804e24c55f5b7d06a1c05d63f06e19284",
        "config_sha256": "db6ebf93247fcb7e26e7d6272354dcf127b8336ba6b487198e01d598942d0898"},
    "graphgps_s20261117": {
        "task_id": "r5_search_graphgps_C4_s20261117", "n_params": 1373466,
        "checkpoint_best_sha256": "e3441bbc6f1dd951323bd69b7222fdd3c0920d81da11754760e21a96e35fc3f5",
        "run_manifest_sha256": "92cc826ed768cd482b38a928a96a9bfb1c2315474f94f79df116f0d0b59e7171",
        "config_sha256": "bf67acace2658ee632ce2946528aab3b8e2a748f4ef1d863d9ce49ae4bff9c0f"},
    "graphgps_s20261118": {
        "task_id": "r5_seed_graphgps_C4_s20261118", "n_params": 1373466,
        "checkpoint_best_sha256": "08765b1b6c514bed8ac0ee4f7953eb592a8c9d9b8ecbd72e123a40d1590652b8",
        "run_manifest_sha256": "0a6d22b4664f8de97b92e3d3a0aa117a436e41909b52d34a8d6258afa0a05ecc",
        "config_sha256": "bf67acace2658ee632ce2946528aab3b8e2a748f4ef1d863d9ce49ae4bff9c0f"},
    "graphgps_s20261119": {
        "task_id": "r5_seed_graphgps_C4_s20261119", "n_params": 1373466,
        "checkpoint_best_sha256": "359e5651a5e5586452a9345ab7c7adaa7f229df6449c6b2cff1130e492106c1d",
        "run_manifest_sha256": "8c53e56b47fd4a2f87e4e293892c3940c76a480a931f8faa027d55240c1e1246",
        "config_sha256": "bf67acace2658ee632ce2946528aab3b8e2a748f4ef1d863d9ce49ae4bff9c0f"},
}
EXPECTED_BUFFER_NAMES = {
    "ours": [],
    "graphgps": [f"blocks.{i}.gps.attn.fast_attn.projection_matrix" for i in range(8)],
}
TASK_PREFIX = "study1p_"
BATCH_ID = "study1_p_batch_20261230"
ROUND_ROOT = MODEL_ROOT / "outputs/ours_study1_p"
OUT_ROOT = MODEL_ROOT / "outputs/ours_study1_p"
REMOTE_JOBS = MODEL_ROOT / "remote_jobs/ours_r1_diagnostic"
SERVER_OPS = MODEL_ROOT / "server_ops/ours_r1_diagnostic"
BATCH_PATH = REMOTE_JOBS / "batch_p.json"
TASK_DIR = REMOTE_JOBS / "tasks"
SYNC_MANIFEST = REMOTE_JOBS / "sync_manifest.json"
SYNC_SIDECAR = REMOTE_JOBS / "sync_manifest.sha256"
RUNTIME_NAMES = (
    "__init__.py", "paths.py", "data.py", "archives.py", "constraints.py",
    "metrics.py", "diagnostics.py", "preflight.py", "run_task.py", "task_state.py",
    "integrity.py",
    "aggregate.py", "package_results.py", "verify_package.py",
    "sync_manifest.py", "verify_sync.py", "local_acceptance.py", "make_tasks.py",
)
REUSED_DEPENDENCIES = (
    "processed/v3_loader.py",
    "src/r2_baseline/data.py", "src/r2_baseline/paths.py",
    "src/r2_round5/paths.py", "src/r2_round5/config.py", "src/r2_round5/models.py",
    "src/r2_round5/graph.py", "src/r2_round5/rwse.py", "src/r2_round5/reload_check.py",
    "src/r2_round7/paths.py", "src/r2_round7/config.py", "src/r2_round7/models.py",
    "src/r2_round7/geometry.py", "src/r2_round7/graph.py", "src/r2_round7/reload_check.py",
    "src/r2_round6/paths.py", "src/r2_round6/config.py", "src/r2_round6/models.py",
    "src/r2_round6/graph.py",
    "src/r2_round4/graph.py", "src/r2_round4/paths.py",
    "src/r2_round3/reload_check.py",
    "src/models/baselines/decoders.py",
    "src/train/three_topology_v2/metrics.py",
    "configs/r2_round5/round5.yaml", "configs/r2_round7/round7.yaml",
)
SCHEMA_PREFLIGHT_RECEIPT = "ours-study1-p-preflight-receipt-v1"
SCHEMA_PREFLIGHT_VALIDATION = "ours-study1-p-preflight-validation-v1"
SCHEMA_INSTANCE_REPORT = "ours-study1-p-instance-report-v1"
SCHEMA_AGGREGATE = "ours-study1-p-aggregate-v1"
GIT_DIRS = ("src/ours_r1_diagnostic", "server_ops/ours_r1_diagnostic",
            "remote_jobs/ours_r1_diagnostic")


def sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_lf(path):
    raw = Path(path).read_bytes().replace(b"\r\n", b"\n")
    return hashlib.sha256(raw).hexdigest()


def sha256_json(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_bytes())


def write_json_atomic(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes((json.dumps(obj, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
    os.replace(tmp, path)


def code_identity():
    files = [MODEL_ROOT / "src/ours_r1_diagnostic" / n for n in RUNTIME_NAMES]
    files += [MODEL_ROOT / p for p in REUSED_DEPENDENCIES]
    out = {}
    for p in sorted(set(files)):
        if not p.is_file():
            raise FileNotFoundError(f"missing diagnostic identity file: {p}")
        out[p.relative_to(MODEL_ROOT).as_posix()] = sha256_lf(p)
    return out


def code_identity_sha():
    return sha256_json(code_identity())

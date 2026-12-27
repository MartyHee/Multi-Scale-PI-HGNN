"""Round-7 T3 R2 paths, frozen identities, geometry and pre-registered constants."""
from __future__ import annotations
import hashlib, json, os
from pathlib import Path
from src.r2_baseline import paths as r1paths
from src.r2_round2 import paths as r2paths
from src.r2_round3 import paths as r3paths
from src.r2_round4 import paths as r4paths
from src.r2_round5 import paths as r5paths
from src.r2_round6 import paths as r6paths

MODEL_ROOT = r1paths.MODEL_ROOT
PROCESSED = r1paths.PROCESSED
ROUND1_CODE_IDENTITY_SHA256 = r2paths.ROUND1_CODE_IDENTITY_SHA256
ROUND2_CODE_IDENTITY_SHA256 = "953cc6eba7223b59f265e6ff905a98eaf392275fead4a5532452f9bc660b5b6c"
ROUND3_CODE_IDENTITY_SHA256 = "33dcc081f4db741ff1e9ea2a01db8b0e343a25bf431cd21a63725eba794a2063"
ROUND4_CODE_IDENTITY_SHA256 = "24661c0d189253678e7bf522774795676a9e4768cc4ac9abf252f7f7d41cdff3"
ROUND4_SYNC_MANIFEST_SHA256 = "6bc5257afb9099e18f3c0537d386510ddac8a4c1a1873ec976df9f1b08e6b250"
ROUND5_CODE_IDENTITY_SHA256 = "7b7222d5fe41eeda9a015aabdffe59c73a5414854ab7db21236d26b331d9aa5d"
ROUND5_SYNC_MANIFEST_SHA256 = "f1fce1bdacbae806f1ec124161011cb0204adb47531ad39a148cca1569ad611d"
ROUND6_CODE_IDENTITY_SHA256 = "1ecc505bf32f9a299092972f651cca0a5316db154f2f94adbaa3a4a0c29c69a2"
ROUND6_SYNC_MANIFEST_SHA256 = "859f20eff70f903a3fc6c42d9c74427f5fd8b49ee782bff4e2903e82da4966cf"
EXPECTED = dict(r1paths.EXPECTED)
ROLE_COUNTS = dict(r1paths.ROLE_COUNTS)
TRAIN_ROLES = ("train",)
VAL_ROLES = ("val_design", "val_load", "val_joint")
VAL_COUNTS = {"val_design": 475, "val_load": 637, "val_joint": 65}
TRAIN_COUNT = 4655
BENCHMARK_ROLES = ("benchmark_design", "benchmark_load", "benchmark_joint")
BENCHMARK_COUNTS = {"benchmark_design": 504, "benchmark_load": 440, "benchmark_joint": 60}
MODELS = ("v3", "region_all")
MODEL_DISPLAY = {"v3": "V3", "region_all": "region-all"}
MODEL_HISTORICAL = {"v3": "hgt_ctx_entity", "region_all": "v3_load_region"}
MODEL_LOAD_MODE = {"v3": "off", "region_all": "region"}
CONFIG_IDS = ("C1", "C2", "C3", "C4")
SEEDS = (20261117, 20261118, 20261119)
SEARCH_SEED = 20261117
SEED_SEEDS = (20261118, 20261119)
SEARCH_PREFIX = "r7_search_"
SEED_PREFIX = "r7_seed_"
SEARCH_BATCH = "round7_r7_search_20261227"
SEED_BATCH = "round7_r7_seed_20261227"
ROUND7_OUT = MODEL_ROOT / "outputs/r2_round7"
CONFIG_YAML = MODEL_ROOT / "configs/r2_round7/round7.yaml"
NUM_REGIONS = 8
NODE_TYPES = list(r6paths.NODE_TYPES)
EDGE_TYPES = list(r6paths.EDGE_TYPES)
SINGLE_GRAPH_COUNTS = list(r6paths.SINGLE_GRAPH_COUNTS)
SINGLE_GRAPH_ENTITIES = int(r6paths.SINGLE_GRAPH_ENTITIES)
SINGLE_GRAPH_EDGES_SHA256 = r6paths.SINGLE_GRAPH_EDGES_SHA256
EDGE_TYPE_SHA256 = r6paths.EDGE_TYPE_SHA256
RELATION_COUNTS = list(r6paths.RELATION_COUNTS)
RELATION_LOCAL_EDGE_SHA256 = list(r6paths.RELATION_LOCAL_EDGE_SHA256)
Q_MODE = "normal"
MEMBERSHIP_MODE = "fps"
LOAD_INJECTION_TARGET = "all"
VARIANT = "region_entity"
CONTEXT_SEED_OFFSET = 193
LOAD_SEED_OFFSET = 7919
MICRO_BATCH_SIZE = 2
EFFECTIVE_BATCH_SIZE = 8
VAL_BATCH_SIZE = 8
# Geometry (frozen from round7_references_20261227/geometry_probe.json)
GEOMETRY_SHA256 = "74acd92d3318a03319e1098b10a70cb23adc5816509db727f52e7745fdafe229"
GEOMETRY_MEAN = (279.2265625, 0.0, 10.362704277038574)
GEOMETRY_SCALE = 558.3400268554688
NORMALIZED_COORD_SHA256 = "8a18b2b7ea8bbb47569e85ba01aa5121587f1be41c9fc3812ce7ad871c3e980e"
ANCHOR_ROWS = (3564, 3226, 932, 1189, 1212, 178, 197, 1098)
ANCHOR_IDS = (4015, 3677, 933, 1640, 1663, 179, 198, 1099)
LABELS_SHA256 = "82d757c84f89bf172f3fc82b9482336a424192d31934ce5fc4376ab91587acd9"
TYPE_IDS_SHA = {
    "node": "3805d1dd0b3ef339df1cdae598902d6989a3a54330745a4396ca9ef0645367ff",
    "beam": "b7746556e9858526a9616116d2c88daf583e8c87d864b8c2eb8fc5c0b96786fd",
    "plate": "c836708889b81603b4a1dc16a3b8268a32aeec54ccb51a332da98fa84d6a1fd3",
}
TYPE_MATRIX_SHA = {
    "node": "731c2850e1837079386831cf90477a7016ae96f7926eae7023333a39808b8ec9",
    "beam": "225528c5be334239e3aba100fbf18fc38e115acf70eade7a85bdeb9959312b53",
    "plate": "f27ad3ac062f7c7eb6222c657040930a6d6ef744af5fbb64319fbcfc4666da85",
}
TYPE_MASS = {
    "node": [927.0, 304.0, 303.0, 538.0, 850.0, 620.0, 620.0, 608.0],
    "beam": [666.0, 207.0, 206.0, 406.0, 632.5, 455.0, 455.0, 449.5],
    "plate": [352.0, 113.5, 113.5, 197.5, 316.5, 234.5, 234.5, 230.0],
}
TYPE_MULTIPLE_REGIONS = {"node": 0, "beam": 92, "plate": 67}
GEOMETRY_ALGORITHM = "fps_fp32_canonical_row_order_v1"
# Reference CPU initial-state hashes (round7_references_20261227/initial_states.json)
INITIAL_STATE_HASHES = {
    "C1_20261117": {"hgt": "2dd38a36ff24ee48116499981c49a670ba7fd0185406754f64fc5b9e13e50456", "context": "e5d3e93f9da848356a066ff81214408351206c4136ec37c0c8d2f3434890b725", "context_with_load": "2a40bb9aaf12871ca8f4c66d0aca62393671591ea06420cc76fa0b667dd38fc3"},
    "C1_20261118": {"hgt": "06f9dcbb63e8529bdc8fe9b67c7ad028a6ee6e34fe7c6738670dc83324fdf301", "context": "eef03a5c8fab2da7ae9ad834b05f35c088fb6a052f6599d661517433415a712b", "context_with_load": "12a207bc754f20527d9fcb2484800a6d668887059bdb0b4a15ef33bd84c4e917"},
    "C1_20261119": {"hgt": "055abde05795145d71e663cd64c03a379c29f9337eca12d119bfd0d68a765da7", "context": "775c82522e6d5facfa31b5942286cfd6254462a91c74461e932eec1817a5d90a", "context_with_load": "768bba10511b074e51b5a1163a58d24316bf4128b434b023ac885f3e30a37e7f"},
    "C2_20261117": {"hgt": "412173bcd0ea2927a1ada6c54ff9d96a571dc7d05dcb692ea8d6bb0f1ab949d1", "context": "8dfdab20522ca0b0c44de700ae5485497311b94d1fb426784b0b05bdc29fb369", "context_with_load": "c236aab7673d2cca37f968f7e02b0751168edc6fce752d78157c46ea24e2a8c9"},
    "C2_20261118": {"hgt": "7f6b30f7ab76c79bef1ad76e83ba0f182aed3ba90e3df850c9febbeca944a803", "context": "519239c0393bdd0e2753d55747f9f2ee781b108b666f70b5618a8b3c7425f0b6", "context_with_load": "ea891679af946a07bba1d882682414d1c0e072f8a05a9508dfadf3888c5a82ff"},
    "C2_20261119": {"hgt": "314034b5aaf433716947e85f88bf0b69b1bed72416f1a242c637724d6f803351", "context": "58f73208cf08b6e1c3431629767a012269607efff6db0349b1cff38297267f09", "context_with_load": "e3894142ed5d0d2f111300ae3c158309c09c0ec25d8a3bdf35c71819d0ddcf85"},
    "C3_20261117": {"hgt": "489a9b7b2d55e6abe1f146127049f9f057204f8b36dbce12ddead760e87bcb9a", "context": "8dfdab20522ca0b0c44de700ae5485497311b94d1fb426784b0b05bdc29fb369", "context_with_load": "c236aab7673d2cca37f968f7e02b0751168edc6fce752d78157c46ea24e2a8c9"},
    "C3_20261118": {"hgt": "93815666e4b59a8b5588252a5429464bb8ca2a0d13e6d0fc2e591f7c8b69ad1b", "context": "519239c0393bdd0e2753d55747f9f2ee781b108b666f70b5618a8b3c7425f0b6", "context_with_load": "ea891679af946a07bba1d882682414d1c0e072f8a05a9508dfadf3888c5a82ff"},
    "C3_20261119": {"hgt": "ccb6359e0237c81012ba0043dd9c24e08ddca8e2b7b0da9a63dac34fa758315b", "context": "58f73208cf08b6e1c3431629767a012269607efff6db0349b1cff38297267f09", "context_with_load": "e3894142ed5d0d2f111300ae3c158309c09c0ec25d8a3bdf35c71819d0ddcf85"},
    "C4_20261117": {"hgt": "91cba274af7d0de7e277007db383062ff3245a115dbd439a7755b38e14d229e3", "context": "8dfdab20522ca0b0c44de700ae5485497311b94d1fb426784b0b05bdc29fb369", "context_with_load": "c236aab7673d2cca37f968f7e02b0751168edc6fce752d78157c46ea24e2a8c9"},
    "C4_20261118": {"hgt": "2107bba7f28a856d26eb36795bf4a55862ca4204a8d2b160281044f1470c1d63", "context": "519239c0393bdd0e2753d55747f9f2ee781b108b666f70b5618a8b3c7425f0b6", "context_with_load": "ea891679af946a07bba1d882682414d1c0e072f8a05a9508dfadf3888c5a82ff"},
    "C4_20261119": {"hgt": "be7ab7d8dcfb5d2b40ed2976dbf97e85d7a6be1b579dae6c1fde3a3fe2f8f640", "context": "58f73208cf08b6e1c3431629767a012269607efff6db0349b1cff38297267f09", "context_with_load": "e3894142ed5d0d2f111300ae3c158309c09c0ec25d8a3bdf35c71819d0ddcf85"},
}
EXPECTED_PARAMS = {
    ("v3", "C1"): 699550, ("region_all", "C1"): 719711,
    ("v3", "C2"): 974435, ("region_all", "C2"): 1009508,
    ("v3", "C3"): 1123550, ("region_all", "C3"): 1158623,
    ("v3", "C4"): 2014634, ("region_all", "C4"): 2049707,
}
EXPECTED_EXTRA_LOAD_PARAMS = {"C1": 20161, "C2": 35073, "C3": 35073, "C4": 35073}
PREVIOUS_ROUND7_CODE_IDENTITY_SHA256 = "d4233db024d0b3decb3f109d51d40d40272d3489b2d5a83b25daf9f6aabea2d2"
REGIONAL_INIT_SCHEMA = "r2-round7-regional-init-isolation-v2"
PREFLIGHT_RECEIPT_SCHEMA = "r2-round7-preflight-receipt-v2"
PREFLIGHT_VALIDATION_SCHEMA = "r2-round7-preflight-validation-v2"
WINDOWS_REFERENCE_PROFILE_SHA256 = "13277a56c2ef1f3008e64b537d9f0e4916c598d696edfc476f50cd0c875808d5"
SINGLE_ROUND_SIMULATION_PROFILE_SHA256 = "5f1e996d28a71378132daa4d616ac6c59bfe179e31b50a106d845a42bad355f6"
INDEPENDENT_INIT_REFERENCE_SCHEMA = "r2-round7-independent-init-reference-v1"
RUNTIME_NAMES = (
    "__init__.py", "paths.py", "geometry.py", "graph.py", "config.py", "models.py",
    "init_reference.py",
    "training.py", "train_model.py", "reload_check.py", "select.py",
    "make_tasks.py", "make_seed_tasks.py", "package_results.py",
    "verify_package.py", "benchmark_eval.py", "diagnostic.py",
    "preflight.py", "local_acceptance.py", "sync_manifest.py",
    "verify_sync.py",
)
ROUND6_RUNTIME_FILES = tuple(
    [f"src/r2_round6/{n}" for n in r6paths.RUNTIME_NAMES] +
    ["configs/r2_round6/round6.yaml", "server_ops/r2_round6/launch_wave.py"])
REUSED_DEPENDENCIES = tuple(r6paths.REUSED_DEPENDENCIES) + ROUND6_RUNTIME_FILES

def sha256_file(path): return r1paths.sha256_file(path)
def sha256_lf(path): return r1paths.sha256_lf(path)
def sha256_json(obj): return r1paths.sha256_json(obj)
def sha256_ids(ids): return r1paths.sha256_ids(ids)
def read_json(path): return r1paths.read_json(path)
def write_json_atomic(path, obj):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    payload = (json.dumps(obj, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    tmp.write_bytes(payload); os.replace(tmp, path)
def check_release_identity(root=None): return r1paths.check_release_identity(root)

def check_frozen_identities():
    r1 = sha256_json(r1paths.code_identity())
    if r1 != ROUND1_CODE_IDENTITY_SHA256: raise RuntimeError(f"round-1 code identity drift: {r1}")
    r2 = r2paths.code_identity_sha()
    if r2 != ROUND2_CODE_IDENTITY_SHA256: raise RuntimeError(f"round-2 code identity drift: {r2}")
    r3 = r3paths.code_identity_sha()
    if r3 != ROUND3_CODE_IDENTITY_SHA256: raise RuntimeError(f"round-3 code identity drift: {r3}")
    r4 = r4paths.code_identity_sha()
    if r4 != ROUND4_CODE_IDENTITY_SHA256: raise RuntimeError(f"round-4 code identity drift: {r4}")
    r4m = MODEL_ROOT / "remote_jobs/r2_round4/sync_manifest.json"
    if not r4m.is_file() or sha256_file(r4m) != ROUND4_SYNC_MANIFEST_SHA256:
        raise RuntimeError("round-4 sync manifest drift")
    r5 = r5paths.code_identity_sha()
    if r5 != ROUND5_CODE_IDENTITY_SHA256: raise RuntimeError(f"round-5 code identity drift: {r5}")
    r5m = MODEL_ROOT / "remote_jobs/r2_round5/sync_manifest.json"
    if not r5m.is_file() or sha256_file(r5m) != ROUND5_SYNC_MANIFEST_SHA256:
        raise RuntimeError("round-5 sync manifest drift")
    r6 = r6paths.code_identity_sha()
    if r6 != ROUND6_CODE_IDENTITY_SHA256: raise RuntimeError(f"round-6 code identity drift: {r6}")
    r6m = MODEL_ROOT / "remote_jobs/r2_round6/sync_manifest.json"
    if not r6m.is_file() or sha256_file(r6m) != ROUND6_SYNC_MANIFEST_SHA256:
        raise RuntimeError("round-6 sync manifest drift")
    return {"round1_code_identity_sha256": r1, "round2_code_identity_sha256": r2,
            "round3_code_identity_sha256": r3, "round4_code_identity_sha256": r4,
            "round4_sync_manifest_sha256": ROUND4_SYNC_MANIFEST_SHA256,
            "round5_code_identity_sha256": r5,
            "round5_sync_manifest_sha256": ROUND5_SYNC_MANIFEST_SHA256,
            "round6_code_identity_sha256": r6,
            "round6_sync_manifest_sha256": ROUND6_SYNC_MANIFEST_SHA256}

def code_identity():
    files = [MODEL_ROOT / "src/r2_round7" / n for n in RUNTIME_NAMES]
    files += [CONFIG_YAML, MODEL_ROOT / "server_ops/r2_round7/launch_wave.py"]
    files += [MODEL_ROOT / rel for rel in REUSED_DEPENDENCIES]
    out = {}
    for p in sorted(set(files)):
        if not p.is_file(): raise FileNotFoundError(f"missing round-7 identity file: {p}")
        out[p.relative_to(MODEL_ROOT).as_posix()] = sha256_lf(p)
    return out

def code_identity_sha(): return sha256_json(code_identity())

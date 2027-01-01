"""Paths, constants, task matrix and frozen identities for Study-1 G paired-seed follow-up (04)."""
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
G0_TASK_ID = "r5_search_graphgps_C4_s20261117"  # legacy seed-17 reference only
G0_SEED_REFERENCE = {
    20261117: {
        "r5_task_id": "r5_search_graphgps_C4_s20261117",
        "p_task_id": "study1p_graphgps_s20261117",
        "best_epoch": 47,
        "selection": 0.009900786282822161,
        "best_sha256": "e3441bbc6f1dd951323bd69b7222fdd3c0920d81da11754760e21a96e35fc3f5",
        "p_report_sha256": "04291d13fe28bf55d9d59c3cc824850fbe014855daf20a56eda11a26515d3bf5",
        "slice_selection": {
            "val_design": 0.009775233865210113,
            "val_load": 0.01004768807745535,
            "val_joint": 0.009879436905801023,
        },
        "roles_p0": {
            "train": 0.010958225069320633,
            "val_design": 0.00977523435444443,
            "val_load": 0.010047690056267367,
            "val_joint": 0.009879439117066874,
        },
        "p0": {"inc_disp": 0.0014946956513853715, "inc_force": 0.002644882781541594,
               "inc_equal": 0.002069789216463483},
        "canonical_arrays_sha256": "73c307a745040a210d1827f54c2be283c082d4b3c0be0c991e5a0e5c1c8f42e0",
        "training_elapsed_sec": 25269.7893, "diagnostic_elapsed_sec": 483.879,
        "diagnostic_peak_allocated_mb": 384.4, "diagnostic_peak_reserved_mb": 488.0,
        "val_errors_sha256": "5fcbe9a361bc59f717c9e9983851b9aafde5022c4fedd9c651d1106dbb8479d7",
    },
    20261118: {
        "r5_task_id": "r5_seed_graphgps_C4_s20261118",
        "p_task_id": "study1p_graphgps_s20261118",
        "best_epoch": 42,
        "selection": 0.010227056881371247,
        "best_sha256": "08765b1b6c514bed8ac0ee4f7953eb592a8c9d9b8ecbd72e123a40d1590652b8",
        "p_report_sha256": "79dee67472310286d8948d8c3f7d94a4aea1b76a617bf9342a04c4376342f69b",
        "slice_selection": {
            "val_design": 0.012257411238758887,
            "val_load": 0.009250189724025398,
            "val_joint": 0.00917356968132946,
        },
        "roles_p0": {
            "train": 0.012726476786017623,
            "val_design": 0.01225741154596786,
            "val_load": 0.0092501914534478,
            "val_joint": 0.00917357174878103,
        },
        "p0": {"inc_disp": 0.0026116895052225204, "inc_force": 0.0029773579981599184,
               "inc_equal": 0.0027945237516912194},
        "canonical_arrays_sha256": "a1808cb37bb688be9b101ee43e8ab5a5862e91d1231da676a7cada2617dc959c",
        "training_elapsed_sec": 23703.4239, "diagnostic_elapsed_sec": 485.589,
        "diagnostic_peak_allocated_mb": 384.4, "diagnostic_peak_reserved_mb": 488.0,
        "val_errors_sha256": "78d1f2c128a0e41a601fb3d15fbba1ac483eb8cfe70738e004af2983e2549baa",
    },
    20261119: {
        "r5_task_id": "r5_seed_graphgps_C4_s20261119",
        "p_task_id": "study1p_graphgps_s20261119",
        "best_epoch": 32,
        "selection": 0.01630830523600008,
        "best_sha256": "359e5651a5e5586452a9345ab7c7adaa7f229df6449c6b2cff1130e492106c1d",
        "p_report_sha256": "4144218ac3425d30e3c89b4667c9bbb88fb33abffea84cce9ae2be1e29b7dae8",
        "slice_selection": {
            "val_design": 0.012664757424508587,
            "val_load": 0.01672834260624947,
            "val_joint": 0.01953181567724218,
        },
        "roles_p0": {
            "train": 0.013421573486499673,
            "val_design": 0.01266475778572335,
            "val_load": 0.0167283448227675,
            "val_joint": 0.019531819097090924,
        },
        "p0": {"inc_disp": 0.0037942641715294706, "inc_force": 0.003324363264098373,
               "inc_equal": 0.0035593137178139217},
        "canonical_arrays_sha256": "95a8945abc9535f86005b1b3295e4af1303055d0726f87498789290fdb89f866",
        "training_elapsed_sec": 19371.9818, "diagnostic_elapsed_sec": 484.266,
        "diagnostic_peak_allocated_mb": 384.4, "diagnostic_peak_reserved_mb": 488.0,
        "val_errors_sha256": "1b6fea56667b7ddadbf707484d1de00bd9dddd8907767a33b8300a910b6f39f3",
    },
}
G0_CONFIG_SHA256 = "bf67acace2658ee632ce2946528aab3b8e2a748f4ef1d863d9ce49ae4bff9c0f"
G0_N_PARAMS = 1373466
G0_BEST_EPOCH = G0_SEED_REFERENCE[20261117]["best_epoch"]
G0_EVAL_SELECTION = G0_SEED_REFERENCE[20261117]["selection"]
G0_BEST_SHA256 = G0_SEED_REFERENCE[20261117]["best_sha256"]
G0_SLICE_SELECTION = G0_SEED_REFERENCE[20261117]["slice_selection"]
G0_P0_RECORD = {"train": G0_SEED_REFERENCE[20261117]["roles_p0"]["train"],
                "val_design": G0_SEED_REFERENCE[20261117]["roles_p0"]["val_design"],
                "val_load": G0_SEED_REFERENCE[20261117]["roles_p0"]["val_load"],
                "val_joint": G0_SEED_REFERENCE[20261117]["roles_p0"]["val_joint"],
                **G0_SEED_REFERENCE[20261117]["p0"]}
G0_ARRAYS_SHA256 = G0_SEED_REFERENCE[20261117]["canonical_arrays_sha256"]
P_RUN_ID = "study1p_graphgps_s20261117"
P_RUN_TASK_ID = "r5_search_graphgps_C4_s20261117"
ROUND5_ARCHIVE = MODEL_ROOT / "remote_artifacts/r2_round5_full_20261223/results_full.tar.gz"
P_ARCHIVE = MODEL_ROOT / "remote_artifacts/ours_study1_p_full_20261231/results_full.tar.gz"
ROUND5_ARCHIVE_SHA256 = "d821fa90cc96aae064e69123b714e8162717eefac86687ad8fbe3a1c9e34174a"
P_ARCHIVE_SHA256 = "33c0ef2639bfc20e5c260762ddc3364afaa97bfde6efaafbed895c014a11b779"
G0_FROZEN_CSV = S1_ROOT / "docs/research_reset_20261209/ours_study1_g_results_20270101/frozen_g0.csv"
INITIAL_SCREEN_PACKAGE = MODEL_ROOT / "remote_artifacts/ours_study1_g_full_20270101_repack1/results_full.tar.gz"
INITIAL_SCREEN_PACKAGE_SHA256 = "fbdb33903585eda93634432a7cc08fb3fd2c47f43af8759df2e4343945b3504e"
INITIAL_SCREEN_CODE_IDENTITY = "194d28d17f760d625fac21ca107cdd45157d0772686ae66eda7b923c8c9c1b68"
INITIAL_SCREEN_SYNC_MANIFEST_SHA256 = "75ab3d96404a09887734c52cd92199aa7cac2af179bd4560ad2423e1aec853c9"
INITIAL_SCREEN_REFERENCE = {
    "G1": {"canonical": "5090dbeb63c4db4f2a7be7ac1db5bde9900fcef36bb1242b6a386ac865a7ebf5", "val_errors_sha256": "de8d4a28267552a126a0d3972a1528da1143e8773f25e28b688849148ac8494b",
           "selection": 0.01946830048412933, "best_epoch": 22, "n_params": 1373466,
           "slices": {"val_design": 0.02895026735098263, "val_load": 0.014995688739407105,
                      "val_joint": 0.014458945361998262},
           "roles_p0": {"train": 0.027365578317962373, "val_design": 0.028950268194804722,
                        "val_load": 0.014995689003067757, "val_joint": 0.014458945628831394}},
    "G2": {"canonical": "72bde3558d06d12136adf714d697f46ef99ca21a1b0826e0c536032e9f191044", "val_errors_sha256": "186d313b0c1909ff797648120199acd93bce7d256ada1e80b0661392b369c3a1",
           "selection": 0.010332978331933152, "best_epoch": 68, "n_params": 1373466,
           "slices": {"val_design": 0.014910506758694902, "val_load": 0.00794886237757477,
                      "val_joint": 0.008139565859529784},
           "roles_p0": {"train": 0.01387125204996461, "val_design": 0.014910507027880188,
                        "val_load": 0.00794886397760907, "val_joint": 0.008139567999916605}},
    "G3": {"canonical": "5bc38ed7a89415407e37448559aab328589b5995c239af2853887c4a7efc5474", "val_errors_sha256": "8702ffa4893ed600cb278397e04839238e471658a36706108cdd1da836db623a",
           "selection": 0.06950097222009109, "best_epoch": 52, "n_params": 846106,
           "slices": {"val_design": 0.15610447867199578, "val_load": 0.027466866820051707,
                      "val_joint": 0.024931571168225773},
           "roles_p0": {"train": 0.14783391844293992, "val_design": 0.15610448286889475,
                        "val_load": 0.02746686707119039, "val_joint": 0.024931571471908304}},
}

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
PAIRED_SEEDS = (20261118, 20261119)
ALL_SEEDS = (20261117, 20261118, 20261119)
BATCH_ID = "ours_study1_g_paired_batch_20270101"
TASK_PREFIX = "study1g_"
SEARCH_PREFIX = "study1g_"
TASK_IDS = {v: f"study1g_{v}_s{INITIAL_SEED}" for v in TRAIN_VARIANTS}  # legacy reference; paired tasks use paired_task_id
def paired_task_id(variant, seed):
    if variant not in TRAIN_VARIANTS:
        raise ValueError(f"not a trainable G variant: {variant}")
    if int(seed) not in PAIRED_SEEDS:
        raise ValueError(f"paired task seed must be 20261118 or 20261119, got {seed}")
    return f"study1g_{variant}_s{int(seed)}"
def paired_task_ids():
    return [paired_task_id(v, s) for s in PAIRED_SEEDS for v in TRAIN_VARIANTS]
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
INITIAL_SCREEN_EXPECTED_N_FILES = 66
INITIAL_SCREEN_TIMING_ADAPTER = "study1g-g0-timing-v1"
INITIAL_SCREEN_TIMING_MEMBER = "G0_REFERENCE.json"
INITIAL_SCREEN_TIMING_NORMALIZED_SHA256 = "48f3f9f73f13df4c7b2d3db0aed8bda8acfe53c255d0c59ce575c5282d62bec5"
INITIAL_SCREEN_TIMING_ORIGINAL_SHA256 = "8d964aa70a8d389b32fb72275286d90e9366523484837e86058bffd5179bcfd2"
INITIAL_SCREEN_TIMING_SOURCE_SHA256 = "fffb6b8fa159fce7fad6e05bf66c1f8869705f35b53f45c253f76c81e21a4a87"
INITIAL_SCREEN_REFERENCE["G1"].update({
    "raw_source": "initial_screen_repack1 training val_metrics study1g_G1_s20261117",
    "source": {
        "initial_screen_package": "remote_artifacts/ours_study1_g_full_20270101_repack1/results_full.tar.gz",
        "initial_screen_package_sha256": INITIAL_SCREEN_PACKAGE_SHA256,
        "initial_screen_code_identity": "194d28d17f760d625fac21ca107cdd45157d0772686ae66eda7b923c8c9c1b68",
        "initial_screen_sync_manifest_sha256": "75ab3d96404a09887734c52cd92199aa7cac2af179bd4560ad2423e1aec853c9",
        "training_manifest_sha256": "c69e9df4c2fd0e71507f97cadd240ffa95b36a8f8e598bbd6aab90a74d94f9ad",
        "val_metrics_sha256": "63da97a9b6d59711479e3e824d7307ed4cb494ee7930a8ea1740d5e600052912",
        "diagnostic_report_sha256": "0dcc69a93f8cf0df9b5818929cb91d1536bd3e513c8ef579f8b3bae2d6f4e0ba",
        "increment_npz_sha256": "5c0ea1e7b78cbbee0715b25cd7a93bd1e6a7933c39a44133d9ad56d15eae4da1",
    },
    "timing": {
        "training_elapsed_sec_epochs": 14050.2623, "training_elapsed_wall_sec_total": 14107.5123,
        "training_peak_allocated_mb": 2845.3, "training_peak_reserved_mb": 4010.0,
        "diagnostic_elapsed_sec": 406.104, "diagnostic_elapsed_wall_sec_total": 408.9644,
        "diagnostic_peak_allocated_mb": 383.6, "diagnostic_peak_reserved_mb": 490.0,
        "timing_sources": {"training": "run_manifest.json timing fields", "diagnostic": "diagnostic_report.json timing fields"},
        "timing_missing_fields": [],
    },
})
INITIAL_SCREEN_REFERENCE["G2"].update({
    "raw_source": "initial_screen_repack1 training val_metrics study1g_G2_s20261117",
    "source": {
        "initial_screen_package": "remote_artifacts/ours_study1_g_full_20270101_repack1/results_full.tar.gz",
        "initial_screen_package_sha256": INITIAL_SCREEN_PACKAGE_SHA256,
        "initial_screen_code_identity": "194d28d17f760d625fac21ca107cdd45157d0772686ae66eda7b923c8c9c1b68",
        "initial_screen_sync_manifest_sha256": "75ab3d96404a09887734c52cd92199aa7cac2af179bd4560ad2423e1aec853c9",
        "training_manifest_sha256": "f3ecd9224e10fe5d51e6435008b96456032a91f12976ef66281795c34c0bcc6e",
        "val_metrics_sha256": "b16080f90111ae5bb5b12db5282d5f9738986e58a9fff2d8bba8da5b291f5ff4",
        "diagnostic_report_sha256": "54996f2ed6f4142a4b5ccab76f84fd42b1404fb9dfc2331291f523f03651d6b6",
        "increment_npz_sha256": "5f9d759f678c0eac5bee439bd78149208b52ab3018b6c70d0d1380a195c5fe6c",
    },
    "timing": {
        "training_elapsed_sec_epochs": 34452.9119, "training_elapsed_wall_sec_total": 34525.9153,
        "training_peak_allocated_mb": 2848.5, "training_peak_reserved_mb": 4010.0,
        "diagnostic_elapsed_sec": 437.763, "diagnostic_elapsed_wall_sec_total": 440.6108,
        "diagnostic_peak_allocated_mb": 384.6, "diagnostic_peak_reserved_mb": 490.0,
        "timing_sources": {"training": "run_manifest.json timing fields", "diagnostic": "diagnostic_report.json timing fields"},
        "timing_missing_fields": [],
    },
})
INITIAL_SCREEN_REFERENCE["G3"].update({
    "raw_source": "initial_screen_repack1 training val_metrics study1g_G3_s20261117",
    "source": {
        "initial_screen_package": "remote_artifacts/ours_study1_g_full_20270101_repack1/results_full.tar.gz",
        "initial_screen_package_sha256": INITIAL_SCREEN_PACKAGE_SHA256,
        "initial_screen_code_identity": "194d28d17f760d625fac21ca107cdd45157d0772686ae66eda7b923c8c9c1b68",
        "initial_screen_sync_manifest_sha256": "75ab3d96404a09887734c52cd92199aa7cac2af179bd4560ad2423e1aec853c9",
        "training_manifest_sha256": "c9b75f19c2f132be146aa6436aeb09c970458807711482a6551a384b6eb3ee49",
        "val_metrics_sha256": "31ca4f8b44dc77d7f859b1200017f2819950611261043e42d54c711548baabb1",
        "diagnostic_report_sha256": "a07f96064c663a38677d4a7d00c31455be32037d90de8224bec2bbd75195e6c1",
        "increment_npz_sha256": "261bf8a6d3174c343bbe3c2f2716f8f31d6f0abae955b563b580b510fa6a0905",
    },
    "timing": {
        "training_elapsed_sec_epochs": 16797.0554, "training_elapsed_wall_sec_total": 16856.3934,
        "training_peak_allocated_mb": 2837.8, "training_peak_reserved_mb": 3856.0,
        "diagnostic_elapsed_sec": 253.059, "diagnostic_elapsed_wall_sec_total": 255.8992,
        "diagnostic_peak_allocated_mb": 382.0, "diagnostic_peak_reserved_mb": 488.0,
        "timing_sources": {"training": "run_manifest.json timing fields", "diagnostic": "diagnostic_report.json timing fields"},
        "timing_missing_fields": [],
    },
})
GEOMETRY_SHA256 = "74acd92d3318a03319e1098b10a70cb23adc5816509db727f52e7745fdafe229"
G_OUT = MODEL_ROOT / "outputs/ours_study1_g_paired"
TASK_DIR = MODEL_ROOT / "remote_jobs/ours_r1_g_paired/tasks"
BATCH_PATH = MODEL_ROOT / "remote_jobs/ours_r1_g_paired/batch_g_paired.json"
SYNC_MANIFEST = MODEL_ROOT / "remote_jobs/ours_r1_g_paired/sync_manifest.json"
G_CONFIG_YAML = MODEL_ROOT / "configs/ours_r1_g_paired/variants.yaml"
SCHEMA_PREFLIGHT_RECEIPT = "ours-study1-g-paired-preflight-receipt-v1"
SCHEMA_PREFLIGHT_VALIDATION = "ours-study1-g-paired-preflight-validation-v1"
SCHEMA_TASK = "ours-study1-g-paired-task-v1"
SCHEMA_TRAIN_RUN = "ours-study1-g-paired-run-manifest-v1"
SCHEMA_VAL_METRICS = "ours-study1-g-paired-val-metrics-v1"
SCHEMA_DIAGNOSTIC = "ours-study1-g-paired-diagnostic-report-v1"
SCHEMA_INCREMENT_SUMMARY = "ours-study1-g-paired-increment-summary-v1"
SCHEMA_AGGREGATE = "ours-study1-g-paired-aggregate-v1"
SCHEMA_PACKAGE = "ours-study1-g-paired-package-v1"
TEST_FIXTURE_MARKER = "TEST_FIXTURE.json"
GIT_DIRS = ("src/ours_r1_g_paired", "configs/ours_r1_g_paired", "server_ops/ours_r1_g_paired", "remote_jobs/ours_r1_g_paired")
RUNTIME_NAMES = (
    "__init__.py", "paths.py", "config.py", "models.py", "mechanisms.py", "data.py",
    "metrics.py", "training.py", "reload_check.py", "train_model.py", "run_task.py",
    "make_tasks.py", "diagnostics.py", "integrity.py", "g0_reference.py",
    "aggregate.py", "package_results.py", "verify_package.py", "preflight.py",
    "sync_manifest.py", "verify_sync.py", "local_acceptance.py", "timing.py", "reference_stats.py",
)
REUSED_DEPENDENCIES = (
    "processed/v3_loader.py",
    "src/ours_r1_g/__init__.py", "src/ours_r1_g/paths.py", "src/ours_r1_g/config.py",
    "src/ours_r1_g/models.py", "src/ours_r1_g/mechanisms.py", "src/ours_r1_g/data.py",
    "src/ours_r1_g/metrics.py", "src/ours_r1_g/reload_check.py",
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


def task_identity(variant, seed):
    return paired_task_id(variant, seed)


def code_identity():
    files = [MODEL_ROOT / "src/ours_r1_g_paired" / n for n in RUNTIME_NAMES]
    files += [MODEL_ROOT / rel for rel in REUSED_DEPENDENCIES]
    # server scripts and config files participating in production identity
    for rel in ("configs/ours_r1_g_paired/variants.yaml",) + tuple(
            f"server_ops/ours_r1_g_paired/{n}" for n in (
                "launch_tasks.py", "launch_diagnostics.py", "run_task.sh", "preflight.sh", "check_env.sh",
                "monitor.sh", "recover.sh", "diagnose.sh", "aggregate.sh",
                "collect_results.sh", "server_config.example.sh", "preflight_stop.sh")):
        p = MODEL_ROOT / rel
        if p.is_file():
            files.append(p)
    out = {}
    for p in sorted(set(files)):
        if not p.is_file():
            raise FileNotFoundError(f"missing paired G identity file: {p}")
        out[p.relative_to(MODEL_ROOT).as_posix()] = sha256_lf(p)
    return out


def code_identity_sha():
    return sha256_json(code_identity())

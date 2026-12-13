# =====================================================================
# THE MET - MODULAR PROJECT SOURCE
# File: pipeline/04_validation/leakage_safe_split_v2.py
# Recovered from accepted Kaggle execution cell 14.
# Purpose: Successful connected-component and object-ID leakage-safe split.
# Original execution logic preserved; paths/settings may be Kaggle-specific.
# =====================================================================
# ======================================================================

# =====================================================================
# THE MET - LEAKAGE SAFE DATASET SPLIT V2
#
# Fixed:
# - Robust column-name normalization.
# - Feature alignment using image_id.
# - Filename fallback.
# - Correct feature_row recovery.
# - Connected image-object grouping.
# - Leakage verification across all object IDs.
#
# Existing DINOv2 features are reused.
# No GPU inference.
# No feature extraction.
# No image modification.
# =====================================================================

import os
import re
import json
import numpy as np
import pandas as pd

from collections import defaultdict
from sklearn.model_selection import GroupShuffleSplit


# =====================================================================
# 1. PATHS
# =====================================================================

ROOT = "/kaggle/working/MET_EGYPTIAN_CENSUS_BULK"

MASTER_DIR = os.path.join(ROOT, "90_MASTER_DATASET")
FEATURE_DIR = os.path.join(ROOT, "120_DINOV2_FEATURE_EXTRACTION")

MASTER_PATH = os.path.join(
    MASTER_DIR, "112_MASTER_IMAGE_DATASET_V2.csv"
)

LINKS_PATH = os.path.join(
    MASTER_DIR, "114_IMAGE_OBJECT_LINKS_V2.csv"
)

SUCCESS_PATH = os.path.join(
    FEATURE_DIR, "125_DINOV2_SUCCESSFUL_FEATURES.csv"
)

INDEX_PATH = os.path.join(
    FEATURE_DIR, "122_DINOV2_FEATURE_INDEX.csv"
)

GLOBAL_PATH = os.path.join(
    FEATURE_DIR, "120_DINOV2_GLOBAL_FEATURES_FP16.npy"
)

SPATIAL_PATH = os.path.join(
    FEATURE_DIR, "121_DINOV2_SPATIAL_FEATURES_16X16_FP16.npy"
)

OUTPUT_DIR = os.path.join(
    ROOT, "130_LEAKAGE_SAFE_SPLIT"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)


# =====================================================================
# 2. LOAD INPUT FILES
# =====================================================================

print("=" * 75)
print("THE MET - LEAKAGE SAFE DATASET SPLIT V2")
print("=" * 75)

required = [
    MASTER_PATH,
    LINKS_PATH,
    SUCCESS_PATH,
    INDEX_PATH,
    GLOBAL_PATH,
    SPATIAL_PATH
]

for path in required:

    if not os.path.exists(path):
        raise FileNotFoundError(path)

master = pd.read_csv(
    MASTER_PATH,
    dtype=str,
    keep_default_na=False
)

links = pd.read_csv(
    LINKS_PATH,
    dtype=str,
    keep_default_na=False
)

successful = pd.read_csv(
    SUCCESS_PATH,
    dtype=str,
    keep_default_na=False
)

feature_index = pd.read_csv(
    INDEX_PATH,
    dtype=str,
    keep_default_na=False
)

global_features = np.load(
    GLOBAL_PATH,
    mmap_mode="r"
)

spatial_features = np.load(
    SPATIAL_PATH,
    mmap_mode="r"
)

print("\nPHASE 1 - LOADED DATA")

print("Master images:", len(master))
print("Image-object relationships:", len(links))
print("Successful feature records:", len(successful))
print("Feature index records:", len(feature_index))
print("Global feature shape:", global_features.shape)
print("Spatial feature shape:", spatial_features.shape)


# =====================================================================
# 3. ROBUST COLUMN DETECTION
# =====================================================================

def normalize_column(value):

    return re.sub(
        r"[^a-z0-9]",
        "",
        str(value).lower()
    )


def find_column(df, aliases):

    normalized = {
        normalize_column(col): col
        for col in df.columns
    }

    for alias in aliases:

        key = normalize_column(alias)

        if key in normalized:
            return normalized[key]

    return None


def require_column(df, aliases, table_name):

    col = find_column(df, aliases)

    if col is None:

        raise ValueError(
            f"Required column not found in {table_name}.\n"
            f"Expected one of: {aliases}\n"
            f"Available columns: {list(df.columns)}"
        )

    return col


# Master columns
MASTER_ID_COL = require_column(
    master,
    ["image_id"],
    "MASTER"
)

MASTER_FILENAME_COL = require_column(
    master,
    ["filename"],
    "MASTER"
)

MASTER_OBJECTS_COL = require_column(
    master,
    ["object_ids_json"],
    "MASTER"
)

MASTER_PRIMARY_COL = find_column(
    master,
    ["primary_object_id", "qc_object_id"]
)

# Relationships
LINK_IMAGE_COL = require_column(
    links,
    ["image_id"],
    "LINKS"
)

LINK_OBJECT_COL = require_column(
    links,
    ["objectID", "object_id"],
    "LINKS"
)

# Successful feature table
SUCCESS_ID_COL = find_column(
    successful,
    ["image_id"]
)

SUCCESS_FILENAME_COL = find_column(
    successful,
    ["filename", "file_name"]
)

SUCCESS_ROW_COL = find_column(
    successful,
    [
        "feature_row",
        "feature_index",
        "array_index",
        "row_index"
    ]
)

# Full feature index
INDEX_ID_COL = find_column(
    feature_index,
    ["image_id"]
)

INDEX_FILENAME_COL = find_column(
    feature_index,
    ["filename", "file_name"]
)

INDEX_ROW_COL = require_column(
    feature_index,
    [
        "feature_row",
        "feature_index",
        "array_index",
        "row_index"
    ],
    "FEATURE INDEX"
)

INDEX_STATUS_COL = find_column(
    feature_index,
    ["feature_status", "status"]
)

print("\nPHASE 2 - COLUMN RECOGNITION")

print("Master image ID:", MASTER_ID_COL)
print("Master filename:", MASTER_FILENAME_COL)
print("Master object IDs:", MASTER_OBJECTS_COL)

print("Success image ID:", SUCCESS_ID_COL)
print("Success filename:", SUCCESS_FILENAME_COL)
print("Success feature row:", SUCCESS_ROW_COL)

print("Index image ID:", INDEX_ID_COL)
print("Index filename:", INDEX_FILENAME_COL)
print("Index feature row:", INDEX_ROW_COL)

print("Index status:", INDEX_STATUS_COL)


# =====================================================================
# 4. NORMALIZE VALUES
# =====================================================================

def normalize_filename(value):

    value = str(value).strip().replace("\\", "/")

    return os.path.basename(value).casefold()


def normalize_id(value):

    value = str(value).strip()

    if value.lower() in {"", "nan", "none", "null"}:
        return ""

    if re.fullmatch(r"\d+\.0+", value):
        value = value.split(".")[0]

    return value


def parse_object_ids(value):

    if value is None:
        return []

    if isinstance(value, (list, tuple, set)):
        return sorted({
            normalize_id(x)
            for x in value
            if normalize_id(x)
        })

    text = str(value).strip()

    if not text or text.lower() in {"nan", "none", "null"}:
        return []

    try:

        parsed = json.loads(text)

        if isinstance(parsed, (list, tuple, set)):
            return parse_object_ids(parsed)

        if isinstance(parsed, dict):

            result = []

            for key, item in parsed.items():

                if normalize_column(key) in {
                    "objectid",
                    "objectids"
                }:
                    result.extend(parse_object_ids(item))

            return sorted(set(result))

    except Exception:
        pass

    # Fallback for serialized numeric object ID lists.
    found = re.findall(
        r"(?<!\d)\d{4,}(?!\d)",
        text
    )

    return sorted(set(found))


master["_image_key"] = master[
    MASTER_FILENAME_COL
].apply(normalize_filename)

master["_image_id_key"] = master[
    MASTER_ID_COL
].apply(normalize_id)

if master["_image_id_key"].duplicated().any():
    raise RuntimeError("Duplicate image IDs in master dataset.")

if master["_image_key"].duplicated().any():
    raise RuntimeError("Duplicate filenames in master dataset.")

master_by_image_id = {
    row["_image_id_key"]: row
    for _, row in master.iterrows()
}

master_by_filename = {
    row["_image_key"]: row
    for _, row in master.iterrows()
}

print("\nPHASE 3 - MASTER ID INDEX")
print("Unique master image IDs:", len(master_by_image_id))
print("Unique master filenames:", len(master_by_filename))


# =====================================================================
# 5. BUILD FEATURE ROW LOOKUP
# =====================================================================

print("\nPHASE 4 - FEATURE ALIGNMENT")

# The feature index identifies the row position in both .npy arrays.

feature_index["_feature_row"] = pd.to_numeric(
    feature_index[INDEX_ROW_COL],
    errors="coerce"
)

if feature_index["_feature_row"].isna().any():
    raise RuntimeError("Invalid feature_row values found.")

feature_index["_feature_row"] = (
    feature_index["_feature_row"].astype(int)
)

if INDEX_STATUS_COL is not None:

    feature_index["_status"] = (
        feature_index[INDEX_STATUS_COL]
        .astype(str)
        .str.upper()
    )

    feature_index = feature_index[
        feature_index["_status"] == "OK"
    ].copy()

print("Valid feature index rows:", len(feature_index))

if SUCCESS_ID_COL is not None:

    successful_keys = set(
        successful[SUCCESS_ID_COL]
        .apply(normalize_id)
    )

    if INDEX_ID_COL is not None:

        feature_index["_join_key"] = feature_index[
            INDEX_ID_COL
        ].apply(normalize_id)

        feature_index = feature_index[
            feature_index["_join_key"].isin(successful_keys)
        ].copy()

    else:

        raise RuntimeError(
            "Successful records have image_id, "
            "but feature index has no image_id."
        )

elif SUCCESS_FILENAME_COL is not None:

    successful_keys = set(
        successful[SUCCESS_FILENAME_COL]
        .apply(normalize_filename)
    )

    if INDEX_FILENAME_COL is None:
        raise RuntimeError("Feature index has no filename column.")

    feature_index["_join_key"] = feature_index[
        INDEX_FILENAME_COL
    ].apply(normalize_filename)

    feature_index = feature_index[
        feature_index["_join_key"].isin(successful_keys)
    ].copy()

else:

    raise RuntimeError(
        "No valid join key found in successful feature table."
    )


# Each feature row must occur once.
if feature_index["_feature_row"].duplicated().any():
    raise RuntimeError("Duplicate feature row indices detected.")

if not feature_index["_feature_row"].between(
    0,
    global_features.shape[0] - 1
).all():
    raise RuntimeError("Feature row outside global feature array.")

if spatial_features.shape[0] != global_features.shape[0]:
    raise RuntimeError("Global/spatial feature array counts differ.")

if len(feature_index) != len(successful):
    raise RuntimeError(
        "Successful feature count does not match the feature index "
        f"after filtering: {len(feature_index)} vs {len(successful)}."
    )


# =====================================================================
# 6. MAP EACH FEATURE TO MASTER IMAGE
# =====================================================================

feature_records = []

for _, feature_row in feature_index.iterrows():

    # Prefer stable image_id matching.
    master_row = None

    if INDEX_ID_COL is not None:

        image_id = normalize_id(
            feature_row[INDEX_ID_COL]
        )

        master_row = master_by_image_id.get(image_id)

    # Filename fallback.
    if master_row is None and INDEX_FILENAME_COL is not None:

        filename = normalize_filename(
            feature_row[INDEX_FILENAME_COL]
        )

        master_row = master_by_filename.get(filename)

    if master_row is None:

        raise RuntimeError(
            "Feature image does not exist in master dataset."
        )

    component_key = master_row["_image_id_key"]

    feature_records.append({

        "image_id": component_key,

        "filename": master_row["_image_key"],

        "feature_row": int(feature_row["_feature_row"]),

        "primary_object_id": normalize_id(
            master_row.get(MASTER_PRIMARY_COL, "")
            if MASTER_PRIMARY_COL is not None else ""
        ),

        "object_ids_json": master_row[MASTER_OBJECTS_COL]

    })


features_df = pd.DataFrame(feature_records)

features_df = features_df.drop_duplicates(
    subset=["image_id"]
).reset_index(drop=True)

if len(features_df) != len(successful):
    raise RuntimeError(
        "Feature-to-master alignment produced duplicates or missing images."
    )

if features_df["feature_row"].duplicated().any():
    raise RuntimeError(
        "Multiple images point to the same feature array row."
    )

print("Successfully aligned feature records:", len(features_df))


# =====================================================================
# 7. BUILD CONNECTED COMPONENTS
# =====================================================================

print("\nPHASE 5 - CONNECTED IMAGE-OBJECT GRAPH")

parent = {}
rank = {}


def add_node(node):

    if node not in parent:

        parent[node] = node
        rank[node] = 0


def find(node):

    if parent[node] != node:
        parent[node] = find(parent[node])

    return parent[node]


def union(a, b):

    add_node(a)
    add_node(b)

    root_a = find(a)
    root_b = find(b)

    if root_a == root_b:
        return

    if rank[root_a] < rank[root_b]:
        root_a, root_b = root_b, root_a

    parent[root_b] = root_a

    if rank[root_a] == rank[root_b]:
        rank[root_a] += 1


# Add every image, including the 20 not used in feature extraction.
for _, row in master.iterrows():

    image_id = normalize_id(
        row[MASTER_ID_COL]
    )

    image_node = ("IMAGE", image_id)

    add_node(image_node)

    ids = set(
        parse_object_ids(
            row[MASTER_OBJECTS_COL]
        )
    )

    # Include QC primary IDs as additional linkage constraints.
    # This prevents leakage if the QC ID differs from segmentation IDs.
    if MASTER_PRIMARY_COL is not None:

        primary = normalize_id(
            row[MASTER_PRIMARY_COL]
        )

        if primary:
            ids.add(primary)

    for object_id in ids:

        object_node = ("OBJECT", object_id)

        union(
            image_node,
            object_node
        )


# Include all explicit relationship table associations.
# This is a second safeguard against missing multi-object links.

for _, row in links.iterrows():

    image_id = normalize_id(
        row[LINK_IMAGE_COL]
    )

    object_id = normalize_id(
        row[LINK_OBJECT_COL]
    )

    if image_id in master_by_image_id and object_id:

        union(
            ("IMAGE", image_id),
            ("OBJECT", object_id)
        )


# Resolve components.
component_to_images = defaultdict(list)
component_to_objects = defaultdict(set)

for _, row in master.iterrows():

    image_id = normalize_id(
        row[MASTER_ID_COL]
    )

    root = find(
        ("IMAGE", image_id)
    )

    component_to_images[root].append(image_id)

    ids = set(
        parse_object_ids(
            row[MASTER_OBJECTS_COL]
        )
    )

    if MASTER_PRIMARY_COL is not None:

        primary = normalize_id(
            row[MASTER_PRIMARY_COL]
        )

        if primary:
            ids.add(primary)

    component_to_objects[root].update(ids)


components = []

image_to_component = {}

for number, (root, images) in enumerate(
    component_to_images.items(),
    start=1
):

    component_id = f"COMP_{number:05d}"

    for image_id in images:

        image_to_component[image_id] = component_id

    components.append({

        "component_id": component_id,

        "image_count": len(images),

        "object_count": len(component_to_objects[root]),

        "image_ids": json.dumps(images),

        "object_ids": json.dumps(
            sorted(component_to_objects[root])
        )

    })

components_df = pd.DataFrame(components)

print("Total connected components:", len(components_df))

print(
    "Largest component:",
    components_df["image_count"].max()
)

print(
    "Images represented in components:",
    sum(components_df["image_count"])
)


# =====================================================================
# 8. ATTACH COMPONENTS TO FEATURES
# =====================================================================

print("\nPHASE 6 - ATTACHING COMPONENT IDS")

features_df["component_id"] = features_df[
    "image_id"
].map(image_to_component)

if features_df["component_id"].isna().any():

    raise RuntimeError(
        "Some feature images have no connected component."
    )

print(
    "Feature images with components:",
    features_df["component_id"].nunique()
)

if features_df["component_id"].nunique() < 3:

    raise RuntimeError(
        "Not enough independent components for a three-way split."
    )


# =====================================================================
# 9. GROUPED TRAIN / VALIDATION / TEST SPLIT
# =====================================================================

print("\nPHASE 7 - GROUPED SPLITTING")

X = np.arange(len(features_df))

groups = features_df[
    "component_id"
].values

# Test: approximately 15% of feature images.
split_1 = GroupShuffleSplit(
    n_splits=1,
    test_size=0.15,
    random_state=42
)

train_val_idx, test_idx = next(
    split_1.split(
        X,
        groups=groups
    )
)

# Validation: approximately 15% of the original dataset.
validation_fraction = 0.15 / 0.85

split_2 = GroupShuffleSplit(
    n_splits=1,
    test_size=validation_fraction,
    random_state=42
)

train_relative, validation_relative = next(
    split_2.split(
        train_val_idx,
        groups=groups[train_val_idx]
    )
)

train_idx = train_val_idx[train_relative]

validation_idx = train_val_idx[validation_relative]

features_df["split"] = ""

features_df.loc[train_idx, "split"] = "train"

features_df.loc[validation_idx, "split"] = "validation"

features_df.loc[test_idx, "split"] = "test"

if (features_df["split"] == "").any():

    raise RuntimeError(
        "Unassigned feature records detected."
    )


# =====================================================================
# 10. STRICT LEAKAGE CHECK
# =====================================================================

print("\nPHASE 8 - LEAKAGE VERIFICATION")


def collect_objects(frame):

    result = set()

    for value in frame["object_ids_json"]:

        result.update(
            parse_object_ids(value)
        )

    result.update({

        normalize_id(value)

        for value in frame["primary_object_id"]

        if normalize_id(value)

    })

    return result


split_groups = {

    name: set(
        features_df.loc[
            features_df["split"] == name,
            "component_id"
        ]
    )

    for name in ["train", "validation", "test"]

}

assert split_groups["train"].isdisjoint(
    split_groups["validation"]
)

assert split_groups["train"].isdisjoint(
    split_groups["test"]
)

assert split_groups["validation"].isdisjoint(
    split_groups["test"]
)


split_objects = {

    name: collect_objects(
        features_df[
            features_df["split"] == name
        ]
    )

    for name in ["train", "validation", "test"]

}

train_val_overlap = (
    split_objects["train"] &
    split_objects["validation"]
)

train_test_overlap = (
    split_objects["train"] &
    split_objects["test"]
)

val_test_overlap = (
    split_objects["validation"] &
    split_objects["test"]
)

if any([
    train_val_overlap,
    train_test_overlap,
    val_test_overlap
]):

    raise RuntimeError(
        "Object leakage detected. Split not accepted."
    )

print("Component separation: PASSED")

print("Object ID separation: PASSED")

print("Train/Validation overlap:", len(train_val_overlap))

print("Train/Test overlap:", len(train_test_overlap))

print("Validation/Test overlap:", len(val_test_overlap))


# =====================================================================
# 11. GENERATE SPLIT REPORT
# =====================================================================

print("\nPHASE 9 - SPLIT STATISTICS")

split_statistics = {}

for name in ["train", "validation", "test"]:

    subset = features_df[
        features_df["split"] == name
    ]

    split_statistics[name] = {

        "images": int(len(subset)),

        "percentage": round(
            len(subset) / len(features_df) * 100,
            2
        ),

        "components": int(
            subset["component_id"].nunique()
        ),

        "primary_object_ids": int(
            subset["primary_object_id"].nunique()
        ),

        "linked_object_ids": int(
            len(split_objects[name])
        )

    }

    print(
        f"{name.upper():12s}",
        f"Images: {len(subset):4d}",
        f"| Components: {split_statistics[name]['components']}",
        f"| Objects: {split_statistics[name]['linked_object_ids']}"
    )


# =====================================================================
# 12. SAVE MANIFESTS
# =====================================================================

print("\nPHASE 10 - SAVING SPLIT FILES")

SPLIT_FILE = os.path.join(
    OUTPUT_DIR,
    "130_DINOV2_LEAKAGE_SAFE_SPLIT_V2.csv"
)

COMPONENT_FILE = os.path.join(
    OUTPUT_DIR,
    "131_CONNECTED_COMPONENT_AUDIT_V2.csv"
)

SUMMARY_FILE = os.path.join(
    OUTPUT_DIR,
    "132_LEAKAGE_SAFE_SPLIT_SUMMARY_V2.json"
)

features_df = features_df.sort_values(
    "feature_row"
).reset_index(drop=True)

features_df.to_csv(
    SPLIT_FILE,
    index=False,
    encoding="utf-8-sig"
)

components_df.to_csv(
    COMPONENT_FILE,
    index=False,
    encoding="utf-8-sig"
)

# Also save separate manifests for convenient downstream loading.
for name in ["train", "validation", "test"]:

    subset = features_df[
        features_df["split"] == name
    ].copy()

    subset.to_csv(
        os.path.join(
            OUTPUT_DIR,
            f"133_{name.upper()}_IMAGES.csv"
        ),
        index=False,
        encoding="utf-8-sig"
    )


# =====================================================================
# 13. FINAL SUMMARY
# =====================================================================

summary = {

    "project": "THE MET EGYPTIAN ART ANOMALY DETECTION",

    "phase": "LEAKAGE SAFE DATASET SPLIT",

    "backbone": "DINOv2 ViT-B/14",

    "feature_extraction_repeated": False,

    "total_feature_images": int(len(features_df)),

    "global_feature_shape": list(global_features.shape),

    "spatial_feature_shape": list(spatial_features.shape),

    "connected_components": int(len(components_df)),

    "largest_component_images": int(
        components_df["image_count"].max()
    ),

    "split_method": "GroupShuffleSplit",

    "grouping_method": "Connected image-object components",

    "random_state": 42,

    "splits": split_statistics,

    "leakage_verification": {

        "component_overlap": 0,

        "object_id_train_validation_overlap": 0,

        "object_id_train_test_overlap": 0,

        "object_id_validation_test_overlap": 0,

        "status": "PASSED"

    },

    "feature_arrays_modified": False,

    "source_images_modified": False,

    "new_images_downloaded": False

}

with open(
    SUMMARY_FILE,
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        summary,
        f,
        ensure_ascii=False,
        indent=4
    )


# =====================================================================
# 14. FINAL REPORT
# =====================================================================

print("\n" + "=" * 75)

print("THE MET - LEAKAGE SAFE SPLIT COMPLETED")

print("=" * 75)

for key, value in summary.items():

    print(f"{key}: {value}")

print("\nOUTPUT DIRECTORY:")
print(OUTPUT_DIR)

print("\nMain manifest:")
print(SPLIT_FILE)

print("\nComponent audit:")
print(COMPONENT_FILE)

print("\nFinal summary:")
print(SUMMARY_FILE)

print("\nDINOv2 features were reused without recomputation.")

print("=" * 75)

# ======================================================================

"""
Combined LBP + GLCM Feature Extraction for Diabetic Retinopathy Classification
================================================================================
Modified: Fuses LBP (10 rotation-invariant uniform bins) + GLCM (4 statistical parameters)
         into a single 14-dimensional feature vector per image.

Folder structure expected:
    Any flat folder of images (no subfolders needed):
        train/
            1ae8c165fd53.png
            1b8ad0afe9fb.png
            ...
        test/
            xxxx.png
            ...
        val/
            xxxx.png
            ...

    A CSV/Excel label file with at least two columns:
        - image filename (or full path — configurable via --filename_col)
        - label column (0-4)

    Example CSV:
        image_name,   diagnosis
        1ae8c165fd53, 0
        1b8ad0afe9fb, 2
        ...

Usage:
    # Extract features for train split
    python feature_extraction.py \
        --image_dir   ./train \
        --label_file  ./train_labels.csv \
        --filename_col image_name \
        --label_col    diagnosis \
        --output       train_features.csv

    # Extract features for test/val split (no labels needed)
    python feature_extraction.py \
        --image_dir  ./test \
        --output     test_features.csv

    # Quick sanity check on a single image
    python feature_extraction.py --demo path/to/image.png
"""

import os
import argparse
import numpy as np
import pandas as pd
from PIL import Image
from skimage.feature import local_binary_pattern, graycomatrix, graycoprops
from tqdm import tqdm


# ──────────────────────────────────────────────────────────────
# LBP Configuration
# ──────────────────────────────────────────────────────────────
LBP_RADIUS   = 1          # radius of circular neighbourhood
LBP_N_POINTS = 8          # number of neighbours  (8 * radius)
LBP_METHOD   = 'uniform'  # Rotation-invariant uniform patterns for P=8
LBP_N_BINS   = 10         # FIX: Changed from 59 to 10

# ──────────────────────────────────────────────────────────────
# GLCM Configuration
# ──────────────────────────────────────────────────────────────
GLCM_DISTANCES = [1]
GLCM_ANGLES    = [0, np.pi/4, np.pi/2, 3*np.pi/4]   # 4 directions, averaged for rotation invariance
GLCM_LEVELS    = 256
GLCM_PROPS     = ['contrast', 'homogeneity', 'energy', 'correlation']

# ──────────────────────────────────────────────────────────────
# Image size (must match your preprocessed images)
# ──────────────────────────────────────────────────────────────
IMAGE_SIZE = (100, 100)

# Supported image extensions
IMG_EXTS = {'.png', '.jpg', '.jpeg', '.bmp', '.tiff', '.tif'}


# ══════════════════════════════════════════════════════════════
# Core feature extraction functions
# ══════════════════════════════════════════════════════════════

def extract_lbp_features(gray_img: np.ndarray) -> np.ndarray:
    """
    Normalised LBP histogram with 10 uniform bins -> shape (10,)
    """
    lbp = local_binary_pattern(gray_img, LBP_N_POINTS, LBP_RADIUS, LBP_METHOD)
    # FIX: range adjusted to (0, LBP_N_BINS) for 10 exact bins
    hist, _ = np.histogram(lbp.ravel(), bins=LBP_N_BINS,
                           range=(0, LBP_N_BINS), density=True)
    return hist.astype(np.float32)


def extract_glcm_features(gray_img: np.ndarray) -> np.ndarray:
    """
    GLCM Haralick statistics averaged over 4 angles -> shape (4,)
    Order: [contrast, homogeneity, energy, correlation]
    """
    glcm = graycomatrix(
        gray_img,
        distances=GLCM_DISTANCES,
        angles=GLCM_ANGLES,
        levels=GLCM_LEVELS,
        symmetric=True,
        normed=True
    )
    features = [float(np.mean(graycoprops(glcm, prop))) for prop in GLCM_PROPS]
    return np.array(features, dtype=np.float32)


def extract_combined_features(gray_img: np.ndarray) -> np.ndarray:
    """
    LBP (10-d) + GLCM (4-d) -> combined feature vector of shape (14,)
    """
    return np.concatenate([
        extract_lbp_features(gray_img),    # indices 0-9
        extract_glcm_features(gray_img)    # indices 10-13
    ])


def load_image(image_path: str):
    """
    Load image -> grayscale uint8 numpy array at IMAGE_SIZE.
    Your images are already 50x50 grayscale, so this is just a safety net.
    Returns None on failure.
    """
    try:
        img = Image.open(image_path).convert('L')
        img = img.resize(IMAGE_SIZE, Image.LANCZOS)
        return np.array(img, dtype=np.uint8)
    except Exception as e:
        print(f"  [WARNING] Could not load {image_path}: {e}")
        return None


# ══════════════════════════════════════════════════════════════
# Label loading helper
# ══════════════════════════════════════════════════════════════

def load_label_map(label_file: str,
                   filename_col: str,
                   label_col: str) -> dict:
    """
    Read a CSV or Excel label file and return a dict:
        { 'bare_filename_without_extension' : label_int }

    Handles filenames with or without extensions, and full paths.
    """
    ext = os.path.splitext(label_file)[1].lower()
    if ext in {'.xlsx', '.xls'}:
        df = pd.read_excel(label_file)
    else:
        df = pd.read_csv(label_file)

    # Normalise: keep only the stem (no extension, no directory)
    df[filename_col] = (
        df[filename_col]
        .astype(str)
        .apply(lambda x: os.path.splitext(os.path.basename(x.strip()))[0])
    )

    label_map = dict(zip(df[filename_col], df[label_col].astype(int)))
    print(f"  Loaded {len(label_map)} labels from '{label_file}'")
    return label_map


# ══════════════════════════════════════════════════════════════
# Main extraction pipeline
# ══════════════════════════════════════════════════════════════

def extract_features_from_folder(image_dir: str,
                                  label_map: dict = None) -> pd.DataFrame:
    """
    Walk a flat image folder, extract 14-d features for every image,
    and return a DataFrame.

    Columns:
        lbp_0 ... lbp_9 | glcm_contrast | glcm_homogeneity |
        glcm_energy | glcm_correlation | label (if labels given) | filename
    """
    all_files = sorted([
        f for f in os.listdir(image_dir)
        if os.path.splitext(f)[1].lower() in IMG_EXTS
    ])

    if not all_files:
        raise ValueError(f"No image files found in '{image_dir}'. "
                         f"Supported extensions: {IMG_EXTS}")

    print(f"\n  Found {len(all_files)} images in '{image_dir}'")

    lbp_cols  = [f'lbp_{i}'  for i in range(LBP_N_BINS)]
    glcm_cols = [f'glcm_{p}' for p in GLCM_PROPS]

    records       = []
    skipped       = 0
    label_missing = 0

    for fname in tqdm(all_files, desc="  Extracting features"):
        fpath = os.path.join(image_dir, fname)
        gray  = load_image(fpath)

        if gray is None:
            skipped += 1
            continue

        features = extract_combined_features(gray)   # (14,)
        stem     = os.path.splitext(fname)[0]        # filename without extension

        row = list(features)   # 14 floats

        if label_map is not None:
            label = label_map.get(stem, None)
            if label is None:
                label_missing += 1
            row.append(label)

        row.append(fname)
        records.append(row)

    # Assemble DataFrame
    cols = lbp_cols + glcm_cols
    if label_map is not None:
        cols += ['label']
    cols += ['filename']

    df = pd.DataFrame(records, columns=cols)

    # ── Summary ────────────────────────────────────────────────
    print(f"\n  Done! Extracted features for {len(df)} images")
    if skipped:
        print(f"  WARNING - Skipped (load error): {skipped} images")
    if label_map is not None:
        if label_missing:
            print(f"  WARNING - Label not found in CSV: {label_missing} images (set to NaN)")
        print(f"\n  Class distribution (label : count):")
        print(df['label'].value_counts().sort_index().to_string())

    return df


# ══════════════════════════════════════════════════════════════
# Single-image demo / sanity check
# ══════════════════════════════════════════════════════════════

def demo_single_image(image_path: str):
    gray = load_image(image_path)
    if gray is None:
        print("Could not load image.")
        return

    features = extract_combined_features(gray)
    print(f"\nFeature vector shape : {features.shape}")   # should be (14,)
    print(f"\nLBP features [0:9]   : {np.round(features[:10], 4)} ...")
    print(f"\nGLCM features [10:13]:")
    for prop, val in zip(GLCM_PROPS, features[10:]):
        print(f"  {prop:15s}: {val:.6f}")


# ══════════════════════════════════════════════════════════════
# CLI
# ══════════════════════════════════════════════════════════════

if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Combined LBP+GLCM (14-d) feature extraction — flat folder'
    )

    parser.add_argument('--image_dir',    type=str, default=None,
                        help='Flat folder of images (train / test / val)')
    parser.add_argument('--label_file',   type=str, default=None,
                        help='CSV or Excel file with filename->label mapping '
                             '(omit for unlabelled test/val sets)')
    parser.add_argument('--filename_col', type=str, default='image_name',
                        help='Column name for filenames in label_file  (default: image_name)')
    parser.add_argument('--label_col',    type=str, default='diagnosis',
                        help='Column name for labels in label_file     (default: diagnosis)')
    parser.add_argument('--output',       type=str, default='features.csv',
                        help='Output CSV path                          (default: features.csv)')
    parser.add_argument('--demo',         type=str, default=None,
                        help='Path to a single image for a quick sanity check')

    args = parser.parse_args()

    if args.demo:
        demo_single_image(args.demo)

    elif args.image_dir:
        print("=" * 60)
        print("  LBP + GLCM Combined Feature Extraction")
        print(f"  Image dir  : {args.image_dir}")
        print(f"  Label file : {args.label_file or '(none — unlabelled split)'}")
        print(f"  Output     : {args.output}")
        print(f"  Vector dim : {LBP_N_BINS} (LBP) + 4 (GLCM) = 14")
        print("=" * 60)

        label_map = None
        if args.label_file:
            label_map = load_label_map(args.label_file,
                                       args.filename_col,
                                       args.label_col)

        df = extract_features_from_folder(args.image_dir, label_map)
        df.to_csv(args.output, index=False)
        print(f"\n  Saved -> '{args.output}'  ({len(df)} rows x {len(df.columns)} cols)")

    else:
        print(__doc__)
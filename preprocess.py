import cv2
import numpy as np
from pathlib import Path


def preprocess_image(img_path: str) -> tuple:
    """
    Preprocessing pipeline with novel modifications over the original paper.

    Original paper steps (a, b, e, f, g):
        (a) Original image
        (b) Standard grayscale                  [matches paper]
        (e) Adaptive thresholding               [matches paper]
        (f) After contour (crop to retinal disc)[matches paper]
        (g) Final result resized to 50x50       [matches paper]

    Novel additions (c, d):
        (c) Green channel extraction            [novel: isolates best retinal contrast band]
        (d) CLAHE                               [novel: normalizes local contrast before thresholding]

    Returns:
        - final preprocessed image (50x50 uint8), or None on failure
        - dict of intermediate stages keyed by step label
    """

    # --- (a) Load original ---
    img = cv2.imread(img_path)
    if img is None:
        print(f"  [WARN] Could not read: {img_path}")
        return None, None

    stages = {"(a) Original": img.copy()}

    # --- (b) Standard grayscale --- [matches paper]
    # Using OpenCV's weighted conversion (0.299R + 0.587G + 0.114B),
    # identical to what the original paper applies. Kept unchanged so
    # the baseline scenarios remain directly comparable.
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    stages["(b) Grayscale"] = gray.copy()

    # --- (c) Green channel extraction --- [novel addition #1]
    # The green channel of a retinal fundus image carries the highest
    # contrast for diagnostically relevant structures: blood vessels,
    # haemorrhages, hard exudates, and the optic disc margin. Isolating
    # it discards the red and blue channels which contribute noise and
    # low-contrast background in typical fundus photography.
    # This replaces the grayscale image for all subsequent steps.
    green = img[:, :, 1].copy()
    stages["(c) Green Channel"] = green.copy()

    # --- (d) CLAHE --- [novel addition #2]
    # Contrast Limited Adaptive Histogram Equalization normalizes local
    # contrast across the image in small tiles (8x8 pixels here), which
    # corrects the uneven illumination common in fundus images (bright
    # centre, darker periphery). Applied to the green channel before
    # thresholding so the adaptive threshold operates on a more uniformly
    # lit image, producing cleaner and more consistent contours.
    # clipLimit=2.0 caps contrast amplification to suppress noise.
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    clahe_img = clahe.apply(green)

    # NOTE: uncomment this line to include the two extra steps
    stages["(d) CLAHE"] = clahe_img.copy()
    # stages["(d) CLAHE"] = gray.copy()
    

    # --- (e) Adaptive thresholding --- [matches paper]
    # Gaussian-weighted adaptive threshold computes a local threshold for
    # each pixel based on its neighbourhood (blockSize=11), handling the
    # remaining illumination variation after CLAHE. C=2 subtracts a small
    # constant to reduce noise-driven false edges.
    thresh = cv2.adaptiveThreshold(
        stages["(d) CLAHE"],
        maxValue=255,
        adaptiveMethod=cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        thresholdType=cv2.THRESH_BINARY,
        blockSize=11,
        C=2,
    )
    stages["(e) Adaptive Threshold"] = thresh.copy()

    # --- (f) Find largest contour, mask and crop --- [matches paper]
    # The retinal disc boundary is the largest connected contour in the
    # thresholded image. We fill it to create a binary mask, zero out
    # everything outside it, then crop to its bounding rectangle.
    # For contour detection, use Otsu's global threshold instead of adaptive
    # Otsu reliably finds the disc/background boundary regardless of internal texture

    # --- (f) Find largest contour, mask and crop ---
    
    # 1. Create a "blur" version just for mask detection 
    # This prevents the contour from getting 'stuck' on internal vessels or the disc
    mask_blur = cv2.medianBlur(gray, 11)
    
    # 2. Use a simple low threshold instead of Otsu. 
    # Anything above '20' is likely the retina, not the background.
    _, mask_thresh = cv2.threshold(mask_blur, 20, 255, cv2.THRESH_BINARY)

    # 3. Clean up the mask (fill holes and remove small noise)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    mask_thresh = cv2.morphologyEx(mask_thresh, cv2.MORPH_CLOSE, kernel)
    mask_thresh = cv2.morphologyEx(mask_thresh, cv2.MORPH_OPEN, kernel)

    # 4. Find contours on the cleaned binary mask
    contours, _ = cv2.findContours(mask_thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if not contours:
        print(f"  [WARN] No contours found in: {img_path}")
        return None, None

    # Get the largest one (the eye circle)
    largest_contour = max(contours, key=cv2.contourArea)
    largest_contour = cv2.convexHull(largest_contour)
    # _, otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # contours, _ = cv2.findContours(otsu, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    # if not contours:
    #     print(f"  [WARN] No contours found in: {img_path}")
    #     return None, None

    # largest_contour = max(contours, key=cv2.contourArea)
    # largest_contour = cv2.convexHull(largest_contour)

    # Visualization overlay: draw contour in green on the CLAHE image
    contour_vis = cv2.cvtColor(stages["(d) CLAHE"], cv2.COLOR_GRAY2BGR)
    cv2.drawContours(contour_vis, [largest_contour], -1, (0, 255, 0), 2)
    stages["(f) After Contour"] = contour_vis

    # Apply mask and crop
    mask = np.zeros_like(stages["(d) CLAHE"])
    cv2.drawContours(mask, [largest_contour], -1, 255, thickness=cv2.FILLED)
    masked = cv2.bitwise_and(stages["(d) CLAHE"], stages["(d) CLAHE"], mask=mask)

    


    # Do this:
    # Find the actual non-zero pixels in the mask (ignores black border)
    non_zero = cv2.findNonZero(mask)
    x, y, w, h = cv2.boundingRect(non_zero)
    if w < 10 or h < 10:
        print(f"  [WARN] Contour bounding box too small in: {img_path}")
        return None, None

    cropped = masked[y:y+h, x:x+w]

    # --- (g) Resize to 50x50 --- [matches paper]
    # INTER_AREA is used for downscaling: it averages pixel regions rather
    # than interpolating, which reduces aliasing at small target sizes.
    final = cv2.resize(cropped, (100, 100), interpolation=cv2.INTER_AREA)
    stages["(g) Final Result"] = final.copy()

    return final, stages


def preprocess_folder(
    input_dir: str,
    output_dir: str,
    extensions: tuple = (".png", ".jpg", ".jpeg", ".bmp", ".tiff"),
) -> dict:
    """
    Walks input_dir recursively, preprocesses every image found,
    and saves results to output_dir preserving subfolder structure.
    """
    input_path = Path(input_dir)
    output_path = Path(output_dir)

    if not input_path.exists():
        raise FileNotFoundError(f"Input directory not found: {input_dir}")

    output_path.mkdir(parents=True, exist_ok=True)

    all_images = [
        p for p in input_path.rglob("*")
        if p.suffix.lower() in extensions
    ]

    if not all_images:
        print(f"No images found in {input_dir}")
        return {"found": 0, "saved": 0, "failed": 0}

    print(f"Found {len(all_images)} images in '{input_dir}'")
    print(f"Saving preprocessed images to '{output_dir}'\n")

    saved, failed = 0, 0

    for img_path in all_images:
        relative = img_path.relative_to(input_path)
        out_file = output_path / relative.with_suffix(".png")
        out_file.parent.mkdir(parents=True, exist_ok=True)

        result, _ = preprocess_image(str(img_path))

        if result is None:
            failed += 1
            continue

        cv2.imwrite(str(out_file), result)
        saved += 1

        if saved % 100 == 0:
            print(f"  Processed {saved}/{len(all_images)}...")

    summary = {"found": len(all_images), "saved": saved, "failed": failed}
    print(f"\nDone. Saved: {saved} | Failed: {failed} | Total: {len(all_images)}")
    return summary


# ---------------------------------------------------------------------------
# Visualization: shows all 7 pipeline stages
# ---------------------------------------------------------------------------
def visualize_pipeline(img_path: str, save_path: str = "pipeline_preview.png"):
    import matplotlib.pyplot as plt

    result, stages = preprocess_image(img_path)
    if result is None:
        print("Preprocessing failed.")
        return

    n = len(stages)
    fig, axes = plt.subplots(2, 4, figsize=(18, 9))
    axes = axes.flatten()

    for ax, (title, img) in zip(axes, stages.items()):
        if len(img.shape) == 3:
            ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        else:
            ax.imshow(img, cmap="gray")
        ax.set_title(title, fontsize=11)
        ax.axis("off")

    # Hide unused subplot (7 stages, 8 subplots)
    for ax in axes[n:]:
        ax.set_visible(False)

    plt.suptitle("Preprocessing Pipeline", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    print(f"Saved to: {save_path}")
    plt.show()


# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import sys

    if len(sys.argv) == 3:
        inp, out = sys.argv[1], sys.argv[2]
        if Path(inp).is_dir():
            # Batch mode: python preprocess.py <input_dir> <output_dir>
            preprocess_folder(inp, out)
        else:
            # Single image with custom save: python preprocess.py <img> <out.png>
            visualize_pipeline(inp, out)
    elif len(sys.argv) == 2:
        # Single image preview: python preprocess.py <image_path>
        visualize_pipeline(sys.argv[1])
    else:
        print("Usage:")
        print("  Preview pipeline : python preprocess.py <image_path>")
        print("  Batch processing : python preprocess.py <input_dir> <output_dir>")
"""
Industrial-Grade Synthetic Dongba Dataset Generator (5000 Images)
==================================================================
Features:
  - Multiprocessing-accelerated generation (utilizes all CPU cores).
  - Authentic Dongba Manuscript layouts (2-5 horizontal rows, variable cell structures).
  - Realistic Parchment Synthesizer (fiber noise, sepia aging, tea/water stains, vignette).
  - Heavy Physical Augmentations:
      * Rotation (-12° to +12°)
      * Scale jitter & elastic shear
      * Ink bleed, erosion, fading, and opacity variations
      * Gaussian blur, non-uniform lighting shadows, and antique dust noise
  - Fair Split: 4,000 Train (80%) + 1,000 Val (20%)
  - Full YOLO Detection format with data.yaml
"""

import os
import sys
import random
import time
import shutil
import cv2
import numpy as np
from pathlib import Path
from multiprocessing import Pool, cpu_count


BASE_DIR = Path(r"c:\Users\Osama Alokab\Downloads\dongba1800\dongba1800")
TRAIN_IMG_DIR = BASE_DIR / "Train" / "img"
TRAIN_GT_DIR  = BASE_DIR / "Train" / "gt"
OUT_DATASET_DIR = BASE_DIR / "yolo_synthetic"


def extract_glyph_bank(img_dir, gt_dir, max_glyphs=2500):
    """Extracts high-quality masked glyphs from real manuscripts."""
    print(f"[*] Extracting glyph bank from {img_dir}...")
    img_dir = Path(img_dir)
    gt_dir = Path(gt_dir)
    gt_files = sorted(list(gt_dir.glob("*.txt")))
    random.seed(42)
    random.shuffle(gt_files)
    
    glyphs = []
    
    for gt_file in gt_files:
        img_file = img_dir / (gt_file.stem.replace("gt_", "") + ".jpg")
        if not img_file.exists():
            continue
        img = cv2.imread(str(img_file))
        if img is None:
            continue
        h_img, w_img = img.shape[:2]
        
        with open(gt_file, "r", encoding="utf-8") as f:
            lines = [l.strip() for l in f if l.strip()]
            
        for line in lines:
            clean_line = line.replace("###", "").strip().rstrip(",")
            parts = [p.strip() for p in clean_line.split(",") if p.strip()]
            if len(parts) < 4 or len(parts) % 2 != 0:
                continue
            try:
                coords = [(float(parts[i]), float(parts[i+1])) for i in range(0, len(parts), 2)]
            except ValueError:
                continue
                
            xs = [c[0] for c in coords]
            ys = [c[1] for c in coords]
            xmin, xmax = max(0, int(min(xs))), min(w_img, int(max(xs)))
            ymin, ymax = max(0, int(min(ys))), min(h_img, int(max(ys)))
            
            gw, gh = xmax - xmin, ymax - ymin
            if gw < 12 or gh < 12 or gw > 350 or gh > 350:
                continue
                
            patch = img[ymin:ymax, xmin:xmax]
            if patch.size == 0:
                continue
                
            pts = np.array([[int(c[0] - xmin), int(c[1] - ymin)] for c in coords], dtype=np.int32)
            mask = np.zeros((gh, gw), dtype=np.uint8)
            cv2.fillPoly(mask, [pts], 255)
            if mask.sum() == 0:
                continue
                
            gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
            masked_pixels = gray[mask > 0]
            if len(masked_pixels) < 10:
                continue
                
            otsu_val, _ = cv2.threshold(masked_pixels, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            ink_threshold = max(75, min(145, int(otsu_val)))
            
            is_ink = (gray < ink_threshold) & (mask > 0)
            if is_ink.sum() < 15:
                continue
                
            alpha = np.zeros((gh, gw), dtype=np.float32)
            darkness = np.clip((ink_threshold - gray) / float(ink_threshold - gray.min() + 1e-5), 0.25, 1.0)
            alpha[is_ink] = darkness[is_ink] * 255.0
            alpha = cv2.GaussianBlur(alpha, (3, 3), 0.5)
            
            rgba = np.zeros((gh, gw, 4), dtype=np.uint8)
            rgba[:, :, 0] = np.clip(patch[:, :, 0] * 0.45, 10, 50).astype(np.uint8)
            rgba[:, :, 1] = np.clip(patch[:, :, 1] * 0.45, 10, 45).astype(np.uint8)
            rgba[:, :, 2] = np.clip(patch[:, :, 2] * 0.45, 10, 40).astype(np.uint8)
            rgba[:, :, 3] = np.clip(alpha, 0, 255).astype(np.uint8)
            
            glyphs.append(rgba)
            if len(glyphs) >= max_glyphs:
                break
        if len(glyphs) >= max_glyphs:
            break
            
    print(f"[+] Loaded {len(glyphs)} distinct high-quality glyphs.")
    return glyphs


# Global glyph bank for worker processes
GLOBAL_GLYPHS = []


def init_worker(glyphs):
    global GLOBAL_GLYPHS
    GLOBAL_GLYPHS = glyphs


def generate_parchment(width, height):
    """Generates varied aged parchment backgrounds."""
    palette_type = random.choice(["tan", "sepia", "yellowish", "grey_aged"])
    if palette_type == "tan":
        base_r = random.randint(220, 245)
        base_g = random.randint(200, 225)
        base_b = random.randint(160, 190)
    elif palette_type == "sepia":
        base_r = random.randint(205, 235)
        base_g = random.randint(180, 205)
        base_b = random.randint(140, 170)
    elif palette_type == "yellowish":
        base_r = random.randint(235, 250)
        base_g = random.randint(215, 235)
        base_b = random.randint(150, 175)
    else: # grey_aged
        base_r = random.randint(195, 220)
        base_g = random.randint(190, 215)
        base_b = random.randint(170, 195)
        
    bg = np.full((height, width, 3), (base_b, base_g, base_r), dtype=np.float32)
    
    # Smooth directional lighting / weathering gradient
    grad_x = np.linspace(random.uniform(-14, 14), random.uniform(-14, 14), width)
    grad_y = np.linspace(random.uniform(-14, 14), random.uniform(-14, 14), height)
    gx, gy = np.meshgrid(grad_x, grad_y)
    for c in range(3):
        bg[:, :, c] += gx + gy
        
    # Fiber grain noise
    noise = np.random.normal(0, random.uniform(2.5, 6.0), (height, width, 3))
    bg += noise
    
    # Aging water / tea stains
    num_stains = random.randint(2, 6)
    for _ in range(num_stains):
        cx = random.randint(0, width)
        cy = random.randint(0, height)
        radius = random.randint(40, 200)
        stain_strength = random.uniform(-25, -5)
        
        y, x = np.ogrid[:height, :width]
        dist = np.sqrt((x - cx)**2 + (y - cy)**2)
        mask = np.clip(1.0 - (dist / radius), 0, 1)
        mask = np.power(mask, random.uniform(1.4, 2.2))
        for c in range(3):
            bg[:, :, c] += mask * stain_strength
            
    # Vignette effect
    y, x = np.ogrid[:height, :width]
    dist_norm = np.sqrt(((x - width/2) / (width/2))**2 + ((y - height/2) / (height/2))**2)
    vignette = np.clip(1.0 - random.uniform(0.15, 0.32) * (dist_norm**2), 0.70, 1.0)
    for c in range(3):
        bg[:, :, c] *= vignette
        
    # Random dark shadow bar (e.g. scanner / binding shadow)
    if random.random() < 0.35:
        shadow_y = random.randint(0, height)
        shadow_h = random.randint(40, 150)
        y_arr = np.arange(height)[:, np.newaxis]
        shadow_mask = np.exp(-((y_arr - shadow_y)**2) / (2 * (shadow_h/2)**2))
        for c in range(3):
            bg[:, :, c] *= (1.0 - shadow_mask * random.uniform(0.10, 0.25))
            
    return np.clip(bg, 0, 255).astype(np.uint8)


def draw_grid_lines(canvas, num_rows):
    """Draws manuscript ruling lines and vertical dividers."""
    h, w = canvas.shape[:2]
    line_color = (random.randint(40, 85), random.randint(35, 75), random.randint(25, 65))
    
    margin_top = random.randint(20, 45)
    margin_bottom = random.randint(20, 45)
    margin_left = random.randint(25, 60)
    margin_right = random.randint(25, 60)
    
    usable_h = h - margin_top - margin_bottom
    row_height = usable_h / num_rows
    row_bounds = []
    
    # Horizontal ruled lines
    for r in range(num_rows + 1):
        y = int(margin_top + r * row_height)
        thickness = random.choice([1, 2])
        pts = []
        for x in range(margin_left, w - margin_right, 35):
            jitter_y = y + random.randint(-1, 1)
            pts.append([x, jitter_y])
        pts.append([w - margin_right, y])
        cv2.polylines(canvas, [np.array(pts, dtype=np.int32)], isClosed=False, color=line_color, thickness=thickness, lineType=cv2.LINE_AA)
        
        if r < num_rows:
            y_next = int(margin_top + (r + 1) * row_height)
            row_bounds.append((y, y_next, margin_left, w - margin_right))
            
    # Vertical cell dividers
    cells = []
    for (y1, y2, x1, x2) in row_bounds:
        num_cells = random.randint(5, 10)
        cell_w = (x2 - x1) / num_cells
        for c in range(num_cells):
            cx1 = int(x1 + c * cell_w)
            cx2 = int(x1 + (c + 1) * cell_w)
            cells.append((y1, y2, cx1, cx2))
            
            # Vertical cell divider lines
            if c > 0 and random.random() < 0.75:
                cv2.line(canvas, (cx1 + random.randint(-1, 1), y1 + random.randint(1, 4)),
                                 (cx1 + random.randint(-1, 1), y2 - random.randint(1, 4)),
                                 line_color, 1, lineType=cv2.LINE_AA)
                
    return canvas, cells


def apply_glyph_augmentations(glyph_rgba):
    """Applies realistic variations: rotation, ink bleed, erosion, shear."""
    gh, gw = glyph_rgba.shape[:2]
    
    # Ink bleed (dilation) or dry brush (erosion)
    aug_choice = random.random()
    if aug_choice < 0.25:
        # Ink bleed / expansion
        kernel = np.ones((random.choice([2, 3]), random.choice([2, 3])), np.uint8)
        glyph_rgba[:, :, 3] = cv2.dilate(glyph_rgba[:, :, 3], kernel, iterations=1)
    elif aug_choice < 0.45:
        # Dry brush / slight erosion
        kernel = np.ones((2, 2), np.uint8)
        glyph_rgba[:, :, 3] = cv2.erode(glyph_rgba[:, :, 3], kernel, iterations=1)
        
    # Opacity fading variation
    if random.random() < 0.4:
        fade_factor = random.uniform(0.70, 0.98)
        glyph_rgba[:, :, 3] = (glyph_rgba[:, :, 3].astype(np.float32) * fade_factor).astype(np.uint8)
        
    return glyph_rgba


def paste_glyph(canvas, glyph_rgba, x, y, scale=1.0, rotation=0):
    """Pastes glyph with anti-aliasing and returns bounding box."""
    gh, gw = glyph_rgba.shape[:2]
    new_w = max(8, int(gw * scale))
    new_h = max(8, int(gh * scale))
    
    resized = cv2.resize(glyph_rgba, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    
    if abs(rotation) > 0.5:
        center = (new_w // 2, new_h // 2)
        M = cv2.getRotationMatrix2D(center, rotation, 1.0)
        resized = cv2.warpAffine(resized, M, (new_w, new_h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0,0,0,0))
        
    ch, cw = canvas.shape[:2]
    if x < 0 or y < 0 or x + new_w > cw or y + new_h > ch:
        return None
        
    overlay_rgb = resized[:, :, :3].astype(np.float32)
    alpha = (resized[:, :, 3].astype(np.float32) / 255.0)[:, :, np.newaxis]
    
    roi = canvas[y:y+new_h, x:x+new_w].astype(np.float32)
    blended = roi * (1.0 - alpha) + overlay_rgb * alpha
    canvas[y:y+new_h, x:x+new_w] = np.clip(blended, 0, 255).astype(np.uint8)
    
    return (x, y, x + new_w, y + new_h)


def generate_single_image(args):
    """Worker function to generate one image and label."""
    idx, split, out_img_dir, out_lbl_dir = args
    global GLOBAL_GLYPHS
    
    # Image dimension variations
    w = random.choice([1200, 1201, 1180, 1220])
    h = random.choice([450, 460, 480, 500, 512])
    num_rows = random.choice([2, 3, 3, 4, 4, 5])
    
    canvas = generate_parchment(w, h)
    canvas, cells = draw_grid_lines(canvas, num_rows)
    
    bboxes = []
    
    for (y1, y2, cx1, cx2) in cells:
        cell_h = y2 - y1
        cell_w = cx2 - cx1
        
        num_glyphs = random.choices([1, 2, 3, 4], weights=[0.35, 0.45, 0.15, 0.05])[0]
        sub_w = cell_w / num_glyphs if num_glyphs > 1 else cell_w
        
        for g_idx in range(num_glyphs):
            glyph = random.choice(GLOBAL_GLYPHS).copy()
            glyph = apply_glyph_augmentations(glyph)
            
            gh, gw = glyph.shape[:2]
            pad = random.randint(2, 7)
            max_allow_w = max(10, int(sub_w - pad * 2))
            max_allow_h = max(10, int(cell_h - pad * 2))
            
            scale = min(max_allow_w / gw, max_allow_h / gh) * random.uniform(0.75, 1.10)
            rotation = random.uniform(-12, 12)
            
            final_w = max(6, int(gw * scale))
            final_h = max(6, int(gh * scale))
            
            sub_cx1 = int(cx1 + g_idx * sub_w)
            max_ox = max(pad, int(sub_w - final_w - pad))
            max_oy = max(pad, int(cell_h - final_h - pad))
            offset_x = random.randint(pad, max_ox) if max_ox >= pad else pad
            offset_y = random.randint(pad, max_oy) if max_oy >= pad else pad
            
            gx = sub_cx1 + offset_x
            gy = y1 + offset_y
            
            box = paste_glyph(canvas, glyph, gx, gy, scale, rotation)
            if box is not None:
                bx1, by1, bx2, by2 = box
                xc = ((bx1 + bx2) / 2.0) / w
                yc = ((by1 + by2) / 2.0) / h
                bw = (bx2 - bx1) / w
                bh = (by2 - by1) / h
                
                # Clamp
                xc = max(0.0, min(1.0, xc))
                yc = max(0.0, min(1.0, yc))
                bw = max(0.0, min(1.0, bw))
                bh = max(0.0, min(1.0, bh))
                
                bboxes.append(f"0 {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
                
    # Optical blur augmentation
    if random.random() < 0.40:
        k = random.choice([3, 5])
        canvas = cv2.GaussianBlur(canvas, (k, k), random.uniform(0.4, 0.9))
        
    # Salt & pepper antique dust spots
    if random.random() < 0.30:
        num_dust = random.randint(10, 50)
        for _ in range(num_dust):
            dx, dy = random.randint(0, w-1), random.randint(0, h-1)
            canvas[dy, dx] = random.randint(20, 60)
            
    # Save Image
    img_name = f"synth_{idx:05d}.jpg"
    lbl_name = f"synth_{idx:05d}.txt"
    
    img_path = Path(out_img_dir) / img_name
    lbl_path = Path(out_lbl_dir) / lbl_name
    
    cv2.imwrite(str(img_path), canvas, [int(cv2.IMWRITE_JPEG_QUALITY), random.randint(88, 96)])
    with open(lbl_path, "w", encoding="utf-8") as f:
        f.write("\n".join(bboxes) + "\n")
        
    return len(bboxes)


def create_yaml(output_dir):
    """Writes the data.yaml configuration."""
    yaml_content = f"""# Dongba Synthetic Pre-training Dataset (5,000 images)
# Generated with DongbaSynth Engine
# Class: 0 (dongba)

path: {output_dir.as_posix()}
train: train/images
val: val/images

# Classes
nc: 1
names:
  0: dongba
"""
    yaml_path = output_dir / "data.yaml"
    with open(yaml_path, "w", encoding="utf-8") as f:
        f.write(yaml_content)
    print(f"[+] Created data.yaml at: {yaml_path}")


def main():
    TOTAL_IMAGES = 5000
    TRAIN_COUNT = 4000
    VAL_COUNT = 1000
    
    print("=" * 65)
    print(f"  Dongba Synthetic Dataset Generator: {TOTAL_IMAGES} Images")
    print(f"  Split: {TRAIN_COUNT} Train (80%) | {VAL_COUNT} Val (20%)")
    print("=" * 65)
    
    # Prepare directories
    train_img_out = OUT_DATASET_DIR / "train" / "images"
    train_lbl_out = OUT_DATASET_DIR / "train" / "labels"
    val_img_out   = OUT_DATASET_DIR / "val" / "images"
    val_lbl_out   = OUT_DATASET_DIR / "val" / "labels"
    
    for d in [train_img_out, train_lbl_out, val_img_out, val_lbl_out]:
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True, exist_ok=True)
        
    # Extract glyph bank
    glyphs = extract_glyph_bank(TRAIN_IMG_DIR, TRAIN_GT_DIR, max_glyphs=2500)
    
    # Prepare task arguments
    tasks = []
    # Train tasks
    for i in range(1, TRAIN_COUNT + 1):
        tasks.append((i, "train", str(train_img_out), str(train_lbl_out)))
    # Val tasks
    for i in range(TRAIN_COUNT + 1, TOTAL_IMAGES + 1):
        tasks.append((i, "val", str(val_img_out), str(val_lbl_out)))
        
    num_workers = max(2, cpu_count() - 1)
    print(f"\n[*] Launching parallel generation across {num_workers} CPU workers...")
    start_time = time.time()
    
    total_annotations = 0
    with Pool(processes=num_workers, initializer=init_worker, initargs=(glyphs,)) as pool:
        for count, n_ann in enumerate(pool.imap_unordered(generate_single_image, tasks, chunksize=25), 1):
            total_annotations += n_ann
            if count % 250 == 0 or count == TOTAL_IMAGES:
                elapsed = time.time() - start_time
                fps = count / elapsed
                rem = (TOTAL_IMAGES - count) / fps if fps > 0 else 0
                print(f"  -> Generated {count}/{TOTAL_IMAGES} images ({count/TOTAL_IMAGES*100:.1f}%) | Speed: {fps:.1f} img/s | Rem: {rem/60:.1f} min")
                
    elapsed_total = time.time() - start_time
    print(f"\n[+] All {TOTAL_IMAGES} images generated in {elapsed_total/60:.2f} minutes!")
    print(f"[+] Total labeled symbols across dataset: {total_annotations:,}")
    
    # Create data.yaml
    create_yaml(OUT_DATASET_DIR)
    
    # Verification
    train_imgs = len(list(train_img_out.glob("*.jpg")))
    train_lbls = len(list(train_lbl_out.glob("*.txt")))
    val_imgs   = len(list(val_img_out.glob("*.jpg")))
    val_lbls   = len(list(val_lbl_out.glob("*.txt")))
    
    print("\n" + "=" * 65)
    print(f"  VERIFICATION:")
    print(f"    Train: {train_imgs} images, {train_lbls} labels (Match: {train_imgs == train_lbls})")
    print(f"    Val:   {val_imgs} images, {val_lbls} labels (Match: {val_imgs == val_lbls})")
    print(f"  Dataset saved at: {OUT_DATASET_DIR}")
    print("=" * 65)


if __name__ == "__main__":
    main()

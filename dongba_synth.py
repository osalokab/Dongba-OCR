"""
Dongba Synthetic Data Generator (DongbaSynth)
==============================================
Generates highly realistic synthetic Dongba manuscript pages for OCR & YOLO pre-training.

Key Components:
  1. Glyph Bank Extractor: extracts real glyphs with ink alpha masks from Dongba1800 Train images.
  2. Procedural Parchment Generator: creates realistic antique paper textures with stains and grain.
  3. Dongba Document Layout Engine: draws horizontal ruling lines and structural cells.
  4. Augmentation & Compositor: applies ink bleeding, elasticity, color jitter, and lighting gradients.
  5. YOLO Labeler: outputs precise normalized bounding boxes [0, 1].
"""

import os
import random
import cv2
import numpy as np
from pathlib import Path


class DongbaGlyphBank:
    """Extracts and caches isolated glyph patches with alpha masks."""
    
    def __init__(self, train_img_dir, train_gt_dir, max_glyphs=2000):
        self.glyphs = []
        self.load_glyphs(train_img_dir, train_gt_dir, max_glyphs)
        
    def load_glyphs(self, img_dir, gt_dir, max_glyphs):
        print(f"[*] Building Dongba Glyph Bank (target: {max_glyphs} glyphs)...")
        img_dir = Path(img_dir)
        gt_dir = Path(gt_dir)
        
        gt_files = sorted(list(gt_dir.glob("*.txt")))
        random.seed(42)
        random.shuffle(gt_files)
        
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
                
                gw = xmax - xmin
                gh = ymax - ymin
                if gw < 12 or gh < 12 or gw > 350 or gh > 350:
                    continue
                    
                patch = img[ymin:ymax, xmin:xmax]
                if patch.size == 0:
                    continue
                    
                # Create mask from polygon relative to crop (Correct shape: list of (N, 2) arrays)
                pts = np.array([[int(c[0] - xmin), int(c[1] - ymin)] for c in coords], dtype=np.int32)
                mask = np.zeros((gh, gw), dtype=np.uint8)
                cv2.fillPoly(mask, [pts], 255)
                
                if mask.sum() == 0:
                    continue
                
                # Extract ink using adaptive thresholding
                gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
                masked_pixels = gray[mask > 0]
                if len(masked_pixels) < 10:
                    continue
                    
                otsu_val, _ = cv2.threshold(masked_pixels, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
                # Keep ink where pixel value is below otsu threshold
                ink_threshold = max(80, min(140, int(otsu_val)))
                
                # Soft alpha map based on darkness
                alpha = np.zeros((gh, gw), dtype=np.float32)
                is_ink = (gray < ink_threshold) & (mask > 0)
                
                if is_ink.sum() < 20:
                    continue
                    
                # Calculate darkness ratio for natural stroke edges
                darkness = np.clip((ink_threshold - gray) / float(ink_threshold - gray.min() + 1e-5), 0.2, 1.0)
                alpha[is_ink] = darkness[is_ink] * 255.0
                
                # Gaussian smooth alpha for soft anti-aliased brush strokes
                alpha = cv2.GaussianBlur(alpha, (3, 3), 0.5)
                
                # RGBA glyph
                rgba = np.zeros((gh, gw, 4), dtype=np.uint8)
                # Dark antique ink colors (deep black / charcoal / dark brown)
                rgba[:, :, 0] = np.clip(patch[:, :, 0] * 0.4, 15, 50).astype(np.uint8)
                rgba[:, :, 1] = np.clip(patch[:, :, 1] * 0.4, 15, 45).astype(np.uint8)
                rgba[:, :, 2] = np.clip(patch[:, :, 2] * 0.4, 15, 40).astype(np.uint8)
                rgba[:, :, 3] = np.clip(alpha, 0, 255).astype(np.uint8)
                
                self.glyphs.append(rgba)
                if len(self.glyphs) >= max_glyphs:
                    break
            if len(self.glyphs) >= max_glyphs:
                break
                
        print(f"[+] Loaded {len(self.glyphs)} clean Dongba glyphs into bank.")

    def get_random_glyph(self):
        return random.choice(self.glyphs)


class DongbaSynthesizer:
    """Procedurally generates authentic manuscript pages with accurate YOLO bboxes."""
    
    def __init__(self, glyph_bank: DongbaGlyphBank):
        self.bank = glyph_bank

    def generate_parchment_background(self, width=1200, height=480):
        """Creates an antique manuscript paper texture with stains, grain and vignette."""
        # Base parchment tone (warm antique sepia/tan)
        base_r = random.randint(225, 245)
        base_g = random.randint(205, 225)
        base_b = random.randint(165, 195)
        
        bg = np.full((height, width, 3), (base_b, base_g, base_r), dtype=np.float32)
        
        # Add smooth color gradient (aging/weathering)
        grad_x = np.linspace(random.uniform(-10, 10), random.uniform(-10, 10), width)
        grad_y = np.linspace(random.uniform(-10, 10), random.uniform(-10, 10), height)
        gx, gy = np.meshgrid(grad_x, grad_y)
        for c in range(3):
            bg[:, :, c] += gx + gy
            
        # Add subtle paper grain / fiber noise
        noise = np.random.normal(0, random.uniform(2, 5), (height, width, 3))
        bg += noise
        
        # Add random water / tea aging stains
        num_stains = random.randint(2, 5)
        for _ in range(num_stains):
            cx = random.randint(0, width)
            cy = random.randint(0, height)
            radius = random.randint(50, 160)
            stain_strength = random.uniform(-20, -6)
            
            y, x = np.ogrid[:height, :width]
            dist = np.sqrt((x - cx)**2 + (y - cy)**2)
            mask = np.clip(1.0 - (dist / radius), 0, 1)
            mask = np.power(mask, 1.8)
            for c in range(3):
                bg[:, :, c] += mask * stain_strength
                
        # Vignette effect (darker edges)
        y, x = np.ogrid[:height, :width]
        dist_from_center = np.sqrt(((x - width/2) / (width/2))**2 + ((y - height/2) / (height/2))**2)
        vignette = np.clip(1.0 - 0.20 * (dist_from_center**2), 0.80, 1.0)
        for c in range(3):
            bg[:, :, c] *= vignette
            
        bg = np.clip(bg, 0, 255).astype(np.uint8)
        return bg

    def draw_manuscript_grid(self, canvas, num_rows=3):
        """Draws historical Dongba ruling lines & cell dividers."""
        h, w = canvas.shape[:2]
        line_color = (random.randint(50, 90), random.randint(45, 80), random.randint(35, 70))
        
        # Margins
        margin_top = random.randint(25, 45)
        margin_bottom = random.randint(25, 45)
        margin_left = random.randint(30, 60)
        margin_right = random.randint(30, 60)
        
        usable_h = h - margin_top - margin_bottom
        row_height = usable_h / num_rows
        
        row_bounds = []
        
        # Draw horizontal lines
        for r in range(num_rows + 1):
            y = int(margin_top + r * row_height)
            thickness = random.choice([1, 2])
            pts = []
            for x in range(margin_left, w - margin_right, 40):
                jitter_y = y + random.randint(-1, 1)
                pts.append([x, jitter_y])
            pts.append([w - margin_right, y])
            cv2.polylines(canvas, [np.array(pts, dtype=np.int32)], isClosed=False, color=line_color, thickness=thickness, lineType=cv2.LINE_AA)
            
            if r < num_rows:
                y_next = int(margin_top + (r + 1) * row_height)
                row_bounds.append((y, y_next, margin_left, w - margin_right))
                
        # Draw vertical cell dividers inside rows
        cells = []
        for r_idx, (y1, y2, x1, x2) in enumerate(row_bounds):
            num_cells = random.randint(5, 9)
            cell_w = (x2 - x1) / num_cells
            for c in range(num_cells):
                cx1 = int(x1 + c * cell_w)
                cx2 = int(x1 + (c + 1) * cell_w)
                cells.append((y1, y2, cx1, cx2))
                
                # Draw vertical divider line between cells
                if c > 0 and random.random() < 0.8:
                    v_thickness = 1
                    cv2.line(canvas, (cx1 + random.randint(-1, 1), y1 + random.randint(2, 5)), 
                                     (cx1 + random.randint(-1, 1), y2 - random.randint(2, 5)), 
                                     line_color, v_thickness, lineType=cv2.LINE_AA)
                    
        return canvas, cells

    def paste_glyph(self, canvas, glyph_rgba, x, y, scale=1.0, rotation=0):
        """Pastes a glyph with transformations and alpha blending."""
        gh, gw = glyph_rgba.shape[:2]
        new_w = max(10, int(gw * scale))
        new_h = max(10, int(gh * scale))
        
        resized = cv2.resize(glyph_rgba, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        
        # Rotation if any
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

    def generate_page(self, width=1200, height=480, num_rows=3):
        """Generates one complete synthetic manuscript page + YOLO bboxes."""
        canvas = self.generate_parchment_background(width, height)
        canvas, cells = self.draw_manuscript_grid(canvas, num_rows)
        
        bboxes = []
        
        for (y1, y2, cx1, cx2) in cells:
            cell_h = y2 - y1
            cell_w = cx2 - cx1
            
            # Number of glyphs per cell (1 to 3 glyphs)
            num_glyphs = random.choices([1, 2, 3], weights=[0.4, 0.45, 0.15])[0]
            sub_w = cell_w / num_glyphs if num_glyphs > 1 else cell_w
            
            for g_idx in range(num_glyphs):
                glyph = self.bank.get_random_glyph()
                gh, gw = glyph.shape[:2]
                
                pad = random.randint(3, 8)
                max_allow_w = max(14, int(sub_w - pad * 2))
                max_allow_h = max(14, int(cell_h - pad * 2))
                
                scale = min(max_allow_w / gw, max_allow_h / gh) * random.uniform(0.80, 1.05)
                rotation = random.uniform(-5, 5)
                
                final_w = int(gw * scale)
                final_h = int(gh * scale)
                
                sub_cx1 = int(cx1 + g_idx * sub_w)
                max_ox = max(pad, int(sub_w - final_w - pad))
                max_oy = max(pad, int(cell_h - final_h - pad))
                offset_x = random.randint(pad, max_ox) if max_ox >= pad else pad
                offset_y = random.randint(pad, max_oy) if max_oy >= pad else pad
                
                gx = sub_cx1 + offset_x
                gy = y1 + offset_y
                
                box = self.paste_glyph(canvas, glyph, gx, gy, scale, rotation)
                if box is not None:
                    bx1, by1, bx2, by2 = box
                    xc = ((bx1 + bx2) / 2.0) / width
                    yc = ((by1 + by2) / 2.0) / height
                    bw = (bx2 - bx1) / width
                    bh = (by2 - by1) / height
                    bboxes.append((0, xc, yc, bw, bh, bx1, by1, bx2, by2))
                    
        return canvas, bboxes


def render_sample_visualizations(out_dir, num_samples=3):
    """Generates sample synthetic images along with YOLO bbox visualization overlays."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    
    train_img = Path(r"c:\Users\Osama Alokab\Downloads\dongba1800\dongba1800\Train\img")
    train_gt  = Path(r"c:\Users\Osama Alokab\Downloads\dongba1800\dongba1800\Train\gt")
    
    bank = DongbaGlyphBank(train_img, train_gt, max_glyphs=1500)
    synth = DongbaSynthesizer(bank)
    
    print(f"\n[*] Generating {num_samples} sample synthetic pages...")
    for i in range(1, num_samples + 1):
        w = random.choice([1200, 1201])
        h = random.choice([460, 480, 512])
        rows = random.choice([3, 4])
        
        img, bboxes = synth.generate_page(width=w, height=h, num_rows=rows)
        
        # Save raw synthetic image
        raw_path = out_dir / f"synthetic_sample_{i}.jpg"
        cv2.imwrite(str(raw_path), img)
        
        # Save label text file
        lbl_path = out_dir / f"synthetic_sample_{i}.txt"
        with open(lbl_path, "w") as f:
            for b in bboxes:
                f.write(f"{b[0]} {b[1]:.6f} {b[2]:.6f} {b[3]:.6f} {b[4]:.6f}\n")
                
        # Save visualized image with colored bounding boxes
        vis_img = img.copy()
        for b in bboxes:
            _, _, _, _, _, x1, y1, x2, y2 = b
            cv2.rectangle(vis_img, (x1, y1), (x2, y2), (0, 0, 220), 2)
            cv2.circle(vis_img, ((x1+x2)//2, (y1+y2)//2), 2, (0, 220, 0), -1)
            
        vis_path = out_dir / f"synthetic_sample_{i}_annotated.jpg"
        cv2.imwrite(str(vis_path), vis_img)
        
        print(f"  [+] Sample {i}: {w}x{h}, {len(bboxes)} symbols -> {raw_path.name} & {vis_path.name}")
        
    print(f"\n[+] Samples successfully generated in: {out_dir}")


if __name__ == "__main__":
    out_dir = Path(r"c:\Users\Osama Alokab\Downloads\dongba1800\dongba1800\synthetic_samples")
    render_sample_visualizations(out_dir, num_samples=3)

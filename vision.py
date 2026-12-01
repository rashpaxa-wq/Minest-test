"""Image grid sampling, basic visual state heuristics, and overlay rendering."""

from typing import Dict, List, Optional, Tuple
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def load_and_crop_grid(
    image_path: str,
    crop_box: Optional[Tuple[int, int, int, int]] = None,
) -> Image.Image:
    """Loads an image in RGB and optionally crops to (left, top, right, bottom)."""
    img = Image.open(image_path).convert("RGB")
    if crop_box is not None:
        w, h = img.size
        left, top, right, bottom = crop_box
        left = max(0, min(w - 1, left))
        top = max(0, min(h - 1, top))
        right = max(left + 1, min(w, right))
        bottom = max(top + 1, min(h, bottom))
        img = img.crop((left, top, right, bottom))
    return img


def extract_grid_cells(
    grid_img: Image.Image,
    rows: int = 3,
    cols: int = 3,
) -> List[Dict]:
    """Splits a cropped grid image into rows x cols cells and samples interior RGB values."""
    w, h = grid_img.size
    cell_w = w / float(cols)
    cell_h = h / float(rows)
    cells: List[Dict] = []

    for r in range(rows):
        for c in range(cols):
            idx = r * cols + c
            box = (
                int(round(c * cell_w)),
                int(round(r * cell_h)),
                int(round((c + 1) * cell_w)),
                int(round((r + 1) * cell_h)),
            )
            sx0 = int(round((c + 0.25) * cell_w))
            sy0 = int(round((r + 0.25) * cell_h))
            sx1 = max(sx0 + 1, int(round((c + 0.75) * cell_w)))
            sy1 = max(sy0 + 1, int(round((r + 0.75) * cell_h)))

            patch = np.asarray(grid_img.crop((sx0, sy0, sx1, sy1)), dtype=np.float32)
            avg_rgb = tuple(int(round(v)) for v in patch.mean(axis=(0, 1)))
            suggested_status = infer_status_from_rgb(avg_rgb)

            cells.append({
                "index": idx,
                "row": r,
                "col": c,
                "box": box,
                "rgb": avg_rgb,
                "suggested_status": suggested_status,
                "status": "unknown",
            })
    return cells


def infer_status_from_rgb(rgb: Tuple[int, int, int]) -> str:
    """Simple color heuristic to suggest whether a tile looks green/gem (safe) or red/bomb (mine)."""
    r, g, b = rgb
    if g - max(r, b) > 25:
        return "safe"
    if r - max(g, b) > 35:
        return "mine"
    return "unknown"


def render_overlay(
    grid_img: Image.Image,
    cells: List[Dict],
    probabilities: Dict[int, float],
    best_index: Optional[int],
    out_path: str,
) -> str:
    """Draws bounding boxes, coordinates, and safe-probability labels onto a copy of the grid image."""
    canvas = grid_img.copy()
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()

    for cell in cells:
        idx = cell["index"]
        r, c = cell["row"], cell["col"]
        x0, y0, x1, y1 = cell["box"]
        prob = probabilities.get(idx, 0.0)
        status = cell["status"]

        if idx == best_index:
            color = (250, 204, 21)
            width = 4
            tag = f"({r},{c}) TOP {prob * 100:.1f}%"
        elif status == "safe":
            color = (34, 197, 94)
            width = 2
            tag = f"({r},{c}) SAFE"
        elif status == "mine":
            color = (239, 68, 68)
            width = 2
            tag = f"({r},{c}) MINE"
        else:
            color = (96, 165, 250)
            width = 2
            tag = f"({r},{c}) {prob * 100:.1f}%"

        draw.rectangle([x0, y0, x1, y1], outline=color, width=width)
        badge_w = min(max(90, x1 - x0 - 4), 150)
        draw.rectangle([x0 + 2, y0 + 2, x0 + 2 + badge_w, y0 + 20], fill=(15, 23, 42))
        draw.text((x0 + 6, y0 + 5), tag, fill=color, font=font)

    canvas.save(out_path)
    return out_path

"""High-level workflow coordinating vision extraction, tile state assignment, and scoring."""

from typing import Dict, Optional, Set, Tuple
from model import MinesProbabilityEngine
from vision import extract_grid_cells, load_and_crop_grid, render_overlay


def analyze_image(
    image_path: str,
    rows: int = 3,
    cols: int = 3,
    total_mines: int = 3,
    crop_box: Optional[Tuple[int, int, int, int]] = None,
    safe_indices: Optional[Set[int]] = None,
    mine_indices: Optional[Set[int]] = None,
    use_color_suggestions: bool = False,
    out_path: str = "annotated_mines.png",
) -> Dict:
    safe_indices = safe_indices or set()
    mine_indices = mine_indices or set()

    grid_img = load_and_crop_grid(image_path, crop_box=crop_box)
    cells = extract_grid_cells(grid_img, rows=rows, cols=cols)

    for cell in cells:
        idx = cell["index"]
        if idx in mine_indices:
            cell["status"] = "mine"
        elif idx in safe_indices:
            cell["status"] = "safe"
        elif use_color_suggestions and cell["suggested_status"] in {"safe", "mine"}:
            cell["status"] = cell["suggested_status"]

    engine = MinesProbabilityEngine(rows=rows, cols=cols, total_mines=total_mines)
    engine.fit()
    probs, best_idx, rem_mines, unopened_count = engine.score_cells(cells)
    saved_path = render_overlay(grid_img, cells, probs, best_idx, out_path=out_path)

    return {
        "cells": cells,
        "probabilities": probs,
        "best_index": best_idx,
        "remaining_mines": rem_mines,
        "unopened_count": unopened_count,
        "output_image": saved_path,
    }


def analyze_image_object(
    image_path: str,
    rows: int = 3,
    cols: int = 3,
    total_mines: int = 3,
    crop_box: Optional[Tuple[int, int, int, int]] = None,
    safe_indices: Optional[Set[int]] = None,
    mine_indices: Optional[Set[int]] = None,
    use_color_suggestions: bool = False,
    out_path: str = "annotated_mines.png",
) -> Dict:
    return analyze_image(
        image_path=image_path,
        rows=rows,
        cols=cols,
        total_mines=total_mines,
        crop_box=crop_box,
        safe_indices=set(safe_indices or ()),
        mine_indices=set(mine_indices or ()),
        use_color_suggestions=use_color_suggestions,
        out_path=out_path,
    )

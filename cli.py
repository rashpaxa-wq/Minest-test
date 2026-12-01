"""CLI runner for the modular Mines image analyzer."""

import argparse
from typing import Set
from .analyzer import analyze_image
from .model import MinesProbabilityEngine
from .vision import extract_grid_cells, load_and_crop_grid, render_overlay


def _parse_indices(raw: str, max_index: int) -> Set[int]:
    result: Set[int] = set()
    for token in raw.replace(",", " ").split():
        if token.isdigit():
            val = int(token)
            if 0 <= val <= max_index:
                result.add(val)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze a Mines board screenshot using a modular pipeline.")
    parser.add_argument("image", help="Path to the input image")
    parser.add_argument("--rows", type=int, default=3, help="Number of grid rows (default: 3)")
    parser.add_argument("--cols", type=int, default=3, help="Number of grid columns (default: 3)")
    parser.add_argument("--mines", type=int, default=3, help="Total mines on the grid (default: 3)")
    parser.add_argument(
        "--crop",
        nargs=4,
        type=int,
        metavar=("LEFT", "TOP", "RIGHT", "BOTTOM"),
        help="Optional pixel bounding box around the board",
    )
    parser.add_argument("--safe", default="", help="Comma/space-separated known safe tile indices")
    parser.add_argument("--known-mines", default="", help="Comma/space-separated known mine tile indices")
    parser.add_argument(
        "--auto-color",
        action="store_true",
        help="Apply simple RGB color suggestions for obvious safe/mine tiles",
    )
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Confirm safe and mine tile indices interactively in the terminal",
    )
    parser.add_argument("--out", default="annotated_mines.png", help="Output overlay image path")
    args = parser.parse_args()

    max_idx = args.rows * args.cols - 1
    safe_set = _parse_indices(args.safe, max_idx)
    mine_set = _parse_indices(args.known_mines, max_idx)

    if args.interactive:
        grid_img = load_and_crop_grid(args.image, crop_box=tuple(args.crop) if args.crop else None)
        preview_cells = extract_grid_cells(grid_img, rows=args.rows, cols=args.cols)
        print("\nDetected cells & RGB suggestions:")
        for c in preview_cells:
            print(
                f"  Tile {c['index']} ({c['row']},{c['col']}): "
                f"RGB{c['rgb']} | suggestion={c['suggested_status']}"
            )
        s_raw = input("\nEnter known SAFE tile indices (or Enter to skip): ").strip()
        m_raw = input("Enter known MINE tile indices (or Enter to skip): ").strip()
        safe_set |= _parse_indices(s_raw, max_idx)
        mine_set |= _parse_indices(m_raw, max_idx)

        for c in preview_cells:
            if c["index"] in mine_set:
                c["status"] = "mine"
            elif c["index"] in safe_set:
                c["status"] = "safe"

        engine = MinesProbabilityEngine(rows=args.rows, cols=args.cols, total_mines=args.mines)
        engine.fit()
        probs, best_idx, rem_mines, unopened_count = engine.score_cells(preview_cells)
        out_file = render_overlay(grid_img, preview_cells, probs, best_idx, out_path=args.out)
        cells = preview_cells
    else:
        report = analyze_image(
            image_path=args.image,
            rows=args.rows,
            cols=args.cols,
            total_mines=args.mines,
            crop_box=tuple(args.crop) if args.crop else None,
            safe_indices=safe_set,
            mine_indices=mine_set,
            use_color_suggestions=args.auto_color,
            out_path=args.out,
        )
        cells = report["cells"]
        probs = report["probabilities"]
        best_idx = report["best_index"]
        rem_mines = report["remaining_mines"]
        unopened_count = report["unopened_count"]
        out_file = report["output_image"]

    print(f"\nUnopened tiles: {unopened_count} | Remaining mines: {rem_mines}")
    if best_idx is not None:
        r, c = divmod(best_idx, args.cols)
        print(f"Top guess: Tile {best_idx} at ({r},{c}) -> ~{probs[best_idx] * 100:.1f}% safe estimate")
    for cell in cells:
        idx = cell["index"]
        print(
            f"  Tile {idx} ({cell['row']},{cell['col']}) "
            f"[{cell['status']}]: {probs[idx] * 100:.1f}%"
        )
    print(f"\nAnnotated image saved to: {out_file}")


if __name__ == "__main__":
    main()

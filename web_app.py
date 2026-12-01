"""Flask web server for uploading a grid image and viewing probability estimates."""

import os
import tempfile
from typing import Set
from flask import Flask, render_template_string, request
from analyzer import analyze_image_object

app = Flask(__name__)

HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Mines Probability Analyzer (Flask)</title>
  <style>
    body {
      font-family: system-ui, -apple-system, sans-serif;
      background: #0f131a;
      color: #f1f5f9;
      margin: 0;
      padding: 20px;
    }
    .wrap { max-width: 820px; margin: 0 auto; }
    .card {
      background: #171d27;
      border: 1px solid #2e394d;
      border-radius: 12px;
      padding: 18px;
      margin-bottom: 16px;
    }
    .row { display: flex; flex-wrap: wrap; gap: 12px; margin-bottom: 12px; }
    label { display: flex; flex-direction: column; font-size: 0.85rem; color: #94a3b8; gap: 4px; }
    input, button {
      background: #1f2735;
      color: #f1f5f9;
      border: 1px solid #2e394d;
      border-radius: 8px;
      padding: 8px 10px;
      font-size: 0.9rem;
    }
    button {
      background: #2563eb;
      border: none;
      font-weight: 600;
      cursor: pointer;
      align-self: flex-end;
    }
    img.preview { max-width: 100%; border-radius: 10px; border: 1px solid #2e394d; }
    .note { color: #94a3b8; font-size: 0.82rem; line-height: 1.45; }
  </style>
</head>
<body>
  <div class="wrap">
    <div class="card">
      <h2>Mines Grid Probability Analyzer</h2>
      <form method="post" enctype="multipart/form-data">
        <div class="row">
          <label>Grid Image
            <input type="file" name="image" accept="image/*" required />
          </label>
          <label>Rows
            <input type="number" name="rows" min="2" max="8" value="{{ rows }}" style="width:72px" />
          </label>
          <label>Cols
            <input type="number" name="cols" min="2" max="8" value="{{ cols }}" style="width:72px" />
          </label>
          <label>Total Mines
            <input type="number" name="mines" min="1" max="30" value="{{ mines }}" style="width:84px" />
          </label>
        </div>
        <div class="row">
          <label style="flex:1; min-width:180px">Known SAFE indices (e.g. 0 4)
            <input type="text" name="safe" value="{{ safe }}" placeholder="0 4" />
          </label>
          <label style="flex:1; min-width:180px">Known MINE indices (e.g. 2)
            <input type="text" name="known_mines" value="{{ known_mines }}" placeholder="" />
          </label>
          <label style="flex:1; min-width:220px">Optional Crop Box L T R B
            <input type="text" name="crop" value="{{ crop }}" placeholder="e.g. 120 400 600 880" />
          </label>
          <button type="submit">Analyze Image</button>
        </div>
      </form>
      <p class="note">
        <strong>Note:</strong> Probabilities are statistical estimates based on remaining unopened tiles and known states; server-side randomized mines games cannot be predicted with certainty.
      </p>
    </div>

    {% if result %}
    <div class="card">
      <h3>Analysis Result</h3>
      {% if result.best_index is not none %}
        <p><strong>Top Guess:</strong> Tile {{ result.best_index }} — ~{{ "%.1f"|format(result.probabilities[result.best_index] * 100) }}% safe estimate</p>
      {% endif %}
      <p>Unopened tiles: <strong>{{ result.unopened_count }}</strong> | Remaining mines: <strong>{{ result.remaining_mines }}</strong></p>
      <img class="preview" src="{{ result.overlay_data_url }}" alt="Annotated Mines Grid" />
      <ul>
        {% for c in result.cells %}
          <li>Tile {{ c.index }} ({{ c.row }},{{ c.col }}) [{{ c.status }}]: {{ "%.1f"|format(result.probabilities[c.index] * 100) }}%</li>
        {% endfor %}
      </ul>
    </div>
    {% endif %}
  </div>
</body>
</html>
"""


def _parse_indices(raw: str, max_idx: int) -> Set[int]:
    out: Set[int] = set()
    for tok in raw.replace(",", " ").split():
        if tok.isdigit():
            v = int(tok)
            if 0 <= v <= max_idx:
                out.add(v)
    return out


def _parse_crop(raw: str):
    parts = [p for p in raw.replace(",", " ").split() if p.lstrip("-").isdigit()]
    if len(parts) == 4:
        return tuple(int(p) for p in parts)
    return None


@app.route("/", methods=["GET", "POST"])
def index():
    rows = 3
    cols = 3
    mines = 3
    safe_raw = ""
    mines_raw = ""
    crop_raw = ""
    result = None

    if request.method == "POST":
        rows = max(2, min(8, int(request.form.get("rows", 3) or 3)))
        cols = max(2, min(8, int(request.form.get("cols", 3) or 3)))
        mines = max(1, min(rows * cols - 1, int(request.form.get("mines", 3) or 3)))
        safe_raw = request.form.get("safe", "")
        mines_raw = request.form.get("known_mines", "")
        crop_raw = request.form.get("crop", "")

        upload = request.files.get("image")
        if upload and upload.filename:
            max_idx = rows * cols - 1
            safe_set = _parse_indices(safe_raw, max_idx)
            mine_set = _parse_indices(mines_raw, max_idx)
            crop_box = _parse_crop(crop_raw)

            with tempfile.NamedTemporaryFile(delete=False, suffix=".png") as tmp:
                upload.save(tmp.name)
                tmp_path = tmp.name

            try:
                result = analyze_image_object(
                    image_path=tmp_path,
                    rows=rows,
                    cols=cols,
                    total_mines=mines,
                    crop_box=crop_box,
                    safe_indices=safe_set,
                    mine_indices=mine_set,
                )
            finally:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)

    return render_template_string(
        HTML_TEMPLATE,
        rows=rows,
        cols=cols,
        mines=mines,
        safe=safe_raw,
        known_mines=mines_raw,
        crop=crop_raw,
        result=result,
    )


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5000"))
    app.run(host="0.0.0.0", port=port)

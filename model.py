"""Probabilistic modeling combining exact remaining-mine odds and a Random Forest classifier."""

import random
from typing import Dict, List, Optional, Tuple
import numpy as np
from sklearn.ensemble import RandomForestClassifier


class MinesProbabilityEngine:
    def __init__(self, rows: int = 3, cols: int = 3, total_mines: int = 3, seed: int = 42):
        self.rows = rows
        self.cols = cols
        self.grid_size = rows * cols
        self.total_mines = max(1, min(self.grid_size - 1, total_mines))
        self.seed = seed
        self.clf: Optional[RandomForestClassifier] = None

    def _featurize(
        self,
        index: int,
        is_revealed: float,
        unopened_count: int,
        remaining_safe_ratio: float,
    ) -> np.ndarray:
        r, c = divmod(index, self.cols)
        center_r = (self.rows - 1) / 2.0
        center_c = (self.cols - 1) / 2.0
        dist_center = np.hypot(r - center_r, c - center_c)
        max_dist = max(1e-6, np.hypot(center_r, center_c))
        centrality = 1.0 - min(1.0, dist_center / max_dist)

        is_corner = (
            1.0
            if (r in (0, self.rows - 1) and c in (0, self.cols - 1))
            else 0.0
        )

        return np.array(
            [[
                r / max(1.0, self.rows - 1),
                c / max(1.0, self.cols - 1),
                centrality,
                is_corner,
                is_revealed,
                unopened_count / max(1, self.grid_size),
                remaining_safe_ratio,
            ]],
            dtype=np.float32,
        )

    def fit(self, num_rounds: int = 6000) -> "MinesProbabilityEngine":
        rng = random.Random(self.seed)
        X_rows: List[np.ndarray] = []
        y_labels: List[int] = []

        for _ in range(num_rounds):
            mines = set(rng.sample(range(self.grid_size), self.total_mines))
            safe_pool = [i for i in range(self.grid_size) if i not in mines]
            revealed_count = rng.randint(0, max(0, len(safe_pool) - 1))
            revealed = set(rng.sample(safe_pool, revealed_count))

            unopened = self.grid_size - len(revealed)
            safe_ratio = max(0.0, (unopened - self.total_mines) / max(1, unopened))

            for idx in range(self.grid_size):
                feat = self._featurize(
                    index=idx,
                    is_revealed=1.0 if idx in revealed else 0.0,
                    unopened_count=unopened,
                    remaining_safe_ratio=safe_ratio,
                )
                X_rows.append(feat[0])
                y_labels.append(0 if idx in mines else 1)

        clf = RandomForestClassifier(
            n_estimators=200,
            random_state=self.seed,
            n_jobs=-1,
        )
        clf.fit(np.vstack(X_rows), np.array(y_labels, dtype=np.int32))
        self.clf = clf
        return self

    def score_cells(
        self,
        cells: List[Dict],
        rf_weight: float = 0.25,
    ) -> Tuple[Dict[int, float], Optional[int], int, int]:
        """Returns (probabilities_by_index, best_unopened_index, remaining_mines, unopened_count)."""
        if self.clf is None:
            self.fit()

        known_mines = sum(1 for c in cells if c["status"] == "mine")
        unopened_cells = [c for c in cells if c["status"] == "unknown"]
        unopened_count = len(unopened_cells)
        rem_mines = max(0, self.total_mines - known_mines)

        exact_safe_prob = (
            max(0.0, (unopened_count - rem_mines) / unopened_count)
            if unopened_count > 0
            else 0.0
        )

        probs: Dict[int, float] = {}
        for c in cells:
            idx = c["index"]
            status = c["status"]
            if status == "safe":
                probs[idx] = 1.0
            elif status == "mine":
                probs[idx] = 0.0
            else:
                feat = self._featurize(
                    index=idx,
                    is_revealed=0.0,
                    unopened_count=unopened_count,
                    remaining_safe_ratio=exact_safe_prob,
                )
                rf_safe_prob = float(self.clf.predict_proba(feat)[0][1])
                blended = (1.0 - rf_weight) * exact_safe_prob + rf_weight * rf_safe_prob
                probs[idx] = max(0.0, min(1.0, blended))

        best_idx = max(
            (c["index"] for c in unopened_cells),
            key=lambda i: probs[i],
            default=None,
        )
        return probs, best_idx, rem_mines, unopened_count

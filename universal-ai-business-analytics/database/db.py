"""SQLite persistence layer for dataset metadata, mappings, analysis, model metrics, and predictions.

Privacy design:
- Stores ONLY metadata, column mappings, aggregated analysis summaries, model metrics, and forecasts.
- Never stores raw customer/transaction rows without explicit user action.
"""

from __future__ import annotations

import json
import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Dict, Iterator, List, Optional, Tuple


DEFAULT_DB_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "database",
    "analytics.db",
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def _json_default(obj: Any) -> Any:
    if hasattr(obj, "item"):
        return obj.item()
    if hasattr(obj, "isoformat"):
        return obj.isoformat()
    return str(obj)


class AnalyticsDB:
    """Thread-safe lightweight SQLite manager with graceful error handling."""

    def __init__(self, db_path: Optional[str] = None) -> None:
        self.db_path = db_path or os.getenv("DB_PATH") or DEFAULT_DB_PATH
        if not os.path.isabs(self.db_path):
            root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            self.db_path = os.path.join(root, self.db_path)
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
        self.init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path, timeout=15)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def init_schema(self) -> Tuple[bool, str]:
        """Create required tables if they do not exist."""
        try:
            with self._connect() as conn:
                conn.executescript(
                    """
                    CREATE TABLE IF NOT EXISTS datasets (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        name TEXT NOT NULL,
                        industry TEXT DEFAULT 'General',
                        file_name TEXT,
                        row_count INTEGER DEFAULT 0,
                        col_count INTEGER DEFAULT 0,
                        date_min TEXT,
                        date_max TEXT,
                        currency TEXT DEFAULT 'USD',
                        notes TEXT,
                        created_at TEXT NOT NULL
                    );

                    CREATE TABLE IF NOT EXISTS column_mappings (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        dataset_id INTEGER NOT NULL,
                        mapping_json TEXT NOT NULL,
                        confirmed INTEGER DEFAULT 0,
                        updated_at TEXT NOT NULL,
                        FOREIGN KEY(dataset_id) REFERENCES datasets(id) ON DELETE CASCADE
                    );

                    CREATE TABLE IF NOT EXISTS analysis_history (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        dataset_id INTEGER NOT NULL,
                        analysis_type TEXT NOT NULL,
                        summary_json TEXT NOT NULL,
                        created_at TEXT NOT NULL,
                        FOREIGN KEY(dataset_id) REFERENCES datasets(id) ON DELETE CASCADE
                    );

                    CREATE TABLE IF NOT EXISTS model_performance (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        dataset_id INTEGER NOT NULL,
                        target_type TEXT NOT NULL,
                        model_name TEXT NOT NULL,
                        mae REAL,
                        rmse REAL,
                        wape REAL,
                        r2 REAL,
                        is_best INTEGER DEFAULT 0,
                        model_path TEXT,
                        trained_at TEXT NOT NULL,
                        FOREIGN KEY(dataset_id) REFERENCES datasets(id) ON DELETE CASCADE
                    );

                    CREATE TABLE IF NOT EXISTS prediction_history (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        dataset_id INTEGER NOT NULL,
                        target_type TEXT NOT NULL,
                        horizon_days INTEGER NOT NULL,
                        model_name TEXT NOT NULL,
                        forecast_total REAL,
                        forecast_json TEXT NOT NULL,
                        created_at TEXT NOT NULL,
                        FOREIGN KEY(dataset_id) REFERENCES datasets(id) ON DELETE CASCADE
                    );
                    """
                )
            return True, ""
        except sqlite3.Error as exc:
            return False, f"Database initialization error: {exc}"

    def register_dataset(
        self,
        name: str,
        file_name: str,
        row_count: int,
        col_count: int,
        industry: str = "General",
        date_min: Optional[str] = None,
        date_max: Optional[str] = None,
        currency: str = "USD",
        notes: str = "",
    ) -> Tuple[Optional[int], str]:
        """Insert a dataset metadata record and return its ID."""
        try:
            with self._connect() as conn:
                cur = conn.execute(
                    """
                    INSERT INTO datasets
                        (name, industry, file_name, row_count, col_count, date_min, date_max, currency, notes, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        name,
                        industry,
                        file_name,
                        int(row_count),
                        int(col_count),
                        date_min,
                        date_max,
                        currency,
                        notes,
                        _utc_now(),
                    ),
                )
                return int(cur.lastrowid), ""
        except sqlite3.Error as exc:
            return None, f"Failed to save dataset metadata: {exc}"

    def save_column_mapping(
        self,
        dataset_id: int,
        mapping: Dict[str, Optional[str]],
        confirmed: bool = True,
    ) -> Tuple[bool, str]:
        """Save or update column mapping for a dataset."""
        try:
            payload = json.dumps(mapping, default=_json_default)
            with self._connect() as conn:
                existing = conn.execute(
                    "SELECT id FROM column_mappings WHERE dataset_id = ? ORDER BY id DESC LIMIT 1",
                    (dataset_id,),
                ).fetchone()
                if existing:
                    conn.execute(
                        "UPDATE column_mappings SET mapping_json = ?, confirmed = ?, updated_at = ? WHERE id = ?",
                        (payload, 1 if confirmed else 0, _utc_now(), existing["id"]),
                    )
                else:
                    conn.execute(
                        "INSERT INTO column_mappings (dataset_id, mapping_json, confirmed, updated_at) VALUES (?, ?, ?, ?)",
                        (dataset_id, payload, 1 if confirmed else 0, _utc_now()),
                    )
            return True, ""
        except sqlite3.Error as exc:
            return False, f"Failed to save column mapping: {exc}"

    def get_latest_mapping(self, dataset_id: int) -> Optional[Dict[str, Optional[str]]]:
        """Retrieve the most recent saved mapping for a dataset."""
        try:
            with self._connect() as conn:
                row = conn.execute(
                    "SELECT mapping_json FROM column_mappings WHERE dataset_id = ? ORDER BY id DESC LIMIT 1",
                    (dataset_id,),
                ).fetchone()
                return json.loads(row["mapping_json"]) if row else None
        except (sqlite3.Error, json.JSONDecodeError):
            return None

    def save_analysis(
        self,
        dataset_id: int,
        analysis_type: str,
        summary: Dict[str, Any],
    ) -> Tuple[bool, str]:
        """Record an aggregated analysis summary."""
        try:
            payload = json.dumps(summary, default=_json_default)
            with self._connect() as conn:
                conn.execute(
                    "INSERT INTO analysis_history (dataset_id, analysis_type, summary_json, created_at) VALUES (?, ?, ?, ?)",
                    (dataset_id, analysis_type, payload, _utc_now()),
                )
            return True, ""
        except (sqlite3.Error, TypeError) as exc:
            return False, f"Failed to save analysis summary: {exc}"

    def save_model_performance(
        self,
        dataset_id: int,
        target_type: str,
        metrics_list: List[Dict[str, Any]],
        model_path: Optional[str] = None,
    ) -> Tuple[bool, str]:
        """Persist validation metrics for all evaluated models."""
        try:
            now = _utc_now()
            with self._connect() as conn:
                for m in metrics_list:
                    conn.execute(
                        """
                        INSERT INTO model_performance
                            (dataset_id, target_type, model_name, mae, rmse, wape, r2, is_best, model_path, trained_at)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            dataset_id,
                            target_type,
                            str(m.get("model_name", "Unknown")),
                            m.get("mae"),
                            m.get("rmse"),
                            m.get("wape"),
                            m.get("r2"),
                            1 if m.get("is_best") else 0,
                            model_path if m.get("is_best") else None,
                            now,
                        ),
                    )
            return True, ""
        except sqlite3.Error as exc:
            return False, f"Failed to save model performance: {exc}"

    def save_prediction(
        self,
        dataset_id: int,
        target_type: str,
        horizon_days: int,
        model_name: str,
        forecast_total: Optional[float],
        forecast_records: List[Dict[str, Any]],
    ) -> Tuple[bool, str]:
        """Store prediction history."""
        try:
            payload = json.dumps(forecast_records, default=_json_default)
            with self._connect() as conn:
                conn.execute(
                    """
                    INSERT INTO prediction_history
                        (dataset_id, target_type, horizon_days, model_name, forecast_total, forecast_json, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        dataset_id,
                        target_type,
                        int(horizon_days),
                        model_name,
                        forecast_total,
                        payload,
                        _utc_now(),
                    ),
                )
            return True, ""
        except (sqlite3.Error, TypeError) as exc:
            return False, f"Failed to save prediction history: {exc}"

    def list_datasets(self, limit: int = 25) -> List[Dict[str, Any]]:
        """List recently registered datasets."""
        try:
            with self._connect() as conn:
                rows = conn.execute(
                    "SELECT * FROM datasets ORDER BY id DESC LIMIT ?", (limit,)
                ).fetchall()
                return [dict(r) for r in rows]
        except sqlite3.Error:
            return []

    def get_model_history(self, dataset_id: Optional[int] = None, limit: int = 30) -> List[Dict[str, Any]]:
        """List saved model evaluation metrics."""
        try:
            with self._connect() as conn:
                if dataset_id is not None:
                    rows = conn.execute(
                        "SELECT * FROM model_performance WHERE dataset_id = ? ORDER BY id DESC LIMIT ?",
                        (dataset_id, limit),
                    ).fetchall()
                else:
                    rows = conn.execute(
                        "SELECT * FROM model_performance ORDER BY id DESC LIMIT ?",
                        (limit,),
                    ).fetchall()
                return [dict(r) for r in rows]
        except sqlite3.Error:
            return []

    def get_prediction_history(self, dataset_id: Optional[int] = None, limit: int = 25) -> List[Dict[str, Any]]:
        """List saved prediction summaries."""
        try:
            with self._connect() as conn:
                if dataset_id is not None:
                    rows = conn.execute(
                        """
                        SELECT id, dataset_id, target_type, horizon_days, model_name, forecast_total, created_at
                        FROM prediction_history WHERE dataset_id = ? ORDER BY id DESC LIMIT ?
                        """,
                        (dataset_id, limit),
                    ).fetchall()
                else:
                    rows = conn.execute(
                        """
                        SELECT id, dataset_id, target_type, horizon_days, model_name, forecast_total, created_at
                        FROM prediction_history ORDER BY id DESC LIMIT ?
                        """,
                        (limit,),
                    ).fetchall()
                return [dict(r) for r in rows]
        except sqlite3.Error:
            return []

    def delete_dataset(self, dataset_id: int) -> Tuple[bool, str]:
        """Delete a dataset record and its cascaded history."""
        try:
            with self._connect() as conn:
                conn.execute("DELETE FROM datasets WHERE id = ?", (dataset_id,))
            return True, ""
        except sqlite3.Error as exc:
            return False, f"Failed to delete dataset record: {exc}"

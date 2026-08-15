"""
CRIMESCOPE AI — Shared path resolution
============================================================
FIX (see FIXES.md #1 and #9): different scripts used to hardcode two
DIFFERENT locations for the source CSV:
  - 'data/Crimes_-_2001_to_Present.csv'          (relative to cwd)
  - '~/crimescope/data/Crimes_-_2001_to_Present.csv'  (fixed home dir)
so half the scripts broke unless the project happened to sit at
exactly ~/crimescope. This module is now the ONE place that decides
where the CSV lives; every script imports resolve_csv_path() instead
of hardcoding a path.

It also fixes the deeper issue that training scripts used to read the
RAW Kaggle CSV directly, bypassing the entire medallion pipeline.
Per the requested layer split:
  Bronze  raw, no cleaning
  Silver  BASIC cleaning only (dedupe, null-drop, coarse validation)
  Gold    ADVANCED cleaning (statistical outlier removal) + feature
          engineering -- this is what ML models read from directly.
spark/hive_loader.py builds crimescope_gold.crime_events_features and
exports it to data/gold_export.csv. resolve_csv_path() prefers that
file automatically, so training/inference now source data straight
from the Gold layer, not the raw CSV.

Resolution order (first match wins):
  1. $CRIMESCOPE_DATA env var, if set (explicit override)
  2. <project_root>/data/gold_export.csv     -- PREFERRED: the
     advanced-cleaned, feature-engineered Gold-layer export (see
     spark/hive_loader.py's Gold-feature stage)
  3. <project_root>/data/Crimes_-_2001_to_Present.csv (relative to
     the project root, not the caller's cwd) -- fallback for
     dev/offline use when the Hadoop/Spark/Hive cluster isn't running
  4. ~/crimescope/data/Crimes_-_2001_to_Present.csv (legacy fixed
     path, kept for backward compatibility with older setups)
If none exist, returns the project-root relative path (#3) so callers
get a consistent, predictable "not found" error instead of one that
depends on which script happened to run.
"""
import os

# Project root = parent of the ml/ folder this file lives in, so path
# resolution no longer depends on the *caller's* current working dir.
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def resolve_csv_path(prefer_gold: bool = True) -> str:
    env_override = os.environ.get("CRIMESCOPE_DATA")
    if env_override and os.path.exists(env_override):
        return env_override

    gold_export = os.path.join(PROJECT_ROOT, "data", "gold_export.csv")
    if prefer_gold and os.path.exists(gold_export):
        return gold_export

    project_relative = os.path.join(PROJECT_ROOT, "data",
                                     "Crimes_-_2001_to_Present.csv")
    if os.path.exists(project_relative):
        return project_relative

    legacy_home = os.path.expanduser(
        "~/crimescope/data/Crimes_-_2001_to_Present.csv")
    if os.path.exists(legacy_home):
        return legacy_home

    # Nothing found -- return the canonical project-relative path so
    # every script fails the same, predictable way (and so the
    # synthetic-data fallback, where present, writes to the same spot).
    return project_relative


def data_source_label(path: str) -> str:
    """Human-readable tag for logs/metrics so it's always visible
    which data source a given training run actually used."""
    if path.endswith("gold_export.csv"):
        return "gold_layer_export"
    if "Crimes_-_2001_to_Present.csv" in path:
        return "real_chicago_csv"
    return "unknown"

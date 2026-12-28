"""Archive-relative paths shared by every script in code/.

All locations are derived from the position of this file, so the archive runs from any
directory and on any machine. Nothing here points outside the archive.

  ARCHIVE   archive root (the folder that holds README.md and reproduce_all.py)
  FIRST      data/first_campaign   raw counts and summaries of the four first-campaign jobs
  SECOND       data/second_campaign    raw counts, circuits and calibration of the 16 second-campaign jobs
  FIGS      figures/              regenerated manuscript figures
  OUT       output/               every regenerated analysis file (override with AQT_OUT)
"""
import os

CODE = os.path.dirname(os.path.abspath(__file__))
ARCHIVE = os.path.dirname(CODE)
DATA = os.path.join(ARCHIVE, "data")
FIRST = os.path.join(DATA, "first_campaign")
SECOND = os.path.join(DATA, "second_campaign")
FIGS = os.path.join(ARCHIVE, "figures")
OUT = os.environ.get("AQT_OUT") or os.path.join(ARCHIVE, "output")


def out(*parts):
    """Return OUT/<parts...> and create the folder (the last part is a folder name)."""
    p = os.path.join(OUT, *parts)
    os.makedirs(p, exist_ok=True)
    return p


OUT_REANA = out("reanalysis")

THIRD = os.path.join(DATA, "third_campaign")

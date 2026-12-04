"""teacher_labels.py -- a teacher's own verdict per student question.

Teachers label questions while reviewing a topic in the web editor:
whether the ORIGINAL deck answers each one. The labels are the ground
truth gap detection is scored against (eval/score.py), so they never feed
back into the pipeline. Stored per deck workspace as JSON and exported in
the CSV format of eval/datasets/gold/*.labels.csv.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import re
import threading
import time
from pathlib import Path
from typing import Dict, Optional

# The evaluation's label names (eval/README.md), not the pipeline's.
LABELS = ("missing", "thin", "scattered", "covered", "off_topic")
CSV_COLUMNS = ["question_id", "question", "gap_type", "slide_numbers", "topic_ids", "annotator", "notes"]


def question_id(text: str) -> str:
    """Same id as eval.common.question_id, so labels join the frozen splits."""
    normalized = re.sub(r"\s+", " ", text.strip()).lower()
    return "q_" + hashlib.sha1(normalized.encode("utf-8")).hexdigest()[:10]


class TeacherLabels:
    def __init__(self, path: Path):
        self.path = Path(path)
        self._lock = threading.Lock()

    def all(self) -> Dict[str, dict]:
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (FileNotFoundError, json.JSONDecodeError):
            return {}
        return data if isinstance(data, dict) else {}

    def set(self, question: str, gap_type: Optional[str], slide_numbers: str = "", annotator: str = "",
            notes: str = "") -> Optional[dict]:
        """Records (or with gap_type None, clears) one question's label."""
        if gap_type is not None and gap_type not in LABELS:
            raise ValueError(f"gap_type must be one of {LABELS}")
        with self._lock:
            labels = self.all()
            key = question.strip()
            if gap_type is None:
                labels.pop(key, None)
                row = None
            else:
                row = {"gap_type": gap_type, "slide_numbers": slide_numbers.strip(), "annotator": annotator.strip(),
                       "notes": notes.strip(), "at": round(time.time())}
                labels[key] = row
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps(labels, indent=1, ensure_ascii=False), encoding="utf-8")
            tmp.replace(self.path)  # atomic: a crash never leaves half a file
            return row

    def to_csv(self) -> str:
        out = io.StringIO()
        writer = csv.DictWriter(out, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for question, row in sorted(self.all().items()):
            writer.writerow({"question_id": question_id(question), "question": question, "gap_type": row["gap_type"],
                             "slide_numbers": row.get("slide_numbers", ""), "topic_ids": "",
                             "annotator": row.get("annotator", ""), "notes": row.get("notes", "")})
        return out.getvalue()

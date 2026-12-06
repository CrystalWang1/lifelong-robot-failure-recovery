from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable
import json
import uuid

import pandas as pd

REQUIRED_COLUMNS = [
    "case_id",
    "failure_family",
    "recovery_skill",
    "validated_success",
    "source_stage",
    "source_version",
    "provenance",
    "state_json",
]

@dataclass
class RecoveryCase:
    failure_family: str
    recovery_skill: str
    state: dict[str, float]
    validated_success: bool = True
    source_stage: str = "stage2"
    source_version: str = ""
    provenance: str = ""
    case_id: str = ""
    notes: str = ""

    def to_row(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id or str(uuid.uuid4()),
            "failure_family": self.failure_family,
            "recovery_skill": self.recovery_skill,
            "validated_success": int(bool(self.validated_success)),
            "source_stage": self.source_stage,
            "source_version": self.source_version,
            "provenance": self.provenance,
            "state_json": json.dumps(self.state, sort_keys=True),
            "notes": self.notes,
        }

class RecoveryKnowledgeBase:
    """CSV-backed persistent store of execution-validated recovery cases."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._df = self._load()

    def _load(self) -> pd.DataFrame:
        if not self.path.exists():
            return pd.DataFrame(columns=REQUIRED_COLUMNS + ["notes"])

        df = pd.read_csv(self.path)
        missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
        if missing:
            raise ValueError(f"KB missing required columns: {missing}")

        if "notes" not in df.columns:
            df["notes"] = ""

        return df

    @property
    def dataframe(self) -> pd.DataFrame:
        return self._df.copy()

    def save(self) -> None:
        self._df.to_csv(self.path, index=False)

    def add_case(self, case: RecoveryCase, *, save: bool = True) -> str:
        if not case.validated_success:
            raise ValueError(
                "Positive KB accepts only execution-validated successes."
            )

        row = case.to_row()

        if len(self._df) and str(row["case_id"]) in set(self._df["case_id"].astype(str)):
            raise ValueError(f"Duplicate case_id: {row['case_id']}")

        self._df = pd.concat(
            [self._df, pd.DataFrame([row])],
            ignore_index=True,
        )

        if save:
            self.save()

        return str(row["case_id"])

    def add_cases(
        self,
        cases: Iterable[RecoveryCase],
        *,
        save: bool = True,
    ) -> list[str]:
        ids: list[str] = []

        for case in cases:
            ids.append(
                self.add_case(
                    case,
                    save=False,
                )
            )

        if save:
            self.save()

        return ids

    def validated_cases(self) -> pd.DataFrame:
        if len(self._df) == 0:
            return self._df.copy()

        ok = pd.to_numeric(
            self._df["validated_success"],
            errors="coerce",
        ).fillna(0).eq(1)

        return self._df.loc[ok].copy()

    def by_skill(self, skill: str) -> pd.DataFrame:
        df = self.validated_cases()
        return df.loc[
            df["recovery_skill"].astype(str).eq(skill)
        ].copy()

    def by_failure_family(self, failure_family: str) -> pd.DataFrame:
        df = self.validated_cases()
        return df.loc[
            df["failure_family"].astype(str).eq(failure_family)
        ].copy()

    def unique_skills(self) -> list[str]:
        df = self.validated_cases()
        if len(df) == 0:
            return []

        return sorted(
            df["recovery_skill"]
            .dropna()
            .astype(str)
            .unique()
            .tolist()
        )

    @staticmethod
    def decode_state(row: pd.Series | dict[str, Any]) -> dict[str, float]:
        raw = row["state_json"]

        if isinstance(raw, dict):
            return raw

        return json.loads(str(raw))

    def integrity_report(self) -> dict[str, Any]:
        valid = self.validated_cases()

        return {
            "path": str(self.path),
            "total_rows": int(len(self._df)),
            "validated_rows": int(len(valid)),
            "unique_skills": int(valid["recovery_skill"].nunique()) if len(valid) else 0,
            "skills": self.unique_skills(),
            "duplicate_case_ids": int(
                self._df["case_id"].astype(str).duplicated().sum()
            ) if len(self._df) else 0,
        }

    def assert_integrity(
        self,
        *,
        required_skills: Iterable[str] = (),
        minimum_rows_by_skill: dict[str, int] | None = None,
    ) -> None:
        if len(self._df) and self._df["case_id"].astype(str).duplicated().any():
            raise AssertionError("Duplicate case_id values found.")

        present = set(self.unique_skills())

        missing = [
            skill
            for skill in required_skills
            if skill not in present
        ]

        if missing:
            raise AssertionError(
                f"Required recovery skills missing: {missing}"
            )

        for skill, minimum in (minimum_rows_by_skill or {}).items():
            n = len(self.by_skill(skill))

            if n < int(minimum):
                raise AssertionError(
                    f"Skill {skill!r} has {n} validated cases; "
                    f"requires at least {minimum}."
                )

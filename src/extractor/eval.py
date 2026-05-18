"""Eval harness.

What gets measured, and why each metric was chosen for each field:

  job_title, company, location:
    Free-text strings. We use exact-match-after-normalization (lowercased,
    whitespace-collapsed, punctuation-stripped). Stricter than fuzzy match
    but the labels were written to match the posting verbatim, so this is fair.

  remote_policy, employment_type, seniority_level:
    Categorical with a small fixed vocabulary. Exact match on enum.

  years_experience_min:
    Integer. Exact match. Tolerance of 0 — these are explicit numbers.

  salary.min, salary.max:
    Numeric. We accept within +/- 5% tolerance to absorb rounding (e.g.
    a posting says "around 150k" and labeler writes 150000, predictor writes
    149500). Both bounds must individually pass for the salary to count.

  required_skills, preferred_skills:
    Sets. Reported as set-based precision / recall / F1.

  visa_sponsorship:
    Ternary (True / False / None). Exact match.

Aggregate score is the macro-average of per-field F1 (treating non-null
match-rate as F1 for single-value fields). This avoids the noisy "exact
match on whole object" trap.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .client import LLMClient
from .schema import JobPosting
from .strategies import ExtractionResult, get_strategy

# ---- field-level metric helpers --------------------------------------------

SALARY_TOLERANCE = 0.05  # +/- 5%

_STRING_FIELDS = ("job_title", "company", "location")
_CATEGORICAL_FIELDS = ("remote_policy", "employment_type", "seniority_level")
_INT_FIELDS = ("years_experience_min",)
_BOOL_FIELDS = ("visa_sponsorship",)
_SET_FIELDS = ("required_skills", "preferred_skills")
_SALARY_FIELDS = ("salary_min", "salary_max")  # special-cased

ALL_SCORED_FIELDS = (
    _STRING_FIELDS
    + _CATEGORICAL_FIELDS
    + _INT_FIELDS
    + _BOOL_FIELDS
    + _SET_FIELDS
    + _SALARY_FIELDS
)


def _normalize_str(s: str | None) -> str | None:
    if s is None:
        return None
    s = s.lower().strip()
    s = re.sub(r"[^a-z0-9 ]+", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s or None


def _equal_str(pred: str | None, gold: str | None) -> bool:
    return _normalize_str(pred) == _normalize_str(gold)


def _equal_salary_value(pred: float | None, gold: float | None) -> bool:
    if pred is None and gold is None:
        return True
    if pred is None or gold is None:
        return False
    if gold == 0:
        return pred == 0
    return abs(pred - gold) / abs(gold) <= SALARY_TOLERANCE


def _set_prf(pred: list[str], gold: list[str]) -> tuple[float, float, float]:
    """Precision/Recall/F1 on lowercased sets.

    Empty-on-both-sides counts as F1=1.0 (we got it right that nothing was there).
    """
    pset = {s.lower().strip() for s in pred or []}
    gset = {s.lower().strip() for s in gold or []}
    if not pset and not gset:
        return 1.0, 1.0, 1.0
    if not pset or not gset:
        # one side empty, other not -> P or R is 0
        return (0.0 if not pset else len(pset & gset) / len(pset)),  (
            0.0 if not gset else len(pset & gset) / len(gset)
        ), 0.0
    tp = len(pset & gset)
    p = tp / len(pset) if pset else 0.0
    r = tp / len(gset) if gset else 0.0
    f = 2 * p * r / (p + r) if (p + r) else 0.0
    return p, r, f


# ---- per-example scoring ----------------------------------------------------


@dataclass
class FieldScore:
    field: str
    correct: bool | None = None  # for binary-correct fields
    precision: float | None = None  # for set fields
    recall: float | None = None
    f1: float | None = None
    pred_value: object = None
    gold_value: object = None


@dataclass
class ExampleScore:
    posting_id: str
    strategy: str
    parsed: bool  # did the LLM return validatable JSON at all?
    parse_error: str | None
    field_scores: list[FieldScore] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    latency_s: float = 0.0

    def field_f1(self, name: str) -> float:
        for fs in self.field_scores:
            if fs.field == name:
                if fs.f1 is not None:
                    return fs.f1
                if fs.correct is not None:
                    return 1.0 if fs.correct else 0.0
        return 0.0


def score_example(pred: JobPosting | None, gold: JobPosting) -> list[FieldScore]:
    """Score one prediction against ground truth, field by field."""
    scores: list[FieldScore] = []

    # When parsing failed, every field is wrong (we count this as 0 across the
    # board rather than dropping the example — failure to produce valid output
    # IS a quality signal).
    if pred is None:
        for f_name in ALL_SCORED_FIELDS:
            if f_name in _SET_FIELDS:
                scores.append(FieldScore(field=f_name, precision=0.0, recall=0.0, f1=0.0))
            else:
                scores.append(FieldScore(field=f_name, correct=False))
        return scores

    pred_d = pred.model_dump()
    gold_d = gold.model_dump()

    for f_name in _STRING_FIELDS:
        ok = _equal_str(pred_d.get(f_name), gold_d.get(f_name))
        scores.append(
            FieldScore(
                field=f_name, correct=ok, pred_value=pred_d.get(f_name), gold_value=gold_d.get(f_name)
            )
        )

    for f_name in _CATEGORICAL_FIELDS + _INT_FIELDS + _BOOL_FIELDS:
        ok = pred_d.get(f_name) == gold_d.get(f_name)
        scores.append(
            FieldScore(
                field=f_name, correct=ok, pred_value=pred_d.get(f_name), gold_value=gold_d.get(f_name)
            )
        )

    for f_name in _SET_FIELDS:
        p, r, f1 = _set_prf(pred_d.get(f_name, []) or [], gold_d.get(f_name, []) or [])
        scores.append(
            FieldScore(
                field=f_name,
                precision=p,
                recall=r,
                f1=f1,
                pred_value=pred_d.get(f_name),
                gold_value=gold_d.get(f_name),
            )
        )

    # Salary: split into min and max so partial credit is possible.
    pred_sal = pred_d.get("salary") or {}
    gold_sal = gold_d.get("salary") or {}
    for sub, label in (("min", "salary_min"), ("max", "salary_max")):
        ok = _equal_salary_value(pred_sal.get(sub), gold_sal.get(sub))
        scores.append(
            FieldScore(
                field=label, correct=ok, pred_value=pred_sal.get(sub), gold_value=gold_sal.get(sub)
            )
        )

    return scores


# ---- dataset loading --------------------------------------------------------


@dataclass
class LabeledExample:
    posting_id: str
    text: str
    gold: JobPosting


def load_dataset(raw_dir: Path, labels_dir: Path) -> list[LabeledExample]:
    """Load every posting that has a matching label file.

    Postings without labels are silently skipped — useful while you're still
    labeling and want to run evals on the labeled subset.
    """
    examples: list[LabeledExample] = []
    for raw_path in sorted(raw_dir.glob("*.txt")):
        label_path = labels_dir / f"{raw_path.stem}.json"
        if not label_path.exists():
            continue
        text = raw_path.read_text(encoding="utf-8")
        gold = JobPosting.model_validate_json(label_path.read_text(encoding="utf-8"))
        examples.append(LabeledExample(posting_id=raw_path.stem, text=text, gold=gold))
    return examples


# ---- main eval loop ---------------------------------------------------------


@dataclass
class StrategyReport:
    strategy: str
    n_examples: int
    n_parsed: int
    per_field_f1: dict[str, float]
    macro_f1: float
    total_input_tokens: int
    total_output_tokens: int
    total_latency_s: float
    per_example: list[ExampleScore]


def run_eval(
    examples: list[LabeledExample],
    strategy_name: str,
    client: LLMClient | None = None,
) -> StrategyReport:
    """Run one strategy over every labeled example and aggregate metrics."""
    if client is None:
        client = LLMClient()
    strategy = get_strategy(strategy_name)

    per_example: list[ExampleScore] = []
    for ex in examples:
        t0 = time.perf_counter()
        result: ExtractionResult = strategy.extract(ex.text, client)
        latency = time.perf_counter() - t0
        field_scores = score_example(result.posting, ex.gold)
        per_example.append(
            ExampleScore(
                posting_id=ex.posting_id,
                strategy=strategy_name,
                parsed=result.posting is not None,
                parse_error=result.parse_error,
                field_scores=field_scores,
                input_tokens=result.input_tokens,
                output_tokens=result.output_tokens,
                latency_s=latency,
            )
        )

    # Aggregate per-field F1 across examples.
    per_field_f1: dict[str, float] = {}
    for f_name in ALL_SCORED_FIELDS:
        scores = [e.field_f1(f_name) for e in per_example]
        per_field_f1[f_name] = sum(scores) / len(scores) if scores else 0.0
    macro_f1 = sum(per_field_f1.values()) / len(per_field_f1) if per_field_f1 else 0.0

    return StrategyReport(
        strategy=strategy_name,
        n_examples=len(examples),
        n_parsed=sum(1 for e in per_example if e.parsed),
        per_field_f1=per_field_f1,
        macro_f1=macro_f1,
        total_input_tokens=sum(e.input_tokens for e in per_example),
        total_output_tokens=sum(e.output_tokens for e in per_example),
        total_latency_s=sum(e.latency_s for e in per_example),
        per_example=per_example,
    )


def report_to_json(report: StrategyReport) -> str:
    d = asdict(report)
    return json.dumps(d, indent=2, default=str)

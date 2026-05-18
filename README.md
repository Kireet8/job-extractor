# job-extractor

A small, end-to-end system that extracts structured data from unstructured job postings, with a labeled evaluation harness that lets you compare prompting strategies on per-field metrics, parse-success rate, and token cost.

This is a deliberately narrow project. The goal isn't to build the world's best job-posting parser — it's to demonstrate the loop that any serious LLM extraction system needs: a typed schema, a hand-labeled eval set, multiple strategies, honest metrics, and a clear path to iterate.

## What it does

Given a job posting like this:

```
Senior Data Engineer
Lattice Robotics — Remote (US only)

Requirements
- 6+ years of experience...
- Strong Python and SQL...

Compensation
$180,000 - $230,000 base... We do not sponsor work visas at this time.
```

It produces structured JSON like this:

```json
{
  "job_title": "Senior Data Engineer",
  "company": "Lattice Robotics",
  "remote_policy": "remote_with_restrictions",
  "seniority_level": "senior",
  "years_experience_min": 6,
  "salary": {"min": 180000, "max": 230000, "currency_original": "USD", "period_original": "year"},
  "required_skills": ["python", "sql", "kafka", "flink", "snowflake"],
  "preferred_skills": ["dbt", "terraform", "ros"],
  "visa_sponsorship": false
}
```

The schema is defined once (`src/extractor/schema.py`) and used three ways:
1. To validate model outputs at runtime (no silent garbage).
2. To generate the JSON schema string handed to the LLM.
3. To validate hand-labeled ground truth before scoring.

## Why this design

A few decisions worth flagging:

- **Pydantic schema with `extra="forbid"`.** If the model hallucinates a field, validation fails loudly. Silent dropping of unknown keys is the worst failure mode for an extraction system.
- **Every field is `Optional`.** Job postings vary wildly. Forcing values invites hallucination; `null` is a legitimate, scoreable answer.
- **Per-field metrics, not whole-object exact match.** "Did we get the salary right?" and "did we get the skills right?" are different questions with different mitigation strategies. Aggregating them into one number throws away the signal you need to improve the system.
- **Strategies are interchangeable.** The `Strategy` protocol takes posting text, returns parsed `JobPosting` + telemetry. Adding a third strategy (few-shot, two-pass self-correction, structured outputs via tool use) is a single file.
- **Salary normalized to annual USD.** Lets us score numerically with a tolerance, instead of trying to score "competitive" against "$150k".
- **Cost tracking baked in.** A strategy that scores 2 F1 points higher at 10x the tokens may not be the right answer. The compare report shows both.

## Layout

```
job-extractor/
├── README.md                       # you are here
├── pyproject.toml                  # deps + entry point
├── Makefile                        # common workflows
├── src/extractor/
│   ├── schema.py                   # the contract — single source of truth
│   ├── client.py                   # Anthropic client wrapper + model IDs
│   ├── prompts.py                  # all prompts, versioned in git
│   ├── strategies/
│   │   ├── base.py                 # protocol, parsing helpers
│   │   ├── single_shot.py          # baseline
│   │   └── reasoned.py             # scratchpad reasoning then JSON
│   ├── eval.py                     # metrics + per-strategy reports
│   └── cli.py                      # `extractor extract|eval|compare`
├── data/
│   ├── raw/                        # job posting .txt files
│   └── labels/                     # matching .json ground truth
├── results/                        # generated reports
├── scripts/scaffold_labels.py      # stamps out label skeletons
└── tests/                          # 21 tests, no API key required
```

## Setup

Requires Python 3.10+.

```bash
git clone <this-repo>
cd job-extractor
pip install -e ".[dev]"
cp .env.example .env  # then put your ANTHROPIC_API_KEY in it
```

Run the test suite (no API key needed):

```bash
make test
# 21 passed in 0.7s
```

## Usage

Extract one posting:

```bash
extractor extract data/raw/001_lattice_senior_de.txt
extractor extract data/raw/001_lattice_senior_de.txt --strategy reasoned
```

Run evaluation against the labeled set:

```bash
extractor eval --strategy single_shot
extractor eval --strategy reasoned
```

Compare every strategy side-by-side and write a markdown report:

```bash
extractor compare
# writes results/single_shot.json, results/reasoned.json, results/summary.md
```

## The eval

### Dataset

`data/raw/` contains job postings as plain text. `data/labels/` contains hand-written JSON ground truth for each one. They're matched by filename stem.

The current set is small (5 postings) and synthetic — written to span common difficulty modes:

| ID | Difficulty signal |
|---|---|
| `001_lattice_senior_de` | Clean USD salary, explicit YOE, clear skill split |
| `002_greenleaf_contract_analyst` | Hourly rate (needs annualization), informal required/preferred phrasing, ambiguous YOE |
| `003_helix_staff_ml` | No salary disclosed, "Must have"/"You probably also have" phrasing, UK on-site |
| `004_tideflow_intern` | Hourly, intern level (0 YOE), three skills listed as alternatives ("one of") |
| `005_quantaforge_principal` | Fully remote, principal seniority, conditional visa sponsorship (treated as `true`) |

This is a starter corpus, not a benchmark. The labeling decisions (e.g., "one of Go/Rust/Python" → all three required; conditional visa sponsorship → `true`) are documented inline above and are debatable — that's part of why having a written-down eval set matters.

To grow the set: drop more `.txt` files in `data/raw/`, run `python scripts/scaffold_labels.py` to stamp out empty label files, then fill them in.

### Metrics

Per field, scored sensibly for that field's type:

| Field | Metric |
|---|---|
| `job_title`, `company`, `location` | Exact match after lowercasing + punctuation strip |
| `remote_policy`, `employment_type`, `seniority_level` | Exact match on enum |
| `years_experience_min` | Integer exact match |
| `salary.min`, `salary.max` | Numeric within ±5% (absorbs rounding) |
| `required_skills`, `preferred_skills` | Set-based precision / recall / F1 |
| `visa_sponsorship` | Ternary exact match (True / False / None) |

The aggregate number is **macro-F1** across these per-field scores. If parsing fails entirely (the model returns text the schema rejects), every field counts as 0 — failure to produce valid output *is* a quality signal.

### Strategies compared

| Strategy | Description |
|---|---|
| `single_shot` | One call. System prompt with hard rules + JSON schema. Model must return JSON only. Baseline. |
| `reasoned` | One call, but the model first reasons inside `<scratchpad>...</scratchpad>` about the four ambiguous fields (seniority, required vs preferred, salary, visa) before emitting the JSON. The eval strips the scratchpad. |

The hypothesis for `reasoned`: structured per-field reasoning helps on the genuinely ambiguous fields at the cost of extra output tokens. The comparison output shows both metric and cost — so we can judge the tradeoff rather than declare a winner on quality alone.

## What this is not

Honest scoping:

- Not a scraper. The corpus is static text files.
- Not a benchmark. 5 examples is enough to demonstrate the loop, not enough to draw confident conclusions. The first thing I'd add with more time is more examples and inter-annotator agreement.
- Not a model. The "extractor" is prompts + a JSON schema + post-processing. The intelligence is Claude's.
- Not exhaustive. The schema covers fields that are commonly present and have analytics value, not every possible field.

## What I'd do next

If this were a real product:

1. **More data.** 200+ real postings across industries and seniority levels, with a second labeler for inter-annotator agreement on the hard fields.
2. **Field-by-field decomposition strategy.** Each field as its own targeted prompt. Higher quality on the hard fields, much higher cost — interesting to measure.
3. **Structured outputs / tool use.** Use Anthropic's tool-use to force schema-conformant output directly, eliminating the parse-failure mode.
4. **Failure-mode-targeted prompts.** Once we have enough data, identify the specific failure clusters (e.g., "model treats 'preferred' under 'Requirements' header as required") and patch the prompt or add a corrective post-pass.
5. **Eval on a held-out set.** Right now there's no train/test split because there's no training. With more data, hold out 30% for honest reporting and use the rest for prompt iteration.
6. **Cost-aware routing.** Try Haiku first; route to Sonnet only when Haiku's output fails validation or confidence is low.

## Stack

- Python 3.10+
- `anthropic` SDK
- `pydantic` for the schema
- `click` + `rich` for the CLI
- `pytest` for tests

## Models

Default is `claude-sonnet-4-6`. The `client.py` module also exposes constants for `claude-opus-4-7` and `claude-haiku-4-5-20251001` for ad-hoc comparison.

## How this was built

I used Claude as a pair-programmer throughout: scoping the problem, scaffolding the repo, drafting the schema, prompts, and eval harness, and iterating on labeling decisions. I wrote and reviewed every commit, made the design calls (what to extract, how to score it, which strategies to compare), hand-labeled the eval set per `data/LABELING.md`, and ran every eval myself. The system is a Claude API wrapper by construction — that is the project — so the README discusses its strengths and limits openly.

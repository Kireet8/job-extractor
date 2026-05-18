# Labeling guidelines

Every dataset is only as good as the consistency of its labeling. These are
the conventions I followed for the labeled examples in `data/labels/`. They
are stricter than the prompt the model sees — the eval set is what the model
is being graded against, so it has to be internally consistent.

## Optional everywhere

If the posting doesn't state a field, the label is `null` (or `[]` for the
two list fields). Never guess. If a posting says "competitive salary," the
label is `null` for salary.

## Seniority

Inferred when stated implicitly. Defaults:
- "intern" only if the role is explicitly an internship
- "junior" 0-2 YOE
- "mid" 3-5 YOE
- "senior" 5-8 YOE or has "Senior" in the title
- "staff" 8+ YOE or has "Staff" in the title
- "principal" 10+ YOE or has "Principal" in the title
- "lead" / "manager" / "director" only if explicitly stated

When a posting says "Senior or Staff" pick the lower (senior) — closer to
the posting's minimum bar.

## Years of experience

Use the *minimum* — "5-7 years" → 5; "5+ years" → 5; "3 years preferred" → 3.

## Required vs preferred skills

- Under "Requirements" / "Qualifications" / "Must have" → required
- Under "Preferred" / "Nice to have" / "Bonus" / "A plus" → preferred
- Phrases like "X is a plus" or "bonus points for X" → preferred
- When a posting lists "one of A, B, or C" in requirements (alternatives that
  satisfy the same hard requirement), label all of them as required. Yes,
  this slightly over-counts what an individual candidate needs to know, but
  it accurately reflects what the posting accepts.

Normalize to lowercase canonical tool names: `python`, `aws`, `postgresql`,
`pytorch`, `dbt`. Drop phrases ("strong communication skills" is not a skill
in our schema). Drop versions ("python 3" → `python`).

## Salary normalization

If currency is USD (or "$" with US-style context), annualize:
- hourly × 2080
- monthly × 12

If currency is not USD, leave `min`/`max` as `null` and only fill
`currency_original` and `period_original`.

If the posting gives a single number ("$120k"), set `min == max`.

## Remote policy

- `on_site`: must be in the office most of the time
- `hybrid`: explicitly a mix of office and remote
- `remote`: fully remote, no geo restriction
- `remote_with_restrictions`: fully remote but with stated geo limits
  (e.g., "Remote (US only)", "Remote within EU")

## Visa sponsorship

- `true`: posting says it will sponsor, even conditionally ("we sponsor in
  countries where we have entities" still counts as true — the affirmative
  intent is the signal)
- `false`: posting says it will not sponsor, or says authorization is required
- `null`: not mentioned

## Currency / period preservation

Always record `currency_original` and `period_original` as stated in the
posting, even when the normalized `min`/`max` is null. This preserves audit
trail for any later decision.

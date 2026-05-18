# Strategy comparison

_5 labeled examples._

| Field | single_shot | reasoned |
|---|---|---|
| job_title | 1.000 | 1.000 |
| company | 1.000 | 1.000 |
| location | 0.600 | 0.800 |
| remote_policy | 1.000 | 1.000 |
| employment_type | 1.000 | 1.000 |
| seniority_level | 1.000 | 1.000 |
| years_experience_min | 0.800 | 0.800 |
| visa_sponsorship | 1.000 | 1.000 |
| required_skills | 0.697 | 0.714 |
| preferred_skills | 0.628 | 0.711 |
| salary_min | 1.000 | 1.000 |
| salary_max | 1.000 | 1.000 |
| **macro F1** | **0.894** | **0.919** |

## Cost
| Strategy | Parsed | Input tokens | Output tokens | Latency (s) |
|---|---|---|---|---|
| single_shot | 5/5 | 11071 | 953 | 15.6 |
| reasoned | 5/5 | 11631 | 1946 | 29.2 |

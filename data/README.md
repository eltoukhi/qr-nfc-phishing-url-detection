# Frozen URL snapshots

These files fix the second corpus used for the transfer experiments, so the
reported numbers do not depend on the state of the PhishTank and Tranco feeds
at the time someone runs the code.

| File | Rows | Size | MD5 | What it holds |
| --- | --- | --- | --- | --- |
| `corpus2.csv` | 20,000 | 849,295 B | `e3dd9626264442cc27a7558fab3959e0` | 10,000 verified PhishTank phishing URLs (label 0) + 10,000 Tranco domains written as `https://<domain>` (label 1) |
| `corpus2_www.csv` | 20,000 | 897,849 B | `31e51dd3c01defd3fcc5d46d6dff179b` | The same 10,000 phishing URLs + the Tranco top-10,000 domains written as `https://www.<domain>/` |

## Provenance

- Phishing URLs: PhishTank verified-online feed, `https://data.phishtank.com/data/online-valid.csv`, downloaded 2026-12-11 with 42,236 verified rows. Rows filtered to `verified = yes`, de-duplicated, then 10,000 sampled with `numpy.random.RandomState(42)`.
- Legitimate domains: Tranco top-1M list, list ID 8PNVV (`https://tranco-list.eu/list/8PNVV`), sorted by rank. `corpus2.csv` draws a random 10,000 of the top 20,000 (seed 42); `corpus2_www.csv` uses the top 10,000 in rank order, which is how `exp2b.py` builds it.
- The legitimate class is balanced by construction: 10,000 of each.

## Rebuilding

`exp2.py` and `exp2b.py` rebuild these corpora from the live feeds, which is why
their output drifts. `reproduce_table12.py` reads these snapshots instead and
reproduces the reported table.

## Terms

These are third-party data. PhiUSIIL is distributed by the UCI Machine Learning
Repository (dataset id 967), the phishing URLs come from PhishTank, and the
domains from Tranco. Their terms apply, not this repository's MIT licence.
The phishing URLs are live malicious addresses: handle them as data, do not
open them.

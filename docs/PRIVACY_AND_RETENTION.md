# What NeuroRoute stores (draft for the author, 3 December 2026)

Two SQLite files in `logs/`, both ignored by Git through `*.db`. They are
not encrypted. Nothing expires or is deleted automatically.

## Fields that can hold personal data or secrets

| File, table | Field | Content | Protection |
|---|---|---|---|
| cache.db, cache | response_text | Raw model reply | Not stored if the prompt or reply looks like a credential. Never redacted |
| neuroroute.db, traces | trace_json: query.text | The question as typed | Pattern redaction |
| | query.id, query.group | Caller's labels | Pattern redaction |
| | query.image_path, audio_path | File paths, which can contain a user name | Not specifically removed |
| | decision.extracted_text | Text read from an image | Pattern redaction |
| | steps[].detail | Routing reasons, passage IDs and scores | Pattern redaction |
| | checks[].detail, reason | Claims from the statement and verifier, calculator expressions | Pattern redaction |
| | answer, statement | Model's answer | Pattern redaction |
| | first_answer | Model's answer before the first escalation | Pattern redaction |
| | totals.failures | Failure reasons, which can quote the answer | Pattern redaction |
| neuroroute.db, calls | error | Backend error text | Pattern redaction |
| | prompt_hash | SHA-256 of the prompt | A short, guessable prompt could be confirmed by hashing guesses |
| cache.db, cache | key | SHA-256 of the call settings and prompt | Same as above |

Other columns (times, model IDs, token counts, cost, request IDs) and the
api_attempts table hold no question or answer text.

Pattern redaction does not recognise names, email addresses, phone
numbers, addresses, ID numbers or unfamiliar secret formats.

Separately, a live call would send the prompt to the model provider.
Free-tier terms may allow the provider to use it [TO VERIFY before any
live call]. Do not enter real personal or confidential data.

## Recommended retention (proposal, NOT implemented)

1. Use synthetic or public data only. This is the main protection.
2. Keep cache.db until the submission is judged, because replay and
   reproducibility depend on it. Then delete it.
3. Keep traces for evaluation evidence until judging ends, at most 30
   days after 6 December 2026. Then delete them.
4. Never remove the current day's api_attempts rows: the daily cap
   counts them.
5. Never share or commit the .db files. Export only aggregate metrics.

## Deletion

Nothing in the code deletes data. When the author approves: stop the app,
then delete the whole database file (cache.db, or neuroroute.db on a day
with no live calls). Deleting single rows can leave text recoverable in
the file unless it is also compacted with VACUUM. Deletion does not reach
backups, cloud-synced copies or the provider's records.

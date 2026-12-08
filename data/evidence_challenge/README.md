# Evidence verification challenge

**AI-written, not human-labelled.** Claude wrote the cases and their labels at
the author's request (8 December 2026). This is a development diagnostic. It is
**not** the specification's 30 hand-labelled NLI pairs, not the test set, and
no figure from it may be reported as a project result without saying this.

| File | Cases | Written by | Use |
|---|---|---|---|
| `development.jsonl` | 40 | The Claude session that changes the code | Tuning and regression |
| `holdout.jsonl` | 60 | A separate Claude agent that was not shown the code | Final measurement only |

The holdout writer and the implementer are the same kind of model, so the two
sets can share blind spots. All content is invented; no real people or data.

## Record format (one JSON object per line)

```json
{"id": "D001", "category": "C", "claim": "one declarative sentence",
 "passages": ["...", "..."], "risk": "low", "difficulty": "medium",
 "expected": {"relationship": "CONTRADICTS", "outcome": "CONTRADICTED",
              "explanation": "why"}}
```

The checker receives only `claim`, `passages` and whether `risk` is `high`.
Nothing under `expected` reaches it.

## Categories

A direct support, B direct contradiction, C contradiction in different words,
D irrelevant, E partial relevance, F negation and quantifiers, G numbers and
units, H time, I entity and role confusion, J mixed evidence, K high risk.

## Labels and the outcome each one requires

| Relationship | Meaning | Required outcome |
|---|---|---|
| SUPPORTS | The passages establish the whole claim, and none disputes it | SUPPORTED |
| CONTRADICTS | A passage shows the claim is false, and none supports it | CONTRADICTED |
| MIXED | One passage supports the claim and another disputes it | CONTRADICTED |
| IRRELEVANT | No passage addresses what the claim asserts | NOT_ESTABLISHED |
| PARTIALLY_RELEVANT | Only part of the claim is addressed; the rest is open | NOT_ESTABLISHED |
| AMBIGUOUS | The passages address it but cannot settle it either way | NOT_ESTABLISHED |

- **SUPPORTED**: the evidence check passes.
- **CONTRADICTED**: the check fails and says the evidence disputes the claim.
- **NOT_ESTABLISHED**: the check fails without claiming a dispute.

The required outcome is the same at both risk levels. What differs by risk is
what happens next: a high-risk question never gets an automatic acceptance
without review. A wrong SUPPORTED is the dangerous error; on a high-risk case
it is counted separately.

The checker has no notion of which document has more authority, so conflicting
passages of different authority are still MIXED.

## Holdout freeze

SHA-256 of `holdout.jsonl`, recorded when it was written, before any checking
code was changed for this challenge:

`3e82b97e448b21d560d054041b3f260a23163ce9f4be7b83ee78e949ce869158`

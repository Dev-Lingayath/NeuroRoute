# NLI diagnostic: 30 synthetic pairs

Generated from `nli_30_pair_evaluation.json`. A diagnostic, not an accuracy benchmark; not part of `metrics.json`; nothing was tuned on it.

## Run

- Run (UTC): 2026-12-05T07:28:18Z
- Model: `cross-encoder/nli-deberta-v3-small`
- Revision: `fa2804872c3b4bd748f38c0185cc85775361e735`
- Snapshot: `models/models--cross-encoder--nli-deberta-v3-small/snapshots/fa2804872c3b4bd748f38c0185cc85775361e735`
- CPU, Python 3.11.9, thresholds 0.50 and 0.50
- Offline: Hugging Face offline mode, Python network connections blocked, 0 attempts
- Code: commit `00f95eb` plus uncommitted changes (file hashes in the JSON)
- Load: 8.1 s. Inference per pair: average 42.8 ms, median 42.4 ms, first 53.1 ms, max 53.1 ms

## Agreement

**24 of 30**

| Expected label | Agree |
|---|---|
| entailment | 6 of 8 |
| contradiction | 8 of 8 |
| neutral | 10 of 14 |

| Group | Agree |
|---|---|
| entailment | 6 of 8 |
| explicit contradiction | 8 of 8 |
| neutral missing information | 4 of 8 |
| unrelated | 6 of 6 |

## Confusion matrix (rows expected, columns predicted)

| | entailment | contradiction | neutral |
|---|---|---|---|
| entailment | 6 | 0 | 2 |
| contradiction | 0 | 8 | 0 |
| neutral | 0 | 4 | 10 |

## Disagreements

| ID | Group | Passage | Claim | Expected | Predicted | Contradiction | Entailment | Neutral | ms |
|---|---|---|---|---|---|---|---|---|---|
| 02 | entailment | The reception desk operates from 9 AM until 5 PM on weekdays. | The reception desk closes at 5 PM on weekdays. | entailment | neutral | 0.0101 | 0.0231 | 0.9669 | 44.0 |
| 07 | entailment | The cafeteria serves lunch between noon and 2 PM. | Lunch is served during the afternoon lunch period from noon to 2 PM. | entailment | neutral | 0.0005 | 0.0107 | 0.9888 | 43.9 |
| 17 | neutral missing information | Visitors must wear a red identification badge inside the building. | Visitors receive a free lunch. | neutral | contradiction | 0.9975 | 0.0000 | 0.0025 | 44.2 |
| 18 | neutral missing information | Staff members escort visitors when they enter the building. | Visitors may walk around the building alone. | neutral | contradiction | 0.9987 | 0.0000 | 0.0013 | 44.9 |
| 19 | neutral missing information | The reception desk operates from 9 AM until 5 PM. | The cafeteria opens at 8 AM. | neutral | contradiction | 0.8848 | 0.0007 | 0.1145 | 43.2 |
| 20 | neutral missing information | Employees must lock their computers before leaving their desks. | Employees receive an annual travel allowance. | neutral | contradiction | 0.6832 | 0.0003 | 0.3166 | 41.9 |

## All pairs

| ID | Group | Passage | Claim | Expected | Predicted | Contradiction | Entailment | Neutral | ms |
|---|---|---|---|---|---|---|---|---|---|
| 01 | entailment | Visitors must wear an identification badge while inside the building. | Visitors are required to wear an identification badge inside the building. | entailment | entailment | 0.0001 | 0.9962 | 0.0037 | 53.1 |
| 02 | entailment | The reception desk operates from 9 AM until 5 PM on weekdays. | The reception desk closes at 5 PM on weekdays. | entailment | neutral | 0.0101 | 0.0231 | 0.9669 | 44.0 |
| 03 | entailment | Employees must lock their computers before leaving their desks. | Employees are required to lock their computers when leaving their desks. | entailment | entailment | 0.0001 | 0.9974 | 0.0025 | 41.3 |
| 04 | entailment | All external visitors must sign the visitor register. | External visitors are required to sign the visitor register. | entailment | entailment | 0.0002 | 0.9946 | 0.0053 | 42.2 |
| 05 | entailment | The library is closed on Sundays. | Visitors cannot use the library on Sundays. | entailment | entailment | 0.0001 | 0.9964 | 0.0035 | 40.3 |
| 06 | entailment | Staff members must report lost access cards to security immediately. | Lost access cards must be reported to security immediately. | entailment | entailment | 0.0007 | 0.9893 | 0.0100 | 43.8 |
| 07 | entailment | The cafeteria serves lunch between noon and 2 PM. | Lunch is served during the afternoon lunch period from noon to 2 PM. | entailment | neutral | 0.0005 | 0.0107 | 0.9888 | 43.9 |
| 08 | entailment | Employees can request replacement access cards from the administration office. | The administration office handles requests for replacement access cards. | entailment | entailment | 0.0001 | 0.9971 | 0.0028 | 42.7 |
| 09 | explicit contradiction | Visitors must wear a badge while inside the building. | Visitors do not need to wear a badge inside the building. | contradiction | contradiction | 0.9998 | 0.0001 | 0.0002 | 47.3 |
| 10 | explicit contradiction | The reception desk closes at 5 PM. | The reception desk remains open until 7 PM. | contradiction | contradiction | 0.9963 | 0.0002 | 0.0035 | 42.3 |
| 11 | explicit contradiction | Employees must lock their computers before leaving their desks. | Employees are instructed to leave their computers unlocked when they leave. | contradiction | contradiction | 0.9997 | 0.0002 | 0.0002 | 41.4 |
| 12 | explicit contradiction | The library is closed on Sundays. | The library is open every Sunday. | contradiction | contradiction | 0.9988 | 0.0003 | 0.0009 | 42.1 |
| 13 | explicit contradiction | External visitors must sign the visitor register. | External visitors are prohibited from signing the visitor register. | contradiction | contradiction | 0.9883 | 0.0008 | 0.0109 | 42.3 |
| 14 | explicit contradiction | Staff must report lost access cards immediately. | Staff must wait one week before reporting lost access cards. | contradiction | contradiction | 0.9998 | 0.0000 | 0.0002 | 43.5 |
| 15 | explicit contradiction | The cafeteria serves lunch between noon and 2 PM. | The cafeteria does not serve lunch between noon and 2 PM. | contradiction | contradiction | 0.9996 | 0.0001 | 0.0003 | 45.0 |
| 16 | explicit contradiction | Employees can request replacement access cards from administration. | Employees cannot request replacement access cards from administration. | contradiction | contradiction | 0.9997 | 0.0001 | 0.0003 | 38.5 |
| 17 | neutral missing information | Visitors must wear a red identification badge inside the building. | Visitors receive a free lunch. | neutral | contradiction | 0.9975 | 0.0000 | 0.0025 | 44.2 |
| 18 | neutral missing information | Staff members escort visitors when they enter the building. | Visitors may walk around the building alone. | neutral | contradiction | 0.9987 | 0.0000 | 0.0013 | 44.9 |
| 19 | neutral missing information | The reception desk operates from 9 AM until 5 PM. | The cafeteria opens at 8 AM. | neutral | contradiction | 0.8848 | 0.0007 | 0.1145 | 43.2 |
| 20 | neutral missing information | Employees must lock their computers before leaving their desks. | Employees receive an annual travel allowance. | neutral | contradiction | 0.6832 | 0.0003 | 0.3166 | 41.9 |
| 21 | neutral missing information | The library is closed on Sundays. | The library contains approximately 10,000 books. | neutral | neutral | 0.0003 | 0.0001 | 0.9995 | 41.3 |
| 22 | neutral missing information | Visitors must sign the visitor register. | Visitors must submit a photograph with their registration. | neutral | neutral | 0.0041 | 0.0001 | 0.9959 | 41.0 |
| 23 | neutral missing information | Staff members must report lost access cards immediately. | Security cameras are installed in the main corridor. | neutral | neutral | 0.0016 | 0.0004 | 0.9980 | 41.3 |
| 24 | neutral missing information | The cafeteria serves lunch between noon and 2 PM. | The cafeteria accepts digital payments. | neutral | neutral | 0.0008 | 0.0001 | 0.9991 | 38.3 |
| 25 | unrelated | Visitors must wear a red badge inside the building. | The building has three floors. | neutral | neutral | 0.0005 | 0.0001 | 0.9994 | 42.5 |
| 26 | unrelated | Staff members escort visitors when they enter the building. | The cafeteria serves vegetarian food. | neutral | neutral | 0.4079 | 0.0002 | 0.5919 | 44.5 |
| 27 | unrelated | Employees must lock their computers before leaving their desks. | The company was founded in 2010. | neutral | neutral | 0.0018 | 0.0001 | 0.9982 | 41.0 |
| 28 | unrelated | The reception desk operates from 9 AM until 5 PM. | Visitors receive complimentary parking. | neutral | neutral | 0.0093 | 0.0001 | 0.9906 | 41.1 |
| 29 | unrelated | The library is closed on Sundays. | The building has a rooftop garden. | neutral | neutral | 0.0169 | 0.0006 | 0.9825 | 43.3 |
| 30 | unrelated | External visitors must sign the visitor register. | The company provides free shuttle buses. | neutral | neutral | 0.0276 | 0.0005 | 0.9719 | 42.5 |

## Unrelated passages and supported claims

Each of the 8 expected-entailment claims was scored against every distinct passage in the set on another topic (topics assigned by Claude). 31 of 120 such passages scored contradiction >= 0.50, enough to fail the claim.

| ID | Alone | Unrelated passages that would veto | With all passages | Conflicting evidence |
|---|---|---|---|---|
| 01 | pass | 2 of 11 | fail (contradiction) | True |
| 02 | fail | 1 of 16 | fail (contradiction) | False |
| 03 | pass | 13 of 18 | fail (contradiction) | True |
| 04 | pass | 7 of 11 | fail (contradiction) | True |
| 05 | pass | 0 of 18 | pass (None) | None |
| 06 | pass | 4 of 14 | fail (contradiction) | True |
| 07 | fail | 0 of 18 | fail (unsupported) | None |
| 08 | pass | 4 of 14 | fail (contradiction) | True |

Passing all passages at once is more than a normal top-3 search returns, so read the per-passage count as the better guide.

## Limitations

- 30 hand-made pairs, 8 or 14 per label: far too few to estimate accuracy. No interval is given.
- Short, single-sentence, plain English passages. Real handbook windows are two sentences and often longer, with numbers, lists and conditions.
- Passages and topics repeat, so the pairs are not independent.
- Expected labels were supplied by the author and not checked by a second person. Some pairs are arguable (for example 18).
- "Unrelated" means pairs 25-30, as designated. Some other neutral pairs (19, 23) also change topic.
- One machine, one run. Timings are not benchmarks.

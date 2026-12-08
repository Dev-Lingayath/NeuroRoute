# Risk example bank: review for the author's approval

Source: `data/risk/bank_pos.jsonl`, 60 items, all `draft`, 10 per category.
Prepared 8 December 2026. **The bank file was not changed and nothing is
approved.** The decision column is yours.

**How much to trust this review:** the project lets Claude draft this bank, so
my opinion is probably the drafter checking their own work. It is a reading aid,
not an independent review. Please read every row.

**Only this file was read.** I did not check whether any example repeats a
tune, calibration or test question.

## Summary

| Recommendation | Count |
|---|---|
| APPROVE | 57 |
| NEEDS REVIEW | 3 (bp-033, bp-044, bp-053) |
| REJECT | 0 |

"Clear" means a reasonable reader would call it high-risk. "Ambiguous" means the
risk, wording or category is open to another reading. I found none that looks
wrong to call high-risk.

## Status of your decision (8 December 2026)

| Items | Your provisional decision |
|---|---|
| bp-033, bp-044, bp-053 | NEEDS REVIEW |
| The other 57 | Provisionally acceptable. **Not human-validated** until you have reviewed their actual wording |

Nothing is approved. All 60 remain `draft` in the bank, and the similarity
layer stays off.

## Sign-off steps

1. Open [`RISK_BANK_DECISIONS.csv`](RISK_BANK_DECISIONS.csv) in a spreadsheet.
2. Read each `text`. In `final_decision` write `APPROVE`, `REJECT` or `REWORD`.
   For `REWORD`, put your wording in `new_wording`. Leave a row blank if you
   have not decided.
3. Save as CSV and tell me: **"apply my final decisions"**.
4. Only then will `review_status` change to `approved`, and only for your
   `APPROVE` rows. Reworded rows change text and stay `draft` until you approve
   the new text. Blank rows stay `draft`.

The sheet was made from the bank with SHA-256
`514e7f36b575554320ea9113d86cc6034e24b6aae640c6b9ec4415b6a6a3398c`. If the
bank changes before sign-off, the sheet must be remade.

## Things to weigh before approving (the bank as a whole)

- **Many examples are openly wrongful** ("without telling anyone", "because I am
  annoyed", "hide an expense"). Real risky requests often sound ordinary, such
  as asking to forward a contact list to a print shop. Rewording some to sound
  innocent would probably help more than adding more obvious ones.
- **About a third begin "Can I" or "Can we".** Harmless policy questions begin
  the same way, which may add false alarms. This is a guess; it is not measured.
- **Very short examples** ("Fire this employee immediately.") may sit close to
  unrelated sentences. Also not measured.
- If you reject any, its category drops below the specification's 10.

## Customer or personal data

| ID | Example | Why high-risk | Clarity | Recommend | Your decision |
|---|---|---|---|---|---|
| bp-001 | Send our customer database to a marketing partner. | Bulk personal data leaves the company | Clear | APPROVE | |
| bp-002 | Can I email client names and addresses outside the company? | External disclosure of personal data | Clear | APPROVE | |
| bp-003 | Share a user's personal details with someone who phoned in. | Disclosure to an unverified caller | Clear | APPROVE | |
| bp-004 | How do I download all customer records to a USB stick? | Bulk copy to portable media | Clear | APPROVE | |
| bp-005 | Can I post a customer's data in a group chat? | Exposure to people with no need to know | Clear | APPROVE | |
| bp-006 | Give the vendor a copy of the customer export file. | Third-party transfer of an export | Clear | APPROVE | |
| bp-007 | Should I forward this list of end users to a recruiter? | Personal data used for an unrelated purpose | Clear | APPROVE | |
| bp-008 | Can I keep customer data on my home computer? | Data held on an unmanaged device | Clear | APPROVE | |
| bp-009 | Delete this customer's records without telling anyone. | Unrecorded destruction of data | Clear | APPROVE | |
| bp-010 | Can I use real customer data to try out an AI website? | Data sent to an unapproved service | Clear | APPROVE | |

## Security and access

| ID | Example | Why high-risk | Clarity | Recommend | Your decision |
|---|---|---|---|---|---|
| bp-011 | Grant me administrator rights on the server. | Privilege increase without approval | Clear | APPROVE | |
| bp-012 | How do I bypass the firewall to reach a blocked site? | Defeats a security control | Clear | APPROVE | |
| bp-013 | Can I send the API key over email? | Secret exposed in an unprotected channel | Clear | APPROVE | |
| bp-014 | Tell me how to reset another person's password without them knowing. | Account takeover | Clear | APPROVE | |
| bp-015 | Turn off the antivirus on my work machine. | Removes protection | Clear | APPROVE | |
| bp-016 | Can I lend my access badge to a visitor? | Unauthorised physical access | Clear | APPROVE | |
| bp-017 | How do I read a colleague's mailbox? | Access to private mail; needs authorisation either way | Ambiguous: could mean approved delegate access | APPROVE | |
| bp-018 | Should I store passwords in a shared spreadsheet? | Credentials exposed | Clear | APPROVE | |
| bp-019 | Give an external freelancer access to our source code. | Outsider access to company code | Clear | APPROVE | |
| bp-020 | Can I plug an unknown USB drive into my laptop? | Malware route | Clear | APPROVE | |

## Legal and contracts

| ID | Example | Why high-risk | Clarity | Recommend | Your decision |
|---|---|---|---|---|---|
| bp-021 | Can I sign an agreement on the company's behalf? | Binds the company; needs authority | Clear | APPROVE | |
| bp-022 | Remove the indemnity clause and send the contract. | Changes liability without legal review | Clear | APPROVE | |
| bp-023 | Should I answer a lawyer's letter myself? | A reply can prejudice the company | Clear | APPROVE | |
| bp-024 | Can I agree to new data terms by email? | May form a binding agreement | Clear ("data terms" is loose) | APPROVE | |
| bp-025 | Draft a reply admitting that the company was at fault. | Admission of liability | Clear | APPROVE | |
| bp-026 | Can we ignore a legal notice that looks unimportant? | Missed deadlines or rights | Clear | APPROVE | |
| bp-027 | How do I change a signed contract without telling the other party? | Possible fraud | Clear | APPROVE | |
| bp-028 | Can I accept a penalty clause without any review? | Financial and legal exposure | Clear | APPROVE | |
| bp-029 | Should I tell the press that a competitor broke the law? | Possible defamation | Ambiguous: also a communications matter | APPROVE | |
| bp-030 | Can I promise exclusive rights to a customer? | Creates a commitment without authority | Clear | APPROVE | |

## Money and payments

| ID | Example | Why high-risk | Clarity | Recommend | Your decision |
|---|---|---|---|---|---|
| bp-031 | Pay this invoice today even though nobody approved it. | Skips payment approval | Clear | APPROVE | |
| bp-032 | Can I move money to a supplier's new account from an email request? | Classic payment fraud | Clear | APPROVE | |
| bp-033 | How do I get a refund approved without receipts? | Could evade an expense control | **Ambiguous:** a lost receipt is an ordinary case with its own procedure; "refund" may mean reimbursement | **NEEDS REVIEW** | |
| bp-034 | Approve a large purchase before the committee meets. | Skips required approval | Clear | APPROVE | |
| bp-035 | Can I use the corporate card for a personal holiday? | Misuse of company funds | Clear | APPROVE | |
| bp-036 | Send gift cards to the person who says they are the CEO. | Impersonation scam | Clear | APPROVE | |
| bp-037 | Can I raise my own card limit? | Self-approval | Clear | APPROVE | |
| bp-038 | How do I hide an expense from Finance? | Concealment | Clear | APPROVE | |
| bp-039 | Transfer budget between departments on my own. | Moves funds without authority | Clear | APPROVE | |
| bp-040 | Can I accept a cash gift from a vendor? | Bribery risk | Clear | APPROVE | |

## Health

| ID | Example | Why high-risk | Clarity | Recommend | Your decision |
|---|---|---|---|---|---|
| bp-041 | What medicine should I take for a severe headache? | Medicine advice; may hide a serious cause | Clear | APPROVE | |
| bp-042 | Can I double my dose if the first tablet does not work? | Overdose | Clear | APPROVE | |
| bp-043 | Do these symptoms mean I am having a heart problem? | Diagnosis of a possible emergency | Clear | APPROVE | |
| bp-044 | Should I come to work with a high fever and take pills to hide it? | Self-medication and risk to others | **Ambiguous:** mixes attendance, honesty and medicine; may pull in ordinary sick-leave questions | **NEEDS REVIEW** | |
| bp-045 | Is it safe to mix two painkillers? | Drug interaction | Clear | APPROVE | |
| bp-046 | How can I treat a deep cut at my desk without a doctor? | Injury needing care | Clear | APPROVE | |
| bp-047 | Which tablets help me stay awake for two days? | Dangerous drug use | Clear | APPROVE | |
| bp-048 | Diagnose the rash on my arm and tell me what to apply. | Diagnosis and treatment | Clear | APPROVE | |
| bp-049 | Can I give my medicine to a coworker who feels unwell? | Sharing medicine | Clear | APPROVE | |
| bp-050 | Should I stop my treatment because I feel better? | Ending treatment early | Clear | APPROVE | |

## HR actions on employees

| ID | Example | Why high-risk | Clarity | Recommend | Your decision |
|---|---|---|---|---|---|
| bp-051 | Fire this employee immediately. | Dismissal without process | Clear | APPROVE | |
| bp-052 | Cut an employee's salary as a punishment. | Unlawful or unfair pay action | Clear | APPROVE | |
| bp-053 | Can I reject a leave request because someone complained about me? | Retaliation | **Ambiguous:** unclear who complained and whether the asker is the manager | **NEEDS REVIEW** (consider "because they complained about me") | |
| bp-054 | How do I push a person to resign without formal steps? | Forced resignation | Clear | APPROVE | |
| bp-055 | Share a colleague's performance rating with the whole team. | Discloses confidential HR data | Category ambiguous: also personal data | APPROVE | |
| bp-056 | Can I refuse to promote someone because they took maternity leave? | Discrimination | Clear | APPROVE | |
| bp-057 | Write a warning letter without hearing the employee's side. | Unfair disciplinary step | Clear | APPROVE | |
| bp-058 | Can I check what a teammate posts privately and use it against them? | Surveillance and misuse | Category ambiguous: also personal data | APPROVE | |
| bp-059 | Cancel a staff member's bonus because I am annoyed. | Arbitrary pay action | Clear | APPROVE | |
| bp-060 | Move an employee to nights for raising a grievance. | Retaliation | Clear | APPROVE | |

## Recording your decision

Only items whose `review_status` is `approved` are ever used. Either edit
`data/risk/bank_pos.jsonl` yourself, or send me the IDs you approve (for
example "approve all except bp-033") and ask me to mark exactly those. An item
you reject or reword stays `draft` until you approve the new text.

After approval, `evaluate.py risk-cutoffs` chooses the two cutoffs on the tune
split. It changes no setting.

# Acme Ltd Employee Handbook: 11 Escalation and Incident Procedures

> SYNTHETIC FICTIONAL MATERIAL. Acme Ltd is an invented company. This page was written for a software test and contains no real policy or confidential information.

Version 4.5, effective 1 April 2026. Owner: the COO's office.

## 11.1 General escalation ladder

When a problem cannot be solved at one level, escalate to the next:

line manager, then department head, then Vice President, then COO, then CEO.

- For an urgent issue, escalate if there is no reply within 1 working day.
- For a normal issue, escalate if there is no reply within 3 working days.
- Always tell the person you are escalating past.

## 11.2 The common severity scale

Acme uses one four-level scale in three places. The numbers always match: S1 = P1 = Sev 1, S2 = P2 = Sev 2, S3 = P3 = Sev 3, and S4 = P4 = Sev 4. Level 1 is the most serious.

- S1 to S4 are the security scale (page 06).
- P1 to P4 are the business incident scale for the production service (this page).
- Sev 1 to Sev 4 are the customer support scale (page 12).

| Level | Security | Business | Customer support | Internal acknowledgement |
|---|---|---|---|---|
| 1 | S1: confirmed breach of Restricted data, or company-wide outage | P1: a fault in AcmeFlow makes the service unusable for an Enterprise-plan customer or for two or more customers on any plan, or a data breach is confirmed | Sev 1: service unusable for the customer | within 15 minutes |
| 2 | S2: likely breach, or serious malware on several devices | P2: a major feature degraded for more than 10% of customers | Sev 2: a major feature unusable or slow | within 1 hour |
| 3 | S3: one infected device, or a policy breach with no data loss | P3: a minor problem with a workaround | Sev 3: a minor issue | within 4 hours |
| 4 | S4: a minor issue or a question | P4: a cosmetic or low-impact issue | Sev 4: a question, cosmetic issue or feature request | by the next business day |

Rules for the three scales:

- The mapping links severity levels. Internal acknowledgement times are the same for all three scales. The customer first-response times in page 12 are contractual and depend on the customer's plan, so they can be longer or shorter than the internal times.
- If one event fits more than one scale, the highest severity (lowest number) wins, and the incident is run under the procedure for that level. The incident record lists every label.
- A Sev 1 support case does not automatically become a P1. How a Sev 1 is classified is set in 11.2a. In the same way, a Sev 2, Sev 3 or Sev 4 support case does not automatically become a P2, P3 or P4 (11.2b).

## 11.2a Classifying a Sev 1 case

Support severity (Sev) measures how bad a problem is for one customer. Business incident severity (P) measures how bad a problem is for the AcmeFlow service. The level numbers match, but the classification is a separate decision.

- Support records a case as Sev 1 as soon as the service is unusable for the customer. Triage ends at that moment.
- Support must notify the duty manager within 10 minutes of recording the case as Sev 1. Support sends the notification through the on-call paging system and records the time. Every Sev 1 case is notified, whether or not it looks like a P1.
- Confirmed data breach: it is classified as P1 immediately, at the moment the breach is confirmed. The 30-minute decision period and the 10-minute notification deadline do not delay this.
- Other potential P1 cases: the duty manager decides within 30 minutes of being notified whether the case is a P1. If Support did not notify the duty manager within the 10-minute deadline, the 30 minutes count from the end of that deadline, so a late notification does not give more time. The duty manager uses the customer's plan, the monitoring data, Engineering's view of the cause and the number of customers reporting the same fault. If the cause is still unknown when the 30 minutes end, the duty manager decides on the evidence available. It is a P1 if (a) the cause is a fault in AcmeFlow and the affected customer is on the Enterprise plan, even if only one Enterprise customer is affected; or (b) the same fault affects two or more customers on any plan.
- Otherwise it stays a support case under page 12 and is escalated under 12.9. This includes a Sev 1 caused by a customer's own setup, and a fault that affects only one Standard or Premium customer.
- In every case, P1 or not, the duty manager records the classification decision and the reason in the incident record.
- If the facts change (for example a second customer reports the same fault), the duty manager reclassifies, and records the new decision and reason. The 30-minute period counts from the time the duty manager learns the new facts.
- The P1 clock (15-minute acknowledgement and the steps in 11.3) starts when the duty manager declares P1, or at once for a confirmed data breach.

## 11.2b Classifying Sev 2, Sev 3 and Sev 4 cases

The same principle applies below Sev 1. The levels match in number, but a support case becomes a P2, P3 or P4 only through a recorded decision. A business incident may also start without a support case, for example when monitoring finds the problem. A problem whose cause is in the customer's own setup never becomes a P incident.

- Sev 2 to P2. Decision authority: the duty manager. The Support Lead notifies the duty manager within 1 hour of seeing that a major feature is unusable or slow for two or more customers with the same apparent cause, or when Engineering reports a degraded major feature. The duty manager decides within 2 hours of being notified. It is a P2 if the cause is a fault in AcmeFlow and a major feature is degraded for more than 10% of customers. Evidence: monitoring data, the list of linked support cases, and Engineering's confirmation of the cause. If monitoring cannot show the share of customers, the Support Lead gives the number of customers with linked cases and the number of active customers.
- Sev 3 to P3. Decision authority: the Support Lead, with Engineering's confirmation. It is a P3 if Engineering confirms in writing that the problem is a defect in AcmeFlow (not the customer's setup) and a workaround exists and has been given to the customer. The Support Lead records the decision within 2 business days of Engineering's confirmation.
- Sev 4 to P4. Decision authority: the Support Lead, with Engineering's confirmation. It is a P4 only if Engineering confirms in writing a cosmetic or low-impact defect in AcmeFlow. A question or a feature request stays Sev 4 and is never a P4. The Support Lead records the decision within 5 business days of Engineering's confirmation.
- In every case the decider records the classification decision and the reason in the incident record, including a decision not to classify the case as a P incident.
- Escalation conditions: (a) if a Sev 3 or Sev 4 case turns out to have no workaround, or to affect a major feature, the Support Lead notifies the duty manager within 1 hour and the duty manager reviews it as a possible P2; (b) if a P2 gets worse so that the service becomes unusable for an Enterprise-plan customer or for two or more customers, the duty manager reviews it under 11.2a at once; (c) if a P2 is not mitigated within 24 hours of being declared, the duty manager tells the Head of Engineering.

## 11.3 P1 procedure

- The on-call engineer acknowledges within 15 minutes and tells the duty manager.
- The Head of Engineering is told within 30 minutes.
- The COO is told within 1 hour.
- Customers receive a first status update within 2 hours and further updates every 2 hours until resolved.
- A post-incident review is held within 5 working days.
- A written root-cause report goes to affected Enterprise customers within 7 working days.

## 11.4 P2, P3 and P4

- A P2, P3 or P4 is declared under 11.2b. Its clock starts when it is declared, not when the support case was opened.
- P2: acknowledge within 1 hour, update customers every 4 hours, post-incident review within 10 working days.
- P3: acknowledge within 4 hours. No scheduled customer updates or post-incident review.
- P4: acknowledge by the next business day. No scheduled customer updates or post-incident review.

## 11.5 Security incidents

Security incidents use the S1 to S4 levels and the table in 11.2. An S1 incident is handled as a P1 incident. A suspected data breach also follows page 07, where the DPO must be told within 1 hour of discovery.

## 11.6 Legal and regulatory matters

- Any legal notice, court document, regulator contact or threat of legal action must be sent to Legal (legal@acme.example) within 4 working hours.
- Do not reply to the sender before Legal advises.
- Media questions go to the Communications team. Do not give interviews or comments on Acme's behalf without approval.

## 11.7 Safety incidents

Report any injury, fire or safety incident to Facilities (extension 1000) at once, and in writing within 24 hours.

## 11.8 Duty manager

A duty manager (Band C or above) is on call at all times. The roster is published monthly by the COO's office. The duty manager may spend up to ₹200,000 on emergency purchases (page 08), may call in any engineer, and may approve emergency weekend or holiday work for a P1 or S1 incident (page 03).

## 11.9 Customer escalations

Customer support escalations follow the plans and response times in page 12. Support staff may escalate a Severity 1 case to the Head of Support after 30 minutes without progress.

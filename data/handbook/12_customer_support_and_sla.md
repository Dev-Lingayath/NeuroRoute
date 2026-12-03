# Acme Ltd Employee Handbook: 12 Customer Support and SLA

> SYNTHETIC FICTIONAL MATERIAL. Acme Ltd is an invented company. This page was written for a software test and contains no real policy or confidential information.

Version 4.5, effective 1 April 2026. Owner: Head of Support.

## 12.1 Support plans

AcmeFlow customers buy one of three plans. Fees are per month.

- Standard: ₹40,000. Support hours are Monday to Friday, 9:00 to 18:00 IST.
- Premium: ₹95,000. Support is 24 hours a day, Monday to Friday.
- Enterprise: ₹250,000. Support is 24 hours a day, 7 days a week, with a named Customer Success Manager (CSM).

These are service hours for customers. They are not employee working hours (page 01). "Business hours" and "business days" in this page follow the Standard plan hours and the working-day definition in page 01.

## 12.2 Case severity (Sev 1 to Sev 4)

The customer support scale matches the other two scales (page 11): Sev 1 = P1 = S1, Sev 2 = P2 = S2, Sev 3 = P3 = S3, Sev 4 = P4 = S4.

- Sev 1: the service is unusable for the customer. A Sev 1 case is not automatically a P1. The duty manager classifies it under page 11, section 11.2a.
- Sev 2: a major feature is unusable or slow.
- Sev 3: a minor issue.
- Sev 4: a question, a cosmetic issue or a feature request.

A Sev 2, Sev 3 or Sev 4 case is not automatically a P2, P3 or P4 either. The classification rules are in page 11, section 11.2b.

## 12.3 First response times

These are contractual. They are different from the internal acknowledgement times in page 11.

- Standard: Sev 1 within 4 business hours; Sev 2 within 8 business hours; Sev 3 within 2 business days; Sev 4 within 5 business days.
- Premium: Sev 1 within 1 hour; Sev 2 within 4 hours; Sev 3 within 1 business day; Sev 4 within 3 business days.
- Enterprise: Sev 1 within 15 minutes; Sev 2 within 1 hour; Sev 3 within 8 hours; Sev 4 within 2 business days.

For Premium and Enterprise, hours count only during the plan's support coverage.

## 12.4 Monthly uptime commitment

- Standard: 99.5%. Premium: 99.9%. Enterprise: 99.95%.
- Measurement period: one calendar month, in IST.
- Uptime percent = (total minutes in the month minus minutes of downtime) divided by total minutes in the month, times 100, rounded to two decimal places. Downtime is any minute in which Acme's monitoring, checked every minute, shows the service unavailable to the customer.
- Planned maintenance is not downtime if it is announced 7 days ahead, takes place on a Sunday between 01:00 and 05:00 IST, and totals no more than 4 hours in the month.
- The uptime commitment applies 24 hours a day on every plan, even if support coverage is shorter.

## 12.5 Uptime credit ranges

A credit is due only if measured uptime is below the plan's commitment. The same credit ranges apply to every plan:

- 5% of the monthly fee: uptime of at least 99.00% but below the plan's commitment.
- 10% of the monthly fee: uptime of at least 98.00% but below 99.00%.
- 25% of the monthly fee: uptime below 98.00%.

Per plan this means:

- Standard (commitment 99.5%): 5% for 99.00% to 99.49%; 10% for 98.00% to 98.99%; 25% below 98.00%.
- Premium (commitment 99.9%): 5% for 99.00% to 99.89%; 10% for 98.00% to 98.99%; 25% below 98.00%.
- Enterprise (commitment 99.95%): 5% for 99.00% to 99.94%; 10% for 98.00% to 98.99%; 25% below 98.00%.

## 12.6 Cumulative credits and the 30% cap

- An uptime credit (12.5) and a response-time credit are cumulative. Both can apply in the same month.
- Response-time credit: 5% of the monthly fee for each Severity 1 case in the month where Acme missed the first-response time in 12.3. The same Severity 1 case may earn a response-time credit even if its outage also caused an uptime credit.
- There is one cap. The total of all uptime credits and response-time credits for one month may not be more than 30% of that month's plan fee (before GST). Anything above 30% is not paid.
- Calculation order: (1) one uptime credit only, the tier for the measured uptime, never more than one tier; (2) add 5% for each Severity 1 case with a missed first response; (3) add the two; (4) cap the total at 30% of that month's plan fee before GST; (5) round to the nearest rupee.
- Example: an Enterprise customer pays ₹250,000. Uptime was 97.50% (25%) and two Severity 1 first responses were missed (2 x 5% = 10%). The total of 35% is capped at 30%, which is ₹75,000.
- Goodwill credits (12.8) are separate and do not count toward the 30% cap.

## 12.7 Claiming, approving and settling a service credit

1. The customer makes one claim per month through the support portal within 30 calendar days after the last day of the month. A corrected claim made within the same 30 days replaces the earlier claim.
2. The Support Lead checks the monitoring report within 5 working days.
3. Approval is on the capped amount from 12.6, before GST. A credit of ₹25,000 or less is approved by the Support Lead. A credit above ₹25,000 is approved by the Head of Support. The approver records the decision within 5 working days of the check. The approval date starts the 90-day period in step 5.
4. The credit is applied to the next invoice issued after approval (see 12.7a for monthly, quarterly and annual billing). If that invoice is smaller than the credit, the unused balance carries to later invoices. A credit is not paid in cash while the customer continues to be invoiced.
5. Settlement of an unused approved credit. If any balance of an approved credit is still unused 90 days after the approval date, it is settled by bank transfer, together with the GST described in 12.7a. This is the payment of a credit that was already approved. It is not a goodwill credit: the amount cannot be more than the approved balance, the goodwill limits in 12.8 do not apply, and the amount does not count toward the 30% cap a second time.
6. Authority and timing for the settlement: the person who approved the credit (the Support Lead or the Head of Support) confirms in writing, within 5 working days after day 90, the unused balance. The Finance Controller then releases the payment within 15 working days after that confirmation, to the bank account on the customer record.
7. A claim made after the 30-day deadline is refused unless the Head of Support makes an exception.

## 12.7a Monthly, quarterly and annual billing, and GST

- A credit is always worked out for one calendar month at a time under 12.5 and 12.6, on that month's plan fee, whatever the billing period. The 30% cap applies to each month separately. Unused cap in one month is not carried to another month, and credits from different months are never added together under one cap.
- Monthly plan fee. This is the fee in 12.1. If the customer's contract price is different, the monthly plan fee is the invoice total (before GST) divided by the number of months the invoice covers.
- Monthly billing: the invoice covers one month. An approved credit is applied to the next monthly invoice issued after approval.
- Quarterly billing: the invoice covers 3 months. Each month's credit is claimed and approved separately (12.7, one claim per month), and is applied to the next quarterly invoice issued after approval.
- Annual billing: the invoice covers 12 months. Each month's credit is claimed and approved separately and is applied to the next annual invoice issued after approval.
- How credits accumulate. The approved credits of one customer form a running credit balance, listed by approval date. Each approved credit has its own 90-day period that starts on its own approval date. Credits are used oldest first. The most a customer can earn in a billing period is the total of the capped monthly credits: for example, up to 90% of one month's plan fee over a quarter (30% for each of 3 months).
- Settlement still applies. Any part of an approved credit that is unused when its own 90th day passes is settled by bank transfer under step 5 of 12.7. With quarterly or annual billing the next invoice can be more than 90 days after approval, so such a credit is often settled by bank transfer instead of being applied to an invoice.
- GST. A credit is worked out on the fee before GST. Because a service credit lowers the price of the service, Acme issues a credit note that reduces the invoice value and reverses the GST on the credited amount, at the GST rate shown on the original invoice. The customer therefore receives the credit plus the GST on it. When the credit is applied to an invoice, the invoice goes down by that total. When it is settled by bank transfer, the payment is that total. The 30% cap, the ₹25,000 approval limit and the check against the approved balance use the amount before GST. The GST on a credit does not count toward the cap.

## 12.8 Refunds and goodwill credits

- A refund for a billing error may be asked for within 30 days of the invoice date and can be up to 100% of the error.
- Goodwill credits (not caused by an SLA breach) may be approved by: the Support Lead up to ₹10,000; a Customer Success Manager up to ₹50,000; the Head of Support up to ₹200,000. Anything above ₹200,000 needs the COO or CFO. Each limit is inclusive.

## 12.9 Escalation inside support

Tier 1 passes a case to Tier 2 if it is not solved in the first response window. For Severity 1, after 30 minutes with no progress, the case goes to the Head of Support. If a customer is still unhappy, the Head of Support informs the COO.

## 12.10 Handling customer data

Support staff never ask a customer for a password. Restricted data in a case attachment must be removed or masked before sharing it inside Acme. Support call recordings are kept for 90 days (page 07).

## 12.11 Contracts

Customer contracts up to ₹2,000,000 a year are signed by the Sales Director. Larger contracts are signed by the CEO or the CFO (page 09).

# 8D Report – Edge cracks and chips on Tempering Pre-Assembly L2

*Based on simulated plant data. Numbers come from `output/` after running `python run_all.py`.*

| | |
|---|---|
| Report no. | 8D-WIQ-001 |
| Line | Tempering Pre-Assembly L2 |
| Period | 2026-11-19 to 2026-11-23 |
| Opened by | Rohith Singhu |

## D1 – Team
Quality analyst (owner), tempering line lead, furnace maintenance technician, process engineer.

## D2 – Problem description
From 19 to 23 Nov, the daily defect rate on Tempering Pre-Assembly L2 rose above the p-chart upper control limit on all five days. The defect rate was 13.85% (845 lites inspected) against 3.89% in the rest of the month (4,272 lites). The defect mix changed: edge cracks became the top defect (60), followed by chips (35) and bubbles (22).

## D3 – Containment
- Quarantine all L2 lites produced 19–23 Nov and re-inspect edges.
- Hold shipment of affected ARG racks until re-inspection is complete.
- Add 100% edge inspection on L2 until the root cause is confirmed.

## D4 – Root cause
- **SPC evidence:** the I-chart for L2 furnace temperature shows a sustained shift to about 650 °C (target 640 °C) in the same window, with 38 readings above the UCL. For the month, L2 furnace temperature has Ppk 0.76 (overall spread), the lowest of all line/variable pairs, and Cpk 1.14 (within-shift spread). The gap between the two shows the problem is a shift in the process over days, not random noise within a shift. Excluding the drift days, Ppk recovers to 1.23 (see `output/spc/capability_report_tempering_L2.png`).
- **5 Whys:** edges cracked → glass overheated in the tempering furnace → furnace ran about 10 °C hot → a temperature control drift was not caught → there was no SPC alarm tied to the furnace controller.
- **Contributing factor:** third shift runs a higher defect rate on every line (L2: 6.39% vs 4.33% on first shift).

## D5 – Permanent corrective actions (chosen)
- Recalibrate the L2 furnace thermocouples and controller.
- Add an automatic SPC alarm when furnace temperature breaks the control limits twice in a row.

## D6 – Implement and verify
- After the fix (24 Nov onward), L2 furnace temperature returned inside the control limits and the daily defect rate returned below the UCL.

## D7 – Prevent recurrence
- Add furnace temperature to the daily SPC review for all tempering lines.
- Add the furnace to the predictive maintenance model's watch list.
- Review third-shift handover and training.

## D8 – Close and recognize
Closed after 5 consecutive in-control days. Lessons shared at the weekly quality meeting.

# Maintenance notes (illustrative, written for this demo; not a real engine manual)

## HPC degradation
FD001 engines degrade through the high-pressure compressor (HPC). Typical signs are a rising HPC outlet
temperature (s3) and static pressure (s11) drifting from the healthy baseline. Suggested actions: borescope
inspection of compressor blades, check for fouling and tip clearance, schedule a compressor wash.

## Critical engine actions
A critical engine has an estimated remaining life under 30 cycles. Plan removal or inspection before the next
block of flights, confirm the trend on raw sensors, and open a work order with the recent sensor history.

## Warning engine actions
A warning engine has an estimated remaining life between 30 and 70 cycles. Increase monitoring frequency,
reserve parts and hangar time, and schedule a borescope inspection at the next planned stop.

## Healthy engine actions
No action beyond routine checks. Keep collecting sensor data to maintain the baseline.

## Sensor anomaly without low remaining life
An anomaly flag with a long remaining life may indicate a sensor fault or an operating condition change.
Check wiring and calibration before replacing any engine component.

## Data drift
When many sensors differ from the training baseline, predictions are less reliable. Verify the data source
and operating conditions, then consider retraining.

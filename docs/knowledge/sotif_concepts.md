# SOTIF concepts (explanatory notes)

These are original explanatory notes written for this project. They are not the text of ISO 21448, which is a paid, copyrighted standard. For exact requirements, consult the standard itself.

## What SOTIF means

SOTIF stands for Safety Of The Intended Functionality. It addresses hazards that occur even when nothing is broken: the system works as designed, but its design or performance is insufficient for a situation. A typical example is a camera-based emergency braking system that does not recognise a pedestrian in unusual lighting, or that brakes for a harmless object such as a plastic bag.

## How SOTIF differs from functional safety

Functional safety (ISO 26262) deals with malfunctions caused by faults. SOTIF deals with functional insufficiencies and with reasonably foreseeable misuse by the driver. Advanced driver assistance and automated driving systems need both.

## Triggering conditions

A triggering condition is a specific situation that causes a functional insufficiency to lead to hazardous behaviour, such as low sun, heavy rain, a sensor partly covered by dirt, or an unusual road layout.

## The four scenario areas

SOTIF work is often explained with four areas of scenarios:

1. Known and safe.
2. Known and unsafe.
3. Unknown and unsafe.
4. Unknown and safe.

The goal is to move scenarios out of area 2 by improving the system or restricting its use, and to shrink area 3 by discovering unknown hazardous scenarios through analysis, simulation and road testing.

## Typical measures

- Restricting the operational design domain (ODD), for example only on motorways or below a speed limit.
- Improving perception performance, sensor fusion and redundancy.
- Driver monitoring and clear warnings to reduce foreseeable misuse.
- Large-scale scenario-based testing, including simulation, to argue that residual risk is acceptable.

## When to consult the standard

Questions about the exact process clauses, acceptance criteria or required work products need ISO 21448 itself.

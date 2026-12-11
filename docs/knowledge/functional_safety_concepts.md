# Functional safety concepts (explanatory notes)

These are original explanatory notes written for this project. They summarise widely taught ideas from automotive functional safety in plain language. They are not the text of ISO 26262, which is a paid, copyrighted standard. For exact requirements, tables and definitions, consult the standard itself.

## What functional safety means

Functional safety is about avoiding unreasonable risk caused by malfunctioning behaviour of electrical and electronic (E/E) systems in a vehicle. It covers both random hardware faults (a sensor that fails) and systematic faults (a software bug or a design error). It does not cover hazards from a system working exactly as designed but being insufficient for a situation; that topic is called SOTIF.

## Item and item definition

An item is a system or combination of systems at vehicle level that implements a function, for example an electric power steering system. The item definition describes the function, its boundaries, its interfaces and its operating assumptions. Everything that follows in the safety lifecycle is based on it.

## Hazard analysis and risk assessment (HARA)

HARA identifies the hazardous events that malfunctions of the item can cause and rates each one. Each hazardous event is a combination of a malfunction and an operational situation, such as unintended full braking while driving on a motorway. Each hazardous event is rated on three parameters:

- Severity (S): how badly people could be hurt, from no injuries to life-threatening or fatal injuries.
- Exposure (E): how often the vehicle is in the operational situation.
- Controllability (C): how easily the driver or other road users can avoid the harm.

## ASIL

The Automotive Safety Integrity Level (ASIL) comes from combining severity, exposure and controllability. There are four levels, from ASIL A (lowest) to ASIL D (highest). If a hazardous event needs no ASIL, it is rated QM, meaning normal quality management is enough. A higher ASIL demands more rigorous development methods, analysis and verification. ASIL D is typical for functions such as steering or braking where a malfunction at speed can be fatal and hard to control.

## Safety goals and the safety concept

A safety goal is a top-level safety requirement derived from the HARA, for example "avoid unintended steering torque above a limit". Each safety goal inherits the ASIL of the hazardous events it covers. The functional safety concept breaks safety goals into functional safety requirements, and the technical safety concept turns those into technical requirements for hardware and software.

## Fault tolerance concepts

- Safe state: an operating mode without unreasonable risk, such as switching a function off with a warning to the driver.
- Fault tolerant time interval (FTTI): how long a fault can be present before a hazardous event could occur. Fault detection and reaction must finish within it.
- ASIL decomposition: splitting a requirement across redundant, sufficiently independent elements that each carry a lower ASIL.

## Typical analyses

- FMEA (failure mode and effects analysis): bottom-up, asks what happens when each part fails.
- FTA (fault tree analysis): top-down, starts from an undesired event and finds the combinations of faults that lead to it.
- Hardware metrics: single-point fault and latent fault metrics measure how well hardware faults are detected or controlled.

## When to consult the standard

Questions about exact ASIL determination tables, required methods per ASIL, metric target values or work-product lists need ISO 26262 itself.

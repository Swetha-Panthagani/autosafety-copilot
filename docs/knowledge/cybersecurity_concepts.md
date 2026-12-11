# Vehicle cybersecurity concepts (explanatory notes)

These are original explanatory notes written for this project. They are not the text of ISO/SAE 21434, which is a paid, copyrighted standard. UN Regulation No. 155 and the NHTSA cybersecurity best practices are public and are ingested directly, so cite those for regulatory requirements.

## How the pieces fit together

- UN Regulation No. 155 (UN R155) is a type-approval regulation. A vehicle manufacturer needs a certified Cyber Security Management System (CSMS) and must show for each vehicle type that cyber risks were assessed and mitigated.
- ISO/SAE 21434 is an engineering standard describing how to do cybersecurity engineering across the vehicle lifecycle. Many manufacturers use it to build the processes that a CSMS under UN R155 requires.
- UN Regulation No. 156 covers software updates and the Software Update Management System (SUMS), including over-the-air updates.

## TARA

Threat Analysis and Risk Assessment (TARA) is the core cybersecurity analysis. In plain terms it:

1. Identifies assets worth protecting, such as braking commands, keys or personal data, and the security properties they need (confidentiality, integrity, availability).
2. Builds damage scenarios: what harm happens if a property is violated.
3. Identifies threat scenarios and attack paths that could cause that damage.
4. Rates impact and attack feasibility to determine risk.
5. Decides on risk treatment: avoid, reduce, share or retain the risk.

## Cybersecurity goals and controls

Risks that are reduced lead to cybersecurity goals, which are refined into cybersecurity requirements and controls, such as secure boot, message authentication on in-vehicle networks, intrusion detection, and key management.

## Lifecycle activities

Cybersecurity continues after production: monitoring for new vulnerabilities, incident response, and delivering fixes, often through software updates managed under UN R156.

## When to consult the standard

Questions about the exact ISO/SAE 21434 clauses, impact rating tables, attack feasibility methods or cybersecurity assurance levels (CAL) need the standard itself.

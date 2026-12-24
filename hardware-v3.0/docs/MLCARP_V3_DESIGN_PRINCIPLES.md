# ML-CARP V3.0 Design Principles

## Core principles

1. Simplicity: introduce only essential functionality.
2. Native reuse: leverage existing robot capabilities whenever possible.
3. Native workflow preservation: minimize changes to native operations.
4. Platform portability: isolate platform-specific dependencies.

## Hardware demonstration scope

ML-CARP operates as a supervisory recovery layer for
user-defined autonomous missions.

MentorPi native navigation remains responsible for mission
execution, planning, localization, obstacle avoidance,
motion control, and native recovery.

Joystick, WonderPi, and other native application modes
remain unchanged and outside the intervention scope.

Prefer native multi-point navigation interfaces over
custom mission execution or waypoint sequencing.

Introduce additional adapters only when native interfaces
cannot satisfy an essential recovery requirement.

Essential safety corrections must be minimal, reversible,
and independently validated.

## Physical acceptance workflow

1. Program MentorPi to visit four waypoints.
2. Introduce a controlled failure between B and C.
3. Allow native recovery to attempt resolution.
4. If native recovery is insufficient, evaluate recovery eligibility.
5. Execute an authorized ML-CARP recovery skill.
6. Verify recovery and return control to native navigation.
7. Complete the remaining mission.
8. Repeat to demonstrate verified memory reuse.

## Research objective

Demonstrate physical feasibility of the ML-CARP architecture,
not comprehensive recovery from every possible robot failure.

ML-CARP should remain platform-independent at its core
and platform-aware at its execution boundary.

---
name: design
description: Apply the SOVA design system when creating or modifying dashboard UI elements
user-invocable: true
---

# SOVA UI Design Standards

Apply the SOVA design system to the specified UI work. Context: $ARGUMENTS

1. Load the `dashboard-design` skill (`.claude/skills/dashboard-design/SKILL.md`). It is the one source of the colour, type, spacing, component, phone and script rules and of the banned patterns; `docs/design-system.md` is the full reference, with the type scale and every component class. Optionally view the living style guide at `/style-guide` in the running dashboard.
2. Read the reference files the skill names in its section 0, then the templates, styles and scripts the change touches.
3. Make the change with the existing macros and component classes.
4. Go through the skill's pre-flight checklist, and add every new shared element to the style guide (`/style-guide`).

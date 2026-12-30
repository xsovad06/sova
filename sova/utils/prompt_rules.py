"""Rules that several agent prompts state in the same words.

Lives in ``sova.utils`` because adapters and core steps both build such prompts.
"""

from __future__ import annotations

# Carried by the address-review, external-findings and coverage fix prompts; `/address-pr` step 7 words it too.
# Not for develop's check-fix prompt: its weakening guard restores a test file the step had not touched.
EXTEND_EXISTING_TEST = (
    "When a test is needed, put the case or the assertion into an existing test of that code and keep what it "
    "already asserts; write a new test function only when no existing test has the set-up."
)

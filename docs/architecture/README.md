# Architecture Entries

How each part of SOVA works and why, one entry per file: components, `sova/` packages (`sova-<package>.md`) and design decisions. This is on-demand reference material. `.claude/rules/architecture.md` keeps only the rules an agent would otherwise break, each with a pointer to its entry here.

## Finding an entry

The folder is the index. File names start with their subject, so related entries sort together. Open one file, never the whole folder: some entries are more than 20,000 characters long.

```bash
ls docs/architecture                                                  # every entry by subject
grep -m1 -hoE '^(- \*\*[^*]+\*\*|## .+)' docs/architecture/*-*.md     # every title
grep -lF '<words of a title, or a name>' docs/architecture/*-*.md     # the files that hold them
```

An older entry can say "the resolver entry above" or "below": the entries were one document once. Search the folder for the words it uses.

## Adding an entry

Add one file. No list needs a second edit, and `tests/test_instruction_surface_budget.py` checks the shape.

- **Name**: two to six lower-case words joined by hyphens, the subject first (`worktree-reuse-check.md`, not `a-reused-worktree-must-prove.md`), at most 60 characters with `.md`.
- **First line**: `- **Title**: text`. The title is what other documents and issues cite, so it is unique and stays when the text changes.
- **One entry per file**, with its details as sub-bullets. A new decision is a new file, not a second bullet in a related one.

Cite an entry by its path: `(full entry: docs/architecture/<name>.md)`.

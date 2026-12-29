"""The code review itself: prompts, model calls, finding parsing and the posted markdown.

Shared by ``ReviewerRole``, which posts the review, and the developer pipeline's ``review`` step, which runs it
before the first push and posts nothing.

Allowed imports: sova.core, sova.work, sova.llm, sova.git, sova.adapters, sova.db, sova.config, sova.utils.
Outside the layers contract (import-linter does not check these): sova.knowledge.
"""

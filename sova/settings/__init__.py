"""Project settings as people edit them: validated config writes, secrets, routing, the model profile and catalog.

``sova config`` and the dashboard both read and write settings through this package, so neither can persist a value
the other would reject. The metadata registry it validates against is ``sova.config.settings_meta``.

Allowed imports: the layers below it (sova.llm, sova.git, sova.ipc, sova.adapters, sova.db, sova.config, sova.utils).
"""

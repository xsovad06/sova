"""Resource monitoring for SOVA agent processes.

Allowed imports: sova.config, sova.db, sova.runs, sova.utils (not a layer; chains through it are checked). The live
system metrics read the agent pool in ``sova.runs``, so a layer below ``sova.runs`` must not import this package.
"""

"""MECA0027 - MBB-beam topology optimisation with NX + SAMCEF TOPOL, fully scripted.

One sub-package per feature:
    nx_models/    build the NX model variants and export the SAMCEF decks
    samcef_deck/  fix the decks (separate load cases, supports after a height change)
    topol/        write and run the TOPOL jobs
    results/      read the TOPOL outputs (histories, topology)
    plots/        figures (one folder per feature) + overview
"""

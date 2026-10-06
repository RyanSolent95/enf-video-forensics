# -*- coding: utf-8 -*-
"""Consistent, slightly larger styling for the thesis figures.

Add this once per notebook, right after the imports, then re-run:

    import plot_style
    plot_style.apply()

It bumps font, tick, legend and line sizes uniformly so every figure reads the
same. Titles are handled per figure (removed where the Word caption carries the
description); this module does not touch them. For the confusion-matrix figures,
also pass ``text_kw={'fontsize': 15}`` to ``ConfusionMatrixDisplay(...).plot(...)``
so the in-cell numbers scale with everything else.
"""
import matplotlib as mpl


def apply():
    mpl.rcParams.update({
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
        "font.size": 13,
        "axes.titlesize": 13.5,
        "axes.labelsize": 12.5,
        "xtick.labelsize": 11.5,
        "ytick.labelsize": 11.5,
        "legend.fontsize": 11.5,
        "lines.linewidth": 1.6,
        "lines.markersize": 7,
    })

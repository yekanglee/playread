"""Overcooked (Carroll et al., 2019).

`layouts` holds the grids and does not import torch, so that the scripts that run the reference simulator
in its own environment can use it. `env` is the batched torch port.
"""

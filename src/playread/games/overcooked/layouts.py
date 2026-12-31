"""The five layouts of Carroll et al. (2019), as the grids of the 2019 human-human data.

In a grid, 1 and 2 mark the start cells of players 0 and 1. counter_circuit is "random3" in the data (its
start cells differ from overcooked_ai's random3.layout) and forced_coordination is "random0".
"""

GRIDS = {
    "cramped_room": ["XXPXX", "O  2O", "X1  X", "XDXSX"],
    "asymmetric_advantages": ["XXXXXXXXX", "O XSXOX S", "X   P 1 X", "X2  P   X", "XXXDXDXXX"],
    "coordination_ring": ["XXXPX", "X 1 P", "D2X X", "O   X", "XOSXX"],
    "forced_coordination": ["XXXPX", "O X1P", "O2X X", "D X X", "XXXSX"],
    "counter_circuit": ["XXXPPXXX", "X      X", "D XXXX S", "X2    1X", "XXXOOXXX"],
}
LAYOUTS = list(GRIDS)
DATA_NAME = {
    "cramped_room": "cramped_room",
    "asymmetric_advantages": "asymmetric_advantages",
    "coordination_ring": "coordination_ring",
    "forced_coordination": "random0",
    "counter_circuit": "random3",
}

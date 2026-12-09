ACTIONS = {
    "North": (-1, 0),
    "South": (1, 0),
    "East": (0, 1),
    "West": (0, -1),
}

ACTION_ORDER = ("North", "South", "East", "West")

LEFT_RIGHT = {
    "North": ("West", "East"),
    "South": ("East", "West"),
    "East": ("North", "South"),
    "West": ("South", "North"),
}

ARROWS = {
    "North": "^",
    "South": "v",
    "East": ">",
    "West": "<",
    "Transmit": "T",
    None: ".",
}

"""The two colour schemes and the few numbers that all visuals share."""

MONO = "ui-monospace, 'IBM Plex Mono', 'JetBrains Mono', SFMono-Regular, Menlo, Consolas, monospace"

THEMES = {
    "dark": {
        "name": "dark", "ground": "#0a0b0c", "cut": "#090a0b", "surface": "#121417", "surface2": "#181b1f",
        "rule": "#24282d", "rule2": "#343a40", "track": "#101215", "hatch": "#272b30",
        "ink": "#e5e3dc", "head": "#f4f3ee", "dim": "#8d9196", "faint": "#62666c",
        "accent": "#10e89b", "second": "#38bdf8", "bad": "#ff5f56",
        "plus": "#10e89b1a", "minus": "#ff5f561a",
    },
    "light": {
        "name": "light", "ground": "#f8f7f3", "cut": "#f8f7f3", "surface": "#efede6", "surface2": "#e8e5dc",
        "rule": "#d6d3c9", "rule2": "#b9b5a9", "track": "#f2f0e9", "hatch": "#d5d2c8",
        "ink": "#141619", "head": "#141619", "dim": "#5a5f66", "faint": "#848990",
        "accent": "#059669", "second": "#0284c7", "bad": "#dc2626",
        "plus": "#0596691a", "minus": "#dc26261a",
    },
}

RAIL = 40  # left edge of the text column on the left
COLUMN = 288  # left edge of the wide column
RIGHT = 1060  # right edge of everything on a canvas of 1100

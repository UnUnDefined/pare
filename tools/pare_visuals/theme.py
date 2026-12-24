"""The two colour schemes and the few numbers that all visuals share."""

MONO = "ui-monospace, 'IBM Plex Mono', 'JetBrains Mono', SFMono-Regular, Menlo, Consolas, monospace"

THEMES = {
    "dark": {
        "name": "dark", "ground": "#0a090a", "cut": "#090809", "surface": "#141213", "surface2": "#1c191a",
        "rule": "#292426", "rule2": "#3c3538", "track": "#121011", "hatch": "#2c2628",
        "ink": "#e6e2dc", "head": "#f5f2ec", "dim": "#928c8e", "faint": "#676164",
        "accent": "#ef233c", "second": "#38bdf8", "bad": "#f59e0b",
        "plus": "#ef233c22", "minus": "#f59e0b22",
    },
    "light": {
        "name": "light", "ground": "#f9f7f4", "cut": "#f9f7f4", "surface": "#f0ece6", "surface2": "#e7e1d9",
        "rule": "#d8d1c8", "rule2": "#bdb5aa", "track": "#f3efe9", "hatch": "#d6cfc5",
        "ink": "#161314", "head": "#161314", "dim": "#5e575a", "faint": "#898184",
        "accent": "#c81d32", "second": "#0284c7", "bad": "#d97706",
        "plus": "#c81d321c", "minus": "#d977061c",
    },
}

RAIL = 40  # left edge of the text column on the left
COLUMN = 288  # left edge of the wide column
RIGHT = 1060  # right edge of everything on a canvas of 1100

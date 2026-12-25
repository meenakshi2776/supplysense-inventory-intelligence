"""Derive a product category from the item description.

The source data has no category field. These keyword rules are ours; the first match wins,
so more specific groups come first.
"""

import re

RULES = [
    ("Christmas", r"christmas|xmas|advent|santa|reindeer|snowflake|rudolph|bauble|noel"),
    ("Bags & Travel", r"\bbags?\b|shopper|luggage|passport|purse|suitcase|umbrella"),
    ("Lighting & Candles", r"candle|t-?light|lantern|lamp|\blights?\b|nightlight|incense"),
    (
        "Kitchen & Dining",
        r"mug|cup|plate|bowl|cake|kitchen|lunch|jar|bottle|teapot|\btea\b|coffee|spoon|cutlery|"
        r"baking|jug|glass|napkin|snack|egg|recipe|apron|tray|bread|popcorn|jam|dish|oven|pantry",
    ),
    (
        "Stationery & Craft",
        r"card|wrap|paper|pencil|\bpens?\b|notebook|sticker|ribbon|stamp|sketch|journal|tape|"
        r"tissue|envelope|gift tag|sewing|craft|chalk|ruler|book|calculator",
    ),
    (
        "Toys & Children",
        r"toy|doll|child|kids|game|playing|puzzle|skipping|spaceboy|dolly|baby|jigsaw|teddy|"
        r"dinosaur|soldier|circus|balloon",
    ),
    ("Garden & Outdoor", r"garden|plant|flower pot|watering|\bbird|picnic|parasol|seed|herb"),
    ("Accessories", r"necklace|bracelet|earring|ring\b|brooch|hair|scarf|glove|jewel|keyring|key ring|charm"),
    ("Storage", r"box|basket|drawer|storage|\btins?\b|cabinet|rack|holder|hook|hanger|crate"),
    (
        "Home Decor",
        r"heart|sign|clock|frame|mirror|cushion|decoration|vintage|wall|door|wicker|bunting|metal|"
        r"wood|ornament|garland|rug|quilt|throw|doormat|hot water|warmer|knob|chair|table",
    ),
]
_COMPILED = [(name, re.compile(pattern)) for name, pattern in RULES]


def categorise(description: str) -> str:
    text = str(description).lower()
    for name, pattern in _COMPILED:
        if pattern.search(text):
            return name
    return "Other"

"""Hand audit of the 168 generated clips in named topics (2026-11-21).

Topics come from caption keywords, so a clip can be "crash" because its caption says "a news story
about a car accident". For physics that clip is useless: nothing crashes on screen. Each clip below was
read by caption and judged off-topic when the caption shows the topic's event NOT happening: aftermath,
a news or TV screen, a video game, a sign, a poster, a still picture, or a different subject.

The audit covers fakes only. Real Vript clips were selected the same way and are not audited.
Physics-IQ, Nexar and UCF-Crime real clips are on-topic by construction.

`on_topic(df)` adds a boolean column; "other" is always on-topic (it is the catch-all).
"""
from __future__ import annotations

import pandas as pd

OFF_TOPIC = {
    # animals
    "f18139cdd6": "a sign", "c1f42a21ac": "a soldier", "380c0f1ce2": "pictures of animals", "28c62adbd7": "beach sunset",
    "c2d5e6caa1": "trees", "b1621d771e": "video game", "d69e965d63": "website screen", "066f3238c0": "news screen",
    "f51791d6b3": "bicyclists", "7de1b1e631": "empty cage",
    # crash: only clips where a crash or explosion happens on screen stay
    "67c6472abe": "aftermath", "dd901e7d83": "wreckage", "321400d0df": "wreck at roadside", "e40ccc781e": "aftermath",
    "bbf0a0ec77": "news anchor", "50995429ed": "TV screen", "1282e4feb4": "aftermath", "f42c1330b7": "news screen",
    "94e3bfa63e": "video game", "f47287e47d": "aftermath", "a36555b51b": "aftermath", "bab68f2b84": "news article",
    "e250228288": "news article", "adfe43adbd": "police officer", "f6035f2d91": "aftermath",
    # falling_rigid: something must fall, be thrown or be caught
    "17e45fbd4a": "tractor", "85ecbae658": "players holding a ball", "3fc4199f22": "dog running", "83b6abbe5f": "video game",
    "25e41b674c": "elephant rolling", "adac81ca29": "cartoon", "ddecf2b44f": "sunlight 'falling'", "01219d6358": "boxing",
    "47fa83bc96": "poster", "ecc495e932": "sign", "30a5d6c7d9": "sign with the word 'fall'",
    # gas: visible smoke, steam or flame
    "4ae59a9be9": "video game", "7446459d02": "fire damage, no fire", "47166e3568": "video game", "98c9170179": "candy floss",
    "a23b9b52ca": "underwater fog", "8980401534": "static fog", "43dc01ab82": "a picture", "ad7a4ad740": "screen shot",
    "2a1801f223": "news screen", "7a282c17da": "news report",
    # liquid: moving water or another liquid
    "2664611b17": "a picture", "fc5d11e931": "kite, water as background", "30fbb4d2b8": "watermelon", "3a0084cd56": "text card",
    "ee61d87497": "abstract", "211ccb6481": "still lake", "cfb7be414e": "bowls of still liquid", "6af04a5724": "an image",
    "4636d4334e": "words on a ship",
    # people
    "e1af76afc1": "a dog", "4b148bb3b8": "video game", "f96cf56ac4": "story text", "49554c1f32": "image with text",
    # vehicles
    "a8c498e545": "tools", "9768c07314": "cartoon", "2b18263b76": "a tyre", "5761b8b006": "a dragon",
    "d170ba34c6": "toy cars", "bf2ca08fed": "fire hydrant",
}


def on_topic(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["on_topic"] = ~out.clip_id.isin(OFF_TOPIC) | (out.topic == "other")
    return out

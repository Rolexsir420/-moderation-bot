"""
Sticker check: is the sticker pack's username advertising a group?

Only the pack's username is looked at (t.me/addstickers/<this>), e.g. a pack
called "mygroup_by_fStikBot" when @mygroup is a group. A public channel with
group links inside counts too (same rule as the bio check). Our own group
never counts.

Switch it while the bot is running (you or a group admin, in the group):
    /allowpubstic      sticker check ON   (the default)
    /disallowpubstic   sticker check OFF
The choice is kept after a restart. STICKER_CHECK=0 in .env turns it off fully.
"""
import json
import os
import re
import time

import bio_check
import config

ENABLED = os.environ.get("STICKER_CHECK", "1") not in ("0", "false", "False", "")
KEEP_SECONDS = 24 * 60 * 60

_seen = {}      # pack name -> (time, found)


MODE_PATH = os.path.join(config.DATA_DIR, "sticker_mode.json")


def _load_off():
    try:
        with open(MODE_PATH) as f:
            return set(json.load(f)["off"])
    except (OSError, ValueError, KeyError, TypeError):
        return set()


_off = _load_off()      # chats where the check is switched off


def is_on(chat_id):
    return chat_id not in _off


def set_on(chat_id, on):
    if on:
        _off.discard(chat_id)
    else:
        _off.add(chat_id)
    try:
        with open(MODE_PATH, "w") as f:
            json.dump({"off": sorted(_off)}, f)
    except OSError as e:
        print(f"[ERROR] could not save sticker mode: {e}", flush=True)


def _pack_usernames(set_name):
    """"MyGroup_by_fStikBot" -> "@MyGroup"; also without a "_stickers" ending."""
    name = re.sub(r"_by_\w+?bot$", "", set_name, flags=re.I)
    names = [name, re.sub(r"_?(?:stickers?|pack)\d*$", "", name, flags=re.I)]
    return " ".join("@" + n for n in dict.fromkeys(names) if len(n) >= 5)


async def find_group(client, sticker, own_ids):
    """True if the pack's username leads to a group."""
    name = getattr(sticker, "set_name", None)
    if not ENABLED or not name:
        return False
    cached = _seen.get(name)
    if cached and time.time() - cached[0] < KEEP_SECONDS:
        return cached[1]
    result = await bio_check._text_has_group(client, _pack_usernames(name), own_ids)
    if result is None:                 # Telegram would not answer: try next time
        return False
    if len(_seen) >= 5000:
        _seen.clear()
    _seen[name] = (time.time(), bool(result))
    return bool(result)

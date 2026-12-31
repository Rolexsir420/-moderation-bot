"""
Bio check: when a member sends a message, look at their bio (and name).

  group link or group @username   -> the message gets .delmute with a reason
  channel with group links inside -> muted (public channels only: description,
                                     pinned post and last 20 posts are read)
  any other channel               -> left alone
  a person's or bot's @username   -> left alone
  a link to our own group         -> left alone

If Telegram won't answer (rate limit, error) nothing is done. Turn the whole
check off with BIO_CHECK=0 in .env.
"""
import os
import re
import time
import unicodedata

from pyrogram import raw
from pyrogram.errors import FloodWait

ENABLED = os.environ.get("BIO_CHECK", "1") not in ("0", "false", "False", "")

CLEAN_SECONDS = 30 * 60          # a clean member is not looked at again for this long
LINK_SECONDS = 24 * 60 * 60      # remember what each link points to
BIO_PER_MINUTE = 20              # Telegram limits these lookups
LINK_PER_MINUTE = 10
CHANNEL_PER_MINUTE = 5           # channels opened and read
CHANNEL_POSTS = 20
CHANNEL_MIN_LINKS = int(os.environ.get("BIO_CHANNEL_MIN", "2"))
CHANNEL_MAX_LINKS = 8            # links tried per channel

_INVITE_RE = re.compile(
    r"(?:(?:t|telegram)\.(?:me|dog)/(?:\+|joinchat/)|tg://join\?invite=)([A-Za-z0-9_-]{10,})", re.I)
_USERNAME_RE = re.compile(
    r"(?:(?:t|telegram)\.(?:me|dog)/|tg://resolve\?domain=|(?<![A-Za-z0-9_.])@)"
    r"([A-Za-z][A-Za-z0-9_]{3,31})(?![A-Za-z0-9_]|\.[A-Za-z])", re.I)
_NOT_USERNAMES = {"joinchat", "addlist", "addstickers", "addemoji", "share", "proxy", "socks"}

_clean_until = {}    # user id -> time
_links = {}          # link -> (time, is_group, public channel or None)
_channels = {}       # channel id -> (time, has group links)
_calls = {"bio": [], "link": [], "channel": []}
_pause_until = {"bio": 0.0, "link": 0.0, "channel": 0.0}


def _allowed(kind, per_minute):
    now = time.time()
    _calls[kind] = [t for t in _calls[kind] if now - t < 60]
    if now < _pause_until[kind] or len(_calls[kind]) >= per_minute:
        return False
    _calls[kind].append(now)
    return True


def _is_other_group(chat, own_ids):
    """A raw Channel/Chat object that is a group, and not one of ours."""
    if chat is None or getattr(chat, "broadcast", False):
        return False
    return not ({int(f"-100{chat.id}"), -chat.id} & set(own_ids))


async def _points_to_group(client, key, request, own_ids):
    """True / False, or None when Telegram could not be asked right now."""
    cached = _links.get(key)
    if cached and time.time() - cached[0] < LINK_SECONDS:
        return cached[1]
    if not _allowed("link", LINK_PER_MINUTE):
        return None
    channel = None
    try:
        result = await client.invoke(request)
    except FloodWait as e:
        _pause_until["link"] = time.time() + e.value
        print(f"[bio] link lookups paused for {e.value}s", flush=True)
        return None
    except Exception as e:
        name = type(e).__name__
        if not name.startswith(("Invite", "Username")):   # not just a dead link
            print(f"[ERROR] bio link lookup: {name}: {e}", flush=True)
            return None
        is_group = False
    else:
        if key[0] == "user":
            peer = getattr(result, "peer", None)
            chats = getattr(result, "chats", None) or []
            is_group = bool(getattr(peer, "channel_id", None) and chats
                            and _is_other_group(chats[0], own_ids))
            if (getattr(peer, "channel_id", None) and chats
                    and getattr(chats[0], "broadcast", False)):
                channel = (chats[0].id, getattr(chats[0], "access_hash", 0) or 0, key[1])
        elif getattr(result, "chat", None) is not None:     # already in / preview
            is_group = _is_other_group(result.chat, own_ids)
        else:                                               # plain invite
            is_group = not getattr(result, "broadcast", False)
    if len(_links) >= 5000:
        _links.clear()
    _links[key] = (time.time(), is_group, channel)
    return is_group


def _requests(text):
    """(key, Telegram request) for every link or @username written in text."""
    found = {}
    text = unicodedata.normalize("NFKC", text)      # links typed in fancy letters
    for invite in _INVITE_RE.findall(text):
        found[("invite", invite)] = raw.functions.messages.CheckChatInvite(hash=invite)
    for name in _USERNAME_RE.findall(_INVITE_RE.sub(" ", text)):
        name = name.lower()
        if name not in _NOT_USERNAMES and not name.endswith("bot"):
            found[("user", name)] = raw.functions.contacts.ResolveUsername(username=name)
    return list(found.items())


def _post_text(post):
    """Everything in a post that can hold a link: text, hidden links, buttons."""
    parts = [getattr(post, "message", None) or ""]
    parts += [e.url for e in (getattr(post, "entities", None) or []) if getattr(e, "url", None)]
    for row in getattr(getattr(post, "reply_markup", None), "rows", None) or []:
        parts += [b.url for b in row.buttons if getattr(b, "url", None)]
    return " ".join(parts)


async def _read_channel(client, channel_id, access_hash):
    """Description, pinned post and latest posts of a public channel."""
    peer = raw.types.InputChannel(channel_id=channel_id, access_hash=access_hash)
    full = (await client.invoke(raw.functions.channels.GetFullChannel(channel=peer))).full_chat
    texts = [getattr(full, "about", None) or ""]
    pinned = getattr(full, "pinned_msg_id", None)
    if pinned:
        result = await client.invoke(raw.functions.channels.GetMessages(
            channel=peer, id=[raw.types.InputMessageID(id=pinned)]))
        texts += [_post_text(p) for p in result.messages]
    history = await client.invoke(raw.functions.messages.GetHistory(
        peer=raw.types.InputPeerChannel(channel_id=channel_id, access_hash=access_hash),
        offset_id=0, offset_date=0, add_offset=0, limit=CHANNEL_POSTS,
        max_id=0, min_id=0, hash=0))
    texts += [_post_text(p) for p in history.messages]
    return "\n".join(texts)


async def _channel_has_groups(client, channel, own_ids):
    """True when enough working group links are inside; None if not known yet."""
    channel_id, access_hash, username = channel
    cached = _channels.get(channel_id)
    if cached and time.time() - cached[0] < LINK_SECONDS:
        return cached[1]
    if not _allowed("channel", CHANNEL_PER_MINUTE):
        return None
    try:
        text = await _read_channel(client, channel_id, access_hash)
    except FloodWait as e:
        _pause_until["channel"] = time.time() + e.value
        print(f"[bio] channel reading paused for {e.value}s", flush=True)
        return None
    except Exception as e:
        print(f"[ERROR] bio channel read: {type(e).__name__}: {e}", flush=True)
        return None
    links = [(k, r) for k, r in _requests(text) if k != ("user", username)]
    working, unknown = 0, False
    for key, request in links[:CHANNEL_MAX_LINKS]:
        found = await _points_to_group(client, key, request, own_ids)
        working += bool(found)
        unknown = unknown or found is None
        if working >= CHANNEL_MIN_LINKS:
            break
    result = working >= CHANNEL_MIN_LINKS
    if not result and unknown:
        return None                      # finish on the member's next message
    if len(_channels) >= 5000:
        _channels.clear()
    _channels[channel_id] = (time.time(), result)
    return result


async def _text_has_group(client, text, own_ids):
    """"group", "channel" (with group links inside), False, or None if unsure."""
    unknown = False
    channels = []
    for key, request in _requests(text)[:3]:
        found = await _points_to_group(client, key, request, own_ids)
        if found:
            return "group"
        unknown = unknown or found is None
        if found is False and _links[key][2]:
            channels.append(_links[key][2])
    for channel in channels:
        found = await _channel_has_groups(client, channel, own_ids)
        if found:
            return "channel"
        unknown = unknown or found is None
    return None if unknown else False


async def find_group_link(client, user, own_ids):
    """"bio", "name", "channel" or None."""
    if not ENABLED or user is None or _clean_until.get(user.id, 0) > time.time():
        return None
    name = " ".join(x for x in (user.first_name, user.last_name) if x)
    in_name = await _text_has_group(client, name, own_ids)
    if in_name:
        return "channel" if in_name == "channel" else "name"
    if not _allowed("bio", BIO_PER_MINUTE):
        return None
    try:
        bio = (await client.get_chat(user.id)).bio or ""
    except FloodWait as e:
        _pause_until["bio"] = time.time() + e.value
        print(f"[bio] bio lookups paused for {e.value}s", flush=True)
        return None
    except Exception as e:
        print(f"[ERROR] bio lookup: {type(e).__name__}: {e}", flush=True)
        return None
    in_bio = await _text_has_group(client, bio, own_ids)
    if in_bio:
        return "channel" if in_bio == "channel" else "bio"
    if in_bio is False and in_name is False:
        if len(_clean_until) >= 20000:
            _clean_until.clear()
        _clean_until[user.id] = time.time() + CLEAN_SECONDS
    return None

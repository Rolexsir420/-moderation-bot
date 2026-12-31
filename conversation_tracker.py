"""
Keeps short-term memory of recent messages per chat, for three purposes:

1. find_instigator — reconstruct "who started it" when a message gets
   flagged as abusive, so a victim replying to an earlier abusive message
   isn't the one who gets actioned.
2. get_recent_texts — a sender's own recent messages, used ONLY to soften
   a borderline score toward safe (never to escalate), e.g. someone
   clearly mid-conversation about something unrelated.
3. check_and_record_duplicate — flood/spam detection: the same exact
   message text from the same user within SPAM_WINDOW_HOURS.

This layer is deterministic (reply chains, timestamps, and exact-text
matches aren't guesses) — but (1) and (2) are only as good as the upstream
classifier's is_abusive decision for earlier messages in the window.
"""

from collections import deque
import json
import os
import re
import time
import unicodedata

import config

# chat_id -> deque of message records (small, fixed-size, short-term)
history = {}

# (chat_id, user_id) -> list of (normalized_text, timestamp), pruned by
# SPAM_WINDOW_HOURS. Separate from `history` because spam detection needs
# hours-long per-user memory, not just the last N messages in the chat.
# Saved to DATA_DIR/spam_counts.json (the Railway Volume) at most every
# SPAM_SAVE_SECONDS, and loaded on startup, so a redeploy no longer resets
# everyone's repeat count to zero.
_spam_history = {}
_SPAM_PATH = os.path.join(config.DATA_DIR, "spam_counts.json")
_last_spam_save = 0.0


def _load_spam_history():
    try:
        with open(_SPAM_PATH, encoding="utf-8") as f:
            raw = json.load(f)
    except (OSError, ValueError):
        return
    now = time.time()
    window = config.SPAM_WINDOW_HOURS * 3600
    for key, entries in raw.items():
        try:
            chat_id, user_id = (int(x) for x in key.split("|"))
        except ValueError:
            continue
        kept = [(t, ts) for t, ts in entries if now - ts <= window]
        if kept:
            _spam_history[(chat_id, user_id)] = kept


def _save_spam_history(force=False):
    global _last_spam_save
    now = time.time()
    if not force and now - _last_spam_save < config.SPAM_SAVE_SECONDS:
        return
    _last_spam_save = now
    window = config.SPAM_WINDOW_HOURS * 3600
    data = {}
    for (chat_id, user_id), entries in _spam_history.items():
        kept = [[t, ts] for t, ts in entries if now - ts <= window]
        if kept:
            data[f"{chat_id}|{user_id}"] = kept
    try:
        tmp = _SPAM_PATH + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False)
        os.replace(tmp, _SPAM_PATH)
    except OSError as e:
        print(f"[ERROR] saving spam counts failed: {type(e).__name__}: {e}")


_load_spam_history()


def record_message(chat_id, msg_id, user_id, reply_to_id, text, is_abusive):
    """
    Adds a message to the chat's short-term history. If this msg_id is
    already recorded (an EDITED message), the existing record is updated
    in place instead of appending a duplicate, so history rescue never
    sees both the old and the edited text as two separate messages.
    """
    buf = history.setdefault(chat_id, deque(maxlen=config.MAX_HISTORY_PER_CHAT))
    for m in buf:
        if m["msg_id"] == msg_id:
            m["text"] = text
            m["is_abusive"] = m["is_abusive"] or is_abusive
            return
    buf.append({
        "msg_id": msg_id,
        "user_id": user_id,
        "reply_to_id": reply_to_id,
        "text": text,
        "is_abusive": is_abusive,
        "ts": time.time(),
    })


def find_instigator(chat_id, target_user_id, target_msg_id, reply_to_id):
    """
    Given a flagged message from target_user_id, check whether it's a
    reply/reaction to an earlier abusive message directed at them.
    Returns (instigator_user_id, instigator_msg_id), or (None, None) if
    target_user_id appears to be the first abusive message in this
    thread, as far as we can tell from the recent window.
    """
    buf = history.get(chat_id)
    if not buf:
        return None, None

    now = time.time()

    # 1) direct reply chain: does this message reply to an earlier
    #    abusive message from someone else?
    if reply_to_id:
        for m in buf:
            if m["msg_id"] == reply_to_id and m["is_abusive"] and m["user_id"] != target_user_id:
                return m["user_id"], m["msg_id"]

    # 2) fallback: no explicit reply_to — look at the recent window for
    #    an earlier abusive message from someone else aimed at this user
    participants_recent = [
        m for m in buf
        if now - m["ts"] <= config.CONTEXT_WINDOW_SECONDS and m["msg_id"] != target_msg_id
    ]
    for m in participants_recent:
        if m["is_abusive"] and m["user_id"] != target_user_id:
            return m["user_id"], m["msg_id"]

    return None, None


def get_record(chat_id, msg_id):
    """The stored record for msg_id in this chat, or None if not in the window."""
    buf = history.get(chat_id)
    if not buf:
        return None
    for m in buf:
        if m["msg_id"] == msg_id:
            return m
    return None


def get_reply_chain_texts(chat_id, first_reply_to_id, exclude_msg_id=None, max_depth=3,
                           within_seconds=None):
    """
    Walk UP a reply chain starting at first_reply_to_id (the immediate
    parent's msg_id — pass message.reply_to_message_id), through our own
    short-term history only — no Telegram calls, so this never adds
    latency or rate-limit risk in a busy group. Returns up to max_depth
    ancestor texts, nearest first (immediate parent, then grandparent,
    ...; the immediate parent itself may already be fetched elsewhere via
    get_parent_text, which also tries Telegram as a fallback — this is
    only for the DEEPER levels that helper can't reach, since only the
    direct parent is ever attached to the message object or worth an API
    call).

    This only ever follows REAL reply links (whatever each message in
    the chain actually tapped "Reply" to) — never a nearby or random
    message from some other, unrelated user, the way the recent-chat
    rescue does. But a reply chain alone has no time limit of its own
    (someone could reply to a months-old message, and it would still be
    "real"), so it's ALSO capped to within_seconds (default
    config.CONTEXT_WINDOW_SECONDS, the same short window find_instigator
    uses) measured from now, so a stale old message that happens to sit
    at the top of today's reply chain can't supply context either.
    Stops as soon as either limit is hit, or an ancestor isn't in our
    window (aged out of the fixed-size buffer, or this chain wasn't all
    recorded here).

    Used only to find context that EXPLAINS a later message's anchor word
    (see trainer.parent_explains) — never to escalate a score, same rule
    as every other rescue helper in this module.
    """
    buf = history.get(chat_id)
    if not buf or not first_reply_to_id:
        return []
    if within_seconds is None:
        within_seconds = config.CONTEXT_WINDOW_SECONDS
    now = time.time()
    by_id = {m["msg_id"]: m for m in buf}
    out = []
    rid = first_reply_to_id
    seen = {exclude_msg_id} if exclude_msg_id is not None else set()
    while rid and len(out) < max_depth:
        if rid in seen:
            break  # guard against any accidental cycle
        seen.add(rid)
        m = by_id.get(rid)
        if m is None:
            break
        if now - m["ts"] > within_seconds:
            break  # this ancestor (and anything further back) is too old
        out.append(m["text"])
        rid = m.get("reply_to_id")
    return out


def get_recent_texts(chat_id, user_id, exclude_msg_id=None, n=3):
    """
    Returns up to n of this sender's own most recent message texts in
    this chat (most recent first), excluding exclude_msg_id. Used only to
    RESCUE a borderline score toward safe — never to push toward warn.
    """
    buf = history.get(chat_id)
    if not buf:
        return []
    out = []
    for m in reversed(buf):
        if m["user_id"] != user_id:
            continue
        if exclude_msg_id is not None and m["msg_id"] == exclude_msg_id:
            continue
        out.append(m["text"])
        if len(out) >= n:
            break
    return out


def get_last_messages(chat_id, n=5, exclude_msg_id=None):
    """The last n messages in the chat (any sender, oldest first), as
    {"user_id", "text"} — context saved with each review-log entry."""
    buf = history.get(chat_id)
    if not buf:
        return []
    out = [{"user_id": m["user_id"], "text": m["text"]}
           for m in buf if m["msg_id"] != exclude_msg_id]
    return out[-n:]


def get_recent_chat_texts(chat_id, exclude_user_id, within_seconds=120, n=5):
    """
    Up to n recent message texts from OTHER users in this chat, sent in the
    last within_seconds (most recent first), skipping ones already flagged
    abusive. Used ONLY to rescue a borderline score toward safe when
    someone answers a question without tagging it — e.g. Prem asks "pvt
    or govt?" and Tharun just types "nanba pvt la".
    """
    buf = history.get(chat_id)
    if not buf:
        return []
    now = time.time()
    out = []
    for m in reversed(buf):
        if now - m["ts"] > within_seconds:
            break
        if m["user_id"] == exclude_user_id or m["is_abusive"]:
            continue
        out.append(m["text"])
        if len(out) >= n:
            break
    return out


_WS_RE = re.compile(r"\s+")
_RUNS_RE = re.compile(r"(.)\1+")


def _normalize_for_spam_check(text):
    """
    Spam comparison key. Ignores what spammers change to dodge an exact
    match: case, spaces, emoji and symbols, punctuation, fancy fonts and
    stretched letters. "Join our channel 🔥", "JOIN our channel!!" and
    "Joinnn our channel 😍" all become "join our channel". Tamil and other
    scripts keep their letters and vowel signs.
    """
    text = unicodedata.normalize("NFKC", text or "").lower()
    kept = []
    for ch in text:
        cat = unicodedata.category(ch)
        if cat[0] in ("S", "P", "C"):      # symbols/emoji, punctuation, control
            kept.append(" ")
        else:
            kept.append(ch)
    text = "".join(kept)
    text = _RUNS_RE.sub(r"\1", text)       # "joinnnn" -> "join", "!!!" gone already
    return _WS_RE.sub(" ", text).strip()


# Ordinary chit-chat that naturally repeats many times a day in any
# friend group and should never be treated as flood/spam, however many
# times it's sent. Checked after normalization (lowercased, whitespace
# collapsed), so "Hi", "HI", "hi  " all match "hi".
COMMON_FILLERS = {
    "hi", "hii", "hiii", "hello", "hey", "heyy",
    "saaptiya", "saaptingala", "saapten", "saapten da",
    "nalla iruken", "nalla irukken", "nalla irukka",
    "mm", "mmm", "mmmm", "hmm", "hmmm",
    "ok", "okay", "k", "kk",
    "vanakkam", "bye", "byee", "gm", "gn",
    "good morning", "good night", "good afternoon",
    "thanks", "thank you", "tq", "thx",
    "yes", "no", "ya", "yeah", "nope",
    "super", "nice", "lol", "haha", "hahaha",
}


# same key form as messages ("good morning" -> "god morning"), so the
# filler exemption still matches after letter-run collapsing
_FILLERS_NORMALIZED = {_normalize_for_spam_check(f) for f in COMMON_FILLERS}


# "Any srilankans" again and again: a short call for people repeated this
# many times within this many minutes is spam, without waiting for 8
CALL_BURST_COUNT = 5
CALL_BURST_MINUTES = 30
# words that can be added or dropped without changing the call
_CALL_EXTRAS = {"here", "there", "inga", "iruka", "irukangala", "irukingala", "irukinga", "pa", "da", "bro", "pls", "plz"}


def _call_key(normalized):
    """One key for "any srilankans", "Anyone Sri Lankan here??"."""
    text = re.sub(r"^(?:any ?one|anybody|any1|any)(?![a-z])", "", normalized)
    words = [w for w in text.split() if w not in _CALL_EXTRAS]
    return "any:" + "".join(words).rstrip("s")


# An ad or "anyone for..." line often comes back slightly changed: a new
# number, one word added, words moved around, l e t t e r s spaced out.
# Those count together. Ordinary chat (scores, times) is never matched this way.
SIMILAR_SHARE = 0.75           # share of words two such messages must have in common
# the same ordinary line (4+ words) from one person this many times in the window
PLAIN_REPEAT_THRESHOLD = 10
_SPACED_RE = re.compile(r"(?<![a-z])(?:[a-z] ){2,}[a-z](?![a-z])", re.I)
_LINKISH_RE = re.compile(r"https?://|t\.me|www\.|@\w", re.I)


def _ad_key(text):
    """"ad:..." word set for ad-like text, or None."""
    joined = _SPACED_RE.sub(lambda m: m.group().replace(" ", ""), text)
    if not (_AD_WORDS_RE.search(joined) or _SEEKING_RE.search(joined)
            or _LINKISH_RE.search(joined)):
        return None
    words = {w for w in _normalize_for_spam_check(joined).split()
             if not any(ch.isdigit() for ch in w)}
    return "ad:" + " ".join(sorted(words)) if len(words) >= 4 else None


def _similar(a, b):
    if a == b:
        return True
    if not (a.startswith("ad:") and b.startswith("ad:")):
        return False
    x, y = set(a[3:].split()), set(b[3:].split())
    return len(x & y) / len(x | y) >= SIMILAR_SHARE


# Any line at all, sent this many times by one person within CALL_BURST_MINUTES
QUICK_REPEAT_COUNT = 6
# A line made only of these words is greeting / small talk: never spam
_SMALL_TALK = {_RUNS_RE.sub(r"\1", w) for w in (
    "hi hii hello hey hai vanakkam good gud morning mrng afternoon evening night nyt gm gn "
    "summa than dhan thaan enna ena panra panre panringa panreenga panurega panurenga "
    "pannuringa pannurenga saptiya saptingala sapdiya sapten sapdala epdi eppadi iruka "
    "irukinga irukingala irukeenga irukken iruken nalla nallarukingala ok okay okk mm mmm hmm "
    "ama aama illa illai seri sari da di pa ma bro sis nanba nanbi machi thala anna akka "
    "ninga neenga nee nenga neengalum pandra pandre pandringa pandreenga pandrenga panurenga pannunga irukenga "
    "friends frnds all everyone ellarum ellorum ellarkum yellarkum bye tc take care sweet "
    "dreams thanks thank you welcome vanga vaanga lol haha super nice").split()}


def check_and_record_duplicate(chat_id, user_id, text, promo_like=True):
    """
    Returns True once this exact (normalized) text has been sent by this
    same user in this chat at least SPAM_REPEAT_THRESHOLD times within
    SPAM_WINDOW_HOURS (counting the current message). Always records the
    current message afterward (whether or not the threshold was hit yet),
    so the window keeps sliding forward.

    Two deliberate limits on what counts as spam:
      - near-exact match only: case, spaces, emoji, punctuation and
        stretched letters are ignored (see _normalize_for_spam_check), but
        the words themselves must be the same, so messages that are merely
        similar in topic never count together.
      - a single word, or a common greeting/filler phrase (COMMON_FILLERS
        above), never counts as spam no matter how many times it repeats
        — ordinary chat is full of people saying "hi"/"ok"/"mm" a dozen
        times a day, that's not flooding.
    """
    if user_id is None:
        return False

    normalized = _normalize_for_spam_check(text)
    if not normalized:
        return False

    if len(normalized.split()) <= 1 or normalized in _FILLERS_NORMALIZED:
        return False

    is_advert = is_self_advert(text)
    is_call = bool(_ANY_CALL_RE.search(text)) and len(normalized.split()) <= 6
    if is_call:
        normalized = _call_key(normalized)
        if normalized == "any:":        # "any one here": nothing asked for
            return False

    ad_key = None if (is_call or is_advert) else _ad_key(text)
    if ad_key:
        normalized = ad_key

    key = (chat_id, user_id)
    now = time.time()
    window_seconds = config.SPAM_WINDOW_HOURS * 3600

    entries = _spam_history.setdefault(key, [])
    # prune anything outside the window
    entries[:] = [(t, ts) for (t, ts) in entries if now - ts <= window_seconds]

    # Everyday sentences ("Summa than ninga", "Enna pandringa", "Good
    # morning friends") are never spam here, however often they repeat:
    # flooding is handled by the Group Help bot. Only messages that look
    # like spam/promotion (bot.py decides: links, @usernames, numbers, DM
    # words, "anyone for friendship"-style seeking, long pasted text) count,
    # SPAM_REPEAT_THRESHOLD times within SPAM_WINDOW_HOURS.
    window, threshold = window_seconds, config.SPAM_REPEAT_THRESHOLD
    if not (promo_like or ad_key or is_advert):
        if all(w in _SMALL_TALK for w in normalized.split()):
            return False
        # short lines only count when repeated quickly (below)
        threshold = (max(threshold, PLAIN_REPEAT_THRESHOLD)
                     if len(normalized.split()) >= 4 else float("inf"))
    matching_count = sum(1 for (t, ts) in entries if _similar(t, normalized) and now - ts <= window)
    entries.append((normalized, now))
    _save_spam_history()

    # +1 to count the current message itself, not just prior occurrences
    if is_call or is_advert:      # repeated quickly: no need to wait for 8
        recent = sum(1 for (t, ts) in entries
                     if t == normalized and now - ts <= CALL_BURST_MINUTES * 60)
        if recent >= CALL_BURST_COUNT:   # entries already holds this one
            return True
    elif sum(1 for (t, ts) in entries
             if _similar(t, normalized)
             and now - ts <= CALL_BURST_MINUTES * 60) >= QUICK_REPEAT_COUNT:
        return True
    return (matching_count + 1) >= threshold


_PROMO_RE = re.compile(r"https?://|t\.me|www\.|@\w|\d{3,}", re.I)


_SEEKING_RE = re.compile(
    r"(?<![a-z])(any ?one|anybody|any1|looking|loking|lookin|need|want|searching|wanted)(?![a-z])"
    r".*(?<![a-z])(friend\w*|frnd\w*|fren\w*|girl\w*|boy\w*|aunty|aunties|partner|gf|bf|"
    r"chat\w*|talk\w*|relationship|single|age)(?![a-z])", re.I)


_AD_WORDS_RE = re.compile(
    r"(?<![a-z])(join|channel|subscribe|subscribers|follow|followers|promo\w*|offer|offers|"
    r"discount|earn|earning|income|invest\w*|crypto|bitcoin|trading|loan|free|giveaway|"
    r"sale|buy|sell|selling|order|whatsapp|insta|instagram|youtube|link|links)(?![a-z])", re.I)


# A short call for people: "Any srilankans", "Anyone from Chennai"
_ANY_CALL_RE = re.compile(r"^\W*(any ?one|anybody|any1|any)(?![a-z])", re.I)


# People advertising themselves: "Tattoo artist here", "Doctor here"
_TRADE_RE = re.compile(
    r"(?<![a-z])(artists?|tat+oo|doctor|astrologer|jothidar|photographer|videographer|mehandi|mehendi|"
    r"makeup|designer|developer|editor|consultant|trainer|tutor|agent|dealer|broker|seller|"
    r"tailor|painter|plumber|electrician|advocate|lawyer|masseur|massage|therapist|dj|chef)"
    r"(?![a-z])", re.I)
_OFFER_HERE_RE = re.compile(r"(?<![a-z])(here|available|avl|iruken|irukken|service)(?![a-z])", re.I)


def is_self_advert(text):
    t = unicodedata.normalize("NFKC", text or "")
    return bool(len(t.split()) <= 8 and "?" not in t
                and _TRADE_RE.search(t) and _OFFER_HERE_RE.search(t))


def looks_promo(raw_text, has_dm_word=False):
    """Spam-shaped: links, @usernames, numbers, a DM word, friend-seeking,
    or a long message (7+ words) pasted again and again."""
    t = raw_text or ""
    if _ANY_CALL_RE.search(t) and len(_normalize_for_spam_check(t).split()) <= 6:
        return True
    return bool(_PROMO_RE.search(t) or _SEEKING_RE.search(t) or _AD_WORDS_RE.search(t) or has_dm_word
                or len(_normalize_for_spam_check(t).split()) >= 7)

"""
Userbot (phone/OTP or SESSION_STRING login — NOT a bot-token bot) that
moderates a Tamil-language Telegram group.

Architecture: this bot NEVER deletes/mutes/bans anyone itself. It only
REPLIES to the offending message with short command text in the exact
convention a separate, pre-existing admin command bot in the group
understands (that bot infers the target from the reply-to relationship,
no @mention needed):

    .delwarn {reason}            - warn + delete, no mute
    .delmute {hours}h {reason}   - delete + mute for {hours}
    .delban {reason}             - delete + ban   (NOT currently used —
                                     blocklist hits are always .delwarn,
                                     and DM-solicitation is always a fixed
                                     .delmute, never escalating to ban)

Pipeline per message:
  1. Hardcoded blocklist (blocklist.py) — deterministic, checked first.
     Any hit -> always ".delwarn {category reason}", never escalates.
  2. Duplicate-message spam detection (conversation_tracker.py) — same
     exact text from the same user within SPAM_WINDOW_HOURS -> immediate
     ".delmute {SPAM_MUTE_HOURS}h no spam".
  3. Learned classifier (trainer.py / predict.py) for DM-solicitation
     intent ("pm me", "dm pannuga", "add me", ...) with several
     context-aware rescue mechanisms before committing to a mute:
       a. reply-to-parent-message rescue (fetches the message being
          replied to; can rescue even a confident "warn" label)
       b. bias-only + long-message gate (a bare anchor word in an
          otherwise long, unrelated sentence doesn't by itself mute)
       c. sender's-own-recent-message rescue (only softens borderline
          scores toward safe, never escalates)
"""

import asyncio
import re
import time
import os
from datetime import datetime, timezone, timedelta

from pyrogram.raw.functions.updates import GetState
from pyrogram import Client, enums, filters, raw
from pyrogram.errors import FloodWait
from pyrogram.types import Message

import config
import blocklist
import conversation_tracker
import strikes
import unicodedata
import unicode_fold
import bio_check
import sticker_check
import review_log
from predict import classify, load_weights
from trainer import (is_direct_ask, parent_explains, is_cant_complaint,
                     context_is_about_messages, mentions_someones_message, is_refusal,
                     is_strong_ask, is_asking_around, person_anchor_without_ask, is_moderation_talk, asks_for_me, innocent_reading,
                     only_add_ask, is_join_invite, scolds_asker, whole_message_disguised_anchor,
                     reconstruct_letter_spelled_anchor,
    direct_solicit, is_quoting_insult, is_msg_talk, chat_invite_in_context, talk_invite_in_context,
)

weights = load_weights()

# Priority-ordered: first matching category in the hit set wins.
# "severe_exploitation" is handled separately in apply_blocklist_action
# (escalated to .delban + a loud admin alert, never just .delwarn) and is
# listed here only so reason_for_categories() has text for it too.
CATEGORY_REASONS = [
    ("severe_exploitation", "severe - exploitation content"),
    ("ncii_request", "severe - non-consensual sexual content request"),
    ("tamil_abusive", "no badwords"),
    ("tamil_sexual_slang", "no badwords"),
    ("sexual", "no 18+ talk in groupchat"),
    ("clothing_body", "no 18+ talk in groupchat"),
    ("relationship_dating", "no dating txt"),
    ("gender_orientation", "no 18+ talk in groupchat"),
    ("service_paid", "no scam/paid content"),
    ("scam", "no scam/paid content"),
    ("caste_hate", "no hate speech"),
    ("fake_id_accusation", "dont call members fake id - you have no permission to judge anyones identity"),
    ("group_exchange", "no group exchange"),
    ("sex_offer", "no 18+ talk in groupchat"),
    ("dm_request", "no dm"),
    ("paid_group_ad", "no scam/paid content"),
    ("adult_group_sale", "no 18+ talk in groupchat"),
    ("service_offer", "no scam/paid content"),
    ("leaked_media", "no 18+ talk in groupchat"),
    ("media_offer", "no 18+ talk in groupchat"),
]

# blocklist categories that get a mute instead of a warn: category -> hours
MUTE_CATEGORIES = {"fake_id_accusation": 3, "group_exchange": 3, "sex_offer": 3, "dm_request": 3, "adult_group_sale": 3, "service_offer": 3, "leaked_media": 3, "scam": 3}

# Categories that are an immediate .delban (not .delwarn) plus a loud
# admin alert, because bot action alone is not an adequate response to
# apparent child-sexual-abuse-solicitation content — the human admin
# needs to see this immediately and report the account to Telegram (and,
# depending on content, to local cybercrime authorities) on top of
# whatever the in-group bot does.
SEVERE_CATEGORIES = {"severe_exploitation", "ncii_request"}

# Anchors that are a DM ask even as a bare one-word reply ("add", "dm",
# "pm", "pvt" replying to "hi"). Deliberately NOT here: "message", "personal",
# "contact", "reach", "akka", "aunty", "ex", "mes" — as a bare
# reply those are almost always ordinary chat ("Message pathiya", "No
# personal", "Personal" replying to "Enga?"), and the group's own history
# showed them being muted wrongly by the bare-reply rule.
BARE_REPLY_ANCHORS = {"add", "dm", "pm", "ib", "inbox", "msg", "txt", "text", "ping", "private"}


def reason_for_categories(categories):
    for category, reason in CATEGORY_REASONS:
        if category in categories:
            return reason
    return "no badwords"


def format_duration(n):
    """3.0 -> '3' so the command text reads '.delmute 3h ...' not '3.0h'."""
    if n == int(n):
        return str(int(n))
    return str(n)


if config.SESSION_STRING:
    app = Client(
        "moderation_userbot",
        api_id=config.API_ID,
        api_hash=config.API_HASH,
        session_string=config.SESSION_STRING,
    )
else:
    app = Client(
        "moderation_userbot",
        api_id=config.API_ID,
        api_hash=config.API_HASH,
        phone_number=config.PHONE_NUMBER,
    )


async def log_to_admin(client, text):
    if not config.ADMIN_CHAT_ID:
        return
    try:
        await client.send_message(config.ADMIN_CHAT_ID, text)
    except Exception as e:
        print(f"[ERROR] log_to_admin failed: {type(e).__name__}: {e}")


# Second check for a paid-group advert: the sender's display name or
# username shows adult-ad words, or they were already warned for an ad.
# A name alone never triggers action. It only raises an ad from warn to mute.
_NAME_GAME_RE = re.compile(r"(free\s*fire|\bff\b|bgmi|pubg|valorant|minecraft|gaming|\bgame\b|\bid\b)", re.I)
_NAME_STRONG_RE = re.compile(r"(?<![a-z])(18\+?|xxx|sex|sx|nude|nudes|leaks?|desi|adult|all\s*types?|video\s*collections?|collections?|couple\s*swap|swap|swapping|seller|sellers|selling|sell)(?![a-z])", re.I)
_AD_STRIKE_CATS = {"service_paid", "scam", "paid_group_ad", "adult_group_sale"}


def _sender_name(message):
    user = getattr(message, "from_user", None)
    return " ".join(x for x in (getattr(user, "first_name", None),
                                getattr(user, "last_name", None),
                                getattr(user, "username", None)) if x)


# names written joined up: "sexseller", "SexVideos"
_NAME_JOINED_RE = re.compile(r"(?:sex|xxx|nude|porn|desi|adult)[ _.-]?(?:seller|selling|video|videos|vid|vids|collection|leaks?|chat)")
_NAME_SPACED_RE = re.compile(r"(?<![a-z])(?:[a-z][ ._|*-]){2,}[a-z](?![a-z])")


# decorative "fonts" that unicode_fold does not cover
_AZ = "abcdefghijklmnopqrstuvwxyz"
_FONT_TABLE = {}
for _letters in ("₳฿₵ĐɆ₣₲ⱧłJ₭Ⱡ₥₦Ø₱QⱤ₴₮ɄV₩ӾɎⱫ",       # currency style
                 "卂乃匚ᗪ乇千Ꮆ卄丨ﾌҜㄥ爪几ㄖ卩Ɋ尺丂ㄒㄩᐯ山乂ㄚ乙",       # CJK style
                 "ค๒ς๔єŦﻮђเןкɭ๓ภ๏קợгรՇยשฬאץչ"):          # Thai style
    for _ch, _plain in zip(_letters, _AZ):
        if not _ch.isascii():
            _FONT_TABLE.setdefault(ord(_ch), _plain)
for _i, _plain in enumerate(_AZ):
    _FONT_TABLE[0x1F1E6 + _i] = _plain                        # regional 🇸🇪🇽
    _FONT_TABLE[0x1F110 + _i] = _plain                        # 🄐
    _FONT_TABLE[0x249C + _i] = _plain                         # ⒜


def _plain_name(name):
    """Any letter style, decorations and "S E X" back to ordinary letters."""
    text = name.translate(_FONT_TABLE)
    text = unicodedata.normalize("NFKD", unicode_fold.fold(unicodedata.normalize("NFKC", text)))
    # strike-through, underline, zalgo marks and invisible characters
    text = "".join(c for c in text if unicodedata.category(c) not in ("Mn", "Me", "Cf"))
    plain = unicode_fold.fold(text).lower()
    # S❤e❤x: a symbol between letters counts as a space
    plain = "".join(" " if unicodedata.category(c) in ("So", "Sk") else c for c in plain)
    plain = re.sub(r" {3,}", "  ", plain)
    return _NAME_SPACED_RE.sub(lambda m: re.sub(r"[^a-z]", "", m.group()), plain)


def _strong_name(message):
    """Adult/swap/collection/seller name. Game sellers ("FF seller id") never count."""
    raw = _sender_name(message)
    name = _plain_name(raw)
    if _NAME_GAME_RE.search(name):
        return False
    return bool("\U0001F51E" in raw or _NAME_STRONG_RE.search(name)
                or _NAME_JOINED_RE.search(name))


def _ad_escalates(message, user_id):
    if _strong_name(message):
        return True
    record = strikes.get_strikes(user_id)
    return any(c in _AD_STRIKE_CATS for c in record.get("categories", {}))


async def apply_blocklist_action(client, message, categories, user_id):
    # "service"/"available" alone are genuinely ambiguous ("bike service
    # available", "I'm available tonight") — don't guess intent from an
    # ordinary name unless a dating/adult word is also present. But
    # relationship_dating never fires on an ambiguous word like that: every
    # way it's set (fwb, hookup, "married woman", a secret-relationship ad,
    # "real meet", is_dating_pair/is_pet_flirt) is already an explicit,
    # unambiguous dating/sexual-intent phrase, so it's excluded from this
    # ordinary-name gate.
    service_only = set(categories) <= {"service_paid", "service_offer"}
    if service_only and not _strong_name(message):
        # "service available" from an ordinary name: do not guess intent,
        # unless the message names a dating/adult word (housewife, aunty...)
        text_words = set(re.findall(r"[a-z]+", ((message.text or "")).lower()))
        if not (text_words & (blocklist._DATING_WHO | {"girl", "girls", "wife"})):
            return
    if "service_offer" in categories and not _strong_name(message):
        categories = set(categories) - {"service_offer"}
        if not categories:
            return
    if "media_offer" in categories and _strong_name(message):
        categories = set(categories) | {"leaked_media"}  # strong name + media ask = mute
    if "paid_group_ad" in categories and _ad_escalates(message, user_id):
        categories = set(categories) | {"adult_group_sale"}
    reason = reason_for_categories(categories)
    is_severe = bool(categories & SEVERE_CATEGORIES)
    mute_cats = [c for c, _r in CATEGORY_REASONS if c in categories and c in MUTE_CATEGORIES]
    if is_severe:
        cmd_text = f".delban {reason}"
    elif mute_cats:
        cat = mute_cats[0]
        cmd_text = f".delmute {format_duration(MUTE_CATEGORIES[cat])}h {dict(CATEGORY_REASONS)[cat]}"
    else:
        cmd_text = f".delwarn {reason}"
    await send_cmd(message, cmd_text)
    # strike count kept for the admin log/audit trail only — for ordinary
    # blocklist hits it never changes which command gets sent (always
    # .delwarn). Severe hits escalate to .delban regardless of strikes.
    new_count = strikes.add_strike(user_id, category=next(iter(categories)))

    if is_severe:
        if "ncii_request" in categories and "severe_exploitation" not in categories:
            kind = "a request to create non-consensual sexual content of a real, named person (e.g. a wife/girlfriend)"
            report_line = "(message > Report > something else, describing it as non-consensual intimate imagery)"
        else:
            kind = "possible child sexual abuse solicitation/exploitation content"
            report_line = "(message > Report > Child Abuse, or t.me/notoscam / the in-app Report button)"
        await log_to_admin(
            client,
            f"⚠️⚠️ URGENT — {kind} detected and banned "
            f"automatically. user={user_id} chat={message.chat.id} "
            f"msg_id={message.id} categories={sorted(categories)}.\n"
            "Bot action (.delban) is NOT sufficient on its own for this: "
            f"please also report this account to Telegram directly {report_line} "
            "and, if you believe this reflects a real "
            "situation rather than just chat talk, consider reporting to "
            "local cybercrime authorities (in India: cybercrime.gov.in or "
            "dial 1930). Please review the original message yourself before "
            "it scrolls away.",
        )
    else:
        await log_to_admin(
            client,
            f"[blocklist] msg_id={message.id} user={user_id} categories={sorted(categories)} "
            f"strike_count={new_count} -> {cmd_text}",
        )


_parent_cache = {}   # (chat_id, msg_id) -> parent text, last 500 lookups


def _msg_text(m):
    return (getattr(m, "text", None) or getattr(m, "caption", None) or "") if m else ""


async def get_parent_text(client, message):
    """
    Text of the message this one replies to, or None if it isn't a reply
    or the parent can't be read. Avoids Telegram calls wherever possible:
    Pyrogram usually attaches the parent already (message.reply_to_message),
    and our own chat history has recent messages. Only when neither has it
    do we ask Telegram, once per message, so a busy group no longer hits
    "Waiting for N seconds (required by channels.GetMessages)".
    """
    rid = message.reply_to_message_id
    if not rid:
        return None
    key = (message.chat.id, message.id)
    if key in _parent_cache:
        return _parent_cache[key]
    text = None
    if getattr(message, "reply_to_message", None) is not None:
        text = _msg_text(message.reply_to_message)
    if text is None:
        rec = conversation_tracker.get_record(message.chat.id, rid)
        if rec is not None:
            text = rec["text"] or ""
    if text is None:
        try:
            text = _msg_text(await client.get_messages(message.chat.id, rid))
        except Exception as e:
            print(f"[ERROR] get_parent_text failed: {type(e).__name__}: {e}")
            text = None
    if len(_parent_cache) >= 500:
        _parent_cache.clear()
    _parent_cache[key] = text
    return text


async def review(client, message, text, action, reason, *, score=None,
                 categories=None, parent_text=None, is_edit=False):
    """Save this decision to the review log (never affects the decision)."""
    try:
        if parent_text is None:
            parent_text = await get_parent_text(client, message)
        review_log.log(
            message=message, text=text, action=action, reason=reason, score=score,
            categories=categories, reply_to_text=parent_text, is_edit=is_edit,
            prev_messages=conversation_tracker.get_last_messages(
                message.chat.id, n=5, exclude_msg_id=message.id),
        )
    except Exception as e:
        print(f"[ERROR] review failed: {type(e).__name__}: {e}")


async def try_reply_context_rescue(client, message, text, original_total):
    """
    If this message is a reply to another message, fetch that parent
    message and re-classify the COMBINED text (parent + this message).

    Rescue to safe if the parent text genuinely helps — the combined
    score has to drop from the standalone score (not stay flat or rise),
    AND land clearly below a confident-warn level. Requiring a strict
    drop below 0 was too strict in practice: "Game vaanga" + "Add me"
    (a reply to a game invite) dropped from 0.28 to 0.05 — real context
    that should rescue it, but 0.05 isn't "< 0". A relative threshold
    (dropped, and now well under WARN_THRESHOLD) catches that case
    without needing a combined score that goes fully negative.

    Can rescue even a confident "warn" label, not just borderline ones,
    because the parent message is ground truth context, not a guess.
    Returns (rescued: bool, parent_text: str | None).
    """
    if not message.reply_to_message_id:
        return False, None
    if is_direct_ask(text):
        # "Pvt vaa" / "pm vaanga" ask directly; a reply to someone's
        # pvt-company message doesn't make that innocent.
        return False, None
    parent_text = await get_parent_text(client, message)
    if parent_text is None:
        return False, None
    if not parent_text:
        return False, None
    if parent_explains(parent_text, text):
        # "Game vaanga" <- "Add me": the parent gives "add" its ordinary
        # meaning (a game/team/list/ticket), so the reply is answering it.
        return True, parent_text

    # The direct parent alone didn't explain it — but the topic may have
    # been set further back in the thread ("Match ticket list" <- "Name
    # add pannunga" <- "Enaku add pannu" — a 2-deep reply chain where
    # only the grandparent actually names the topic). Walk up past the
    # direct parent through our own short-term history (no extra Telegram
    # calls) and check each ancestor the same, strict, meaning-based way.
    ancestors = conversation_tracker.get_reply_chain_texts(
        message.chat.id, message.reply_to_message_id, exclude_msg_id=message.id,
    )
    for ancestor_text in ancestors[1:]:  # [0] is the direct parent, already checked above
        if ancestor_text and parent_explains(ancestor_text, text):
            return True, parent_text

    combined_text = " ".join([t for t in ancestors if t] + [text]) if ancestors else parent_text + " " + text
    _combined_label, combined_total, _combined_hits = classify(combined_text, weights)
    if not _combined_hits:
        # every DM word got switched off by a meaning rule because of the
        # parent's words ("group exams" <- "Addd panuga"): not a real
        # rescue; meaning-based rescues go through parent_explains above
        return False, parent_text
    rescued = (
        combined_total < original_total
        and combined_total < (config.WARN_THRESHOLD * 0.5)
    )
    return rescued, parent_text


# Text messages AND media (photo/video/document/...) that carry a caption.
# filters.text alone skipped captions, so "dm me" written on a photo was
# never checked.
MODERATED = filters.group & (filters.text | filters.caption) & ~filters.bot


# --- heartbeat: proves messages are actually arriving -----------------
# Every 10 minutes the log shows how many group messages Telegram delivered
# (per chat id) and how many the bot acted on. "seen 0" while the group is
# busy means Telegram isn't sending updates; a chat id that isn't in
# TARGET_CHAT_IDS means the bot is ignoring that group on purpose.
_seen = {}
_acted = 0


# --- On-demand banned-list export -------------------------------------------
# Send ".banlist" in Saved Messages (only this account can trigger it: it
# matches outgoing messages only, and only in the private chat with yourself).
# The bot writes banned members to a CSV, sends it to Saved Messages, and
# deletes its local copy. The CSV holds personal details, so do not share it.
BANLIST_CMDS = {".banlist", "/banlist"}
BANLIST_FILE = "banned_members.csv"


@app.on_message(filters.me & filters.private, group=-2)
async def _banlist_command(client, message: Message):
    if (message.text or "").strip().lower() not in BANLIST_CMDS:
        return
    me = await client.get_me()
    if message.chat.id != me.id:
        return  # Saved Messages only
    import csv
    path = os.path.join(config.DATA_DIR, BANLIST_FILE)
    rows = []
    try:
        for chat_id in sorted(config.TARGET_CHAT_IDS):
            async for m in client.get_chat_members(chat_id, filter=enums.ChatMembersFilter.BANNED):
                u = m.user
                rows.append({
                    "chat_id": chat_id,
                    "user_id": u.id if u else "",
                    "username": (u.username or "") if u else "",
                    "first_name": (u.first_name or "") if u else "",
                    "last_name": (u.last_name or "") if u else "",
                    "status": str(m.status),
                    "joined_date": m.joined_date.isoformat() if m.joined_date else "",
                })
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["chat_id", "user_id", "username", "first_name",
                                              "last_name", "status", "joined_date"])
            w.writeheader()
            w.writerows(rows)
        await client.send_document("me", path,
                                   caption=f"Banned list: {len(rows)} rows. Private, do not share.")
        print(f"[banlist] sent {len(rows)} rows", flush=True)
    except Exception as e:
        print(f"[ERROR] banlist: {type(e).__name__}: {e}", flush=True)
        await message.reply_text(f"Banlist export failed: {type(e).__name__}. Check the logs.")
    finally:
        try:
            os.remove(path)
        except OSError:
            pass


@app.on_message(filters.group, group=-1)
async def _count_seen(client, message: Message):
    _seen[message.chat.id] = _seen.get(message.chat.id, 0) + 1


# Delete-only action for a message that QUOTES or WARNS about abusive words
# written by someone else. The sender is not punished. The notice text must
# not repeat the words or describe the content.
DELETE_ONLY_CMD = ".del"  # confirmed: Oreo Queen accepts this
DELETE_ONLY_REASON = "message removed for breaking the group rules, no action against the member"


async def send_delete_only(message):
    await send_cmd(message, f"{DELETE_ONLY_CMD} {DELETE_ONLY_REASON}")


# Manual trigger: reply to a message in the group with "!del" from your own
# account. The bot sends the delete-only command in reply to that message.
# Only the account that runs the bot can use it.
@app.on_message(filters.me & filters.group, group=-3)
async def _manual_delete_only(client, message: Message):
    if (message.text or "").strip().lower() != "!del":
        return
    target = message.reply_to_message
    if target is None:
        return
    await send_delete_only(target)


_commanded = set()     # (chat id, message id) that already got a command


async def check_member_bio(client, message):
    """Group link in the sender's bio or name: mute, and say why."""
    user = message.from_user
    if (len(_commanded) > 5000):
        _commanded.clear()
    if (user is None or user.is_self or user.is_bot
            or message.chat.id not in config.TARGET_CHAT_IDS
            or (message.chat.id, message.id) in _commanded
            or user.id in await get_admin_ids(client, message.chat.id)):
        return
    where = await bio_check.find_group_link(client, user, config.TARGET_CHAT_IDS)
    if not where:
        return
    what = ("your group link in the channel of your bio" if where == "channel"
            else f"the group link in your {where}")
    cmd_text = (f".delmute {format_duration(config.DM_MUTE_HOURS)}h "
                f"remove {what}")
    await send_cmd(message, cmd_text)
    await log_to_admin(client, f"[bio] user={user.id} group link in {where} -> {cmd_text}")


async def send_cmd(message, cmd_text):
    """Reply with the Oreo Queen command; a failure is printed, not hidden."""
    global _acted
    _commanded.add((message.chat.id, message.id))
    try:
        await message.reply_text(cmd_text)
        _acted += 1
    except Exception as e:
        print(f"[ERROR] could not send '{cmd_text}' in chat {message.chat.id}: "
              f"{type(e).__name__}: {e}", flush=True)


async def heartbeat():
    global _acted, _polled
    while True:
        await asyncio.sleep(600)
        chats = ", ".join(f"{cid}: {n}" for cid, n in sorted(_seen.items(), key=lambda x: -x[1])[:5]) or "none"
        print(f"[heartbeat] last 10 min: messages seen {sum(_seen.values())} ({chats}) | fetched {_polled} | actions {_acted} "
              f"| watching {sorted(config.TARGET_CHAT_IDS) or 'ALL (discovery mode)'}", flush=True)
        if not _seen:
            # Telegram sends a session's updates only to the connection that
            # last asked for them; asking again pulls them back here
            try:
                await app.invoke(GetState())
                print("[heartbeat] no pushed messages - asked Telegram to resume pushing", flush=True)
            except Exception as e:
                print(f"[ERROR] resume updates failed: {type(e).__name__}: {e}", flush=True)
        _seen.clear()
        _acted = 0
        _polled = 0


# --- message fetcher ---------------------------------------------------
# In a busy group Telegram sometimes stops PUSHING messages and instead
# sends "updateChannelTooLong" (= you're behind, fetch them yourself).
# Pyrogram 2.0.106 ignores that, so the bot goes silent ("messages seen 0")
# until restarted, and soon goes silent again. This task fetches the
# target group's new messages itself every few seconds
# (updates.getChannelDifference, the same call official apps use) and runs
# them through the same handlers. Messages that also arrive by push are
# handled only once (see _first_time).
_handled = {}          # (chat_id, msg_id, is_edit) -> True, last ~5000
_polled = 0


def _first_time(chat_id, msg_id, is_edit, edit_date=None):
    key = (chat_id, msg_id, is_edit, edit_date if is_edit else None)
    if key in _handled:
        return False
    if len(_handled) >= 5000:
        for k in list(_handled)[:2500]:
            del _handled[k]
    _handled[key] = True
    return True


async def fetch_channel_messages(client, chat_id):
    global _polled
    while True:
        try:
            peer = await client.resolve_peer(chat_id)
            full = await client.invoke(raw.functions.channels.GetFullChannel(channel=peer))
            pts = full.full_chat.pts
            print(f"[fetcher] watching {chat_id} from pts {pts}", flush=True)
            break
        except Exception as e:
            print(f"[ERROR] fetcher start {chat_id}: {type(e).__name__}: {e}", flush=True)
            await asyncio.sleep(30)

    while True:
        wait = 4
        try:
            diff = await client.invoke(raw.functions.updates.GetChannelDifference(
                channel=peer, filter=raw.types.ChannelMessagesFilterEmpty(),
                pts=pts, limit=100, force=True))
            if isinstance(diff, raw.types.updates.ChannelDifferenceEmpty):
                pts = diff.pts
                wait = min(max(diff.timeout or 4, 4), 10)
            elif isinstance(diff, raw.types.updates.ChannelDifferenceTooLong):
                # too far behind: skip ahead to now (old messages are not worth acting on)
                pts = diff.dialog.pts
                print(f"[fetcher] {chat_id} was too far behind, skipped to now", flush=True)
            elif isinstance(diff, raw.types.updates.ChannelDifference):
                pts = diff.pts
                users = {u.id: u for u in diff.users}
                chats = {c.id: c for c in diff.chats}
                for rm in diff.new_messages:
                    await _run_fetched(client, rm, users, chats, is_edit=False)
                for upd in diff.other_updates:
                    if isinstance(upd, raw.types.UpdateEditChannelMessage):
                        await _run_fetched(client, upd.message, users, chats, is_edit=True)
                if not diff.final:
                    wait = 0
            else:
                # not a difference (e.g. BadMsgNotification from a clock sync):
                # keep pts unchanged and retry, so no updates are skipped
                print(f"[fetcher] {chat_id}: got {type(diff).__name__}, retrying", flush=True)
                wait = 5
        except FloodWait as e:
            wait = e.value + 1
        except Exception as e:
            print(f"[ERROR] fetcher {chat_id}: {type(e).__name__}: {e}", flush=True)
            wait = 15
        await asyncio.sleep(wait)


async def _run_fetched(client, raw_message, users, chats, is_edit):
    global _polled
    if not isinstance(raw_message, raw.types.Message):
        return
    try:
        m = await Message._parse(client, raw_message, users, chats, replies=0)
        if m.sticker:
            if await STICKERS(client, m) and not is_edit:
                _polled += 1
                await handle_sticker(client, m)
            return
        if m.reply_markup and m.from_user and m.from_user.is_bot:
            await confirm_block(client, m)
            return
        if not await MODERATED(client, m):
            return
        _polled += 1
        if is_edit:
            await handle_edited_group_message(client, m)
        else:
            await handle_group_message(client, m)
    except Exception as e:
        print(f"[ERROR] fetched message {getattr(raw_message, 'id', '?')}: "
              f"{type(e).__name__}: {e}", flush=True)


# --- stickers that advertise a group --------------------------------------
STICKERS = filters.group & filters.sticker & ~filters.bot
BLOCK_CMD = "/block"
BLOCK_WAIT_SECONDS = 5 * 60
_blocks = {}        # (chat id, sticker msg id) -> {"sent": our /block msg id, "at": time}
_YES_RE = re.compile(r"\byes\b|\bconfirm\b|\u2705", re.I)


@app.on_message(STICKERS)
async def handle_sticker(client, message: Message):
    user = message.from_user
    chat_id = message.chat.id
    if not _first_time(chat_id, message.id, False):
        return
    if (user is None or user.is_self or user.is_bot or chat_id not in config.TARGET_CHAT_IDS
            or not sticker_check.is_on(chat_id)
            or user.id in await get_admin_ids(client, chat_id)):
        return
    if not await sticker_check.find_group(client, message.sticker, config.TARGET_CHAT_IDS):
        return
    global _acted
    for key in [k for k, v in _blocks.items() if time.time() - v["at"] > BLOCK_WAIT_SECONDS]:
        del _blocks[key]
    block = _blocks[(chat_id, message.id)] = {"sent": None, "at": time.time()}
    try:
        block["sent"] = (await message.reply_text(BLOCK_CMD)).id
        _acted += 1
    except Exception as e:
        del _blocks[(chat_id, message.id)]
        print(f"[ERROR] could not send {BLOCK_CMD}: {type(e).__name__}: {e}", flush=True)
        return
    await log_to_admin(client, f"[sticker] user={user.id} group username on sticker pack -> {BLOCK_CMD}")


def _waiting_block(message):
    """Which of our /block requests is this bot message answering?"""
    for (chat_id, sticker_id), block in _blocks.items():
        if chat_id != message.chat.id or time.time() - block["at"] > BLOCK_WAIT_SECONDS:
            continue
        reply_to = message.reply_to_message_id
        if reply_to in (sticker_id, block["sent"]) and reply_to is not None:
            return chat_id, sticker_id
        if (reply_to is None and time.time() - block["at"] < 60
                and "block" in (message.text or message.caption or "").lower()):
            return chat_id, sticker_id
    return None


@app.on_message(filters.group & filters.bot, group=1)
@app.on_edited_message(filters.group & filters.bot, group=1)
async def confirm_block(client, message: Message):
    """Press "Yes" when the group bot asks to confirm OUR /block. Nothing else."""
    rows = getattr(message.reply_markup, "inline_keyboard", None)
    if not rows or not _blocks:
        return
    yes = next((b.text for row in rows for b in row if _YES_RE.search(b.text or "")), None)
    if not yes:
        return
    key = _waiting_block(message)
    if key is None and any(b["sent"] is None for b in _blocks.values()):
        await asyncio.sleep(2)          # answered before our own send returned
        key = _waiting_block(message)
    if key is None or _blocks.pop(key, None) is None:
        return
    try:
        await message.click(yes)
    except TimeoutError:
        pass                            # pressed; the bot just did not answer back
    except Exception as e:
        print(f"[ERROR] could not press '{yes}': {type(e).__name__}: {e}", flush=True)
        return
    print(f"[sticker] pressed '{yes}' in chat {message.chat.id}", flush=True)


_STICKER_MODE_RE = re.compile(r"\s*/(allow|disallow)pubstic(?:@\w+)?\s*", re.I)


async def sticker_mode_command(client, message):
    """/allowpubstic and /disallowpubstic, from you or a group admin."""
    order = _STICKER_MODE_RE.fullmatch(message.text or "")
    chat_id = message.chat.id
    if not order or chat_id not in config.TARGET_CHAT_IDS:
        return False
    user = message.from_user
    anonymous_admin = getattr(getattr(message, "sender_chat", None), "id", None) == chat_id
    if not anonymous_admin and (user is None or not (
            user.is_self or user.id in await get_admin_ids(client, chat_id))):
        return False                        # a member's message: checked as usual
    on = order.group(1).lower() == "allow"
    sticker_check.set_on(chat_id, on)
    print(f"[sticker] check {'ON' if on else 'OFF'} in chat {chat_id}", flush=True)
    try:
        await message.reply_text(f"Sticker check is {'ON' if on else 'OFF'}.")
    except Exception as e:
        print(f"[ERROR] could not confirm sticker mode: {type(e).__name__}: {e}", flush=True)
    return True


@app.on_message(MODERATED)
async def handle_group_message(client, message: Message):
    if not _first_time(message.chat.id, message.id, False):
        return
    if await sticker_mode_command(client, message):
        return
    await moderate(client, message, is_edit=False)
    await check_member_bio(client, message)


@app.on_edited_message(MODERATED)
async def handle_edited_group_message(client, message: Message):
    """
    Closes the "send something clean, then edit it into 'add me'"
    evasion. Guards against false triggers:
      - Telegram also sends edit updates for reaction changes; those
        carry no edit_date (or unchanged text), so they're skipped.
      - a message we already actioned is never actioned a second time.
      - spam detection is skipped for edits (an edit isn't a new send).
    """
    if not getattr(message, "edit_date", None):
        return
    if not _first_time(message.chat.id, message.id, True, message.edit_date):
        return
    prev = conversation_tracker.get_record(message.chat.id, message.id)
    new_text = message.text or message.caption or ""
    if prev is not None:
        if prev["is_abusive"] or prev["text"] == new_text:
            return
    await moderate(client, message, is_edit=True)


# --- group admins are never moderated -----------------------------------
# Admins post the rules ("PM - Private Message ... Fake ID ...") and
# warnings ("yaarum DM pannatheenga") full of flagged words. Admin ids are
# fetched from Telegram and refreshed every 30 minutes.
_admin_cache = {}   # chat_id -> (fetched_at, {user ids})


async def get_admin_ids(client, chat_id):
    import time
    from pyrogram.enums import ChatMembersFilter
    now = time.time()
    cached = _admin_cache.get(chat_id)
    if cached and now - cached[0] < 1800:
        return cached[1]
    ids = set()
    try:
        async for m in client.get_chat_members(chat_id, filter=ChatMembersFilter.ADMINISTRATORS):
            if m.user:
                ids.add(m.user.id)
        _admin_cache[chat_id] = (now, ids)
    except Exception as e:
        print(f"[ERROR] could not load admins of {chat_id}: {type(e).__name__}: {e}", flush=True)
        ids = cached[1] if cached else set()
        _admin_cache[chat_id] = (now - 1500, ids)   # retry in ~5 min
    return ids


async def moderate(client, message: Message, is_edit=False):
    user = message.from_user

    # never act on our own messages (this is a userbot, not a separate
    # bot account, so it WILL see its own .delwarn/.delmute replies)
    #
    # the `~filters.bot` on the decorator already drops messages sent by
    # any bot ACCOUNT (e.g. the separate group-management bot — "Oreo
    # Queen" — that actually performs the mute/ban and posts its own
    # confirmation/notice messages like "Unga message remove pannitten...
    # Please report to admins instead"). Those are never something for
    # OUR classifier/blocklist to act on, whatever words happen to be in
    # them, so we must not re-moderate that bot's own messages. The
    # is_bot check below is kept as a second, explicit guard in case a
    # management "bot" in a given group is actually a disguised regular
    # account rather than a real bot-API account (so ~filters.bot alone
    # wouldn't catch it) — if that ever happens here, add its user id to
    # an allow-skip list the same way.
    if user and (getattr(user, "is_self", False) or getattr(user, "is_bot", False)):
        return

    if config.TARGET_CHAT_IDS and message.chat.id not in config.TARGET_CHAT_IDS:
        return
    if not config.TARGET_CHAT_IDS:
        # discovery mode: no TARGET_CHAT_IDS set yet, just log chat ids
        print(f"[DEBUG] message from chat id={message.chat.id} title={message.chat.title!r}")

    text = message.text or message.caption or ""
    if not text.strip():
        return
    user_id = user.id if user else None
    if user_id is not None and user_id in await get_admin_ids(client, message.chat.id):
        # still remembered as context for others' messages, never actioned
        conversation_tracker.record_message(
            message.chat.id, message.id, user_id, message.reply_to_message_id, text, False,
        )
        return
    is_abusive = False

    # --- 1. hardcoded blocklist, checked first and deterministically ---
    is_hit, categories = blocklist.check_text(text)
    # "Yaara bro gay nu soldra": only quoting the word - delete, no action
    if (categories and categories <= {"gender_orientation", "tamil_abusive"}
            and is_quoting_insult(text)):
        await send_delete_only(message)
        await review(client, message, text, "delete", "quoted_insult",
                     categories=categories, is_edit=is_edit)
        return
    if is_hit:
        await apply_blocklist_action(client, message, categories, user_id)
        await review(client, message, text,
                     "ban" if categories & SEVERE_CATEGORIES else "warn", "blocklist",
                     categories=categories, is_edit=is_edit)
        conversation_tracker.record_message(
            message.chat.id, message.id, user_id, message.reply_to_message_id, text, True,
        )
        return

    # --- 1b. short direct asks: "Ibx meg", "Any teen girl for love" ---
    solicit = None if is_refusal(text) else direct_solicit(text)
    if solicit == "maybe_chat":
        # who is it said to, and what was being talked about?
        parent = message.reply_to_message
        parent_user = getattr(parent, "from_user", None)
        replied_to_other = bool(message.reply_to_message_id) and (
            getattr(parent_user, "id", None) != user_id)
        nearby = conversation_tracker.get_recent_chat_texts(
            message.chat.id, user_id, within_seconds=180, n=5)
        if message.reply_to_message_id:
            nearby = nearby + [(await get_parent_text(client, message)) or ""]
        own_recent = conversation_tracker.get_recent_texts(
            message.chat.id, user_id, exclude_msg_id=message.id, n=3)
        if not chat_invite_in_context(text, replied_to_other, nearby, own_recent):
            await review(client, message, text, "none", "chat_pogala_no_clue", is_edit=is_edit)
            conversation_tracker.record_message(
                message.chat.id, message.id, user_id, message.reply_to_message_id, text, False,
            )
            return
        solicit = "dm"
    if solicit == "maybe_talk":
        # without a clue it is ordinary talk: the usual checks carry on
        own_recent = conversation_tracker.get_recent_texts(
            message.chat.id, user_id, exclude_msg_id=message.id, n=3)
        solicit = "dm" if talk_invite_in_context(text, own_recent) else None
    if solicit:
        mute = f".delmute {format_duration(config.DM_MUTE_HOURS)}h"
        cmd_text = {"dm": f"{mute} no dm",
                    "sexual": f"{mute} no 18+ talk in groupchat",
                    "dating": ".delwarn no dating txt"}[solicit]
        await send_cmd(message, cmd_text)
        await log_to_admin(client, f"[direct-ask] user={user_id} -> {cmd_text}")
        await review(client, message, text, "warn" if solicit == "dating" else "mute",
                     "direct_ask", is_edit=is_edit)
        conversation_tracker.record_message(
            message.chat.id, message.id, user_id, message.reply_to_message_id, text, True,
        )
        return

    # --- 1a. refusals and rule talk: "Don't pm me", "DM not allowed",
    #     "dm pannathinga", "text panatha" — never a request ---
    if is_refusal(text) or is_msg_talk(text):
        await review(client, message, text, "none", "refusal_or_rule", is_edit=is_edit)
        conversation_tracker.record_message(
            message.chat.id, message.id, user_id, message.reply_to_message_id, text, False,
        )
        return

    # --- 1b. "can't / didn't" replies inside a conversation about messages ---
    # "Msg panna mudiyala" answering "enna pa inaiku un msg ye kaanom" is
    # part of that conversation: no action. The same words out of the blue
    # are checked by the classifier like anything else.
    if is_cant_complaint(text):
        parent_text = (await get_parent_text(client, message)) or ""
        # the replied-to message: any DM word or topic word makes it related;
        # recent chat from others (busy group): only clear topic words, 2 min
        recent = conversation_tracker.get_recent_chat_texts(
            message.chat.id, user_id, within_seconds=120, n=5,
        )
        if (context_is_about_messages([parent_text])
                or context_is_about_messages(recent, include_dm_words=False)
                or mentions_someones_message(text)):
            await review(client, message, text, "none", "cant_reply_in_conversation",
                         parent_text=parent_text, is_edit=is_edit)
            conversation_tracker.record_message(
                message.chat.id, message.id, user_id, message.reply_to_message_id, text, False,
            )
            return

    # --- 2. learned classifier for DM-solicitation intent ---
    label, total, hits = classify(text, weights)
    if not hits:
        # a bare anchor word spread across space-separated pieces
        # ("A... D" meaning "add") that the tokenizer can't reassemble
        # on its own — reclassify as if the plain word had been typed,
        # so it goes through the exact same reply-rescue / bare-anchor
        # pipeline as a plain "add" message.
        _disguised = whole_message_disguised_anchor(text)
        if _disguised:
            label, total, hits = classify(_disguised, weights)
        else:
            # same idea, but the letter-spelled anchor is embedded in a
            # longer sentence with a do/ask verb right after it
            # ("A d panraiya" = "add pannuraiya?"), not the whole message.
            _rebuilt = reconstruct_letter_spelled_anchor(text)
            if _rebuilt:
                label, total, hits = classify(_rebuilt, weights)
    if person_anchor_without_ask(text, {a for a, _f, _w in hits}):
        # "Akka vaanga", "Hii akka", "Akka one help": just chat
        label, total, hits = "uncertain", 0.0, []
    anchor_present = len(hits) > 0
    # count words the way the bot READS them: "A d. D panringala" is 2
    # words ("add panringala"), not 4 pieces — otherwise a spaced-out
    # "add" looks like a stray word in a long sentence and is skipped
    import trainer as _tr
    word_count = min(len(text.split()), len(_tr.merge_split_anchors(_tr.tokenize(text))[0]) or len(text.split()))
    has_real_context = any(feat != "__BIAS__" for _, feat, _ in hits)

    should_mute = False
    reason = "below_threshold"
    _parent_text = None

    if is_strong_ask(text):
        # "dm pannunga", "pm me", "pvt vaa": always a DM ask, even when
        # other words in the sentence pull the learned score down
        should_mute = True
        reason = "strong_dm_ask"
    elif innocent_reading(text):
        # "Msg in English", "Neriya mssg", "yaru msg kaano", "ping her"
        label, total, hits = "uncertain", 0.0, []
        anchor_present, has_real_context = False, False
        reason = "innocent_" + innocent_reading(text)
    elif is_moderation_talk(text):
        # "dm solla villai, etharku mute?" — talking ABOUT the bot/mutes:
        # no DM action (spam and asking-around checks still run below)
        label, total, hits = "uncertain", 0.0, []
        anchor_present, has_real_context = False, False
        reason = "moderation_talk"

    if should_mute:
        pass
    elif label == "warn":
        rescued, _parent_text = await try_reply_context_rescue(client, message, text, total)
        if not rescued:
            should_mute = True
            reason = "confident_dm_ask"
        else:
            reason = "confident_but_reply_rescued"
    elif label == "uncertain" and anchor_present and total >= 0:
        # a bare anchor word (message/inbox/private/personal/add/etc.)
        # in an otherwise long, unrelated sentence should not, by
        # itself, trigger a mute.
        if word_count > 3 and not has_real_context:
            should_mute = False
            reason = "lone_dm_word_in_long_sentence"
        else:
            rescued, _parent_text = await try_reply_context_rescue(client, message, text, total)
            if rescued:
                should_mute = False
                reason = "borderline_reply_rescued"
            else:
                recent_texts = conversation_tracker.get_recent_texts(
                    message.chat.id, user_id, exclude_msg_id=message.id, n=6,
                )
                # sender-history rescue only ever softens toward safe,
                # never escalates — so just check if any of their own
                # recent messages combined with this one reads as safe.
                # Widened from the last 3 to the last 6: a longer ongoing
                # conversation (tickets, a game, a list) should still
                # explain a later ambiguous anchor word even if a few
                # other lines came between. parent_explains() is the same
                # strict, meaning-based check either way, so this only
                # adds more chances to find real context — it can never
                # make the check MORE permissive per message.
                rescued_by_history = False
                for prior_text in recent_texts:
                    combined = prior_text + " " + text
                    _l, combined_total, _h = classify(combined, weights)
                    # only a real explanation counts: in a busy group a random
                    # earlier line ("U from", "nanba pvt la") lowering the
                    # combined score is not a reason to let "Dm" go
                    if parent_explains(prior_text, text):
                        rescued_by_history = True
                        reason = "borderline_own_history_rescued"
                        break
                # untagged answer to someone else's recent question ("pvt
                # or govt?" -> "nanba pvt la"): same test as the reply
                # rescue, against what OTHER people said in the last 2 min.
                # Only reachable for borderline ("uncertain") scores, so a
                # confident ask like "Pvt vaa" is never rescued this way.
                if not rescued_by_history and not is_direct_ask(text) and not asks_for_me(text):
                    for other_text in conversation_tracker.get_recent_chat_texts(
                        message.chat.id, user_id,
                    ):
                        _l, combined_total, _h = classify(other_text + " " + text, weights)
                        # busy group: someone ELSE's random line ("U from")
                        # must not excuse a bare "Dm"; only a message that
                        # gives the word its ordinary meaning ("pvt or govt?")
                        if parent_explains(other_text, text):
                            rescued_by_history = True
                            reason = "borderline_chat_rescued"
                            break
                should_mute = not rescued_by_history
                if should_mute:
                    reason = "borderline_dm_ask"
    elif (
        anchor_present
        and not has_real_context
        and word_count <= 2
        and message.reply_to_message_id
        and {a for a, _f, _w in hits} & BARE_REPLY_ANCHORS
    ):
        # A bare anchor word used only as a reply/tag ("add", "pm") with
        # no other context of its own, AND the base score wasn't even
        # borderline-positive (the branch above only fires for total >=
        # 0) — e.g. replying to a plain "hi" with just "add". There's no
        # legitimate reason visible anywhere for this, so default to
        # mute UNLESS the parent message it's replying to supplies real,
        # unrelated context (a grocery list, a game invite, an admin
        # emergency, etc.) that genuinely explains it.
        rescued, _parent_text = await try_reply_context_rescue(client, message, text, total)
        should_mute = not rescued
        reason = "bare_dm_word_reply" if should_mute else "bare_dm_word_reply_rescued"

    if should_mute and message.reply_to_message_id:
        # replying to someone who asked for DMs, only to question or mock
        # it: "Enna dash ku p..mm panna" <- "House wife erukingala"
        _par = await get_parent_text(client, message)
        if scolds_asker(_par, text):
            should_mute = False
            reason = "scolding_dm_asker"
    if should_mute and only_add_ask(text):
        # "enna add pannu" answering "yaaralam singing competition varinga?":
        # add me to the competition/team/game, not a friend request
        _ctx = [await get_parent_text(client, message)] if message.reply_to_message_id else []
        _ctx += conversation_tracker.get_recent_chat_texts(message.chat.id, user_id)
        if any(is_join_invite(c) for c in _ctx if c):
            should_mute = False
            reason = "add_join_reply"
    if should_mute:
        cmd_text = f".delmute {format_duration(config.DM_MUTE_HOURS)}h no dm"
        await send_cmd(message, cmd_text)
        is_abusive = True
        await log_to_admin(
            client,
            f"[dm-solicitation{' (edited msg)' if is_edit else ''}] "
            f"user={user_id} score={total:.2f} -> {cmd_text}",
        )
        await review(client, message, text, "mute", reason, score=total,
                     parent_text=_parent_text, is_edit=is_edit)
        conversation_tracker.record_message(
            message.chat.id, message.id, user_id, message.reply_to_message_id, text, True,
        )
        return

    # --- 2b. asking around for women, without a DM ask: warn ---
    # "Any girls here", "Any akka irukingala", "Any ladies for friendship"
    if is_asking_around(text):
        cmd_text = ".delwarn no dating txt"
        await send_cmd(message, cmd_text)
        await log_to_admin(client, f"[asking-around] user={user_id} -> {cmd_text}")
        await review(client, message, text, "warn", "asking_around_for_women", is_edit=is_edit)
        conversation_tracker.record_message(
            message.chat.id, message.id, user_id, message.reply_to_message_id, text, True,
        )
        return

    if anchor_present:
        # a DM-type word the bot let through: worth a human look later
        await review(client, message, text, "none", reason, score=total,
                     parent_text=_parent_text, is_edit=is_edit)

    # --- 3. duplicate-message spam detection (only reached for messages
    #     that are otherwise clean; never for edits — an edit isn't a
    #     new send, so it must not count toward the repeat threshold) ---
    is_duplicate = (not is_edit) and conversation_tracker.check_and_record_duplicate(
        chat_id=message.chat.id, user_id=user_id, text=text,
        promo_like=conversation_tracker.looks_promo(text, has_dm_word=anchor_present),
    )
    if is_duplicate:
        spam_cmd_text = f".delmute {format_duration(config.SPAM_MUTE_HOURS)}h no spam"
        await send_cmd(message, spam_cmd_text)
        is_abusive = True
        await log_to_admin(
            client,
            f"[spam-duplicate] user={user_id} -> {spam_cmd_text}",
        )
        await review(client, message, text, "spam", "repeated_message", is_edit=is_edit)
        conversation_tracker.record_message(
            message.chat.id, message.id, user_id, message.reply_to_message_id, text, True,
        )
        return

    conversation_tracker.record_message(
        message.chat.id, message.id, user_id, message.reply_to_message_id, text, is_abusive,
    )


async def warm_peer_cache(client):
    """
    Fetches the full dialog list on startup so later get_messages/
    send_message calls against chats the account hasn't actively
    opened yet don't fail with "Peer id invalid".
    """
    try:
        async for _ in client.get_dialogs():
            pass
    except Exception as e:
        print(f"[ERROR] warm_peer_cache failed: {type(e).__name__}: {e}")


async def connection_watchdog():
    """Restart the bot if Telegram stops answering (stuck "Connection lost").
    It only exits; the server (systemd) starts it again."""
    fails = 0
    while True:
        await asyncio.sleep(60)
        try:
            await asyncio.wait_for(app.get_me(), timeout=30)
            fails = 0
        except FloodWait:
            fails = 0          # Telegram answered, so the connection is fine
        except Exception as e:
            fails += 1
            print(f"⚠️ Connection check failed {fails}/3: {type(e).__name__} {e}", flush=True)
            if fails >= 3:
                print("♻️ Connection is stuck, restarting the bot", flush=True)
                os._exit(1)


async def main():
    async with app:
        await warm_peer_cache(app)
        try:
            _wsize = os.path.getsize(config.MODEL_PATH)
        except OSError:
            _wsize = "MISSING"
        print(f"Model: {config.MODEL_PATH} ({_wsize} bytes) | data folder: {config.DATA_DIR}", flush=True)
        print(f"Userbot moderation online. Watching chats: "
              f"{sorted(config.TARGET_CHAT_IDS) or 'ALL (discovery mode)'}", flush=True)
        asyncio.create_task(heartbeat())
        for _cid in config.TARGET_CHAT_IDS:
            asyncio.create_task(fetch_channel_messages(app, _cid))
        await connection_watchdog()


if __name__ == "__main__":
    app.run(main())

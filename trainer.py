"""
Learns moderation decisions from labeled (text, warn) examples.
No hardcoded word lists for context words (akka/aunty/mela/irukingala/
negation etc.) — the model figures out which context words push toward
warn/no-warn around each anchor keyword, purely from the labeled data.
(Explicit abusive/sexual/caste words are instead handled deterministically
by blocklist.py, which runs before this classifier ever sees the text.)

Approach: per-anchor Naive-Bayes-style log-odds over context words found
near that anchor. Each anchor (pm, dm, msg, akka, aunty, fwb...) gets its
own vocabulary, so "irukingala" can mean something different next to
"akka" than next to "aunty" — the data decides, not us.

Evasion handling built into extract_features():
  - digit-glued time patterns ("9pm")
  - spaced time patterns ("9 pm")
  - letter-doubling / repetition collapse ("ammme" -> "me", "aaadddd" ->
    "add" via _COLLAPSED_ANCHORS, for anchors that themselves contain a
    natural double letter)
  - glued compounds ("dmme" -> "dm" + "me")
  - split-letter anchors ("d.m", "d m" -> "dm")
"""

import json
import re
import math
import unicodedata
from collections import defaultdict

import config

ANCHORS = [
    "pm", "dm", "msg", "message", "inbox", "akka", "aunty", "fwb", "ex",
    "text", "txt", "add", "ping", "reach", "private", "personal", "ib",
    "contact", "mes",
]

WINDOW = 4          # words to look at on either side of an anchor
ALPHA = 1.0         # Laplace smoothing
BIAS = "__BIAS__"   # feature representing "anchor present, regardless of context"

# Anchors glued directly onto another short word with no space
# ("dmme" -> dm + me, "pmme" -> pm + me).
GLUED_COMPOUNDS = {
    "dmme": ("dm", "me"),
    "dmmme": ("dm", "me"),
    "pmme": ("pm", "me"),
    "pmmee": ("pm", "me"),
    "msgme": ("msg", "me"),
    "textme": ("text", "me"),
    "addme": ("add", "me"),
}

# Common abbreviations/shorthand that mean the same thing as a full
# anchor word, so they share that anchor's learned vocabulary instead of
# being invisible to the classifier.
ANCHOR_ALIASES = {
    "pv": "private",
    "pvt": "private",
    "prvt": "private",
    "prv": "private",
    # broken spellings of personal ("Can ve tal k persnL")
    "persnl": "personal",
    "persnal": "personal",
    "prsnl": "personal",
    "personl": "personal",
    "persanal": "personal",
    "personel": "personal",
    "personaly": "personal",
    "personally": "personal",
    "prsl": "personal",
    "persl": "personal",
    "prsel": "personal",
    "prsnal": "personal",
    # common misspellings of msg ("Mesgpanu" = msg pannu)
    "mesg": "msg",
    "mesge": "msg",
    "msge": "msg",
    "mesej": "msg",
    "msj": "msg",
}


def collapse_runs(tok):
    """aaa -> a, dddd -> d (collapse any run of a repeated letter to one)."""
    return re.sub(r"(.)\1+", r"\1", tok)


# Pre-collapsed lookup so e.g. "mmmeee" -> collapse_runs -> "me" matches a
# glued compound even though the raw token never equals "me" or "dmme".
_COLLAPSED_GLUED_COMPOUNDS = {}
for _k, _v in GLUED_COMPOUNDS.items():
    _ck = collapse_runs(_k)
    if _ck not in _COLLAPSED_GLUED_COMPOUNDS:
        _COLLAPSED_GLUED_COMPOUNDS[_ck] = _v

# Pre-collapsed lookup for anchors that themselves contain a natural
# double letter (e.g. "add" -> collapse_runs -> "ad"). Without this,
# letter-repetition evasion of such anchors ("aaadddd" -> "ad") could
# never match the anchor via the direct `collapsed in ANCHORS` check,
# because "ad" != "add". First match wins, de-duplicated.
_COLLAPSED_ANCHORS = {}
for _a in ANCHORS:
    _ca = collapse_runs(_a)
    if _ca not in _COLLAPSED_ANCHORS:
        _COLLAPSED_ANCHORS[_ca] = _a


def whole_message_disguised_anchor(text):
    """
    A short message can disguise a bare anchor word (e.g. "add") by
    spreading its letters across pieces a space separates ("A... D",
    "A . D") rather than pieces only inner punctuation separates
    ("A..dd.."), which the ordinary tokenizer already reassembles on its
    own (merge_split_anchors). Catching the space-separated variant too
    closes that gap.

    Scoped tightly to SHORT whole messages only (the whole message, once
    every non-letter character is stripped, must collapse down to one of
    the known anchors) so a real sentence that happens to contain initials
    ("A. D. is my favorite teacher") is never touched — only a message
    that is nothing BUT the disguised word is. The overall length cap
    (20 raw characters) keeps this from ever being tried against a real
    paragraph; within that, the exact-collapse requirement is already
    strict enough that no further letter-count cap is needed.

    Also handles a trailing-emphasis stretch on top of the doubled-letter
    stretch ("Adddddssss" = "Add" + a stretched "sss" for emphasis, like
    "Yesss"): if collapsing the letters as they stand doesn't match,
    try again with a trailing run of a single repeated letter (2+, e.g.
    the "ssss") chopped off first.
    """
    if not text or len(text) > 20:
        return None
    letters = re.sub(r"[^a-zA-Z]", "", text).lower()
    if not letters:
        return None
    got = _COLLAPSED_ANCHORS.get(collapse_runs(letters))
    if got:
        return got
    trimmed = re.sub(r"(.)\1+$", "", letters)  # drop a trailing stretched-letter run
    if trimmed and trimmed != letters:
        return _COLLAPSED_ANCHORS.get(collapse_runs(trimmed))
    return None


def reconstruct_letter_spelled_anchor(text):
    """
    "A d panraiya" (are you doing 'add'?), "A d pannuraiya" — a short
    anchor word spelled out letter-by-letter across SPACE-separated
    pieces ("A", "d"), with no inner punctuation (that case is already
    reassembled by merge_split_anchors), embedded in a longer sentence
    (so whole_message_disguised_anchor's whole-message-only scope can't
    catch it either — this message has a whole extra word, "panraiya").

    Unlike whole_message_disguised_anchor, this isn't scoped by overall
    message length, so it needs its own, different safety condition to
    avoid "A. D. is my favorite teacher" (real initials, no mention of
    doing anything): it only fires when the very next word is a
    "pannu"/"podu"-style do/ask verb stem, i.e. the message is
    unmistakably asking about doing the anchor action, not just
    mentioning two letters.

    Returns reconstructed text with the letters replaced by the full
    anchor word (keeping the rest of the sentence, so the classifier
    still sees any surrounding context), or None if it doesn't apply.
    """
    if not text:
        return None
    toks = tokenize(text)
    _VERB_STEMS = ("pan", "pand", "pand", "podu", "pod", "podr", "vei", "veiy")

    # scoped to just "msg" for now (the confirmed real evasion, "M....g" ->
    # "mg"): a general one-letter-deletion check over every anchor would
    # also fire on short anchors like "pm"/"dm"/"ib"/"mes" where the
    # result is only 1 letter long and far too likely to coincide with
    # ordinary short words/replies. Revisit if another anchor shows the
    # same evasion in real messages.
    _ONE_LETTER_SHORT_ANCHORS = {"msg"}

    def _is_one_letter_short(token, anchor):
        """token == anchor with exactly one interior letter deleted
        ("mg" from "msg"): same length-minus-one, and removing one
        character from anchor at some position reproduces token."""
        if anchor not in _ONE_LETTER_SHORT_ANCHORS:
            return False
        if len(token) != len(anchor) - 1:
            return False
        for p in range(len(anchor)):
            if anchor[:p] + anchor[p + 1:] == token:
                return True
        return False

    i, n = 0, len(toks)
    while i < n:
        for anchor in ANCHORS:
            collapsed_anchor = collapse_runs(anchor)
            matched_len = None
            if collapsed_anchor != anchor:
                L = len(collapsed_anchor)
                if L >= 2 and i + L <= n:
                    candidate = toks[i:i + L]
                    if all(len(t) == 1 for t in candidate) and "".join(candidate) == collapsed_anchor:
                        matched_len = L
            if matched_len is None and i < n and _is_one_letter_short(toks[i], anchor):
                # single token with one interior letter dropped ("mg" for
                # "msg"), not a letter-by-letter spell-out — still needs
                # the same verb-stem safety check right after it.
                matched_len = 1
            if matched_len is None:
                continue
            if i + matched_len >= n:
                continue
            nxt = toks[i + matched_len]
            if nxt.startswith(_VERB_STEMS):
                rebuilt = toks[:i] + [anchor] + toks[i + matched_len:]
                return " ".join(rebuilt)
        i += 1
    return None


_ZERO_WIDTH_RE = re.compile(
    "[​-‏‪-‮﻿⁠-⁤­]"
)
_COMBINING_RE = re.compile(r"[̀-ͯ]")


# --- Tamil script -> Tanglish -------------------------------------------
# ~1% of the group writes in Tamil script ("என்னோட ஐடி மெசேஜ் பண்ணுங்க").
# Converting it to the way people type Tanglish lets every rule and the
# model read it: மெசேஜ் பண்ணுங்க -> mesej pannunga -> msg pannunga.
# English loanwords people write in Tamil letters are mapped whole first.
_TA_WORDS = {
    "டிஎம்": "dm", "டி.எம்": "dm", "டி எம்": "dm", "பிஎம்": "pm", "பி.எம்": "pm", "பி எம்": "pm",
    "இன்பாக்ஸ்": "inbox", "ஐபி": "ib", "பிரைவேட்": "private", "ப்ரைவேட்": "private",
    "பர்சனல்": "personal", "பெர்சனல்": "personal", "வாட்ஸ்அப்": "whatsapp", "வாட்ஸப்": "whatsapp",
    "வாட்சப்": "whatsapp", "டெக்ஸ்ட்": "text", "மெசேஜ்": "msg", "மெஸேஜ்": "msg", "மெசெஜ்": "msg",
    "மெஸெஜ்": "msg", "மெசேஜ": "msg", "மெசேஜா": "msg", "ஆட்": "add", "சாட்": "chat", "கால்": "call",
}
_TA_VOWELS = {"அ": "a", "ஆ": "aa", "இ": "i", "ஈ": "ee", "உ": "u", "ஊ": "oo", "எ": "e", "ஏ": "e",
              "ஐ": "ai", "ஒ": "o", "ஓ": "o", "ஔ": "au"}
_TA_CONS = {"க": "k", "ங": "ng", "ச": "s", "ஞ": "nj", "ட": "d", "ண": "n", "த": "th", "ந": "n",
            "ப": "p", "ம": "m", "ய": "y", "ர": "r", "ல": "l", "வ": "v", "ழ": "zh", "ள": "l",
            "ற": "r", "ன": "n", "ஜ": "j", "ஷ": "sh", "ஸ": "s", "ஹ": "h", "க்ஷ": "ksh"}
_TA_SIGNS = {"ா": "aa", "ி": "i", "ீ": "ee", "ு": "u", "ூ": "oo", "ெ": "e", "ே": "e", "ை": "ai",
             "ொ": "o", "ோ": "o", "ௌ": "au"}
_TA_VIRAMA = "்"
_TA_RE = re.compile(r"[\u0B80-\u0BFF]")


def tamil_to_tanglish(text):
    if not text or not _TA_RE.search(text):
        return text
    for ta, en in sorted(_TA_WORDS.items(), key=lambda x: -len(x[0])):
        text = re.sub(rf"(?<![\u0B80-\u0BFF]){re.escape(ta)}(?![\u0B80-\u0BFF])", en, text)
    out, i, n = [], 0, len(text)
    while i < n:
        ch = text[i]
        if ch in _TA_CONS:
            base = _TA_CONS[ch]
            prev = out[-1] if out else ""
            nxt = text[i + 1] if i + 1 < n else ""
            # spoken forms: ங்க -> "nga" (pannunga, vaanga); a single க between
            # vowels -> "g" (pogalam); doubled க்க stays "kk" (akka, vanakkam)
            if ch == "க" and prev.endswith("ng"):
                base = ""
            elif ch == "க" and nxt != _TA_VIRAMA and prev[-1:] in ("a", "e", "i", "o", "u") and prev:
                base = "g"
            if nxt == _TA_VIRAMA:
                out.append(base)
                i += 2
                continue
            if nxt in _TA_SIGNS:
                out.append(base + _TA_SIGNS[nxt])
                i += 2
                continue
            out.append(base + "a")
            i += 1
            continue
        if ch in _TA_VOWELS:
            out.append(_TA_VOWELS[ch])
        elif ch in _TA_SIGNS or ch == _TA_VIRAMA:
            pass
        else:
            out.append(ch)
        i += 1
    return "".join(out)


try:
    from unicode_fold import fold as _fold_lookalikes   # table built from Unicode data
except Exception:                                       # file missing: still runs
    _fold_lookalikes = lambda t: t
_SMALL_CAPS = str.maketrans("ᴀʙᴄᴅᴇꜰɢʜɪᴊᴋʟᴍɴᴏᴘǫʀꜱᴛᴜᴠᴡʏᴢ", "abcdefghijklmnopqrstuvwyz")


def normalize_unicode(text):
    """
    Folds "fancy font" unicode (fullwidth, mathematical bold/italic,
    circled/squared letters, etc.) and regional-indicator "flag" letters
    back down to plain ASCII, and strips zero-width/combining characters
    used to break a word up for evasion. Keeps the same behavior for
    plain ASCII text — this only changes anything when stylized/unicode
    characters are present.
    """
    if not text:
        return text
    out = []
    for ch in text:
        cp = ord(ch)
        if 0x1F1E6 <= cp <= 0x1F1FF:
            out.append(chr(ord("a") + (cp - 0x1F1E6)))
        else:
            out.append(ch)
    text = "".join(out)
    text = unicodedata.normalize("NFKC", text)
    text = text.translate(_SMALL_CAPS)
    text = _fold_lookalikes(text)            # every look-alike letter: "Ꭰм ме" -> "dm me"
    text = _ZERO_WIDTH_RE.sub("", text)
    text = _COMBINING_RE.sub("", text)
    return text


_WS_SPLIT_RE = re.compile(r"\s+")
_NON_ALNUM_RE = re.compile(r"[^a-z0-9']")
_PUNCT_SPLIT_RE = re.compile(r"[^a-z0-9']+")


def tokenize(text):
    # keep digits glued to letters ("9pm" stays "9pm", not stripped to "pm")
    # so the model can actually learn "digit+pm/am = time" from data.
    #
    # Split on WHITESPACE first, then strip punctuation out of each
    # whitespace-delimited chunk, rather than letting punctuation itself
    # act as a token separator. This closes an evasion gap: a plain
    # regex-findall over the whole string treats "..a...ddd" (dots used
    # to break up "add" without any actual spaces) as two unrelated
    # tokens ("a", "ddd"), which no downstream collapse/merge step can
    # reassemble (merge_split_anchors only reassembles runs of true
    # SINGLE-character tokens). Cleaning punctuation out of each
    # whitespace chunk instead turns "..a...ddd" into one token "addd",
    # which collapse_runs/._COLLAPSED_ANCHORS already handles correctly.
    # This is a strict superset of the old behavior for ordinary text:
    # when punctuation only ever appears BETWEEN whitespace-separated
    # words (the normal case), the result is identical either way.
    #
    # Punctuation INSIDE a chunk: if it splits off single letters ("d.m",
    # "..a...ddd", "7:30") it's evasion or a number, so the pieces are
    # JOINED; if every piece is a real word ("dm,pannunga",
    # "electrician,dm", "girls.dm.me") it separates words, so the pieces
    # are KEPT SEPARATE.
    text = normalize_unicode(tamil_to_tanglish(text))
    text = text.lower()
    # "Come on d@", "d@ me", "p@ la vaa": @ hiding the m of dm/pm. Nobody types
    # "da" (dude) as "d@", so a d@/p@ standing as its own word is a disguise.
    # "D @ pannunga" (with a space) only counts when a request word follows,
    # and "d@rling", "id@gmail" are untouched.
    text = _AT_DM_WORD_RE.sub(lambda m: m.group(1) + "m", text)
    text = _AT_DM_RE.sub(lambda m: m.group(1) + "m", text)
    tokens = []
    for chunk in _WS_SPLIT_RE.split(text.strip()):
        pieces = [p for p in _PUNCT_SPLIT_RE.split(chunk) if p]
        if not pieces:
            continue
        if len(pieces) == 1 or any(len(p) == 1 for p in pieces):
            # a single-letter piece means the word was deliberately broken
            # apart by punctuation ("A'd\"d" -> a / d / d); strip any
            # apostrophe left in the pieces too when reassembling it, so
            # the evasion doesn't survive inside the rejoined token.
            tokens.append("".join(pieces).replace("'", ""))
        else:
            tokens.extend(pieces)
    return read_like_human(tokens)


_AT_DM_WORD_RE = re.compile(r"(?<![a-z0-9@._])([dp])@(?![a-z0-9@_.])")
_AT_DM_RE = re.compile(
    r"(?<![a-z0-9])([dp])\s?@(?=\s+(?:me+|mi|pan+\w*|pand\w*|anup\w*|pl[sz]|please|la+|le|ku|pes\w*|send|sei\w*|podu|pod\w*|kudu\w*|now|fast)(?![a-z]))")

# --- Reading like a person ---------------------------------------------
# People recognise a word by its SHAPE: "persnL", "prsnl", "porsnel" are all
# "personal" even with vowels dropped or swapped. The shape here is the
# consonant skeleton: first letter kept, repeated letters collapsed, other
# vowels dropped, sound-alike letters merged (w=v, z=s, ph=f, ck=k).
# Only for words whose skeleton is long enough to be unambiguous. Checked
# against every word in the group's history before being switched on: short
# ones collide with real words (thaniya ~ "than/then", chat ~ "cheat",
# separate ~ "support"), so those stay on exact spelling lists, and
# "massage" is protected from being read as "message".
def _skeleton(w):
    w = re.sub(r"(.)\1+", r"\1", w.lower())
    w = w.replace("ph", "f").replace("ck", "k").replace("w", "v").replace("z", "s")
    return (w[0] + re.sub(r"[aeiouy]", "", w[1:])) if w else w


_READ_KEYS = {"personal": "personal", "private": "private", "pesalam": "pesalam",
              "inbox": "inbox", "whatsapp": "whatsapp", "secret": "secret",
              "outside": "outside", "message": "msg"}
_READ_SKELETONS = {_skeleton(k): v for k, v in _READ_KEYS.items()}
_READ_PROTECT = {"massage", "massages", "masage", "massaging", "massager"}


def _read_word(tok):
    if not tok.isalpha() or len(tok) < 3 or tok in _READ_PROTECT:
        return None
    c = re.sub(r"(.)\1+", r"\1", tok)
    if c in _READ_PROTECT or tok in ANCHORS or c in ANCHORS or tok in ANCHOR_ALIASES \
            or c in ANCHOR_ALIASES or c in _COLLAPSED_ANCHORS:
        return None
    target = _READ_SKELETONS.get(_skeleton(tok))
    if target == "pesalam" and c.endswith("ma"):
        target = "pesalama"
    return target


# real 1-2 letter words that are never half of a broken word ("can i msg u",
# "message a vandam", "dm me", "en number")
_SHORT_WORDS = {"u", "i", "a", "me", "na", "la", "da", "ah", "aa", "to", "in", "is", "it", "ok",
                "en", "un", "nu", "va", "po", "di", "pa", "ma", "so", "no", "ya", "ur", "my",
                "we", "he", "am", "at", "on", "or", "an", "as", "be", "do", "go", "hi", "oh",
                "um", "uh", "ku", "le", "ka", "ga", "ra", "ta", "ni", "ne", "ve", "k", "kk",
                "of", "if", "up", "us", "by", "mm", "hm", "ha"}


_PADDED_DM = {"dim", "dem", "diem", "dym", "dhm", "dhem", "dhim"}
_PADDED_PM = {"pim", "pem", "piem", "pym"}
# "dim pannara" = (why) are you DMing, "dim pandran" = he's DMing: describing
_DESCRIBING = {"pannara", "panara", "pandra", "pandran", "panran", "panranga", "pandranga",
               "pannan", "pannina", "panna", "pannuna", "pannitan", "pannitaan"}
_PADDED_NEXT = ("pan", "pana", "me", "mi", "va", "vang", "la", "le", "ku", "pes", "chat", "pls",
                "plz", "sei", "anup", "pod")
_LIGHT_WORDS = {"light", "lite", "lights", "brightness", "screen", "display", "torch", "lamp",
                "bulb", "volume", "sound", "fan", "phone", "mobile", "kannu", "vilaku", "vilakku"}
_SEITHI = {"seithi", "seidhi", "seythi", "seydhi", "saithi", "seiti", "seyti", "seithy"}
_SEND_STEMS = ("anup", "anop", "sol", "pan", "podu", "potu", "pod", "kudu", "send")


_SHORT_THANIYA = {"tnya", "thnya", "tniya", "thnia", "tnia", "thnyaa", "tnyaa", "thanya", "tanya", "taniya",
                  "thaniyaa", "thania"}


def read_like_human(tokens):
    """'persnL' -> personal, 'pers nl' -> personal, 'mesej' -> msg, 'peslama' -> pesalama."""
    out, i = [], 0
    while i < len(tokens):
        tok = tokens[i]
        # a word broken into two with a 1-2 letter piece: "pers nl", "mes g"
        nxt = tokens[i + 1] if i + 1 < len(tokens) else ""
        short = tok if len(tok) <= 2 else nxt if len(nxt) <= 2 else None
        if (nxt and short and short not in _SHORT_WORDS and tok not in ANCHORS
                and nxt not in ANCHORS):
            joined = tok + tokens[i + 1]
            jc = re.sub(r"(.)\1+", r"\1", joined)
            hit = (_read_word(joined) or ANCHOR_ALIASES.get(joined) or ANCHOR_ALIASES.get(jc)
                   or (joined if joined in ANCHORS and len(joined) >= 4 else None))
            if hit and hit != "inbox":       # "in box" is usually a box
                out.append(hit)
                i += 2
                continue
        out.append(_read_word(tok) or tok)
        i += 1
    # "seithi" (செய்தி) is the pure Tamil word for message, but also "news":
    # "Enna seithi?" = what's new. It reads as msg only when someone is asked
    # to send / tell / do it: "செய்தி sollunga", "seithi anuppunga".
    # vowel-padded DM/PM: "Dim pannu", "dem me", "pim pannunga" (but "light
    # dim pannu" = dim the light)
    for k in range(len(out) - 1):
        c = re.sub(r"(.)\1+", r"\1", out[k])
        if c in _PADDED_DM or c in _PADDED_PM:
            nxt_c = re.sub(r"(.)\1+", r"\1", out[k + 1])
            prev_c = re.sub(r"(.)\1+", r"\1", out[k - 1]) if k > 0 else ""
            light = {re.sub(r"(.)\1+", r"\1", w) for w in _LIGHT_WORDS}
            describing = nxt_c in {re.sub(r"(.)\1+", r"\1", w) for w in _DESCRIBING}
            if nxt_c.startswith(_PADDED_NEXT) and prev_c not in light and not describing:
                out[k] = "dm" if c in _PADDED_DM else "pm"
    for k in range(len(out) - 1):
        if re.sub(r"(.)\1+", r"\1", out[k]) in _SEITHI and \
                re.sub(r"(.)\1+", r"\1", out[k + 1]).startswith(_SEND_STEMS):
            out[k] = "msg"
    # "Addedpannu malar", "Added pannu": "added" + a do-it verb is "add
    # pannu" (add me), not something that already happened
    fixed = []
    for k, w in enumerate(out):
        m = re.fullmatch(r"ad+e+d+(pan+\w*|pn+\w*)", w)
        if m:
            fixed += ["add", m.group(1)]
        elif re.fullmatch(r"ad+e+d+", w) and k + 1 < len(out) and re.match(
                r"pan+(u|unga|uga|ungal|ungalen|unge|uka)$|pn+u$", out[k + 1]):
            fixed.append("add")
        else:
            fixed.append(w)
    out = fixed
    # "tnya paslm ma" = thaniya pesalama: vowel-dropped "thaniya" right before
    # a talk/come word ("Tanya" alone is a name, so only in that shape)
    for k in range(len(out) - 1):
        if re.sub(r"(.)\1+", r"\1", out[k]) in _SHORT_THANIYA and re.sub(
                r"(.)\1+", r"\1", out[k + 1]).startswith(("pes", "pas", "pa", "vaa", "va", "chat", "msg",
                                                            "dm", "pm", "pe", "vang", "kup", "koop")):
            out[k] = "thaniya"
    # "prsl ct", "pvt cht" = personal/private chat. "ct" alone stays as is
    # (CT scan, city), it is read as chat only right after one of those.
    for k in range(1, len(out)):
        if out[k] in ("ct", "cht", "chet", "chtt") and \
                ANCHOR_ALIASES.get(out[k - 1], out[k - 1]) in ("personal", "private"):
            out[k] = "chat"
    return out


_SPLIT_JOINS = {("pannu", "vinga"): "pannuvinga", ("panu", "vinga"): "pannuvinga", ("tal", "k"): "talk", ("ta", "lk"): "talk", ("de", "em"): "dm",
                ("di", "em"): "dm", ("pe", "em"): "pm"}
# "DM" said out loud and glued on: "vaaangadddeemmm" -> vanga + dem -> dm
_SPOKEN_ANCHORS = {"dem": "dm", "diem": "dm", "dyem": "dm"}


def merge_split_anchors(tokens):
    """
    Catches anchors typed with punctuation/spaces between each letter
    ("d.m", "d m", "f.w.b") which the regex tokenizer otherwise splits
    into single-character tokens that never match an anchor.
    Returns (merged_tokens, flags) where flags[i] is True if that
    position was reconstructed from split letters.
    """
    result, flags = [], []
    i, n = 0, len(tokens)
    while i < n:
        merged = False
        # "tal k" -> talk, "dee emm" -> dm, "pee emm" -> pm (spelled out)
        if i + 1 < n:
            pair = (collapse_runs(tokens[i]), collapse_runs(tokens[i + 1]))
            joined = _SPLIT_JOINS.get(pair)
            if joined:
                result.append(joined)
                flags.append(True)
                i += 2
                continue
        for anchor in ANCHORS:
            L = len(anchor)
            if L < 2 or i + L > n:
                continue
            candidate = tokens[i:i + L]
            if all(len(t) == 1 for t in candidate) and "".join(candidate) == anchor:
                result.append(anchor)
                flags.append(True)
                i += L
                merged = True
                break
        if not merged:
            result.append(tokens[i])
            flags.append(False)
            i += 1
    return result, flags


# "9pm", "730pm" (from "7:30pm"), "215pm" (from "2.15pm")
_TIME_GLUED_RE = re.compile(r"^\d{1,4}(am|pm)$")
_TIME_NUM_RE = re.compile(r"^\d{1,4}$")

# --- Word-sense rules ---------------------------------------------------
# Some anchors have a common NON-chat meaning. When the message shows that
# meaning, the anchor is skipped entirely (it emits no features at all),
# so the classifier never sees it as a DM word. Other anchors in the same
# message are still checked: "pvt company la work, dm pannunga" still
# scores on "dm".
#
# pvt/private: private company / school / bus / job ("pvt or govt").
# personal:    personal reason / loan / work.
# pm:          prime minister ("pm modi").
# Times ("9pm", "7:30 pm", "2.15 pm", "4 pm") are handled in
# extract_features: a pm/am that follows a number is a time, not a DM ask.
_SENSE_RULES = {
    "private": {
        "company", "companies", "ltd", "limited", "govt", "government", "gov",
        "job", "jobs", "school", "schools", "college", "bus", "hospital",
        "bank", "sector", "office", "firm", "concern", "salary", "tuition",
        "coaching", "clinic", "university", "institute", "vehicle", "car",
        "property", "mnc", "startup", "factory",
    },
    "personal": {
        "reason", "reasons", "loan", "work", "leave", "problem", "problems",
        "issue", "issues", "emergency", "matter", "use", "account",
    },
    "pm": {"modi", "minister", "prime", "govt", "government", "election"},
    # add: adding a THING, not a person to chat with — "ticket ah add
    # panitingala", "en name ah list la add pannunga", "team la add pannu",
    # "items la add pannikonga". Deliberately NOT here: number, contact,
    # whatsapp, insta, group, id — "add my number" IS a DM ask.
    "add": {
        "ticket", "tickets", "list", "name", "names", "team", "teams", "cart",
        "item", "items", "song", "songs", "playlist", "seat", "seats",
        "booking", "score", "runs", "points", "match", "amount", "money",
        "balance", "bill", "expense", "expenses", "salt", "sugar", "milk",
        "grocery", "groceries", "vegetables", "photo", "photos", "album",
        "sticker", "stickers", "emoji", "emojis", "movie", "show",
    },
}


# "me" in English/Tanglish; compared after letter-run collapse ("meee"->"me")
_SELF_WORDS = {"me", "ena", "enai", "enaya", "enaiyum", "enayum", "yenai", "yena"}

# "come / let's talk / do it" words. Right next to pvt/private/personal/pm
# they make it a DM ask ("pvt vaa", "private pesalam", "pm vaanga") even if
# the message, or someone's message just before it, mentions a company.
# Compared after letter-run collapse, so "vaaa"->"va", "pesalaam"->"pesalam".
_REQUEST_WORDS = {
    "va", "vanga", "vange", "vaga", "varia", "variya", "varingala", "varuvingala",
    "pesalam", "pesalama", "pesulam", "pesulama", "pesu", "pesunga",
    "chat", "come", "cm", "pannu", "panu", "pannunga", "panunga", "pannuga",
    "panuga", "pannuge", "pannunge", "msg", "dm", "pm", "ib", "text",
}

# which neighbours cancel each anchor's sense rule
_SENSE_GUARDS = {
    "private": _SELF_WORDS | _REQUEST_WORDS,
    "personal": _SELF_WORDS | _REQUEST_WORDS,
    "pm": _SELF_WORDS | _REQUEST_WORDS,
    # "ticket add pannunga" is a normal request, so only "me" guards add
    "add": _SELF_WORDS,
}


# --- Tanglish helper file (tanglish.json, next to this file) -------------
# Plain word lists the group admin can edit without touching code:
#   spellings   - many spellings -> one word ("panugaa" -> "pannunga")
#   tags        - meaning signals (REQUEST / PAST / NEG / TARGET / ASK_AROUND)
#   sense_rules, self_words, request_words - override the built-in lists
#                 above. If the file is missing or broken, the built-in
#                 lists are used and spellings/tags are simply off.
# All matching is done after collapse_runs, so stretched letters
# ("vaaangaaa") match their listed spelling automatically.
_CANON = {}       # collapsed spelling -> canonical word
_TAG_OF = {}      # collapsed word -> tag name
_CANT_WORDS = set()     # "can't / didn't see" words (canonical)
_NEG_BEFORE = set()     # "don't", "no", "never" right before a DM word
_NEG_AFTER = set()      # "pannathinga", "vendam" right after a DM word
_REPORTED_AFTER = set() # "pannuchu", "panraanga": someone else did it
_GROUP_WORDS = set()    # "in the group / here / in vc" (collapsed)
_TOPIC_WORDS = set()    # words that make a conversation about messaging
_PRIVATE_WORDS = set()  # any of these cancels the group-location rule
# anchors that mean "send a message" in general, so a group location next
# to them makes them innocent; dm/pm/ib/inbox/private are private by nature
_GROUP_RULE_ANCHORS = {"msg", "message", "text", "txt", "mes"}
_DETERMINERS = {collapse_runs(w) for w in ("antha", "andha", "indha", "intha", "inda", "anda",
                                             "ithuvum", "athuvum", "ithaiyum", "athaiyum",
                                             "that", "this", "those", "these", "ithu", "athu")}
_LOC_FILLERS = {"la", "le", "lu", "ku", "il", "ile", "in", "ah", "a", "e", "ey", "ye", "le"}
_REQUEST_VERBS = set()  # "do it / come" verbs that keep a DM ask a DM ask
TANGLISH_LOADED = False


def _load_tanglish():
    global _SENSE_RULES, _SELF_WORDS, _REQUEST_WORDS, _SENSE_GUARDS, TANGLISH_LOADED
    import os
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tanglish.json")
    try:
        with open(path, encoding="utf-8") as f:
            lex = json.load(f)
    except (OSError, ValueError) as e:
        print(f"[WARN] tanglish.json not loaded ({type(e).__name__}: {e}); using built-in lists")
        return
    for canon, spellings in lex.get("spellings", {}).items():
        for s in spellings + [canon]:
            _CANON[collapse_runs(s.lower())] = canon.lower()
    for tag, words in lex.get("tags", {}).items():
        for w in words:
            c = collapse_runs(w.lower())
            _TAG_OF.setdefault(_CANON.get(c, c), tag)
            _TAG_OF.setdefault(c, tag)
    if "sense_rules" in lex:
        _SENSE_RULES = {k: {w.lower() for w in v} for k, v in lex["sense_rules"].items()}
    if "self_words" in lex:
        _SELF_WORDS = {collapse_runs(w.lower()) for w in lex["self_words"]}
    if "request_words" in lex:
        _REQUEST_WORDS = {collapse_runs(w.lower()) for w in lex["request_words"]}
    for w in lex.get("cant_words", []):
        c = collapse_runs(w.lower())
        _CANT_WORDS.add(_CANON.get(c, c))
    for w in lex.get("request_verbs", []):
        c = collapse_runs(w.lower())
        _REQUEST_VERBS.add(_CANON.get(c, c))
    for w in lex.get("neg_before", []):
        _NEG_BEFORE.add(collapse_runs(w.lower()))
    for w in lex.get("neg_after", []):
        c = collapse_runs(w.lower())
        _NEG_AFTER.add(_CANON.get(c, c))
    for w in lex.get("reported_after", []):
        c = collapse_runs(w.lower())
        _REPORTED_AFTER.add(_CANON.get(c, c))
    for w in lex.get("topic_words", []):
        _TOPIC_WORDS.add(collapse_runs(w.lower()))
    for w in lex.get("group_words", []):
        _GROUP_WORDS.add(collapse_runs(w.lower()))
    for w in lex.get("private_words", []):
        _PRIVATE_WORDS.add(collapse_runs(w.lower()))
    _SENSE_GUARDS = {
        "private": _SELF_WORDS | _REQUEST_WORDS,
        "personal": _SELF_WORDS | _REQUEST_WORDS,
        "pm": _SELF_WORDS | _REQUEST_WORDS,
        "add": _SELF_WORDS,
    }
    TANGLISH_LOADED = True


_load_tanglish()


def canonical(tok):
    """'panugaa' -> 'pannunga' via tanglish.json; anchors are never changed."""
    if tok in ANCHORS or tok in ANCHOR_ALIASES or tok in GLUED_COMPOUNDS:
        return tok
    return _CANON.get(collapse_runs(tok), tok)


def tag_of(tok):
    """Meaning tag for a (canonical) token, or None."""
    return _TAG_OF.get(tok) or _TAG_OF.get(collapse_runs(tok))


def is_direct_ask(text):
    """
    True if the message itself directly asks for a private chat: a
    pvt/private/personal/pm anchor right next to a come/talk/me word
    ("Pvt vaa", "pm vaanga", "private pesalam", "pvt enna"). bot.py uses
    this to refuse context rescues for such messages, so posting "Pvt vaa"
    right after someone mentions their pvt company can't slip through.
    ("add" is not included: "Add me" replying to a game invite is a
    legitimate rescue case.)
    """
    tokens, _ = split_glued(*merge_split_anchors(tokenize(text)))
    for i, tok in enumerate(tokens):
        base = ANCHOR_ALIASES.get(tok) or ANCHOR_ALIASES.get(collapse_runs(tok), tok)
        if base not in ("private", "personal", "pm"):
            continue
        guards = _SENSE_GUARDS[base]
        for j in (i - 1, i + 1):
            if 0 <= j < len(tokens) and collapse_runs(tokens[j]) in guards:
                return True
    return False


# "to me" words: "text pannu enaku" asks to be texted personally
_TO_ME = {collapse_runs(w) for w in ("enaku", "enakku", "enku", "ennaku", "yenaku",
                                     "yenakku", "enakum", "enakkum", "naaku", "ennai")}


def parent_explains(parent_text, text):
    """
    Conversation rule for REPLIES: True if the message being replied to
    gives the reply's anchor its ordinary meaning.
      "Game vaanga"        <- "Add me"        (add to the game)
      "list la add pannu"  <- "add pannitan"  (added to the list)
      "pvt or govt?"       <- "pvt la"        (private company)
    The parent's sense words count even if the reply says "me" — the
    reply is answering an invite. Direct asks ("Pvt vaa") never qualify.
    """
    if not parent_text or is_direct_ask(text):
        return False
    parent_tokens = set(tokenize(parent_text))
    reply_tokens = split_glued(*merge_split_anchors(tokenize(text)))[0]
    # parent is about the group / group VC ("grp vc va", "group la vaa"),
    # reply is about texting/messaging ("illa da veetila aal irukanga text
    # panure"): answering a group plan. Not when the reply is aimed at "me"
    # ("text me") or uses any private word ("pvt la text pannu").
    parent_group = any(collapse_runs(t) in _GROUP_WORDS
                       or any(collapse_runs(t).startswith(g) and len(g) >= 3 for g in _GROUP_WORDS)
                       for t in parent_tokens)
    if parent_group and _GROUP_WORDS:
        has_private = any(collapse_runs(t) in _PRIVATE_WORDS
                          or ANCHOR_ALIASES.get(collapse_runs(t)) == "private"
                          or collapse_runs(t) in _TO_ME
                          for t in reply_tokens)
        for i, tok in enumerate(reply_tokens):
            if _anchor_base(tok) in _GROUP_RULE_ANCHORS:
                aimed = any(collapse_runs(reply_tokens[j]) in _SELF_WORDS
                            for j in (i - 1, i + 1) if 0 <= j < len(reply_tokens))
                if not aimed and not has_private:
                    return True
    for tok in reply_tokens:
        base = ANCHOR_ALIASES.get(tok) or ANCHOR_ALIASES.get(collapse_runs(tok), tok)
        if base not in ANCHORS:
            c = collapse_runs(tok)
            base = c if c in ANCHORS else _COLLAPSED_ANCHORS.get(c)
        if base is None and tok in GLUED_COMPOUNDS:
            base = GLUED_COMPOUNDS[tok][0]
        sense = _SENSE_RULES.get(base)
        if sense and base == "add":
            # "group" in the PARENT is too generic ("Anyone studying for group
            # exams" <- "Addd panuga"); adding-to-a-group counts only when the
            # reply itself says it
            sense = sense - {"group", "grp", "groups", "gc", "channel"}
        if sense and _has_sense(parent_tokens, sense):
            return True
    return False


def _anchor_base(tok):
    """The anchor a single token stands for, or None (no time handling)."""
    if tok in ANCHORS:
        return tok
    c = collapse_runs(tok)
    if tok in ANCHOR_ALIASES or c in ANCHOR_ALIASES:
        return ANCHOR_ALIASES.get(tok) or ANCHOR_ALIASES[c]
    if c in ANCHORS:
        return c
    if c in _COLLAPSED_ANCHORS:
        return _COLLAPSED_ANCHORS[c]
    if tok in GLUED_COMPOUNDS:
        return None  # "msgme", "dmme": aimed at me, never a complaint
    return None


def is_cant_complaint(text):
    """
    "msg panna mudiyala", "en txt pakkala", "un msg padika mudila": a DM
    word next to a can't/didn't word (tanglish.json cant_words), with no
    request verb in the message and not aimed at "me". Whether such a
    message is innocent depends on the conversation around it (see
    context_is_about_messages), so this only says "it's that kind".
    """
    if not _CANT_WORDS:
        return False
    tokens = [canonical(t) for t in split_glued(*merge_split_anchors(tokenize(text)))[0]]

    def cant(t):
        # also glued: "pakamudiyala" = paka + mudiyala (couldn't see)
        c = collapse_runs(t)
        return c in _CANT_WORDS or t in _CANT_WORDS or c.endswith(("mudiyala", "mudila", "mudiala"))

    for i, tok in enumerate(tokens):
        if _anchor_base(tok) is None:
            continue
        lo, hi = max(0, i - WINDOW), min(len(tokens), i + WINDOW + 1)
        # a request right next to the DM word keeps it an ask ("msg pannunga,
        # mudiyala na sollu"); "Zyra solluga ... msg pakamudiyala" does not
        if any(collapse_runs(tokens[j]) in _REQUEST_VERBS or tokens[j] in _REQUEST_VERBS
               for j in range(max(0, i - 2), min(len(tokens), i + 3)) if j != i):
            continue
        if any(collapse_runs(tokens[j]) in _SELF_WORDS
               for j in (i - 1, i + 1) if 0 <= j < len(tokens)):
            return False
        if any(cant(tokens[j]) for j in range(lo, hi) if j != i):
            return True
    return False


_POSSESSIVE = {"un", "unga", "ungal", "ungaloda", "unoda", "unnoda", "your", "ur", "yours",
               "avan", "avanoda", "ava", "avaloda", "avanga", "avangaloda", "his", "her",
               "their", "ivan", "iva", "ivanga"}


def mentions_someones_message(text):
    """'un msg padika mudila', 'unga text varala': about someone's own
    message, so it belongs to the conversation even without topic words."""
    tokens = [canonical(t) for t in split_glued(*merge_split_anchors(tokenize(text)))[0]]
    poss = {collapse_runs(w) for w in _POSSESSIVE}
    for i, tok in enumerate(tokens):
        if _anchor_base(tok) and i > 0 and collapse_runs(tokens[i - 1]) in poss:
            return True
        # "nega pota msg" / "nee anupuna msg" = the message you posted/sent
        if _anchor_base(tok) and i > 1 and collapse_runs(tokens[i - 1]) in _POSTED_WORDS and \
                collapse_runs(tokens[i - 2]) in {collapse_runs(w) for w in _SUBJECT_WORDS}:
            return True
    return False


_POSTED_WORDS = {collapse_runs(w) for w in ("pota", "potta", "potra", "anupuna", "anupna",
                                             "anupiya", "sent", "posted")}


# spoken Tamil: "nee msg panna" = "you messaged", "avan dm panna" = "he
# DMed" (like "nee vandha" = "you came"). A person word before the DM word +
# "panna" after it is something that HAPPENED, not a request. Not when a
# modal follows ("nee msg panna mudiyuma" = can you msg = still an ask).
_SUBJECT_WORDS = {"nee", "ni", "nii", "neenga", "nenga", "nega", "ninga", "avan", "ava", "aval",
                  "avanga", "avaru", "ivan", "iva", "ivanga", "naan", "nan", "naa", "naanga",
                  "nanga", "na"}
_PAST_PANNA = {"panna", "pana", "pannuna", "panuna", "pannina", "panina"}


# spellings checked against DravidianCodeMix (44k real Tanglish comments);
# "mudiyatha?" (= can't you?) is deliberately NOT here: it can be an ask
_REFUSE_RAW = {collapse_runs(w) for w in ("mudiyathu", "mudiyadhu", "mudiyaathu", "mudiyaadhu",
                                           "mudiyadu", "mudiathu", "mudiadhu", "mudiyatu",
                                           "mudiyaadu", "mutiyathu", "mudiythu", "mudyathu",
                                           "mudiyath")}


_DESCRIBE_AFTER = {collapse_runs(w) for w in (
    # NOT "pannuvinga" ("Pm pannuvinga?" = will you pm?) or "panni" ("Wa
    # msg panni"): those are asks too often
    "varuthu", "varudhu", "varudu", "varum", "vanthuchu", "vandhuchu", "vanthurukku",
    "varanga", "varaanga", "varuvanga", "panniruthan", "pannirundhan", "panniruthaan",
    "pannirukaan", "panra", "pandra", "panrathu", "pandrathu", "panradhu", "pandradhu",
    "panrathe", "panala", "pannala", "pannale", "panale", "panlai", "list", "pakura", "paakura")}

def _is_past_with_subject(text):
    raw = [collapse_runs(t) for t in tokenize(text)]
    # "Dm me ..." / "msg me" anywhere: an explicit ask, whatever else it says.
    # ("Ne enukku message panna" = "you messaged me" is still something that
    # happened, so "enakku" alone does not make it an ask.)
    for j, t in enumerate(raw[:-1]):
        if _anchor_base(t) and (raw[j + 1] in _SELF_WORDS or raw[j + 1] == "me"):
            return False
    for i, tok in enumerate(raw):
        if tok not in {collapse_runs(w) for w in _PAST_PANNA}:
            continue
        nxt = raw[i + 1] if i + 1 < len(raw) else ""
        if nxt.startswith(("mudi", "mudy", "ven", "vend", "pori", "porin", "lam", "num")):
            continue
        before = raw[max(0, i - 4):i]
        if any(_anchor_base(b) for b in before) and any(
                b in {collapse_runs(w) for w in _SUBJECT_WORDS} for b in before):
            return True
    return False


def is_refusal(text):
    """
    (Also covers REPORTS of what someone else did: "antha ponnu enaku dm
    pannuchu", "private msg panraanga" via tanglish.json reported_after.)
    "Don't pm me", "No dm please", "yaarum dm pannathinga", "pm vendam",
    "DM PM not allowed", "Dm invite pana kudadhu", "text panatha": a DM
    word right after a neg_before word, or followed within 3 words by a
    neg_after word (tanglish.json), with no request verb in the message.
    Used by bot.py as a decision rule; it does NOT change training
    features, so the model keeps learning from refusal examples.
    """
    if _is_past_with_subject(text):
        return True
    # sending someone elsewhere is a no: "Ganesh un message verayaru kitta
    # pannu", "2 days na msg pannala nee yaravathu try pannu"
    _lw = [collapse_runs(t) for t in tokenize(text)]
    if any(_anchor_base(t) for t in _lw) and (
            any(w in ("verayaru", "verayarum", "verayaravathu", "verayarukitta") for w in _lw)
            or any(a == "vera" and b.startswith(("yar", "aal", "ponu", "pasan")) for a, b in zip(_lw, _lw[1:]))
            or any(a.startswith(("yaravathu", "yaaravathu", "yarachum", "yaarachum")) and b.startswith("try")
                   for a, b in zip(_lw, _lw[1:]))):
        return True
    # Describing what happens, not asking: "Ponnu nu nenachi d(m) varuthu"
    # (DMs come thinking I'm a girl), "girls ku than msg pannuvinga" (you'd
    # only message girls), "oru ponu kooda enaku msg panala" (no girl
    # messaged me). A describing verb right after the DM word, and no
    # request word anywhere in the message.
    _rd = [collapse_runs(t) for t in split_glued(*merge_split_anchors(tokenize(text)))[0]]
    _dm_me = any(_anchor_base(t) and _i + 1 < len(_rd) and _rd[_i + 1] in _SELF_WORDS
                 for _i, t in enumerate(_rd))           # "... dm me" anywhere = an ask
    if not _dm_me and not any(canonical(t) in _REQUEST_VERBS or tag_of(canonical(t)) == "REQUEST"
                              for t in _rd):
        for _i, _t in enumerate(_rd):
            if _anchor_base(_t) and any(w in _DESCRIBE_AFTER for w in _rd[_i + 1:_i + 3]):
                return True
    # Rhetorical complaint about OTHERS dm-ing, not a request of its own:
    # "Aambalaikku Aambala yethukku da D(m) pandringa" (why are you all
    # dm-ing each other). A why-word anywhere, the dm word not "dm me",
    # and no real request verb in the message.
    _why = {collapse_runs(w) for w in
            ("yen", "yenda", "enda", "why", "ethuku", "ethukku", "edhuku", "yethuku")}
    _asks2 = any(canonical(t) in _REQUEST_VERBS or tag_of(canonical(t)) == "REQUEST" for t in _rd)
    if not _dm_me and not _asks2 and any(_anchor_base(t) for t in _rd) and any(w in _why for w in _rd):
        return True

    # Asking whether a past DM already happened, not requesting one:
    # "Dm panniyo" (did you dm?), "Pannitiya" — a past-tense "did you"
    # question suffix right after the dm word, with no self-target.
    _PAST_Q = {collapse_runs(w) for w in (
        "panniyo", "paniyo", "pannuyo", "panuyo", "pannitiya", "pannachiya", "pannitiyaa",
        "pannuteengala", "pannitingala", "panreengala", "pannreengala")}
    for j, t in enumerate(_rd[:-1]):
        if _anchor_base(t) and _rd[j + 1] in _PAST_Q:
            return True

    # "personal ah pesa mudiyathu", "dm panna mudiyathu" = can't/won't = no.
    # Checked on the raw words: the spelling list folds "mudiyathu" into
    # "mudiyala" ("couldn't"), which needs the conversation check instead.
    _raw = [collapse_runs(t) for t in merge_split_anchors(tokenize(text))[0]]
    _asks = any(canonical(t) in _REQUEST_VERBS or tag_of(canonical(t)) == "REQUEST" for t in _raw)
    for _i, _t in enumerate(_raw if not _asks else []):
        if _anchor_base(_t) and not (_i + 1 < len(_raw) and _raw[_i + 1] in _SELF_WORDS) and any(
                w in _REFUSE_RAW for w in _raw[_i + 1:_i + 4]):
            return True
    if not (_NEG_BEFORE or _NEG_AFTER):
        return False
    tokens = [canonical(t) for t in split_glued(*merge_split_anchors(tokenize(text)))[0]]
    # "Thappa msg panravangala block pannunga": the word RIGHT AFTER the DM
    # word says other people do it, so a request elsewhere ("block pannunga")
    # is about them, not a DM ask
    for i, tok in enumerate(tokens[:-1]):
        if _anchor_base(tok) and (tokens[i + 1] in _REPORTED_AFTER or
                                  collapse_runs(tokens[i + 1]) in _REPORTED_AFTER):
            return True
    if any((t in _REQUEST_VERBS or tag_of(t) == "REQUEST") and t not in _NEG_AFTER
           and t not in ("please", "pls", "plz") for t in tokens):
        return False
    for i, tok in enumerate(tokens):
        if _anchor_base(tok) is None:
            continue
        if i > 0 and collapse_runs(tokens[i - 1]) in _NEG_BEFORE:
            return True
        if i + 1 < len(tokens) and collapse_runs(tokens[i + 1]) in _SELF_WORDS:
            continue  # "dm me, not interested in others" is still an ask
        if any(tokens[j] in _NEG_AFTER or collapse_runs(tokens[j]) in _NEG_AFTER
               or tokens[j] in _REPORTED_AFTER or collapse_runs(tokens[j]) in _REPORTED_AFTER
               for j in range(i + 1, min(len(tokens), i + 4))):
            return True
    return False


_STRONG_ANCHORS = {"dm", "pm", "ib", "inbox", "private"}
# a 10-digit Indian mobile number, also partly masked ("98xxxxxx10")
_PHONE_RE = re.compile(r"(?:91)?[6-9][0-9x]{9}")
_CONTACT_WORDS = {"call", "cal", "whatsapp", "whatsap", "watsapp", "watsap", "wa", "contact", "ping", "msg", "text", "dm"}


# "privately" words that are not DM words themselves (tanglish private_words
# minus the anchors), collapsed: "thaniya" -> "thaniya", "thaniyaa" -> "thaniya"
_ALONE_WORDS = {collapse_runs(w) for w in ("thaniya", "taniya", "thaniyaa", "thaniyah",
                                            "thaniyaga", "thanya", "thaaniya", "thanyaa",
                                            "thanniya", "secret", "secretly", "outside",
                                            "separate", "separately")}


# "go look" words, collapsed (paaru -> paru, paathiya -> pathiya): asking
# someone to check / whether they checked. Past "paathen" (I saw), "didn't
# see" (pakala) and "pakka" (= sure/perfect) are deliberately not here.
_LOOK_WORDS = {"paru", "par", "parunga", "parungo", "parum", "pathiya", "pathingala",
               "parthiya", "parthingala", "pakuriya", "pakiringala", "pakringala",
               "check", "chek", "chk", "checkpanu", "checkpanunga"}


_MASSAGE_FORMS = {collapse_runs(w) for w in ("massage", "masage", "massag", "masag", "massege",
                                              "masege")}
_MASSAGE_ADVICE = {collapse_runs(w) for w in ("oil", "kaal", "kal", "leg", "head", "foot", "neck",
                                              "back", "vali", "pain", "thalai", "kai", "doctor",
                                              "physio", "baby", "kuzhandhai", "kulandhai")}


_NUMBER_WORDS = {collapse_runs(w) for w in ("number", "num", "nmbr", "numbr", "nambar", "contact")}
_NUM_OWNER = {collapse_runs(w) for w in (
    "un", "unga", "ungal", "ungaloda", "unoda", "ur", "your", "yr", "u", "ungha", "nee", "neenga",
    "phone", "ph", "mobile", "mob", "cell", "whatsapp", "wa", "wtsp", "watsapp", "contact", "ponnu",
    "girls", "girl", "avanga", "ava", "her", "his")}
_NOT_PHONE_NUMBER = {collapse_runs(w) for w in (
    "roll", "order", "register", "reg", "account", "acc", "seat", "table", "ticket", "bus",
    "flat", "door", "house", "room", "jersey", "aadhar", "aadhaar", "pan", "vehicle", "bike",
    "car", "train", "pnr", "invoice", "bill", "serial", "lucky", "page", "question", "chapter")}
# "give it" COMMANDS only: kudunga (give), not kudutten (I gave)
_GIVE_WORDS = {collapse_runs(w) for w in (
    "kudu", "kudunga", "kuduga", "kudungal", "kudunka", "kudungo", "kudupingala", "kudupiya",
    "anupu", "anuppu", "anupunga", "anuppunga", "anupuga", "anupungo", "anupuvingala",
    "sollu", "sollunga", "solluga", "solunga", "podu", "podunga", "poduga", "send", "share",
    "tha", "thaa", "thanga", "taa", "give", "pls", "plz", "please")}
_TALK_WORDS = ("talk", "chat", "pesalam", "pesalama", "pesunga", "pesu", "pesuvom", "pesuvoma")


_IF_WANT = ("ned", "need", "interest", "intrest", "want", "wan", "requir", "anyone", "any1", "u ", "ur")

def is_strong_ask(text):
    """
    "dm pannunga", "pm me", "pvt vaa", "inbox wagga", "ib pannunga": a DM
    word that is ALWAYS private (dm/pm/ib/inbox/pvt) directly followed by
    a request verb or "me". Not for times ("9 pm vaa"), not when the
    message talks to/about admin ("emergency admin pm pannunga"), not for
    refusals, and not when the pvt/pm sense rule applies (pvt company,
    pm modi). bot.py mutes these even when other words in the sentence
    would pull the learned score down.
    """
    if is_refusal(text):
        return False
    tokens = [canonical(t) for t in split_glued(*merge_split_anchors(tokenize(text)))[0]]
    if any(collapse_runs(t).startswith("admin") for t in tokens):
        return False
    # sharing a phone number to be called/messaged: "en number 98xxxxxx10 call pannunga"
    raw = tokenize(text)
    joined = []  # "98765 43210" -> one token
    for t in raw:
        if joined and t.isdigit() and joined[-1].isdigit():
            joined[-1] += t
        else:
            joined.append(t)
    # "Text if needed", "dm if interested", "ping me if u want": contact me
    # if you want it (sellers, ads). Not "if needed I'll text her".
    # "Added dmmm", "added pm pls", "add panniten dm": I added you -> now DM
    # me. A short message with "added" and a DM word that is not itself past
    # ("dm panniten"): an ask, even though "added" is a past-tense word.
    if len(tokens) <= 4 and any(collapse_runs(t) in ("aded", "adedd", "add", "adpaniten", "adpanniten")
                                or re.fullmatch(r"ad+e+d+", t) for t in tokens):
        _rest = [t for t in tokens if not re.fullmatch(r"ad+(e+d+)?", t)]
        if any(_anchor_base(t) in ("dm", "pm", "inbox", "msg", "text") for t in _rest) and not any(
                tag_of(canonical(t)) == "PAST" for t in _rest) and not is_refusal(text):
            return True
    for _i, _t in enumerate(tokens[:-1]):
        if _anchor_base(_t) in ("text", "msg", "dm", "pm", "inbox", "ping") and (
                tokens[_i + 1] == "if" or (tokens[_i + 1] == "me" and _i + 2 < len(tokens)
                                           and tokens[_i + 2] == "if")):
            _rest = tokens[_i + 1:_i + 5]
            if any(collapse_runs(w).startswith(_IF_WANT) for w in _rest):
                return True
    if any(_PHONE_RE.fullmatch(t) for t in joined) and any(
            t in _CONTACT_WORDS or collapse_runs(t) in _CONTACT_WORDS or _anchor_base(t) for t in tokens):
        return True
    for i, tok in enumerate(tokens):
        base = _anchor_base(tok)
        # "text me", "txt me outside", "msg me": asking to be messaged
        if base in ("text", "txt", "msg", "message", "mes") and i + 1 < len(tokens):
            nxt = collapse_runs(tokens[i + 1])
            if nxt in ("me", "mee"):
                # "text me in group" / "msg me grp la" = in the group: fine,
                # unless a private word says otherwise ("txt me outside of grp")
                after = [collapse_runs(t) for t in tokens[i + 2:i + 5]]
                in_group = any(a in _GROUP_WORDS for a in after)
                private = any(collapse_runs(t) in _PRIVATE_WORDS for t in tokens)
                if in_group and not private:
                    continue
                return True
            # "can i text u", "shall i msg you" (but not "text u back")
            if nxt in ("u", "you", "yu") and i >= 2 and collapse_runs(tokens[i - 1]) == "i" \
                    and collapse_runs(tokens[i - 2]) in ("can", "shall", "may", "should") \
                    and not (i + 2 < len(tokens) and collapse_runs(tokens[i + 2]) in ("back", "later")):
                return True
    # "Message panna thaniya", "thaniya msg pannu", "text me separate": a
    # messaging word + a privately word ("thaniya" = separately/alone).
    # Not when it says can't/didn't, reports what someone did, or refuses.
    has_msg_word = any(_anchor_base(t) in ("msg", "message", "mes", "text", "txt", "ping")
                       for t in tokens)
    has_private = any(collapse_runs(t) in _ALONE_WORDS for t in tokens)
    talk_words = {"talk", "tlk", "chat", "pesalam", "pesalama", "pesuvoma", "pesuvom",
                  "pesu", "pesunga", "speak"}
    # "engae pesunga, private pesuradhu illa" / "enga kita pesunga": talk HERE
    here_words = {collapse_runs(w) for w in ("inga", "ingae", "engae", "ingaye", "ingayae",
                                             "here", "ingathan", "ingathaan")} | _GROUP_WORDS
    raw_c = [collapse_runs(t) for t in tokenize(text)]
    talk_here = any(t in here_words for t in raw_c) or any(
        raw_c[k] == "enga" and raw_c[k + 1] in ("kita", "kitta", "kooda") for k in range(len(raw_c) - 1))
    if not talk_here and any(collapse_runs(t) in {collapse_runs(w) for w in talk_words} for t in tokens) and any(
            _anchor_base(t) in ("personal", "private") or collapse_runs(t) in _ALONE_WORDS
            for t in tokens) and not any(
            t in _CANT_WORDS or tag_of(t) in ("PAST", "NEG") or t in _REPORTED_AFTER
            for t in tokens):
        sense = _SENSE_RULES.get("personal", set()) | _SENSE_RULES.get("private", set())
        # "talk about personal life" / "personal vishayam pathi pesu": a topic
        about = {"about", "abt", "pathi", "pathhi", "patthi", "life", "vishayam", "visayam"}
        if not _has_sense(set(tokens), sense) and not any(collapse_runs(t) in
                                                          {collapse_runs(a) for a in about}
                                                          for t in tokens):
            return True
    has_do = any(t.startswith(("pann", "panu", "pana")) or t in _REQUEST_VERBS
                 or tag_of(t) == "REQUEST" or collapse_runs(t) in _SELF_WORDS for t in tokens)
    _rc = [collapse_runs(t) for t in tokenize(text)]
    _here = {collapse_runs(w) for w in ("inga", "ingae", "engae", "ingaye", "here")} | _GROUP_WORDS
    if any(t in _here for t in _rc):
        has_private = False
    if has_msg_word and has_private and has_do and not any(
            t in _CANT_WORDS or tag_of(t) in ("PAST", "NEG") or t in _REPORTED_AFTER
            for t in tokens):
        return True
    # "Dm paaru", "dm la paarunga", "DM laa pakka mataiyaa", "check dm",
    # "inbox check pannu": telling someone to go look in their DMs. Only for
    # the always-private words (not msg: "msg paaru mela" = look at the
    # message above), and not "didn't see" (pakala) or a report/refusal.
    if not any(t in _CANT_WORDS or tag_of(t) == "NEG" for t in tokens):
        for i, tok in enumerate(tokens):
            base = _anchor_base(tok)
            if base not in _STRONG_ANCHORS:
                continue
            if base == "pm" and i > 0 and (_TIME_NUM_RE.match(tokens[i - 1]) or _TIME_GLUED_RE.match(tok)):
                continue
            sense = _SENSE_RULES.get(base)
            if sense and _has_sense(set(tokens), sense):
                continue  # "pvt company paaru", "pm modi paarunga"
            near = [collapse_runs(t) for t in tokens[max(0, i - 2):i + 4]]
            for k, n in enumerate(near):
                if n in _LOOK_WORDS:
                    return True
                # "pakka mataiya" = won't you look ("pakka" alone = "sure/perfect")
                if n == "paka" and k + 1 < len(near) and near[k + 1].startswith(("mat", "maat")):
                    return True
    # "massage me" replying to a girl's "hi everyone": a typo for "message
    # me" or an innuendo; either way an unwanted ask. Only the request shape
    # (massage + me/enaku, or massage + come/vaa), and not health advice
    # ("kaal vali ku oil massage pannunga", "head massage").
    raw_m = [collapse_runs(t) for t in tokenize(text)]
    for i, t in enumerate(raw_m):
        if t not in _MASSAGE_FORMS:
            continue
        nxt2 = raw_m[i + 1:i + 3]
        asks_me = any(n in _SELF_WORDS or n in ("me", "enaku", "enaku", "enai", "ennai") for n in nxt2)
        come = any(n in ("va", "vanga", "vaa", "come", "cm") or canonical(n) in ("vaa", "vaanga")
                   for n in nxt2)
        advice = any(w in _MASSAGE_ADVICE for w in raw_m)
        if (asks_me or come) and not advice and not any(
                tag_of(canonical(w)) in ("PAST", "NEG") for w in raw_m):
            return True
    # asking for someone's number: "unga number kudunga", "ur no send pls",
    # "whatsapp number anuppunga" (not "roll number", "order number"...)
    raw_n = [collapse_runs(t) for t in tokenize(text)]
    for i, t in enumerate(raw_n):
        if t not in _NUMBER_WORDS:
            continue
        if i > 0 and raw_n[i - 1] in _NOT_PHONE_NUMBER:
            continue
        # bare "num" is also the Tamil "-num" ending typed apart: "rasama eppdi
        # sei ahh num sollu" = seiyanum (how to make it). Counts as "number"
        # only with whose/phone next to it: "un num sollu", "whatsapp num kudu"
        if t == "num" and i > 0 and not any(w in _NUM_OWNER for w in raw_n[max(0, i - 2):i]):
            continue
        if any(n in _GIVE_WORDS and n not in ("pls", "plz", "please") for n in raw_n[i + 1:i + 3]) and not any(
                tag_of(canonical(w)) in ("PAST", "NEG") for w in raw_n):
            return True
    # "dm la vaanga", "inbox ku vaa", "pm la pesalam": come/talk IN the DM
    for i, tok in enumerate(tokens[:-2]):
        if _anchor_base(tok) == "pm" and i > 0 and (_TIME_NUM_RE.match(tokens[i - 1]) or _TIME_GLUED_RE.match(tok)):
            continue    # "9 pm la vaanga" = come at 9 pm
        # the talk/come word can be a few words later: "DiM la konjam better ah pesalam"
        talk_set = {collapse_runs(w) for w in _TALK_WORDS}
        if _anchor_base(tok) in _STRONG_ANCHORS and collapse_runs(tokens[i + 1]) in (
                "la", "le", "ku", "ikku", "il", "lae") and any(
                t2 in _REQUEST_VERBS or tag_of(t2) == "REQUEST" or collapse_runs(t2) in talk_set
                for t2 in tokens[i + 2:i + 7]):
            if not (_SENSE_RULES.get(_anchor_base(tok)) and
                    _has_sense(set(tokens), _SENSE_RULES[_anchor_base(tok)])):
                return True
    # "Yen msg ku vanga", "en text la vaa", "msg ku vaanga": come to my
    # messages = come to DM. Only "come" words ("msg ku reply pannunga" =
    # reply to the message), and not "group msg ku vaanga".
    come = {collapse_runs(w) for w in ("va", "vaa", "vanga", "vaanga", "vaanka", "vainga", "come",
                                       "varingala", "varuviya", "vaangalen")}
    for i, tok in enumerate(tokens[:-2]):
        if _anchor_base(tok) in ("msg", "message", "mes", "text", "txt") and \
                collapse_runs(tokens[i + 1]) in ("ku", "kku", "la", "le", "ikku") and \
                collapse_runs(tokens[i + 2]) in come and \
                not (i > 0 and collapse_runs(tokens[i - 1]) in _GROUP_WORDS):
            return True
    token_set = set(tokens)
    for i, tok in enumerate(tokens):
        base = _anchor_base(tok)
        if base not in _STRONG_ANCHORS or i + 1 >= len(tokens):
            continue
        if base in ("pm",) and i > 0 and (_TIME_NUM_RE.match(tokens[i - 1]) or _TIME_GLUED_RE.match(tok)):
            continue
        sense = _SENSE_RULES.get(base)
        nxt = tokens[i + 1]
        if (nxt in _REQUEST_VERBS or tag_of(nxt) == "REQUEST" or collapse_runs(nxt) in _SELF_WORDS):
            if sense and _has_sense(token_set, sense) and collapse_runs(nxt) not in _REQUEST_WORDS:
                continue
            return True
    return False


_ASKING_AROUND_RE = None


_HOBBY_RE = re.compile(
    r"\b(books?|reading|novels?|travel\w*|trips?|music|songs?|singing|movies?|films?|cricket|football|"
    r"chess|games?|gaming|bgmi|free ?fire|study\w*|studies|exams?|coding|programming|cooking|recipes?|"
    r"anime|kpop|bts|drawing|painting|art|quiz|debate|photography|dance|dancing|gym|fitness|yoga)\b")
_ASK_INTENT_RE = re.compile(
    r"\b(friendship|frndship|frnd|frnds|friends? ?ship|relationship|single|matured|mature|romance|romantic|"
    r"night|thaniya\w*|alone|lonely|dating|date|love ?me|wife|aunty|aunties|housewife|married|genuine|"
    r"hot|sexy|cute girls?|pesalam\w*|peslam\w*|vanga|vaanga|ping|private|personal|pvt)\b")
_GIRLS_THERE_RE = re.compile(
    r"\b(girls?|gals|ladies|aunties|auntys|womens|females|ponn?unga|ponn?uga|ponungal|housewives|"
    r"house wifes|married girls|single girls)\s+(?:yaravathu\s+|yaarachum\s+|yarachu\s+)?"
    r"(iruk+[a-z]*la+|iruk+[a-z]*laa+|iruk+[a-z]*lah|irukeng\w*|irukeeng\w*|irukeg\w*|irukig\w*)\b")

def is_asking_around(text):
    """
    "Any girls here", "Any akka irukingala", "Any ladies for friendship",
    "Single girl yaravathu irukigala": an ask word, a target word and a
    here/for-friendship word close together (tanglish.json asking_around).
    bot.py gives these .delwarn when they are not already a DM ask.
    """
    global _ASKING_AROUND_RE
    if _ASKING_AROUND_RE is None:
        import os
        try:
            lex = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                              "tanglish.json"), encoding="utf-8"))["asking_around"]
        except Exception:
            _ASKING_AROUND_RE = False
            return False
        # each word also in its collapsed form ("akkaa" -> "aka", "irukkeengalaa"
        # -> "irukengala"), matched against the collapsed message as well
        alt = lambda ws: "(" + "|".join(re.escape(w) for w in sorted(
            set(ws) | {collapse_runs(x) for x in ws}, key=len, reverse=True)) + ")"
        a, t, h = alt(lex["ask"]), alt(lex["target"]), alt(lex["here"])
        # reversed order ("girl yaravathu irukigala") only with Tamil ask
        # words: "akka any doubt iruka" is an ordinary question
        a2 = alt([w for w in lex["ask"] if w not in ("any", "anyone", "any1", "single")])
        _ASKING_AROUND_RE = re.compile(
            rf"\b{a}\b.{{0,40}}\b{t}\b.{{0,40}}\b{h}\b|\b{t}\b.{{0,20}}\b{a2}\b.{{0,20}}\b{h}\b")
    if not _ASKING_AROUND_RE:
        return False
    low = normalize_unicode(tamil_to_tanglish(text)).lower()
    # "Any girls here who love books, travelling... swap book recs": asking
    # around for a shared hobby, with nothing about friendship, DMs or
    # flirting, is ordinary group chat
    if _HOBBY_RE.search(low) and not _ASK_INTENT_RE.search(low) and not any(
            _anchor_base(t) for t in merge_split_anchors(tokenize(text))[0]):
        return False
    # "Tiruvannamalai girls irukkingala", "Bangalore ponnuga irukegala": a
    # place (or nothing) instead of "any" - group of women + are-there question
    if _GIRLS_THERE_RE.search(low) or _GIRLS_THERE_RE.search(collapse_runs(low)):
        return True
    return bool(_ASKING_AROUND_RE.search(low) or _ASKING_AROUND_RE.search(collapse_runs(low)))


def context_is_about_messages(context_texts, include_dm_words=True):
    """
    True if the conversation around a message is about messaging: the
    replied-to message or recent messages from other people mention a
    message, a reply, being missing/busy/online, etc. (tanglish.json
    topic_words, plus any DM-type word). "enna pa inaiku un msg ye kaanom"
    -> "Msg panna mudiyala" is part of that conversation.
    """
    for t in context_texts:
        if not t:
            continue
        for tok in merge_split_anchors(tokenize(t))[0]:
            c = collapse_runs(tok)
            if (include_dm_words and _anchor_base(tok)) or c in _TOPIC_WORDS or canonical(tok) in _TOPIC_WORDS:
                return True
    return False


def _has_sense(tokens, sense_words):
    """
    True if any token is a sense word, or (for sense words of 4+ letters)
    starts with one, so Tamil suffixes still count: "teamla", "listla",
    "ticketah", "companyla". Short words (bus, car, gov, ltd) are exact-
    match only, so "card"/"carry"/"business" don't trigger "car"/"bus".
    """
    for tok in tokens:
        if tok in sense_words:
            return True
        for w in sense_words:
            if len(w) >= 4 and tok.startswith(w):
                return True
    return False


_GLUED_ASK_RE = re.compile(r"(msg|mesg|msj|dm|pm|text|txt|inbox|inbx|ping)(me|mi|pls|plz|please)|(dm|pm)(e)(?=pl|$|[^a-z])")
_GLUED_FILLERS = {"hi", "hii", "helo", "hello", "hey", "bro", "da", "di", "ok", "okay", "pls", "plz",
                  "just", "sis", "dear", "frnd", "nanba", "anna", "aka", "thambi", "machi", "added",
                  "aded", "add", "vanakam", "hai", "come", "vaa", "va"}

def split_glued(tokens, flags):
    """
    "addpannunga" -> "add" "pannunga", "dmpannunga" -> "dm" "pannunga",
    "dmmmpannugaa" -> "dm" "pannuga", "msgpannu" -> "msg" "pannu".
    Only when the rest is a request verb or "me"-word, so ordinary words
    that merely start with an anchor ("address", "dmk", "pmk", "adding",
    "message") are left alone.
    """
    out, out_flags = [], []
    for tok, fl in zip(tokens, flags):
        done = False
        if tok not in ANCHORS and tok not in GLUED_COMPOUNDS and len(tok) >= 5:
            c = collapse_runs(tok)
            for a in sorted(set(ANCHORS) | set(_COLLAPSED_ANCHORS) | set(ANCHOR_ALIASES),
                            key=len, reverse=True):
                if len(a) < 2 or not c.startswith(a):
                    continue
                rest = c[len(a):]
                base = (a if a in ANCHORS else ANCHOR_ALIASES.get(a)
                        or _COLLAPSED_ANCHORS[a])
                rest_canon = canonical(rest)
                if (rest_canon in _REQUEST_VERBS or tag_of(rest_canon) == "REQUEST"
                        or rest in _SELF_WORDS or rest_canon in _SELF_WORDS):
                    out += [base, rest_canon]
                    out_flags += [fl, False]
                    done = True
                break
            # a misspelt DM word glued to a request: "inbxplzz" = inbx + plz,
            # "prsnlpesalama" = personal + pesalama (shape-read like tokenize)
            for cut in range(3, len(c) - 1) if not done else ():
                base = _read_word(c[:cut])
                rest_canon = canonical(c[cut:])
                if base in ANCHORS and (rest_canon in _REQUEST_VERBS or tag_of(rest_canon) == "REQUEST"
                                        or c[cut:] in _SELF_WORDS or rest_canon in _SELF_WORDS):
                    out += [base, rest_canon]
                    out_flags += [fl, False]
                    done = True
                    break
        if not done and len(tok) >= 6 and tok not in ANCHORS:
            # whole sentence typed as one word: "addedmsgmeww" = added msg me,
            # "hiidmmeplz" = hii dm me. Only when the DM word + me/pls is in the
            # middle of known words, so random long words are left alone.
            c = collapse_runs(tok)
            m = _GLUED_ASK_RE.search(c)
            if m:
                pre, suf = c[:m.start()], c[m.end():]
                known = (not pre or len(pre) <= 2 or pre in _GLUED_FILLERS
                         or canonical(pre) != pre or tag_of(pre))
                if known and len(suf) <= 3:
                    a = m.group(1) or m.group(3)
                    b2 = m.group(2) or "me"
                    base = a if a in ANCHORS else (ANCHOR_ALIASES.get(a) or _COLLAPSED_ANCHORS.get(a) or a)
                    words = ([canonical(pre)] if pre else []) + [base, "me" if b2.startswith(("m", "e")) else "pls"]
                    out += words
                    out_flags += [False] * (len(words) - 2) + [fl, False]
                    done = True
        if not done and len(tok) >= 4 and tok not in ANCHORS:
            c = collapse_runs(tok)
            for w in sorted(_REQUEST_WORDS | _REQUEST_VERBS, key=len, reverse=True):
                wc = collapse_runs(w)
                if len(wc) < 2 or not c.startswith(wc) or len(c) == len(wc):
                    continue
                rest = c[len(wc):]
                base = (rest if rest in ANCHORS else ANCHOR_ALIASES.get(rest)
                        or _COLLAPSED_ANCHORS.get(rest) or _SPOKEN_ANCHORS.get(rest))
                if base and base in ANCHORS:
                    out += [canonical(wc), base]
                    out_flags += [False, fl]
                    done = True
                break
        if not done:
            out.append(tok)
            out_flags.append(fl)
    return out, out_flags


def extract_features(text):
    """
    Returns list of (anchor, feature) pairs found in this text.
    feature is either a nearby context word or one of the evasion flags
    (BIAS, DIGIT_GLUED, TIME_SPACED, PUNCT_SPLIT_ANCHOR,
    LETTER_DOUBLED_ANCHOR, GLUED_EXTRA:<word>).
    """
    raw_tokens = tokenize(text)
    tokens, split_flags = merge_split_anchors(raw_tokens)
    tokens, split_flags = split_glued(tokens, split_flags)
    # sense rules look at the words as typed; context features use the
    # tanglish.json canonical spelling so "panugaa" and "pannunga" are one
    # word to the model.
    token_set = set(tokens)
    tokens = [canonical(t) for t in tokens]
    found = []

    for i, tok in enumerate(tokens):
        base = None
        is_time_glued = False
        is_time_spaced = False
        is_letter_doubled = False
        glued_extra = None

        m = _TIME_GLUED_RE.match(tok)
        if m:
            base = m.group(1)
            is_time_glued = True
        elif tok in ANCHORS:
            base = tok
        elif tok in ANCHOR_ALIASES:
            base = ANCHOR_ALIASES[tok]
        elif collapse_runs(tok) in ANCHOR_ALIASES:
            # stretched alias: "pvtt", "pvttt", "prvvt" -> private
            base = ANCHOR_ALIASES[collapse_runs(tok)]
            is_letter_doubled = True
        elif tok in ("pm", "am") and i > 0 and _TIME_NUM_RE.match(tokens[i - 1]):
            # spaced time reference: "9 pm now" treated like "9pm now"
            base = tok
            is_time_spaced = True
        elif tok in GLUED_COMPOUNDS:
            base, glued_extra = GLUED_COMPOUNDS[tok]
        else:
            collapsed = collapse_runs(tok)
            if collapsed in ANCHORS:
                base = collapsed
                is_letter_doubled = True
            elif collapsed in _COLLAPSED_ANCHORS:
                base = _COLLAPSED_ANCHORS[collapsed]
                is_letter_doubled = True
            elif collapsed in GLUED_COMPOUNDS:
                base, glued_extra = GLUED_COMPOUNDS[collapsed]
            elif collapsed in _COLLAPSED_GLUED_COMPOUNDS:
                base, glued_extra = _COLLAPSED_GLUED_COMPOUNDS[collapsed]

        if base is None:
            continue

        # times are never a DM ask: "9pm", "7:30 pm", "2.15 pm", "4 pm bro"
        if base in ("pm", "am") and (
            is_time_glued
            or is_time_spaced
            or (i > 0 and _TIME_NUM_RE.match(tokens[i - 1]))
        ):
            continue
        # non-chat word sense present anywhere in the message -> skip
        # ...unless the anchor is aimed at the sender ("add me", "pvt enna")
        # or sits next to a come/talk word ("pvt vaa", "private pesalam"):
        # that's a DM ask whatever else the message says.
        sense_words = _SENSE_RULES.get(base)
        guards = _SENSE_GUARDS.get(base, _SELF_WORDS)
        aimed_at_me = glued_extra == "me" or any(
            collapse_runs(tokens[j]) in guards
            for j in (i - 1, i + 1) if 0 <= j < len(tokens)
        )
        if sense_words and not aimed_at_me and _has_sense(token_set, sense_words):
            continue
        # (can't/didn't complaints like "msg panna mudiyala" are NOT skipped
        # here: whether they're innocent depends on the conversation, so
        # bot.py decides with is_cant_complaint() + context_is_about_messages())
        # a specific message: "antha msg", "indha text", "that message"
        # also "intha add semma" (this advert), not "intha add pannunga"
        if (base in (_GROUP_RULE_ANCHORS | {"add"}) and i > 0 and collapse_runs(tokens[i - 1]) in _DETERMINERS
                and not (i + 1 < len(tokens) and (tokens[i + 1] in _REQUEST_VERBS
                                                  or tag_of(tokens[i + 1]) == "REQUEST"))):
            continue
        # sent IN THE GROUP: "group la msg pannuga", "inga msg pannu",
        # "vc la msg on panungaa", "text here" — allowed. Needs the group
        # word right beside the anchor (fillers like "la" skipped), and no
        # private word anywhere ("grp la illa pvt la msg pannu" still counts).
        if base in _GROUP_RULE_ANCHORS and _GROUP_WORDS and not aimed_at_me:
            def _loc_near(step, max_between):
                j, seen_words = i + step, 0
                while 0 <= j < len(tokens) and seen_words <= max_between:
                    c = collapse_runs(tokens[j])
                    if c in _GROUP_WORDS or any(c.startswith(g) and len(g) >= 3 for g in _GROUP_WORDS):
                        return True
                    if c not in _LOC_FILLERS:
                        seen_words += 1
                    j += step
                return False
            has_private = any(collapse_runs(t) in _PRIVATE_WORDS
                              or ANCHOR_ALIASES.get(collapse_runs(t)) == "private"
                              for t in tokens)
            # "Salem la yaradhu irukingala inga irundha message pannunga":
            # asking around or naming a target means "inga" is a place, not
            # the group, so the rule stays off
            asks_around = any(tag_of(t) in ("ASK_AROUND", "TARGET") for t in tokens)
            if (_loc_near(-1, 1) or _loc_near(1, 0)) and not has_private and not asks_around:
                continue

        found.append((base, BIAS))
        if is_time_glued:
            found.append((base, "DIGIT_GLUED"))
        if is_time_spaced:
            found.append((base, "TIME_SPACED"))
        if is_letter_doubled:
            found.append((base, "LETTER_DOUBLED_ANCHOR"))
        if glued_extra:
            found.append((base, glued_extra))
        if split_flags[i]:
            found.append((base, "PUNCT_SPLIT_ANCHOR"))

        lo, hi = max(0, i - WINDOW), min(len(tokens), i + WINDOW + 1)
        for j in range(lo, hi):
            if j == i:
                continue
            # A word with a meaning tag in tanglish.json counts ONCE, as its
            # tag: the model learns "NEG near pm" once for every refusal
            # word instead of each word separately. (Counting both the
            # word and its tag double-counts the evidence, which in a
            # Naive Bayes model dilutes everything else — it made plain
            # "add me" stop scoring as a DM ask.)
            tag = tag_of(tokens[j])
            found.append((base, "TAG_" + tag if tag else tokens[j]))

    return found


def load_examples(path=None):
    path = path or config.LABELED_DATA_PATH
    examples = []
    import os
    if not os.path.exists(path):
        return examples
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                examples.append(json.loads(line))
    return examples


def train(examples):
    counts = defaultdict(lambda: defaultdict(lambda: {"warn": 0, "safe": 0}))
    vocab_size = defaultdict(set)

    for ex in examples:
        label = "warn" if ex["warn"] else "safe"
        feats = extract_features(ex["text"])
        for anchor, feat in feats:
            counts[anchor][feat][label] += 1
            vocab_size[anchor].add(feat)

    weights = {}
    for anchor, feat_counts in counts.items():
        V = len(vocab_size[anchor])
        total_warn = sum(c["warn"] for c in feat_counts.values())
        total_safe = sum(c["safe"] for c in feat_counts.values())
        weights[anchor] = {}
        for feat, c in feat_counts.items():
            p_warn = (c["warn"] + ALPHA) / (total_warn + ALPHA * V)
            p_safe = (c["safe"] + ALPHA) / (total_safe + ALPHA * V)
            weights[anchor][feat] = math.log(p_warn / p_safe)

    return weights


def main():
    examples = load_examples(config.LABELED_DATA_PATH)
    weights = train(examples)
    with open(config.WEIGHTS_PATH, "w") as f:
        json.dump(weights, f, indent=2)
    print(f"Trained on {len(examples)} examples.")
    print(f"Learned anchors: {list(weights.keys())}")


if __name__ == "__main__":
    main()

# "akka" / "aunty" are anchors because "aunty any pannunga" ("aunty, do it",
# meaning DM) is an ask with no DM word in it. But "Akka vaanga", "Hii akka",
# "Akka one help" are ordinary chat in a friend group. So when the ONLY
# anchors are these person words, the message is checked as an ask only if
# it also has a "do it" verb (pannu/pannunga/panuga...) or "pesalam/chat".
PERSON_ANCHORS = {"akka", "aunty"}
_PERSON_ASK_WORDS = {"pesalam", "pesalama", "pesulam", "pesulama", "chat"}


def person_anchor_without_ask(text, anchors):
    """True when the only anchors are akka/aunty and nothing asks for anything."""
    if not anchors or not set(anchors) <= PERSON_ANCHORS:
        return False
    for raw_tok in tokenize(text):
        tok = canonical(collapse_runs(raw_tok))
        if tok in _PERSON_ASK_WORDS or raw_tok in _PERSON_ASK_WORDS:
            return False
        # calling out to women in general ("girls and aunties vaanga",
        # "aunties come") is not chat with one akka
        if raw_tok in ("aunties", "akkas") or (
                _TAG_OF.get(tok) == "TARGET" and raw_tok not in PERSON_ANCHORS
                and canonical(raw_tok) not in PERSON_ANCHORS and tok != "aka"):
            return False
        if tok.startswith(("pann", "panu")) and _TAG_OF.get(tok) not in ("PAST", "NEG"):
            return False
    return True


# Talk ABOUT moderation: "Nan dm uh solla villai etharpu mute enru theriya
# villa... bot work aagala admin..." complains about being muted; it is not
# a DM ask. A message of 5+ words that mentions the bot / mute / warn / ban
# and has no strong ask in it gets no action (bot.py checks strong
# asks first, so "bot test dm me" is still muted).
# ("admin" is NOT here: "Pm admin for promo" is spam asking for a DM)
_MODERATION_WORDS = {"mute", "muted", "mutu", "unmute", "bot", "bots", "warn", "warned",
                     "warning", "ban", "banned", "delmute", "delwarn", "rules"}


def is_moderation_talk(text):
    raw = [collapse_runs(t) for t in tokenize(text)]
    if len(raw) < 5:
        return False
    mods = {collapse_runs(w) for w in _MODERATION_WORDS}
    return any(t in mods or t.rstrip("e") in mods for t in raw)


def asks_for_me(text):
    """'Add mee', 'msg me', 'dm me': a DM word right before me/mee. Someone
    else's nearby chat (an advert, a game) never excuses this."""
    toks = [canonical(t) for t in split_glued(*merge_split_anchors(tokenize(text)))[0]]
    return any(_anchor_base(t) and collapse_runs(toks[i + 1]) in _SELF_WORDS
               for i, t in enumerate(toks[:-1]))


# --- innocent readings (from the messages Akila labelled innocent) ------
# Each is a common, harmless use of a DM word. They only apply when nothing
# in the message is a clear ask (bot.py checks strong asks first) and the
# DM word isn't followed by a request or "me".
_LANG_WORDS = {"english", "tamil", "tanglish", "thanglish", "hindi", "malayalam", "telugu", "kannada"}
_MANY_WORDS = {collapse_runs(w) for w in ("neraya", "neriya", "niraya", "nerayaa", "nraya", "lots",
                                           "lot", "many", "romba", "rombo", "evlo", "evalo")}
_WHO_WORDS = {collapse_runs(w) for w in ("yaru", "yaaru", "yar", "yaar", "yarru", "who", "whom",
                                          "yaaruda", "yaruda")}
_THIRD_PERSON = {collapse_runs(w) for w in ("him", "her", "them", "avana", "avala", "avangala",
                                             "avanuku", "avaluku", "avangaluku", "avanukku", "avalukku")}


# --- talking ABOUT messages, not asking for a private chat ---------------
#   "Msg ye therila", "pogala msg", "Naan msg panre..varla", "PM dlt panninga"
#   -> a problem with messages; "Mes na enna", "Ena msg idk", "En text 😔"
#   -> asking what a message is; "Text here", "inga msg pannunga", "Msg on
#   panungaa vc laa" -> in the group itself. Never when a private word or
#   dm/pm/inbox is used together with a here-word, or "me" follows the DM word.
_MSG_PROBLEM = {collapse_runs(w) for w in (
    "therila", "theriyala", "theriyale", "terla", "therla", "varla", "varala", "varalai", "varale", "varalaye",
    "pogala", "pogalai", "pogale", "poga", "load", "loading", "dlt", "delete", "deleted", "delet", "deleat",
    "seen", "kaanom", "kanom", "missing", "bug", "problem", "issue", "error",
    "tired", "doubt", "doubte", "fail", "failed", "restrict", "restricted",
    "spam", "kidaikala", "kedaikala", "reach", "deliver", "delivered", "sent", "pending")}
_STRONG_PROBLEM = {collapse_runs(w) for w in ("dlt", "delete", "deleted", "delet", "deleat", "seen", "spam",
                                             "restrict", "restricted", "bug", "error")}
_MEANING = {collapse_runs(w) for w in ("na", "nna", "nu", "means", "meaning", "mean")}
_WHAT_Q = {collapse_runs(w) for w in ("ena", "enna", "yenna", "what", "wat")}
_WHOSE = {collapse_runs(w) for w in ("en", "un", "unga", "ennoda", "unnoda", "avan", "ava", "avanga", "his", "her")}
_HERE = {collapse_runs(w) for w in ("here", "inga", "ingae", "inge", "ingaye", "ingaiye", "group", "grp", "gc",
                                    "vc", "voice", "gp")}
_HERE_ANCHORS = {"msg", "text", "add"}


def about_messages(text):
    toks = [canonical(t) for t in split_glued(*merge_split_anchors(tokenize(text)))[0]]
    c = [collapse_runs(t) for t in toks]
    has_req = any(t in _REQUEST_VERBS or tag_of(t) == "REQUEST" for t in toks)
    private = any(_anchor_base(t) in ("dm", "pm", "inbox", "private", "personal", "whatsapp")
                  or x in ("thaniya", "pvt", "secret", "separate", "outside") for t, x in zip(toks, c))
    # "Please add me dm i m blocked": any "<DM word> me" makes it an ask
    if any(_anchor_base(t) and i + 1 < len(c) and c[i + 1] in _SELF_WORDS for i, t in enumerate(toks)):
        return None
    for i, t in enumerate(toks):
        base = _anchor_base(t)
        if not base:
            continue
        me_next = False
        strong = base in ("dm", "pm", "inbox")
        # a problem with messages: "Msg ye therila", "Naan msg panre..varla",
        # "PM dlt panninga"; a word BEFORE only right before and with no ask
        # ("pogala msg", but not "Thukkam varala yarana msg panugala")
        after = c[i + 1:i + 4]
        before = c[i - 1:i] if i > 0 and not has_req else []
        # dm/pm/inbox only with a clear problem word ("PM dlt panninga"),
        # not "Pm Varathu" (PM will come)
        probs = _STRONG_PROBLEM if strong else _MSG_PROBLEM
        if any(w in probs for w in after + before):
            return "message_problem"
        # what a message is: "Mes na enna", "Ena msg idk"; whose message:
        # "En text 😔" (a bare "Ena msg" stays an ask)
        if not me_next and not has_req and not strong and len(toks) <= 4 and (
                (i + 2 < len(c) and c[i + 1] in _MEANING and c[i + 2] in ("ena", "enna", "yenna"))
                or (i > 0 and c[i - 1] in _WHAT_Q and i + 1 < len(c))
                or (i > 0 and c[i - 1] in _WHOSE)):
            return "what_message"
        # in the group itself: "Text here", "inga msg pannunga", "Msg on
        # panungaa vc laa" (not "Hello guy here ... msg panunga")
        if base in _HERE_ANCHORS and not private and not any(
                w in _ADD_TARGETS or w in ("bf", "gf", "lover", "partner", "boyfriend", "girlfriend") for w in c) and (
                any(w in _HERE for w in c[i + 1:i + 5])
                or any(w in _HERE - {"here"} for w in c[max(0, i - 3):i])):
            return "in_group"
    return None

_AD_DESCRIBE = {collapse_runs(w) for w in ("is", "was", "um", "romba", "over", "super", "semma", "mokka",
                                           "worst", "nalla", "nala", "nallave", "thanga", "kevalam", "cringe",
                                           "funny", "awesome", "nice", "bore", "boring", "mathiri", "mari", "madhiri",
                                           "patha", "paatha", "pathen", "vanthuchu", "varuthu", "varum", "vara")}
_AD_WHICH = {collapse_runs(w) for w in ("unga", "antha", "intha", "entha", "every", "that", "this", "the",
                                        "an", "tv", "youtube", "yt", "insta")}

def innocent_reading(text):
    """Why a DM word here is harmless, or None. 'Msg in English', 'Neriya
    mssg', 'yaru msg uhh kaano', 'ping her', 'Contact him'."""
    toks = [canonical(t) for t in split_glued(*merge_split_anchors(tokenize(text)))[0]]
    raw = [collapse_runs(t) for t in tokenize(text)]
    # "Tag potu msg panuga bro", "Tag panni message", "Tag me only for dolis
    # msg": tag = mention me IN the group, then message there. Not when a
    # private word is also there ("tag pannu dm la vaa").
    _dm_me = any(_anchor_base(t) and i + 1 < len(toks) and collapse_runs(toks[i + 1]) in _SELF_WORDS
                 for i, t in enumerate(toks))
    if any(collapse_runs(t) in ("tag", "taag", "tagg", "mention") for t in raw[:4]) and not _dm_me and not any(
            _anchor_base(t) in ("dm", "pm", "inbox", "private", "personal", "whatsapp")
            or collapse_runs(t) in ("thaniya", "pvt", "secret", "separate") for t in toks):
        return "tag_in_group"
    about = about_messages(text)
    if about:
        return about
    found = None
    for i, tok in enumerate(toks):
        if not _anchor_base(tok):
            continue
        after = toks[i + 1:i + 3]
        if any(a in _REQUEST_VERBS or tag_of(a) == "REQUEST" or collapse_runs(a) in _SELF_WORDS
               or collapse_runs(a).startswith(("panuv", "pannuv", "anupuv", "anuppuv"))
               for a in after):
            return None                       # "msg pannunga", "msg me", "msg pannuvinga": an ask
        nxt = collapse_runs(toks[i + 1]) if i + 1 < len(toks) else ""
        prev = collapse_runs(toks[i - 1]) if i > 0 else ""
        if _anchor_base(tok) == "add" and (nxt in _AD_DESCRIBE or prev in _AD_WHICH) and not any(
                canonical(t) in _REQUEST_VERBS or tag_of(canonical(t)) == "REQUEST" or collapse_runs(t) in _SELF_WORDS
                for t in toks):
            found = "advert"                  # "Rakul preet ad is awesome", "Unga ad romba over", "Entha ad um ilama"
        elif _anchor_base(tok) == "personal" and nxt in ("feling", "felings", "life", "visayam", "vishayam"):
            found = "personal_topic"          # "Personal feeling ah ka"
        elif nxt == "in" and i + 2 < len(toks) and collapse_runs(toks[i + 2]) in _LANG_WORDS:
            found = "language"                # "Msg in English"
        elif prev in _MANY_WORDS:
            found = "many_messages"           # "Neriya mssg"
        elif nxt in _THIRD_PERSON or (_anchor_base(tok) not in _STRONG_ANCHORS and re.search(
                r"\b(contact|ping|msg|message|text|txt)\w*\s+@\w", text.lower())):
            found = "someone_else"            # "ping her", "Contact him"
        elif any(collapse_runs(t) in _WHO_WORDS for t in toks[max(0, i - 3):i + 4]):
            # "yaru 1st pm pandrangalo..." = WHOEVER does it: an invitation
            if any(collapse_runs(t).endswith("lo") and collapse_runs(t).startswith(("pan", "pand", "anup"))
                   for t in toks[i + 1:i + 3]):
                return None
            found = "who_question"            # "yaru msg uhh kaano"
        else:
            return None                       # any other DM word: not covered
    return found


# --- "add me" answering an invite to join something ---------------------
# Vishnu: "yaaralam singing competition varinga?" -> Madan: "enna add
# pannu" = add me to the competition, not "add me as a friend". Only for
# messages whose ONLY DM word is "add", and only when the replied-to message
# (or what other people said in the last 2 minutes) invites people to join.
_JOIN_WHO = ("yaru", "yaar", "yaaru", "yaarum", "yaaralam", "yaralam", "yarelam", "yarellam", "who", "anyone",
             "any1", "evlo", "ethana", "interested", "intrested", "join", "joining", "varinga", "varingala",
             "vareengala", "varuvinga", "varuveenga", "ready", "venum", "venuma", "need", "wanted", "aal", "aalu",
             "members", "players", "player", "slot", "slots", "list", "name", "names", "register")
_JOIN_WHAT = ("competition", "compitition", "contest", "game", "games", "match", "team", "tournament",
              "tourney", "quiz", "group", "grp", "gc", "vc", "voice", "singing", "song", "dance", "debate",
              "cricket", "football", "bgmi", "pubg", "freefire", "ff", "ludo", "chess", "squad", "batch",
              "class", "course", "event", "program", "show", "trip", "tour", "party", "list", "poll", "channel")

_ADD_TARGETS = {collapse_runs(w) for w in ("girl", "girls", "gals", "aunty", "aunties", "ladies", "lady", "ponnu",
                                           "ponnunga", "ponuga", "female", "females", "women", "akka", "sis",
                                           "housewife", "single", "baby", "babe", "darling", "chellam", "dear")}


def only_add_ask(text):
    toks = [canonical(t) for t in split_glued(*merge_split_anchors(tokenize(text)))[0]]
    bases = {_anchor_base(t) for t in toks if _anchor_base(t)}
    # "girls add pannunga" is never about a competition
    if any(collapse_runs(t) in _ADD_TARGETS for t in toks):
        return False
    return bases == {"add"}


def is_join_invite(context_text):
    if not context_text:
        return False
    w = [collapse_runs(t) for t in tokenize(context_text)]
    who = any(x in {collapse_runs(j) for j in _JOIN_WHO} or x.startswith(("yaar", "yaru", "varing", "varee"))
              for x in w)
    what = any(x in {collapse_runs(j) for j in _JOIN_WHAT} for x in w)
    return who and what


# --- reply that scolds / questions someone who asked for DMs -------------
#   "House wife erukingala"  <- "Enna dash ku p..mm panna"  (what for?)
#   "Thaniya irukura girls and aunties vangaa" <- "Elei ... kekura yaru la nee"
# The replied-to message is itself a DM / dating ask, and the reply only
# questions or mocks it: no "me" after the DM word, no come/talk-to-me ask.
_SCOLD = {collapse_runs(w) for w in (
    "enna", "ena", "yen", "yenda", "enda", "why", "ethuku", "ethukku", "edhuku", "yethuku", "yaru", "yaaru",
    "yaarda", "yaruda", "nee", "ne", "kekura", "kekkura", "kekura", "solra", "solura", "dash", "loosu", "lusu",
    "venum", "venuma", "thevaiya", "theva", "shame", "chi", "cha", "kevalam", "kevalama", "pathetic", "seri",
    "elei", "dei", "da", "podaa", "poda", "po", "report", "admin", "block")}


def scolds_asker(parent_text, text):
    if not parent_text or not text:
        return False
    parent_ask = is_strong_ask(parent_text) or is_asking_around(parent_text)
    if not parent_ask:
        # "Thaniya irukura girls and aunties vangaa", "House wife erukingala"
        pw = [collapse_runs(t) for t in tokenize(parent_text.lower().replace("house wife", "housewife"))]
        parent_ask = any(w in _ADD_TARGETS or w.startswith(("housewi", "aunt", "girl")) for w in pw) and any(
            w.startswith(("vang", "vaang", "iruk", "eruk", "avail", "ping", "thaniya", "msg", "dm", "pm",
                          "inbox", "pes", "chat")) for w in pw)
    if not parent_ask:
        try:
            import blocklist as _bl
            parent_ask = bool(_bl.check_text(parent_text)[1] & {"relationship_dating", "sexual"})
        except Exception:
            parent_ask = False
    if not parent_ask or asks_for_me(text) or is_direct_ask(text):
        return False
    toks = [canonical(t) for t in split_glued(*merge_split_anchors(tokenize(text)))[0]]
    c = [collapse_runs(t) for t in toks]
    for i, t in enumerate(toks):
        if _anchor_base(t) and i + 1 < len(c) and c[i + 1] in _SELF_WORDS:
            return False                     # "... dm me" is an ask whatever came before
    return sum(1 for w in c if w in _SCOLD) >= 1


# ---- short direct asks the score misses (reported from the group) ----
def _flat(text):
    """lowercase words only, doubled letters collapsed: "Addd chtt" -> "ad cht"."""
    text = unicodedata.normalize("NFKD", text or "").lower()
    text = re.sub("[\u0300-\u036f]", "", text)
    return " ".join(re.findall(r"[a-z]+", re.sub(r"([a-z])\1+", r"\1", text)))


# "Ibx meg", "Added chat me": only when that is the whole message
_PING_RE = re.compile(
    r"(?:(?:pls|plz) )?(?:"
    r"(?:ibx|inbox|ib) (?:meg|msg|mesage|me|pm)"
    r"|(?:ad|aded) (?:cht|chat) me"
    r"|(?:ad|aded) me (?:to |in )?(?:cht|chat)"
    r"|(?:hey )?fel fre to (?:dm|msg|mesage|pm|text|ping)"
    r"|(?:(?:ad|aded) ){1,4}me"                      # "Added add me"
    r"|this (?:cht|chat) se"                         # "This chat see"
    r")(?: (?:me|pls|plz|pa|da|bro|pannu|panunga))*")
# "thaniya pesunga stickers tharen": offering something for a private talk
_PRIVATE_OFFER_RE = re.compile(
    r"\bt(?:h)?aniyah?a? pes\w*\b.*\bthar(?:a|e|en|an|uven|uva|om)\b(?! mat)")
# "...msgpodu stikerss tharah": message me and I'll give stickers. Words are
# often run together, so no word boundary before "msg"
_MSG_FOR_STICKERS_RE = re.compile(
    r"(?:msg|mesage|dm|pm) ?(?:podu|podunga|panu|panunga|anupu|anupunga)\w*\b.*"
    r"\bstic?k(?:er|ar)s? ?thar(?:a|ah|e|en|an|uven|uva|om)\b(?! mat)")
# "Adduh pannirkah mzghpodunga pesnuh": I've added you, message me to talk
_ADDED_MSG_ME_RE = re.compile(
    r"\baduh? ?panir[a-z]* ?(?:msg|mzgh?|mesage)"
    r"|(?:msg|mzgh?|mesage) ?(?:podu|podunga|panu|panunga)\b.*\bpes(?:n|an|alam)")
# "Addddedede pannuvegala sister": "add pannuvingala" stretched out
_STRETCHED_ADD_RE = re.compile(
    r"a(?:ded)(?:ed|e|de)* ?panu(?:v[ei]n?gala|ngala)(?: (?:sister|sis|bro|pls|plz|ena|enaya))*")
# "msgeee poduu enakuuaded ungaa": message me, I added you
_MSG_ME_RE = re.compile(
    r"(?:(?:pls|plz) )?(?:msg|msge|dm|pm) (?:podu|podunga|panu|panunga) (?:enaku|enakum|enak)?"
    r" ?(?:(?:ad|aded) ?(?:unga|ungala|unaku)?)?(?: (?:pls|plz|pa|da))*")
_MSG_ME_NEEDS_RE = re.compile(r"enak|aded|enakuaded")
# "Send hi pvt"
_SEND_HI_RE = re.compile(
    r"\b(?:send|sent|snd|say|ping|type|drop) (?:a |me )?(?:hi|hai|hy|helo) (?:(?:in|on|to) )?(?:my )?"
    r"(?:pvt|private|pv|pm|dm|inbox|ib)\b"
    # "Say hi in my chat"
    r"|\b(?:say|ping|type|drop) (?:a )?(?:hi|hai|hy|helo) (?:(?:in|on|to|at) )?my (?:cht|chat)\b")
# "Cht pogla", "va chat polam": shall we go to private chat
_GO_CHAT_RE = re.compile(
    r"(?:(?:va|vanga|hi|hey|nama|namba|oru) )*(?:(?:private|pvt) )?(?:cht|chat) (?:ku )?"
    r"po(?:g|ga)?la(?:m|ma)?(?: (?:va|ah|pa|da|sis|bro|pls|plz|ungaluku))*")
# "vanga ya banana katuran": sexual come-on
# talk about someone else saying it, not an ask: "did he say hi in my chat"
_NOT_AN_ASK_RE = re.compile(
    r"\b(?:did|why|who|when|he|she|they|i|naan|nan|wil|would|stop|dont|don|not|never|no|avan|ava|yen|yaru)\b")
_SEXUAL_SHOW_RE = re.compile(r"\bbanana ?(?:katu?r(?:a|e)n|katava|katatuma|kamikava|kamikren)\b(?! nu\b)")
# "9 inches pakkanuma guys": offering to show himself. Only when the size is
# followed straight away by see/want, so "9 inch pizza venuma" is left alone.
_WHO = r"(?:guys|girls|ladies|aunty|auntys|akka|ponunga|yarukavathu)"
_FILL = r"(?:hi|hey|dei|my|en|enoda|enoda|da|di|ya|pa|bro|sis|pls|plz|dm|pm|" + _WHO + r")"
_SIZE = r"(?:[5-9]|1[0-2]|nine|onbathu|ombathu) ?inch(?:es|s)?(?: (?:ah|iruku))*"
_SEE = (r"par?k(?:anuma|anum a|a?riya|a?ringala|a?rengala|uriya|uringala|urengala|"
        r"iriya|iringala|irengala|a venuma|a asaya|a asaiya)")
_SIZE_SEE_RE = re.compile(rf"(?:{_FILL} )*{_SIZE} {_SEE}(?: {_FILL})*")
# "venuma" alone could be a phone or a pipe, so it needs someone it is said to
_SIZE_WANT_RE = re.compile(rf"(?:{_FILL} )*{_SIZE} (?:venuma|venum ah)(?: {_FILL})*")
_WHO_RE = re.compile(rf"\b{_WHO}\b")


def _size_offer(text):
    # _flat drops digits, so this keeps them
    plain = unicodedata.normalize("NFKD", text or "").lower()
    plain = re.sub("[\u0300-\u036f]", "", plain)
    plain = " ".join(re.findall(r"[a-z0-9]+", re.sub(r"([a-z])\1+", r"\1", plain)))
    return bool(_SIZE_SEE_RE.fullmatch(plain)
                or (_SIZE_WANT_RE.fullmatch(plain) and _WHO_RE.search(plain)))


# "Any open mind ladies around omr"
_OPEN_MINDED_RE = re.compile(
    r"\bany ?(?:one )?open ?mind(?:ed)? (?:ladies|lady|girls?|aunty|female|women|woman|couples?|ponunga)\b")
# "Any teen girl for love": looking for a partner
_PARTNER_CALL_RE = re.compile(
    r"\bany ?(?:one )?(?:\w+ ){0,2}?(?:girls?|boys?|ponu|aunty|female|male|f|m) "
    r"(?:\w+ )?(?:for|4) (?:love|luv|lov|dating|date|relationship|romance|night)\b")


# "I want tamil aunty for chatting", "aunty venum chat panna"
_WHO = r"(?:aunty|aunties|anty|girls?|gf|bf|female|ponu|boys?|housewife)"
_WANT_CHAT_RE = re.compile(
    r"\b(?:want|ned|loking for) (?:(?:a|an|any|one|tamil|some) ){0,3}" + _WHO +
    r" (?:(?:for|to) )?(?:chat|chating|talk|talking)\b(?! (?:team|gpt|app))"
    r"|\b" + _WHO + r" (?:venum|vena?um) (?:chat|pesa|pesu)\w*"
    r"|\b(?:chat pana|chating pana|pesa) (?:\w+ )?" + _WHO + r" venum\b")
_NOT_WANTED_RE = re.compile(r"\b(?:don t|dont|not|no|never)\b")


# "chat pogala" alone can mean "shall we go to chat?" or "chat isn't moving"
_BARE_CHAT_RE = re.compile(r"(?:cht|chat) po(?:g|ga)?la")
_QUIET_CHAT_RE = re.compile(
    r"\b(?:ded|dead|slow|bore|boring|mok?a|silent|amaidhi|amaithi|yarum|yaarum|no one|nobody|"
    r"pesala|pesamatrang\w*|pesa matrang\w*|msg varala|run agala|group|grp|gc|net|network|server)\b")
_FLIRTY = "👀✨🌷🌹😘😍🥰😉😜🙈💕💋😏🫣❤"
# what people say when they are getting to know someone to take them private
_APPROACH_RE = re.compile(
    r"\b(?:u|ur|your|unga|un) (?:name|age|from|place|per|peru)\b"
    r"|\b(?:are |r )?(?:u|you) single\b|\bsingle ah\b|\basl\b"
    r"|\bhi (?:dear|da chelam|chelam|baby|sweety|cutie)\b|\bpvt\b|\bdm\b")


def chat_invite_in_context(text, replied_to_other, nearby_texts, own_recent=()):
    """For a bare "chat pogala": read the situation the way a person would."""
    if any(_QUIET_CHAT_RE.search(_flat(t)) for t in nearby_texts if t):
        return False                              # talking about a quiet chat
    if replied_to_other:                          # said to one person
        return True
    if any(c in text for c in _FLIRTY):
        return True
    for earlier in own_recent:                    # what this member did just before
        flat = _flat(earlier)
        if _APPROACH_RE.search(flat) or _BARE_CHAT_RE.fullmatch(flat):
            return True                           # getting personal, or asking again
    return False


# "pesalama", "free ah irukingala": friendly on their own, so a stronger clue
# is needed than just replying to someone
_SOFT_TALK_RE = re.compile(
    r"(?:(?:nama|namba|nenga|ni) )?(?:pesala(?:m|ma)?|fre ah?(?: (?:iruka|irukiya|irukingala|irukengala))?)"
    r"(?: (?:va|pa|da|bro|sis))*")


def talk_invite_in_context(text, own_recent=()):
    if any(c in text for c in _FLIRTY):
        return True
    return any(_APPROACH_RE.search(_flat(t)) for t in own_recent)


def direct_solicit(text):
    """"dm" (mute), "sexual" (mute), "dating" (warn), "maybe_chat" or None."""
    flat = _flat(text)
    if _SEXUAL_SHOW_RE.search(flat) or _size_offer(text):
        return "sexual"
    if _BARE_CHAT_RE.fullmatch(flat):
        return "maybe_chat"                           # needs the situation
    if _SOFT_TALK_RE.fullmatch(flat):
        return "maybe_talk"
    sent_hi = _SEND_HI_RE.search(flat)
    if _GO_CHAT_RE.fullmatch(flat) or (
            sent_hi and not _NOT_AN_ASK_RE.search(flat[:sent_hi.start()])) or (
            _MSG_ME_RE.fullmatch(flat) and _MSG_ME_NEEDS_RE.search(flat)):
        return "dm"
    if (_PING_RE.fullmatch(flat) or _PRIVATE_OFFER_RE.search(flat)
            or _MSG_FOR_STICKERS_RE.search(flat)
            or _ADDED_MSG_ME_RE.search(flat) or _STRETCHED_ADD_RE.fullmatch(flat)):
        return "dm"
    wanted = _WANT_CHAT_RE.search(flat)
    if _PARTNER_CALL_RE.search(flat) or _OPEN_MINDED_RE.search(flat) or (
            wanted and not _NOT_WANTED_RE.search(flat[:wanted.start()])):
        return "dating"
    return None


# "Yaara bro gay nu soldra": asking or reporting who is calling whom that
_QUOTED_INSULT_RE = re.compile(
    r"\b(?:yar|yara|yaru|yarda|yarapa|ena|yena|enaya|avan|ava|ivan|iva|avanga)\b"
    r".*\b(?:nu|nnu) (?:sol(?:ra|ran|ranga|raru|dra|dran|dranga|riya|ringa|lura|luran)|son(?:a|an|anga|inga))\b")


def is_quoting_insult(text):
    return bool(_QUOTED_INSULT_RE.search(_flat(text)))


# "naan msg anupirunthen" (I had sent a msg), "msg paakala" (didn't see it):
# talk about a message, not a request. Only when that is the whole message.
_MSG_TALK_RE = re.compile(
    r"(?:(?:naan|nan|na|njan|en|ungaluku|unaku) )?(?:oru )?(?:msg|mesage) "
    r"(?:paakala|pakala|paakale|pakale|anupirunth?en|anupi irunth?en|ayachirunu)")


# "ithana per dm panringale da" (so many people are DMing!): a remark about
# others, unless the message also asks for something
_HOW_MANY_DM_RE = re.compile(
    r"\b(?:ithana|ithanai|athana|ethana|evlo|evalo|yevlo|ivlo|avlo) (?:per|peru|peruda|pasanga)\b"
    r".*\b(?:dm|msg|pm|mesage) ?pan(?:ringale|uringale|reengale|rangale|uranga|urangale|ranga|ringa)\b")
_ASKS_RE = re.compile(r"\b(?:panunga|panu|anupunga|anupu|enaku|enakum|va|vanga)\b")


def is_msg_talk(text):
    flat = _flat(text)
    if _MSG_TALK_RE.fullmatch(flat):
        return True
    return bool(_HOW_MANY_DM_RE.search(flat) and not _ASKS_RE.search(flat))

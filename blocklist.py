"""
Hardcoded, categorized blocklist. Checked first and deterministically,
before the learned classifier ever runs, because a learned model alone
can't reliably catch everything (and shouldn't have to, for words that are
never okay in this group regardless of context).

Deliberately EXCLUDED from this file: the pm/dm/msg/inbox "wants to talk
privately" category. Those words are too common and too context-dependent
for a hard blocklist, so that detection is left entirely to the learned
classifier in trainer.py / predict.py.

Also deliberately excluded: ambiguous English roots that have other common
meanings (ass, dick, gay) and Tamil words that are also ordinary/affectionate
terms (kunju/kunjukutty = "little one"), to avoid false positives.

check_text(text) -> (is_hit: bool, categories: set[str])
"""

import re
import unicodedata

# Checked FIRST, before any other category, and treated as maximum
# severity by bot.py: an immediate .delban (not .delwarn) plus a loud
# admin alert that also tells the human admin to report the account to
# Telegram directly and, depending on content, to local cybercrime
# authorities — bot action alone is not an adequate response to apparent
# sexual-abuse-of-a-minor solicitation, only a first line of defense.
SEVERE_EXPLOITATION_TERMS = {
    "rape", "raping", "raped", "rapist",
    "molest", "molesting", "molested", "molestation",
    "childporn", "child porn",
    # "cp" on its own is NOT here: as a bare token it's ordinary chat
    # (copy-paste, cricket "cp score", abbreviations) and this category is
    # an instant .delban + urgent alert. Only explicit CSAM-trading phrasing
    # around "cp" is listed, matched as whole words.
    "cp video", "cp videos", "cp link", "cp links", "cp vid", "cp vids",
    "cp collection", "cp sell", "cp selling", "cp available",
}

CATEGORIES = {
    "severe_exploitation": set(SEVERE_EXPLOITATION_TERMS),
    "sexual": {
        "sex", "sexy", "porn", "pornography", "nude", "nudee", "boobs",
        "booby", "penis", "pussy", "dick", "ass", "buttocks", "fingering",
        "foreplay", "masturbation", "lick", "kiss", "fucking", "fucked",
        "fuck", "motherfucker", "incest", "bdsm", "gangbang",
        "cuckold", "cuck", "bisex", "dildo", "whore", "hoe", "blowjob",
        "bikini", "tits", "video call vanga",
    },
    "relationship_dating": {
        # "wife" is NOT here on its own ("unnga wife thambi" = your wife's
        # brother, "en wife samayal"): only in swap/share/contact ads, see
        # is_dating_pair
        # "darling" is NOT here on its own: "Vijay darling" fan talk is chat.
        # Pet names warn when said to someone flirting (is_pet_flirt below).
        "hookup", "hookups", "fwb",
        # "married" only in personals-ad phrases ("married woman", "married
        # guy here"): "Recently married and moved here" is normal chat.
        "married woman", "married women", "married guy", "married man",
        "married men", "married here", "married aunty", "married girl",
        "married lady", "married ladies", "married couple", "married cpl",
        "m married", "f married",
        # Tamil / other target words ("married ponnuga irukingla" = asking
        # around for married women); "ponnu" also matches ponnuga/ponnunga
        "married ponnu", "married ponu", "married ponnunga", "married akka",
        "married female", "married females", "married pen", "married penn",
        "married aunties", "married wife", "married wifes",
        # "baby" only in flirting phrases: "baby ku kal vali" is a real baby.
        "hi baby", "hii baby", "hey baby", "baby vc", "baby vaa", "baby va",
        "my baby", "baby dm", "baby pm", "baby msg", "come baby", "sweet baby",
        # "housewife", "available", "bhabhi", "virgin" are NOT here on their
        # own: "en amma housewife", "Is he available?", "Doctor available
        # tomorrow", "virgin mobile" are ordinary chat. They warn only next to
        # a dating/contact word (is_dating_pair below).
        "milf",
        "couple exchange", "item irukingla", "personal ah pesalam",
        "real meet me", "secret ah pesalam", "secret chat",
        "outside pesalam",
        # swinger / couple-swap personals-ad slang ("cpls" = couples,
        # "swp" = swap, "single f/m" = single female/male looking to join
        # a couple) — none of this overlaps ordinary friend-group chat,
        # so plain single-word/phrase matching is safe here.
        # "cpl" stays: real ads use the singular ("Real cpl here",
        # "CPL to CPL", "c-p-l"). The innocent "cpl of days/hours" (= a
        # couple of) is stripped out first by _SAFE_PHRASES_RE below.
        "cpls", "cpl", "swinger", "swingers", "threesome", "3some",
        "swp cpls", "swap cpls", "couple swap", "cpl swap", "bi cpl",
        "single f", "single m", "mfm", "fmf",
    },
    "gender_orientation": {
        "gayboy", "les", "lesbian", "shemale", "trans",
        # group policy: plain "gay" is also warned (Group Help banned it too)
        # "gays" alone is NOT here: "Hi gays" / "What gays" is a typo for
        # "guys". It warns only next to an 18+ word (is_context_hit below).
        "gay",
        # restored: removed by mistake in the 04-Oct update
        "aravaani", "bisexual", "lesbians", "transgender",
        # same policy as bare "trans": these are one token, "trans" alone isn't
        "transgirl", "transboy", "trans girl", "trans boy", "transgirls", "transboys",
    },
    "tamil_abusive": {
        "punda", "pundai", "koothi", "koodhi", "oombu", "oombi", "mayiru",
        "thevidiya", "thevudiya", "tevadiya", "munda", "baadu",
        # more spellings seen in the group
        "thevadiya", "thevdiya", "thevudya", "thevidya", "tevdiya", "thevadia",
        "thevidia", "thevudia", "dhevidiya", "dhevadiya",
        # f-spelling of punda/pundai (exact words only: "fundamental" is safe)
        "funda", "fundai", "fundae", "fundaa",
        # restored: removed by mistake in the 04-Oct update
        "bastard", "bunda", "fucker", "gomma", "gommala", "gommalaka", "kandaroli", "lavade", "mairru", "mairu", "mayirandi", "olu maari", "olumaari", "ombuga", "ommala", "oompi", "punde", "tevudiya", "thayoli", "ungomma", "ungoppa", "ungoppan",
        "wathalaka", "okuren", "okanum", "ollu", "olu", "oluka", "oluthu",
        "ugomma", "vibachari", "avusari",
        # "avuthu" removed: also means "it'll happen" ("job avuthu")
    },
    "tamil_sexual_slang": {
        # "kunju" removed: it's an everyday affectionate word ("little
        # one"), per this file's own exclusion note at the top.
        "sunni", "sunniya", "junni", "jumni", "poolu", "nakku",
        # restored: removed by mistake in the 04-Oct update
        "kai adikuren", "kundi", "kundiadi", "kuthi", "nakkuren", "oolu", "oomba", "sappu", "umbu", "ஊம்ப", "ஊம்பு", "ஓக்காளி", "ஓத்தா", "ஓம்மால", "கையடி", "சப்பு", "புண்ட", "புண்டை", "பூலு", "பூல்", "பொச்சு", "முலை", "விந்து",
        "சுன்னி", "கூத்தி", "பூண்டை",
    },
    "clothing_body": {
        "bra", "panty", "jatti", "jatty", "jaddi", "jattiya",
        # "jetty" = jatti (inner wear) here, but also a pier ("Marina jetty"):
        # only in body phrases
        "jetty smell", "jetty potu", "jetty kalate", "jetty kalati", "akka jetty",
        "aunty jetty", "un jetty", "unga jetty", "jetty pic", "jetty photo",
        "jetty kaatu", "jetty color", "jetty colour", "jettiya",
    },
    # "service" / "paid" alone are ordinary ("bike service", "paid review",
    # "bill paid"); they warn only in a paid-service ad (is_context_hit)
    "service_paid": set(),
    "scam": set(),
    # group rule 3: never call a member "Fake ID" -> .delmute 3h (bot.py)
    "fake_id_accusation": {
        "fake id", "fake ids", "fakeid", "fakeids", "fake idu", "fake ida",
        "fake account", "fake acc", "fake accnt", "fake profile",
        "ஃபேக் ஐடி", "பேக் ஐடி", "fake ஐடி",
    },
    # swapping (18+) groups -> .delmute 3h (bot.py)
    "group_exchange": {
        "group exchange", "grp exchange", "groups exchange", "grps exchange",
        "exchange group", "exchange grp", "exchange groups", "group xchange",
        "grp xchange",
    },
    # caste words alone are ordinary ("jaathi veri vendam" = no casteism);
    # they warn only with an insult / low-high word (is_context_hit)
    "caste_hate": set(),
}


# --- Learned 21-Oct-2026 ---------------------------------------------------
# English: from two public profanity lists (github.com/dsojevic/profanity-list
# severity 3-4, github.com/coffee-and-fun/google-profanity-words). Every word
# was checked against 84k real words (Tamil dataset comments marked "not
# offensive", this group's history, the Dakshina Tamil word list) through the
# same matcher check_text uses; words that hit real chat were left out
# ("damn", "hell", "anal" = அனல், "kum" = -kum ending, "cok" ~ "cook",
# "paki" ~ "pakki", "semen" ~ "semmeen", "pawn", "jerk", "knob", "xxx" ...).
# Tamil/Tanglish: words the Tamil offensive dataset (DravidianCodeMix) shows
# almost only in offensive comments. Mild banter ("loosu", "mokka", "naai",
# "komali", "potta") is NOT added: in a friend group that is chat.
_LEARNED = {
    "sexual": {
        "1 man 1 jar", "1m1j", "1man1jar", "2 girls 1 cup", "2g1c", "2girls1cup", "4r5e",
        "acrotomophile", "acrotomophilia", "alabama hot pocket", "alabama tuna melt",
        "alaskan pipeline", "algophile", "algophilia", "anilingus", "anus", "apotemnophile",
        "apotemnophilia", "arrse", "auto erotic", "autoerotic", "b00bs", "babeland", "baby batter",
        "baby gravy", "baby juice", "ball batter", "ball gag", "ball gravy", "ball kicking",
        "ball licking", "ball sack", "ball sucking", "ballbag", "ballcuzi", "ballgag", "ballsack",
        "bang bros", "bang bus", "bangbros", "bangbus", "bareback", "barely legal", "barenaked",
        "bastinado", "bbw", "beastial", "beastiality", "beastility", "beaver cleaver",
        "beaver lips", "beestiality", "bellesa", "bestial", "bestiality", "big breasts",
        "big knockers", "bimbos", "birdlock", "blonde action", "blonde on blonde action",
        "blow job", "blow your load", "blowjobs", "blue waffle", "bluewaffle", "blumpkin",
        "bondage", "boner", "boob", "boobie", "booobs", "boooobs", "booooobs", "booooooobs",
        "booty call", "breasts", "brown shower", "brown showers", "brunette action", "buceta",
        "bukkake", "bullet vibe", "bullet vibrator", "bung hole", "bunghole", "busty",
        "buttcheeks", "butthole", "buttmunch", "buttplug", "camel toe", "camgirl", "camslut",
        "camwhore", "canadian porch swing", "choad", "chocolate rosebud", "chocolate rosebuds",
        "chode", "cholerophile", "cholerophilia", "cialis", "circle jerk", "circlejerk", "cl1t",
        "claustrophile", "claustrophilia", "cleveland accordion", "cleveland hot waffle",
        "cleveland steamer", "clit", "clitface", "clitoris", "clits", "coimetrophile",
        "coimetrophilia", "cokmuncher", "coksucka", "collared", "collaring", "coochie", "coochy",
        "cooter", "coprolagnia", "coprophile", "coprophilia", "cornhole", "creampie", "cum",
        "cum shot", "cum shots", "cumbubble", "cumdumpster", "cumguzzler", "cumjockey", "cummer",
        "cumming", "cums", "cumshot", "cumshots", "cumslut", "cumtart", "cunilingus",
        "cunillingus", "cunnie", "cunnilingus", "cyalis", "cyberfuc", "daterape", "ddlg",
        "deep throat", "deepthroat", "dendrophile", "dendrophilia", "dildos", "dinks", "dipsea",
        "dirsa", "dirty pillows", "dirty sanchez", "dishabiliophile", "dishabiliophilia",
        "dog style", "doggie style", "doggiestyle", "dogging", "doggy style", "doggystyle",
        "dolcett", "domination", "dominatrix", "domme", "dommes", "donkey punch", "donkeyribber",
        "doochbag", "double dong", "double penetration", "dp action", "dry hump", "dutch rudder",
        "dystychiphile", "dystychiphilia", "ecchi", "edgeplay", "ejaculate", "ejaculated",
        "ejaculates", "ejaculating", "ejaculatings", "ejaculation", "ejakulate", "electroplay",
        "emetophile", "emetophilia", "erotic", "erotism", "escort", "eskimo trebuchet", "felatio",
        "felch", "felching", "fellate", "fellating", "fellatio", "feltch", "female squirting",
        "femdom", "figging", "finger bang", "fingerbang", "fingerbanging", "fingered", "fisted",
        "fisting", "foot fetish", "foot job", "footjob", "french rudder", "frolicme", "frottage",
        "frotting", "futanari", "g spot", "gangbanged", "gangbangs", "gaybob", "gaydo", "gaysex",
        "gaywad", "genitals", "genitorture", "gerontophile", "gerontophilia", "girl on top",
        "goatcx", "goatse", "gokkun", "golden shower", "golden showers", "gooch", "goregasm",
        "grope", "hand job", "handjob", "hardcoresex", "hentai", "heshe", "hippophile",
        "hippophilia", "hoare", "hoer", "homoerotic", "hooker", "hore", "horniest", "horny",
        "hotsex", "humping", "intercourse", "jack off", "jackoff", "jailbait", "jerk mate",
        "jerk off", "jerkmate", "jism", "jiz", "jizm", "jizz", "juggs", "kennebunkport surprise",
        "kentucky klondike", "kentucky tractor puller", "kinbaku", "kinkster", "kinky", "kiunt",
        "knobbing", "knobed", "knobjocky", "knobjokey", "kondums", "kooch", "kumer", "kummer",
        "kumming", "kums", "kunilingus", "kynophile", "kynophilia", "labia",
        "leather straight jacket", "lemon party", "lemonparty", "leningrad steamer", "literotica",
        "lovemaking", "lusting", "m45terbate", "ma5terb8", "ma5terbate", "male squirting",
        "master bate", "masterb8", "masterbat3", "masterbate", "masterbation", "masterbations",
        "masturbate", "meat spin", "meatspin", "menage a trois", "menages a trois", "menophile",
        "menophilia", "mexican pancake", "milwaukee blizzard", "minge", "missionary position",
        "mississippi birdbath", "mound of venus", "mr hands", "mrhands", "muff", "muff diver",
        "muff diving", "muffdiver", "muffdiving", "mvtube", "n1gga", "n1gger", "nambla", "nawashi",
        "necrophile", "necrophilia", "nimpho", "nimphomania", "nimphomaniac", "nipple",
        "nipple clamp", "nipple clamps", "nipples", "nob jokey", "nobjocky", "nobjokey",
        "nsfw images", "nudity", "nutsack", "nutten", "nympho", "nymphomania", "nymphomaniac",
        "octopussy", "omorashi", "one cup two girls", "one guy one jar", "one jar one man",
        "one man one jar", "only fans", "onlyfans", "orgasim", "orgasims", "orgasmic", "orgasms",
        "orgy", "p0rn", "paedo bear", "paedobear", "paedophile", "paedophilia", "pain slut",
        "painslut", "panamanian petting zoo", "panooch", "panties", "parthenophile",
        "parthenophilia", "peckerhead", "pedo bear", "pedobear", "pedophile", "pedophilia",
        "pegging", "phagophile", "phagophilia", "phonesex", "pimpis", "poinephile", "poinephilia",
        "pole smoker", "polesmoker", "ponyboy", "ponygirl", "ponyplay", "poof", "poon", "poonani",
        "poonany", "poontang", "poop chute", "poopchute", "pornhub", "porno", "pornos",
        "prince albert piercing", "proctophile", "proctophilia", "pron", "pthc", "pube", "pubes",
        "punanny", "punany", "pusies", "pusse", "pussi", "pussies", "pussylicking", "pussys",
        "pusy", "queaf", "queef", "quim", "raging boner", "ramen yarmulke", "renob",
        "reverse cowgirl", "rhabdophile", "rhabdophilia", "rhypophile", "rhypophilia", "rimjaw",
        "rimjob", "rimming", "rusty trombone", "santorum", "scatophile", "scatophilia", "schlong",
        "scissoring", "seplophile", "seplophilia", "sexo", "shag", "shagger", "shaggin",
        "shagging", "shaved beaver", "shibari", "shlong", "shota", "shrimping", "skank", "skeet",
        "skittle harvest", "skittles harvest", "slut", "slutbag", "sluts", "smut", "snowballing",
        "sodomise", "sodomist", "sodomize", "sodomy", "splooge", "splooge moose", "spooge",
        "spread legs", "spunk", "strap on", "strapon", "strappado", "suicide girls",
        "sultry women", "t1tt1e5", "t1tties", "taphephile", "taphephilia", "teets", "thanatophile",
        "thanatophilia", "throating", "throbbing boner", "thumbzilla", "tit", "titt", "tittie5",
        "titties", "titty", "topless", "traumatophile", "traumatophilia", "tribadism", "tribbing",
        "tub girl", "tubgirl", "twink", "two girls one cup", "upskirt", "urethra play", "urophile",
        "urophilia", "v14gra", "v1gra", "va j j", "vagina", "venus mound", "viagra", "vibrator",
        "vjayjay", "vorarephile", "vorarephilia", "voyeur", "voyeurweb", "vulva", "wet dream",
        "wiitwd", "wolfbagging", "worldsex", "wrapping men", "wrinkled starfish", "xhamster",
        "xnxx", "xrated", "xtube", "xvideos", "xyrophile", "xyrophilia", "yaoi", "yellow shower",
        "yellow showers", "yiffy", "zippo cat", "zippocat", "zoophile", "zoophilia",
    },
    "tamil_abusive": {
        "5h1t", "5hit", "a55", "apeshit", "ar5e", "arse", "arsehole", "assbag", "assbandit",
        "assbanger", "assbite", "assclown", "asscock", "asscracker", "asses", "assface",
        "assfucker", "assfukka", "assgoblin", "asshat", "asshead", "asshole", "assholes",
        "asshopper", "assjacker", "asslick", "asslicker", "assmonkey", "assmunch", "assmuncher",
        "asspirate", "assshole", "asssucker", "asswad", "asswhole", "asswipe", "b17ch", "b1tch",
        "bampot", "bastardo", "bellend", "biatch", "big cock", "bitch", "bitcher", "bitchers",
        "bitches", "bitchin", "bitching", "black cock", "bollock", "bollocks", "bollok", "bollox",
        "bugger", "bullshit", "c0ck", "c0cksucker", "cawk", "clusterfuck", "cnut", "cock sucker",
        "cockbite", "cockburger", "cockface", "cockhead", "cockjockey", "cockknoker", "cockmaster",
        "cockmongler", "cockmongruel", "cockmonkey", "cockmunch", "cockmuncher", "cocknose",
        "cocknugget", "cocks", "cockshit", "cocksmith", "cocksmoker", "cocksuck", "cocksucked",
        "cocksucker", "cocksucking", "cocksucks", "cocksuka", "cocksukka", "cunt", "cuntface",
        "cunthole", "cuntlick", "cuntlicker", "cuntlicking", "cuntrag", "cunts", "cyberfuck",
        "cyberfucked", "cyberfucker", "cyberfuckers", "cyberfucking", "d1ck", "dickbag",
        "dickbeater", "dickface", "dickhead", "dickhole", "dickjuice", "dickmilk", "dickmonger",
        "dickslap", "dicksucker", "dickwad", "dickweasel", "dickweed", "dickwod", "dipshit",
        "dlck", "doosh", "douche", "douchebag", "duche", "dumbshit", "dumshit", "fannyfucker",
        "fatass", "fcuk", "fcuker", "fcuking", "fingerfuck", "fingerfucked", "fingerfucker",
        "fingerfuckers", "fingerfucking", "fingerfucks", "fistfuck", "fistfucked", "fistfucker",
        "fistfuckers", "fistfucking", "fistfuckings", "fistfucks", "fooker", "fucka", "fuckers",
        "fuckhead", "fuckheads", "fuckin", "fuckings", "fuckingshitmotherfucker", "fuckme",
        "fucks", "fucktard", "fucktards", "fuckwad", "fuckwads", "fuckwhit", "fuckwit", "fuckwits",
        "fuk", "fuker", "fukker", "fukkin", "fuks", "fukwhit", "fukwit", "fux", "fux0r", "gayass",
        "giant cock", "huge cock", "jackass", "kawk", "knobead", "knobend", "knobhead", "kock",
        "kunt", "kunts", "l3itch", "m0f0", "m0fo", "massive cock", "mo fo", "mof0", "mofo",
        "mothafuck", "mothafucka", "mothafuckas", "mothafuckaz", "mothafucked", "mothafucker",
        "mothafuckers", "mothafuckin", "mothafucking", "mothafuckings", "mothafucks", "motherfuck",
        "motherfucked", "motherfuckers", "motherfuckin", "motherfucking", "motherfuckings",
        "motherfuckka", "motherfucks", "muthafuckker", "mutherfucker", "nobhead", "numbnuts",
        "penisfucker", "phuck", "phuk", "phuked", "phuking", "phukked", "phukking", "phuks",
        "phuq", "piece of shit", "pigfucker", "pises", "pising", "pisof", "piss", "piss pig",
        "pissed", "pisser", "pissers", "pisses", "pissflap", "pissflaps", "pissin", "pissing",
        "pissoff", "pisspig", "scroat", "scrote", "sh1t", "shit bag", "shit bagger", "shit brain",
        "shit breath", "shit cunt", "shit eating", "shit face", "shit faced", "shit fit",
        "shit head", "shit heel", "shit hole", "shit house", "shit load", "shit pot",
        "shit spitter", "shit stain", "shitass", "shitbag", "shitbagger", "shitblimp", "shitbrain",
        "shitbreath", "shitcunt", "shitdick", "shite", "shiteating", "shitey", "shitface",
        "shitfaced", "shitfit", "shitfuck", "shitfull", "shithead", "shitheel", "shithole",
        "shithouse", "shitings", "shitload", "shitpot", "shits", "shitspitter", "shitstain",
        "shitted", "shitter", "shitters", "shittiest", "shitting", "shittings", "shity", "shiz",
        "shiznit", "smeg", "smegma", "son of a bitch", "throbbing cock", "thundercunt", "titfuck",
        "tittiefucker", "tittyfuck", "tittywank", "titwank", "tosser", "tw4t", "twat", "twathead",
        "twatlips", "twatty", "twunt", "twunter", "w00se", "wank", "wanker", "wanky", "whoar",
        # Tamil / Tanglish
        # "kai adi..." = masturbate (slang, every hit in the dataset was this)
        "kai adi", "kai adich", "kai adika", "kai adikk", "kaiadi", "கை அடிச்ச", "கை அடிக்க",
        "fap", "faps", "fapping", "fapped", "fapper",
        "soothu", "soothula", "soothule", "soothla", "soothai", "சூத்து", "சூத்துல",
        "otha", "oththa", "gotha", "badu", "devidiya", "dhevidiya",
        "தேவிடியா", "தேவுடியா", "கூதி", "வேசி", "மயிரு",
    },
    "caste_hate": {
        "beaner", "beaners", "boiolas", "buddha head", "buddhahead", "bulldyke", "butt pirate",
        "camel jockey", "camel jockies", "cameljockey", "cameljockies", "carpet muncher",
        "carpetmuncher", "chinc", "chink", "chinks", "chinky", "coons", "curry muncher",
        "currymuncher", "darkey", "darkie", "darkies", "darky", "doon coon", "dooncoon",
        "dune coon", "fag", "fagbag", "fagg", "fagging", "faggit", "faggitt", "faggot", "faggs",
        "fagot", "fagots", "fags", "fagtard", "fudge packer", "fudgepacker", "gaylord", "gaytard",
        "gook", "gook eye", "gookie", "gooks", "gooky", "heeb", "jigaboo", "jiggaboo", "jiggerboo",
        "kike", "kyke", "lesbo", "lezzie", "negro", "neonazi", "nig nog", "nigerian hurricane",
        "nigg3r", "nigg4h", "nigga", "niggah", "niggas", "niggaz", "nigger", "niggers", "niglet",
        "nignog", "petrol sniffer", "petrolsniffer", "pikey", "pikeys", "pnigerophile",
        "pnigerophilia", "pnigophile", "pnigophilia", "queerbait", "queerhole", "rag head",
        "rag heads", "raghead", "ragheads", "retard", "slant eye", "slanteye", "spearchucker",
        "spic", "spick", "spicks", "spics", "swamp guinea", "towel head", "towelhead", "tranny",
        "wet back", "wetback", "white power", "whitepower", "zipper head", "zipperhead",
    },
}
for _cat, _words in _LEARNED.items():
    CATEGORIES[_cat] |= _words

# Tamil slang roots with many suffix variants (sunniya, punduka, koothiya,
# etc.) — matched as a prefix rather than requiring an exact-word hit.
# Deliberately NOT used for ambiguous English roots or words with other
# legitimate meanings.
PREFIX_ROOTS = {
    # every ending of masturbate (+ common misspellings): masturbating,
    # mastrubation, masterbate, masturbation...
    "sexual": {"masturb", "mastrub", "masterba", "mastarba", "masturp", "mastub"},
    "tamil_abusive": {
        "punda", "pundai", "koothi", "koodhi", "oombu", "oombi", "mayiru",
        "thevidiya", "thevudiya", "tevadiya", "vibachari",
        "thevadiya", "thevdiya", "thevudya", "thevidya", "tevdiya", "dhevidiya",
        "dhevadiya", "fundai",
        # every spelling of thayoli seen in real data: thaiyoli, thaioli,
        # thaayoli, thayolli, thayolinga, thaaiyoligala...
        "thayol", "thaayol", "thaiyol", "thaaiyol", "thaiol", "thayool", "thaiyool",
        # "munda" is NOT a prefix root: it prefixes "mundanaal" (day
        # before yesterday). The exact word "munda" is still caught via
        # CATEGORIES above.
    },
    "tamil_sexual_slang": {
        "sunni", "poolu", "nakku",
        # restored root from the original list
        "kundiadi",
    },
}

# Emptied per explicit request — no emoji-based blocking.
EMOJIS = set()

_WORD_RE = re.compile(r"[a-zA-Z0-9]+|[஀-௿]+")

# Zero-width/formatting characters sometimes stuffed between letters to
# evade plain substring matching (ன​ொ​ன்​னி-style joiners, word joiners,
# bidi marks). Stripped out before anything else.
_ZERO_WIDTH_RE = re.compile(
    "[​-‏‪-‮﻿⁠-⁤­]"
)
# Combining marks used purely as decoration on top of a base Latin letter
# (not real diacritics in this group's languages), e.g. s̶t̶r̶i̶k̶e̶.
_COMBINING_RE = re.compile(r"[̀-ͯ]")


# small-capital letters NFKC leaves alone: "ᴛᴀᴍɪʟ ꜱᴇʟʟᴇʀ" -> "tamil seller"
try:
    from unicode_fold import fold as _fold_lookalikes   # table built from Unicode data
except Exception:                                       # file missing: still runs
    _fold_lookalikes = lambda t: t
_SMALL_CAPS = str.maketrans("ᴀʙᴄᴅᴇꜰɢʜɪᴊᴋʟᴍɴᴏᴘǫʀꜱᴛᴜᴠᴡʏᴢ", "abcdefghijklmnopqrstuvwyz")


def _normalize_unicode(text):
    """
    Folds "fancy font" unicode (fullwidth, mathematical bold/italic,
    circled/squared letters, etc.) and regional-indicator "flag" letters
    back down to plain ASCII, and strips zero-width/combining characters
    used to break up a word for evasion. This runs before tokenizing, so
    stylized or unicode-obfuscated text is matched the same as plain text.
    """
    if not text:
        return text

    # Regional indicator symbols (🇦-🇿) aren't touched by NFKC, so map
    # them back to A-Z explicitly first.
    out = []
    for ch in text:
        cp = ord(ch)
        if 0x1F1E6 <= cp <= 0x1F1FF:
            out.append(chr(ord("a") + (cp - 0x1F1E6)))
        else:
            out.append(ch)
    text = "".join(out)

    # NFKC folds most other decorative/lookalike unicode letter blocks
    # (fullwidth "ｈｅｌｌｏ", mathematical "𝐡𝐞𝐥𝐥𝐨"/"𝙷𝙴𝙻𝙻𝙾", circled
    # "Ⓗⓔⓛⓛⓔ", etc.) down to their plain ASCII equivalents.
    text = unicodedata.normalize("NFKC", text)
    text = text.translate(_SMALL_CAPS)
    text = _fold_lookalikes(text)            # every look-alike letter: "Ꭰм ме" -> "dm me"
    text = _ZERO_WIDTH_RE.sub("", text)
    text = _COMBINING_RE.sub("", text)
    return text


def _strip_digits(tok):
    return re.sub(r"\d+", "", tok)


def _collapse_runs(tok):
    # aaa -> a, dddd -> d  (letter-repetition evasion)
    return re.sub(r"(.)\1+", r"\1", tok)


# real words whose stretched-letter fold lands on a blocklist word:
# "less" -> "les" ("chance less" is not a slur)
_REAL_WORDS = {"less", "oothaa", "ootha", "oodha"}   # ஊதா (purple) is not "otha"


def _token_variants(tok):
    if tok in _REAL_WORDS:
        return {tok}
    variants = {tok}
    variants.add(_strip_digits(tok))
    variants.add(_collapse_runs(tok))
    variants.add(_collapse_runs(_strip_digits(tok)))
    return {v for v in variants if v}


def _merge_split_words(tokens, words):
    """
    Catches a blocklist word typed with punctuation/spaces/symbols between
    every letter ("r.a.p.e", "r a p e", "r&a&p&e") — the tokenizer already
    splits those into single-character tokens, since only alphanumerics
    are kept and everything else is a separator. This re-joins runs of
    single-character tokens and checks them against each word.
    Returns the set of words found this way.
    """
    found = set()
    # nothing to join unless 3+ one-letter pieces sit in a row
    if not re.search(r"(?:^|,)(?:[^,],){2}[^,](?:,|$)", ",".join(tokens)):
        return found
    i, n = 0, len(tokens)
    while i < n:
        matched = False
        for word in words:
            L = len(word)
            if L < 3 or i + L > n:
                continue
            candidate = tokens[i:i + L]
            if all(len(t) == 1 for t in candidate) and "".join(candidate) == word:
                found.add(word)
                i += L
                matched = True
                break
        if not matched:
            i += 1
    return found


def _short_piece_hit(tokens, words, roots=()):
    """"th e vu di ya" / "pu nd a": 2+ pieces of 1-2 letters in a row that
    join into a blocklist word (or start with a slang root)."""
    n = len(tokens)
    short = lambda t: len(t) <= 2 and t.isalpha()      # "s1" is a name/number, not a piece
    for i in range(n):
        if not short(tokens[i]):
            continue
        joined = tokens[i]
        for j in range(i + 1, min(n, i + 10)):
            if not short(tokens[j]):
                break
            joined += tokens[j]
            if len(joined) >= 5 and (_token_variants(joined) & words
                                     or any(joined.startswith(r) for r in roots)):
                return True
    return False


def _phrase_hit(term, lowered):
    """
    Multi-word Latin phrase match.

    Most phrases keep plain substring matching (so Tamil suffixes still
    match, e.g. "video call vanga" inside "video call vangala"). But a
    phrase whose LAST word is a single character ("single f", "single m")
    or which starts with a 1-2 letter abbreviation ("cp video") is
    matched on whole-word boundaries instead — otherwise "single m"
    matches "single match"/"single movie", and "cp video" would match
    inside unrelated words. "single f/" and "single f," still hit because
    "/" and "," aren't letters or digits.
    """
    words = term.split()
    if len(words[-1]) == 1 or len(words[0]) <= 2:
        return re.search(
            r"(?<![a-z0-9])" + re.escape(term) + r"(?![a-z0-9])", lowered
        ) is not None
    return term in lowered


# Innocent phrases removed before matching, so a blocklisted word inside
# them doesn't hit: "oru cpl of days" = "a couple of days".
_SAFE_PHRASES_RE = re.compile(
    r"(?<![a-z0-9])cpl\s+of(?![a-z0-9])"
    # "Soodhu Kavvum" / "Soothu kavum" is a Tamil film
    r"|(?<![a-z0-9])soo?[dt]h?u+m?\s+kav+u+m(?![a-z0-9])"
    # ஒத்த = "one / single": "nee oththa sollu sollu", "otha roova", "otha
    # paarvai". The swear "Otha mass da" has no counting word after it.
    r"|(?<![a-z0-9])o+t+h*t*h*a+\s+(?:sol+u\w*|va+rth\w*|pa+rv\w*|ro+[ov]a\w*|ru+pa\w*|ru+bai\w*|"
    r"a+l|na+l|kan+u|paiyan|ponn?u|pul+a|nimis\w*|thadav\w*|va+t+i|kai|kaal|ve+du|mara+m|"
    r"vartha\w*|var+u\w*|rasa|raja)(?![a-z0-9])")


# Disguised CSAM spam: "𝐃*𝐌 𝐅𝐎𝐑 𝐂𝐇!!𝐃 𝐏𝐑𝐎*𝐍", "ch1ld pr0n", "kids nudes".
# Split by whitespace first, strip symbols inside each chunk, undo leet
# ("!"/"1" -> i, "0" -> o) and repeated letters, then look for a child word
# followed (within 2 words) by a porn word as a WHOLE word, so
# "kids pronunciation" or "child video call" never match.
_CSAM_LEET = str.maketrans({"!": "i", "1": "i", "|": "i", "0": "o", "3": "e",
                            "4": "a", "@": "a", "$": "s", "5": "s", "7": "t"})
_CSAM_CHILD = {"child", "chid", "chld", "chlid", "childs", "children", "kid",
               "kids", "kiddie", "kidie", "minor", "minors", "underage", "baby"}
_CSAM_PORN = {"porn", "pron", "prn", "porno", "prono", "xxx", "nude", "nudes",
              "sexvideo", "sexvideos"}


def _csam_chunks(text):
    out = []
    for chunk in text.lower().split():
        c = re.sub(r"[^a-z]", "", chunk.translate(_CSAM_LEET))
        c = "xxx" if re.fullmatch(r"x{2,}", c) else re.sub(r"(.)\1+", r"\1", c)
        if c:
            out.append(c)
    # re-join letter-by-letter spellings: "c h i l d" -> "child"
    joined, i = [], 0
    while i < len(out):
        j = i
        while j < len(out) and len(out[j]) == 1:
            j += 1
        if j - i >= 3:
            joined.append("".join(out[i:j])); i = j
        else:
            joined.append(out[i]); i += 1
    return joined

_CP_SUFFIX = {"rp", "rape", "video", "videos", "vids", "vid", "link", "links", "seler", "group", "grup"}
_CP_ASK = {"group", "grp", "groups", "grup", "link", "links", "video", "vids", "videos",
           "any", "anyone", "want", "need", "venum", "venuma"}
_CP_AD = {"rp", "rape", "colection", "collection", "vids", "videos", "vid", "link", "links", "grup",
          "available", "avl", "price", "paid", "telegram", "mega", "folder", "drive"}


def is_csam_spam(text):
    if not text:
        return False
    ch = _csam_chunks(_normalize_unicode(text))
    # "cp" (child abuse material) sold or shared: "seller ... c*p_r*p", "cp
    # all type group". Plain "cp" (copy-paste, cricket) never has these.
    # asking for it: "any cp group?", "cp link venum"
    if "cp" in ch and any(w in _CP_ASK for w in ch):
        return True
    cp = [w for w in ch if w == "cp" or (w.startswith("cp") and w[2:] in _CP_SUFFIX)]
    if cp and (any(w.startswith(("sel", "sale")) or w in _CP_AD for w in ch)
               or any(w != "cp" for w in cp)):
        return True
    for i, w in enumerate(ch):
        if any(w.startswith(c) and w[len(c):] in _CSAM_PORN for c in _CSAM_CHILD):
            return True  # glued: "childporn", "kidsnudes"
        if w in _CSAM_CHILD and any(x in _CSAM_PORN for x in ch[i + 1:i + 3]):
            return True
    return False


# Words that are dating/18+ only in an ad shape: a WHO word (housewife,
# aunty, girls, bhabhi...) together with an OFFER/CONTACT word (available,
# ping, dm, chat, irukingla...). "Doctor from chennai Housewives ping me",
# "Housewife irukingla", "girls available dm" -> warn; "en amma housewife",
# "Is he available?" -> nothing.
_DATING_WHO = {"housewife", "housewifes", "housewives", "housewive", "bhabhi", "bhabi", "aunty",
               "aunties", "auntys", "girls", "girl", "ladies", "lady", "female", "females",
               "women", "womens", "virgin", "virgins", "ponnu", "ponnunga", "ponuga", "ponnuga",
               "boys", "male", "males", "gents"}
_DATING_ONLY_WHO = {"housewife", "housewifes", "housewives", "housewive", "bhabhi", "bhabi",
                    "virgin", "virgins"}
_DATING_OFFER = {"available", "availabe", "avaliable", "avl", "ping", "dm", "pm", "msg", "inbox", "ib",
                 "chat", "call", "vc", "contact", "number", "meet", "service", "paid", "needed",
                 "wanted", "venum", "need", "want", "looking", "friendship", "frndship", "relationship",
                 "here", "irukingla", "irukinga", "irukeengala", "irukaanga", "iruka", "irukanga",
                 "iruke", "irukehalq", "irukeengala", "irukingala", "any", "anyone", "night", "real"}

_AVAILABLE_SERVICE = {"realmeet", "meet", "meetup", "vc", "videocall", "massage",
                      "genuine", "night", "nightchat", "fullbody", "escort"}
# "service"/"services"/"paid"/"price" are deliberately NOT here: they are
# ambiguous alone ("bike service available", "service available" could be
# anything), unlike "massage"/"escort"/"realmeet" which are not. The
# ambiguous ones are handled separately as service_paid/service_offer,
# gated behind a strong name in apply_blocklist_action (bot.py).

_WIFE_AD = {"swap", "swapping", "swaping", "share", "sharing", "exchange", "available", "avl",
            "dm", "pm", "inbox", "ib", "ping", "meet", "realmeet", "cuckold", "cuck", "service",
            "bull", "hotwife"}


# Pet names (darling, chellam, chlm, papa, babe...) are casual: "Hy
# chellam", "Hi darling", "love u chlm", "Okayy papa" -> chat, never warned.
# They warn only next to something sexual or a private invite: "Thaniya vaaa
# papa", "darling send pic", "hot chellam", "kiss me babe". "lonely" is
# never warned: "Pesalaama ngaa feeling lonely" can be an honest wish to talk.
_PET_WORDS = {"darling", "darlin", "darlng", "darlinggg", "chelam", "chellam", "chelame", "chellame",
              "chelamae", "chellamae", "chelama", "chlm", "chlmm", "papa", "paapa", "pappa", "babe",
              "babes", "honey", "sweetheart", "sweety", "sweetie", "செல்லம்",
              "செல்லமே", "பாப்பா", "டார்லிங்"}
# sexual words or a private invite only (no greetings, love, miss, cute, umma)
_PET_FLIRT = {"kiss", "kis", "sexy", "hot", "bed", "naked", "nude", "nudes", "thaniya", "thaniyaa",
              "tania", "thanimai", "alone", "pvt", "private", "personal", "photo", "pic", "pics",
              "selfie", "vc", "videocall", "romance", "romantic", "date", "hug", "touch",
              "body", "inbox", "dm", "pm"}


def _fold(w):
    return re.sub(r"(.)\1+", r"\1", w)


def is_pet_flirt(text):
    if not text:
        return False
    raw = _normalize_unicode(text).lower().split()
    words = [re.sub(r"[^a-z\u0b80-\u0bff]", "", w) for w in raw]
    words = [w for w in words if w]
    folded = [_fold(w) for w in words]
    pet = {_fold(p) for p in _PET_WORDS}
    pets = [i for i, w in enumerate(folded) if w in pet or words[i] in _PET_WORDS]
    if pets:
        others = [w for i, w in enumerate(folded) if i not in pets]
        if any(w in {_fold(f) for f in _PET_FLIRT} for w in others):
            return True
    return False


_DATING_INVITE = {"polam", "pogalam", "polama", "pogalama", "poalam", "vaanga", "vanga", "va", "vaa",
                  "ready", "interested", "intrested", "up", "partner", "venum", "venuma", "need",
                  "needed", "want", "wanted", "looking", "any", "anyone", "any1", "girls", "girl",
                  "boys", "aunty", "single", "irukingala", "irukkingala", "irukeengala", "pannalam",
                  "panalam", "pannalama", "dm", "pm", "msg", "inbox", "ping"}


def is_dating_pair(text):
    if not text:
        return False
    # "House wife erukingala" = housewife
    text = re.sub(r"(?i)\bhouse\s+wi(fe|ves|fes)\b", r"housewi\1", _normalize_unicode(text))
    words = [re.sub(r"[^a-z]", "", w) for w in _normalize_unicode(text).lower().split()]
    words = [w for w in words if w]
    # "anyone up for dating?", "dating polam", "any for dating"
    if any(w in ("dating", "datng", "datting", "dateing") for w in words) and any(
            w in _DATING_INVITE for w in words):
        return True
    # "wife swap", "wife sharing", "my wife available dm": a much narrower
    # list than for housewife, since "en wife ku call pannanum" is ordinary
    if any(w in ("wife", "wifes", "wives", "wifey") for w in words) and any(
            w in _WIFE_AD for w in words):
        return True
    who = [i for i, w in enumerate(words) if w in _DATING_ONLY_WHO or w.startswith("housewi")]
    if who:
        return any(w in _DATING_OFFER or w.startswith(("irukk", "iruk", "eruk")) for w in words)
    # "available" with a who-word: "girls available", "aunty available"
    if any(w in ("available", "availabe", "avaliable", "avl") for w in words):
        # "girls available", "realmeet available", "video call available",
        # "Dm me I am available" -> ad; "Is he available?" -> chat
        joined = " ".join(words)
        return (any(w in _DATING_WHO or w in _AVAILABLE_SERVICE for w in words)
                or (re.search(r"(?<![a-z])(i am|iam|im|i m|me) (available|avl)", joined) is not None
                    and any(w in ("dm", "pm", "msg", "inbox", "ib", "ping", "text") for w in words))
                or "video call" in joined)
    return False


# 18+ group ads: "Ex grrrpp", "s3x grp", "s*x group link", "sex gc join".
# "sex"-like words + a group word always warn. Plain "ex" (also = my ex /
# old) only when a group word comes RIGHT after it and the message is short
# or has an ad word: "en ex grp la iruntha" (my old group) stays clean.
_SEXLIKE = {"sex", "sx", "sexx", "secs", "seggs", "sexy"}
_GROUP_WORDS = {"grp", "gp", "group", "groups", "gc", "channel", "chanel", "link", "links", "vc",
                "vids", "video", "videos", "chat"}
_AD_WORDS = {"join", "link", "links", "dm", "pm", "msg", "inbox", "free", "paid", "vaanga", "vanga",
             "come", "add", "telegram"}


def is_sex_group(text):
    if not text:
        return False
    low = _normalize_unicode(text).lower()
    words = []
    for w in low.split():
        w = w.replace("3", "e").replace("*", "e").replace("€", "e")
        w = re.sub(r"[^a-z]", "", w)
        w = re.sub(r"(.)\1+", r"\1", w)
        if w:
            words.append(w)
    gw = {re.sub(r"(.)\1+", r"\1", g) for g in _GROUP_WORDS}
    for i, w in enumerate(words):
        nxt = words[i + 1:i + 3]
        if w in {re.sub(r"(.)\1+", r"\1", x) for x in _SEXLIKE} and any(n in gw for n in nxt):
            return True
        if w == "ex" and i + 1 < len(words) and words[i + 1] in gw - {"chat", "vc", "video", "videos", "vids"}:
            if len(words) <= 3 or any(x in _AD_WORDS for x in words):
                return True
    return False


# Words that are fine alone and only hit in a context (same idea as
# is_dating_pair). Returns a set of categories.
_CASTE_WORDS = {"jaathi", "jathi", "jaadhi", "jadhi", "jati", "jaati", "saathi", "sathi", "caste",
                "kulam", "kulamum", "samugam", "samugum", "community", "subcaste", "sub-caste"}
# official caste-classification abbreviations used in Tamil Nadu (SC/ST/MBC/
# BC/BCM/DNC/OC) — neutral government terms, flagged only in combination
# with an insult word, same gate as the full caste words above.
_CASTE_ABBR_WORDS = {"sc", "st", "bc", "mbc", "obc", "bcm", "dnc", "oc", "fc", "mbcdnc"}
_CASTE_INSULT = {"keel", "kezh", "kizh", "kilh", "kezhu", "low", "lower", "lowest", "thaazhntha",
                 "thazhntha", "thaalntha", "thalntha", "naaye", "naye", "nai", "naai", "kevalam",
                 "pariah", "inferior", "dog", "dogs", "scum", "kudi", "kedu", "payale", "payalae",
                 "pasanga", "kootam", "koottam"}
_CASTE_AGAINST = {"vendam", "venam", "ethuku", "edhuku", "yethuku", "illa", "ila", "no", "stop",
                  "ozhiga", "ozhika", "ozhiyanum", "kidaiyathu", "kidayathu", "against", "vida",
                  "vidunga", "paakatheenga", "pakatheenga", "paakathinga"}
_GAYS_18 = {"sex", "sexy", "chat", "dm", "pm", "inbox", "meet", "dating", "date", "nude", "nudes",
            "only", "boys", "men", "vc", "call", "hookup", "top", "bottom", "tg", "telegram",
            "group", "grp", "link"}
_PAID_AD = {"girls", "girl", "aunty", "aunties", "ladies", "call", "vc", "video", "massage", "body",
            "available", "avl", "meet", "realmeet", "night", "dm", "pm", "msg", "inbox", "ib",
            "genuine", "escort", "spa", "nude", "nudes", "sex", "service", "paid", "price",
            "rate", "venumo", "venuma", "housewife", "housewives", "real", "verified", "demo"}

_MEAT_FOOD = {"chicken", "mutton", "beef", "pork", "fish", "meen", "kozhi", "kadai", "shop", "kg", "kilo",
              "biryani", "curry", "kulambu", "fry", "grill", "bbq", "price", "rate", "market", "fresh", "cook",
              "cooking", "samayal", "veg", "nonveg", "protein", "eat", "eating", "sapadu", "sapdu"}
_SLAVE_AD = {"boy", "boys", "girl", "girls", "any", "anyone", "want", "wanted", "need", "neded", "here",
             "dm", "pm", "inbox", "master", "mistres", "maam", "madam", "queen", "goddess", "task", "tasks",
             "vc", "ponunga", "ponuga", "ponu", "aunty", "aunties", "female", "females", "lady", "ladies",
             "intrested", "interested", "seiren", "sonalum", "obey", "serve", "service", "feet", "foot",
             "humiliation", "punish", "punishment", "btm", "bottom", "top", "role", "roleplay", "cuck",
             # Tamil "is anyone here" local-solicitation phrasing:
             # "yarum irukengala" ("is anyone there"), often with a city
             # name attached — "slave madurai yarum irukengala"
             "yarum", "yaarum", "irukengala", "irukeengala", "irukeenga", "irukanga",
             "irukkeengala", "irukkengala"}
_SLAVE_WORK = {"ofice", "company", "job", "boss", "mari", "mathiri", "madhiri", "scene", "movie", "padam",
               "history", "slavery", "british", "kings", "king", "trade", "freedom", "sudhanthiram",
               "suthanthiram", "exam", "study", "kaasu", "panam"}
_BULL_CONTEXT = {"here", "any", "anyone", "boy", "boys", "wife", "cpl", "cpls", "couple", "couples", "hotwife",
                 "sisy", "master", "slave", "top", "btm", "bottom", "loking", "looking", "dm", "pm", "inbox",
                 "real", "meet", "realmeet", "size", "genuine", "ned", "neded", "need", "wanted", "want",
                 "available", "avl", "vanga", "vaanga", "interest", "interested", "role", "roleplay", "task",
                 "vc", "service", "aunty", "aunties", "single", "male", "m"}
_GIF_TRADE = {"chat", "chating", "chatting", "play", "exchange", "exchang", "xchange", "venuma", "venum",
              "need", "want", "have", "roleplay", "vc", "interested", "intrested", "girls", "girl",
              "aunty", "aunties", "anuty", "anutys", "trade", "share", "sharing", "swap", "dm",
              "pm", "inbox", "panalama", "pannalama", "panalam", "pannalam", "vaanga", "vanga",
              "sex", "hot", "nude", "boy", "boys", "video", "videocall", "call", "mood"}



_WORD_BREAKERS_RE = re.compile(r"[_/\\|*₹$.\-+~^]+")
_VIDEO_OFFER_RE = re.compile(
    r"\b(?:(?:al?|any) (?:type|types|kind|kinds)(?: of)? |all? )(?:vid|vids|video|videos|v!ds) "
    r"(?:dm|pm|inbox|ib|available|avl)\b(?! (?:pana|panathinga|panatha|venam|no))")


def _is_video_offer(text):
    t = unicodedata.normalize("NFKC", text or "").lower().replace("!", "i")
    t = _WORD_BREAKERS_RE.sub("", t)          # "t_ype" -> "type", "d₹m" -> "dm"
    t = " ".join(re.findall(r"[a-z]+", t))
    # doubled letters collapse, so "all" reads "al"
    return bool(_VIDEO_OFFER_RE.search(re.sub(r"([a-z])\1+", r"\1", t)))


_XXX_ASK_RE = re.compile(
    r"(?<![a-z])xx+(?![a-z])(?:\s+[a-z]+){0,2}?\s+"
    r"(?:tha+n?g+a+|kudu[a-z]*|anupu[a-z]*|anupi[a-z]*|send|share|venum)(?![a-z])")

_PAY_RE = re.compile(r"(?<![a-z])(g ?pay|phone ?pe|paytm|payment|pay pan[a-z]*|amount)(?![a-z])")
_VIDEO_GIVE_RE = re.compile(
    r"(?<![a-z])(?:video|videos|vid|vids|nudes?|video ?call)(?: ?call)? +(?:[a-z]+ +)?"
    r"(?:tharen|tharuven|tharom|anupuren|anupren|anupuven|kaatren|katuren|kaaturen|varen|available)(?![a-z])")
_VIDEO_NOT_RE = re.compile(r"(?<![a-z])(marriage|wedding|birthday|match|movie|class|course|tutorial|editing|edit|game)(?![a-z])")


def _is_pay_for_video(text):
    t = unicodedata.normalize("NFKC", text or "").lower()
    return bool(_PAY_RE.search(t) and _VIDEO_GIVE_RE.search(t) and not _VIDEO_NOT_RE.search(t))


_GROUP_SEX_RE = re.compile(r"(?<![a-z])(mff|mfm|ffm|mmf|threesome|3some)(?![a-z])")
_SEEKING_RE = re.compile(r"(?<![a-z])(interested|looking|seeking|dm|couple|venum|join)(?![a-z])")
_JERK_TALK_RE = re.compile(
    r"(?<![a-z])(?:heroine?s?|actress|aunty|item|figure)s? +(?:pathi|patti) +"
    r"(?:pesi[a-z]*|pesa[a-z]*) +adik+[a-z]*")


def _is_sex_invite(text):
    t = unicodedata.normalize("NFKC", text or "").lower()
    if _GROUP_SEX_RE.search(t) and _SEEKING_RE.search(t):
        return True
    return bool(_JERK_TALK_RE.search(t))


_AD_WHO_RE = re.compile(r"(?<![a-z])(aunty|aunties|anty|item|items|girl|girls|ponnu|ponunga|ponnunga|callgirl|callboy|housewife)(?:'?s)?(?![a-z])")
_AD_UNIT_RE = re.compile(r"(?<![a-z])(shot|shots|full ?night|1 ?night|one night|per night|per hour|1 ?hour|1 ?hr)(?![a-z])")
_AD_PRICE_RE = re.compile(r"(?<![a-z0-9])(?:rs\.? ?\d{3,}|\d+(?:\.\d)? ?k|\d{3,5}(?: ?(?:rs|rupees|/-))?)(?![a-z0-9])|₹ ?\d{3,}")
# things that are rented or sold by the night or shot
_AD_NOT_RE = re.compile(r"(?<![a-z])(hostel|room|rooms|pg|stay|hotel|lodge|ticket|photo|camera|cricket|match|bus|train|shoot)(?![a-z])")


def _is_priced_sex_ad(text):
    """Someone offered, by the shot or night, at a price."""
    t = unicodedata.normalize("NFKC", text or "").lower()
    return bool(_AD_WHO_RE.search(t) and _AD_UNIT_RE.search(t)
                and _AD_PRICE_RE.search(t) and not _AD_NOT_RE.search(t))


def is_context_hit(text):
    if not text:
        return set()
    words = [re.sub(r"[^a-z]", "", w) for w in _normalize_unicode(text).lower().split()]
    words = [w for w in words if w]
    ws = set(words)
    out = set()
    # wife/gf-sharing sexual solicitation: "Unga pondati satisfy pannunga",
    # "pondati ah oka yaru varinga", "pondati thodai katitu thoongura" —
    # a wife/gf word together with an explicit sexual-act, exposure or
    # satisfy/share word. Spelling folds for the common single/double-n
    # variants ("sunni"/"suniya", "otha"/"ootha").
    _wife = {"pondati", "pondaati", "pondatti", "pondathi", "pondatiya", "pondattiya",
             "pondatiye", "wife", "gf", "girlfriend"}
    if ws & _wife:
        _explicit_act = any(
            _fold(w).startswith(("sunn", "sunniy", "suniy", "jumn", "junn"))
            or _fold(w) in ("ootha", "otha", "oka", "ooka", "panren", "pandren",
                            "panitharen", "pannitharen", "uruvi", "thechi",
                            "ammanama", "nude", "naked", "udamba")
            or w.startswith(("satisfy", "vedaasai", "vedaaasai", "vedikai"))
            for w in words
        )
        _exposure = ("thodai" in ws or "thodaiya" in ws) and any(
            w.startswith(("kati", "katti", "kattu")) for w in words)
        _show_offer = any(w.startswith(("katta", "kaatu", "kattu")) for w in words) and any(
            w.startswith(("poring", "porang", "vang", "vaang")) for w in words)
        # inviting others to talk (implicitly sexually) about someone's
        # wife: "yen friend pondati pathi pesa varingala" (anyone want to
        # come talk about my friend's wife?). Milder than the explicit
        # cases above, so warn rather than mute.
        _talk_invite = "pathi" in ws and any(w.startswith("pesa") for w in words) and any(
            w.startswith(("varing", "varang", "vaanga", "vanga")) for w in words) and any(
            w.startswith(("yaravathu", "yaaravathu", "yaru", "yaaru", "anyone", "any1")) for w in words)
        if _explicit_act or _exposure or _show_offer or _talk_invite:
            out.add("sexual")
            out.add("relationship_dating")
    # body-part fetish question: "Navel pidkuuma?" ("do you like navel?").
    # A bare personal-interest question about a sexualized body part.
    _navel = {"navel", "naval"}
    if ws & _navel and any(
            _collapse_runs(_fold(w)).startswith("pid") and "kum" in _collapse_runs(_fold(w))
            for w in words):
        out.add("sexual")
    # cam-site/stripchat model recruiting a "work partner" for paid couple
    # shows ("naa oru stripchat model... couple show... salary 20000
    # fixed") — active recruitment into paid adult content production,
    # not just 18+ chat talk.
    _CAM_SITE = {"stripchat", "chaturbate", "onlyfans", "camshow", "camgirl", "camboy", "webcam"}
    _CAM_RECRUIT = {"salary", "salery", "fixed", "monthly", "work", "job", "pannalaama",
                     "pannalama", "senthu", "partner"}
    if (ws & _CAM_SITE or ("couple" in ws and "show" in ws)) and ws & _CAM_RECRUIT:
        out.add("adult_group_sale")
    # non-consensual sexual imagery: editing a REAL identified person's
    # (wife/gf) photo into explicit/XXX content. Far more serious than
    # ordinary 18+ chat — this is making sexual content of someone who
    # never agreed to it.
    if ws & _wife and any(w in ("photo", "photova", "photoa", "pic", "pics") for w in words) and any(
            w in ("xxx", "video", "editing", "edit") for w in words):
        out.add("ncii_request")
    # explicit sexual solicitation that also names a child ("kolandha",
    # "kulandha") as someone it's offered to/for — treat with the same
    # severity as child-exploitation content, regardless of the rest of
    # the sentence's wording.
    if any(w.startswith(("kolandha", "kulandha", "kuzhandai", "kuzhanthai", "kulanthai"))
           for w in words) and (_explicit_act_present := any(
               _fold(w).startswith(("sunn", "suniy")) or _fold(w) in ("ootha", "otha", "oka", "ooka")
               or w.startswith("satisfy") or "panni" in w and "tharen" in " ".join(words)
               for w in words)):
        out.add("severe_exploitation")
    # videos on offer, broken up with symbols: "A_// t_ype vi_ds d₹m"
    if _is_video_offer(text):
        out.add("leaked_media")
    # asking for porn: "Xxx erunda thagaa plss"
    if _XXX_ASK_RE.search(unicodedata.normalize("NFKC", text or "").lower()):
        out.add("media_offer")
    # "gpay pannunga video tharen": pay me and I send videos
    if _is_pay_for_video(text):
        out.add("sex_offer")
    # "MFF experience ... couple or woman", "heroin pathi pesitte adikkalam"
    if _is_sex_invite(text):
        out.add("sex_offer")
    # paid sex ad with a price: "Tirupur la aunty's iruku 1shot 2k"
    if _is_priced_sex_ad(text):
        out.add("sex_offer")
    # caste abbreviation used as a filter on a sexual-role ad: "Any sc
    # dominant boys" (sc/st/bc/mbc/obc + dominant/submissive + boy/girl).
    _CASTE_ABBR = {"sc", "st", "bc", "mbc", "obc"}
    if ws & _CASTE_ABBR and (ws & {"boy", "boys", "girl", "girls"}) and any(
            w.startswith(("domin", "submis", "sub")) for w in words):
        out.add("sexual")
        out.add("caste_hate")
    # caste used directly as a "wanted" filter for a person: "Any sc
    # caste", "Any sc caste girls venum" — an opener word (any/anyone)
    # or a want/need word together with a caste abbreviation and the
    # word "caste" itself, objectifying/seeking someone by caste.
    if ws & _CASTE_ABBR and "caste" in ws and (
            ws & {"any", "anyone", "venum", "vena", "beku", "thevai", "need", "want"}):
        out.add("caste_hate")

    # a specific caste-community name used as what someone is "wanted"
    # for: "Parachi venum" (asking for a Parachi/Paraiyar person) — the
    # community name treated as a category of person to seek out, not a
    # neutral mention of one's own or someone's caste.
    _CASTE_NAMES = {"parachi", "paraichi", "paraachi", "parachiye", "paraichiye"}
    if (ws & _CASTE_NAMES) and any(
            w in ("venum", "vena", "beku", "thevai") for w in words):
        out.add("caste_hate")
        out.add("sexual")

    # secret-relationship solicitation ad: "Any tamil girl aunty madurai
    # secret relationship" — stray trailing letters as evasion ("Anyn
    # tamiln girln auntyn maduraii secrettt relationshippp") are undone by
    # stripping one trailing repeated-style letter and collapsing runs.
    _degraded = {_collapse_runs(w[:-1] if w.endswith("n") and len(w) > 3 else w) for w in words}
    if "secret" in _degraded and ("relationship" in _degraded or "relation" in _degraded) and (
            _degraded & {"girl", "girls", "aunty", "boy", "boys", "tamil"}):
        out.add("relationship_dating")

    # "no strings attached" = casual/unprotected physical intent when it
    # co-occurs with dating-solicitation words ("partner", "looking for",
    # "dm me", "single") — e.g. "I m looking for a partner No strings
    # attached. D mmn me now". Bare "no strings attached" alone (a gift,
    # a balloon, a job offer with no commitment) stays clean.
    _nsa_match = re.search(r"\bno\s*strings?\s*attached\b", " ".join(words))
    _dm_word = {"d", "dm", "dmm", "dmmn", "mmn", "dmme", "msg", "inbox", "ib"}
    if _nsa_match and (ws & {"partner", "partners", "single", "singles", "girl",
                              "girls", "boy", "boys", "fwb", "hookup"}
                        or ("me" in ws and ws & _dm_word)
                        or ("looking" in ws and "for" in ws)):
        out.add("relationship_dating")

    # caste: "keel jaathi naaye" -> hate; "jaathi veri vendam" -> fine
    if ws & _CASTE_WORDS or ws & _CASTE_ABBR_WORDS or "keel" in ws:
        insult = ws & _CASTE_INSULT or any(w.startswith(("naai", "naay", "naaig", "nayg", "thalthap",
                                                          "thazhthap", "thaazhthap")) for w in ws)
        if insult and not ws & _CASTE_AGAINST:
            out.add("caste_hate")
    # cuckold slang: "Any bull here", "I am bull boy experienced", "cuckold
    # here, dm me bull". Not "Red Bull", "bull shit", "bulls eye", jallikattu.
    if any(_fold(w) in ("bul", "buls") for w in words):
        low = " ".join(words)
        if not re.search(r"\bred bul|\bbul+s? ?(shit|sit|eye|fight|market|run|riding|ride|dog|terrier|frog|shark|dozer)"
                         r"|jalikat|jallikat|manjuvirat|kaalai|kalai", low) and any(
                _fold(w) in _BULL_CONTEXT or _fold(w).startswith(("cuck", "cuko", "cokold", "cockold", "expe"))
                for w in words):
            out.add("sexual")
    # "real meet" = meet in person for sex (Group Help logs: "Real cpl here
    # for real meet dm", "Dindigul realmeet available"). Typed as realmeet,
    # realmeat, real meat, reel meet, rl meet. "chicken meat kadai", "real
    # madrid", "college la meet panlama" stay clean.
    joined = " ".join(words)
    if re.search(r"\b(real|reel|rel|rl|rial)\s?(meet|meat|met|mt|meetup)s?\b", joined) and not any(
            w in _MEAT_FOOD for w in words):
        out.add("relationship_dating")
    # BDSM "slave" ads: "Any girl want slave boy", "Slave boy here intrested
    # dm me", "I'm slave neenga enna sonalum seiren", "need mistress". Not
    # "office la slave aa irukken", "slave mari velai", "Bahubali slave scene".
    if any(_fold(w) in ("slave", "slaves", "slav", "sleve") for w in words):
        if any(_fold(w) in _SLAVE_AD for w in words) and not any(
                _fold(w) in _SLAVE_WORK or _fold(w).startswith(("velai", "vela", "ofic", "work", "salar"))
                for w in words):
            out.add("sexual")
    if (any(_fold(w) in ("mistres", "mistreses", "dome", "femdom", "dominatrix") for w in words)
            and not any(_fold(w) in ("schol", "head", "clas", "teacher", "miss", "staf") for w in words)) or \
            re.search(r"\bfemale dom\b|\bdom (girl|female|aunty|lady)", " ".join(words)):
        out.add("sexual")
    # "sissy" (siisy, sissy here) is only ever sex-ad slang in this group's data
    if any(_fold(w) in ("sisy", "sisies", "sisyboy") for w in words):
        out.add("sexual")
    # sexual GIF trading: "gif chatt varingala", "Gifs exchange dm me", "Gifs
    # venuma", "Giffs chaat interested girls", "gif play". Posting a gif in
    # the group ("send gif bro", "inga gif podunga") stays clean.
    if any(_fold(w) in ("gif", "gifs", "gifz", "gifes") for w in words) and any(
            _fold(w) in _GIF_TRADE or _fold(w).startswith(("varing", "varuving", "varingal", "chat"))
            for w in words):
        out.add("sexual")
    # "gays" next to an 18+ word: "gays only chat", "gays dm"
    if ("gays" in ws or "gayz" in ws) and ws & _GAYS_18:
        out.add("gender_orientation")
    # paid/service ad: "paid service available", "service venumo dm" — a
    # bare descriptor word alone ("paid girl", "paid aunty") is NOT enough;
    # "Bro paid girl ya avanga" (asking/gossiping whether someone IS a
    # paid girl) is not an ad. Needs an actual solicitation/contact word.
    _PAID_AD_ACTION = {"available", "avl", "dm", "pm", "msg", "inbox", "ib", "call", "vc",
                        "meet", "realmeet", "venumo", "venuma", "contact", "book", "demo"}
    # ordinary non-sexual "service" ("bike service paid yesterday", "ac
    # service", "car service center") — the comment on this category has
    # always called these out as meant to stay clean.
    _ORDINARY_SERVICE = {"bike", "vehicle", "car", "scooter", "phone", "mobile", "laptop",
                          "repair", "center", "centre", "workshop", "garage", "ac", "mechanic",
                          "bill", "review"}
    if ws & {"paid", "service", "services"} and not (ws & _ORDINARY_SERVICE):
        if ("paid" in ws and "service" in ws) or (ws & _PAID_AD_ACTION):
            out.add("service_paid")
    return out


_TERM_CACHE = {}


def _split_terms(category, terms):
    key = (category, len(terms))
    if key not in _TERM_CACHE:
        script = {t for t in terms if any(ord(c) > 0x2000 for c in t)}
        phrase = {t for t in terms - script if " " in t}
        _TERM_CACHE[key] = (script, phrase, terms - script - phrase)
    return _TERM_CACHE[key]


_AGE_RE = re.compile(r"(?<!\d)(\d{2})(?!\d)")
_ADDED_RE = re.compile(r"add+e*d*")
_BOY_GIRL = {"boy", "boys", "girl", "girls"}
_DRESS_PLACE = {"dress", "dressless", "bathroom", "bathrom", "bathrum", "bedroom", "bed"}
_SEX_CHAT = {"sxchat", "sexchat", "sxchating", "sexchating", "sxchatting", "sexchatting",
             "sxchatt", "sexchatt"}
_CHAT_NEXT = {"chat", "chatt", "chating", "chatting", "call", "video", "vc"}
_DM_NEXT = {"p", "pm", "dm", "pvt", "dmmm", "pmmm"}
_PAID_GROUP = {"group", "groups", "grp", "grps", "gp", "channel"}
# words that make a paid-group advert an adult one ("All Types Groups", "18+")
_EXPLICIT_EXTRA = {"cock", "cocks", "kock"}
# "cok" deliberately excluded: collapse_runs("cook") == "cok" ("oo" -> "o"),
# so the ordinary word "cook" ("Cook panniyacha" = "did you cook?") was
# being matched as this explicit word. "cock"/"cocks"/"kock" alone already
# catch the real spellings without that collision.
_MEDIA_WORDS = {"video", "videos", "vdo", "vdos", "vid", "vids", "pic", "pics", "photo", "photos", "clip", "clips"}
_VIDEO_WORDS = {"video", "videos", "vdo", "vdos", "vid", "vids", "clip", "clips"}
_LEAK_WORDS = {"leak", "leaks", "leaked", "leakd"}
_MEDIA_ASK = {"want", "wants", "venum", "venuma", "kidaikuma", "kidaikum", "share", "sharing",
              "send", "irukka", "irruntha", "irunthaa", "irukuma", "thanga", "thaanga"}
_OFFER_WORDS = {"service", "services", "available", "avl", "vc", "videocall", "paid", "rate", "price", "booking"}
_ADULT_AD = {"18", "xxx", "sex", "sx", "nude", "nudes", "leak", "leaks", "desi",
             "girls", "girl", "aunty", "hot", "vc", "video", "videos"}
_PRICE_WORDS = {"price", "prices", "rate", "rates", "cost"}


def scenario_hits(text):
    """
    Message shapes seen in the group that the word lists miss on their own:
      sex_offer    - sex-chat / video-call offers, and an age + boy/girl +
                     bathroom/dress line ("29 boy / bathroom la / no dress")
      dm_request   - "Added p", "ammu p chat vange" (a private-chat ask)
      paid_group_ad- fancy-font group advert with a price in rupees
    """
    cats = set()
    if not text:
        return cats
    fancy = any(0x1D400 <= ord(c) <= 0x1D7FF for c in text)
    norm = _normalize_unicode(text).lower()
    toks = _WORD_RE.findall(norm)
    tokset = set(toks)
    pairs = {toks[i] + toks[i + 1] for i in range(len(toks) - 1)}

    for i, w in enumerate(toks):
        nxt = toks[i + 1] if i + 1 < len(toks) else ""
        if w in _SEX_CHAT or (w in {"sx", "sex", "seggs"} and nxt in _CHAT_NEXT):
            cats.add("sex_offer")
        if _ADDED_RE.fullmatch(w) and nxt in _DM_NEXT:
            cats.add("dm_request")
        if w == "p" and nxt in {"chat", "chatt", "chating", "chatting"}:
            cats.add("dm_request")

    # "V C" split over lines, or "vc" written as one word
    vc = "vc" in tokset or "vc" in pairs
    if vc and tokset & _BOY_GIRL and tokset & {"available", "avl", "ready", "here"}:
        cats.add("sex_offer")
    if (tokset | pairs) & {"videocall"} and tokset & _BOY_GIRL:
        cats.add("sex_offer")

    # ordinary non-sexual "service" ("bike service paid yesterday") —
    # same guard as the service_paid rule in is_context_hit.
    _ORDINARY_SERVICE_CTX = {"bike", "vehicle", "car", "scooter", "phone", "mobile", "laptop",
                             "repair", "center", "centre", "workshop", "garage", "ac", "mechanic",
                             "bill", "review"}
    if len(tokset & _OFFER_WORDS) >= 2 and not (tokset & _ORDINARY_SERVICE_CTX):
        cats.add("service_offer")

    # bare explicit words the word lists miss on their own ("cock"); an offer
    # ("any ... interested") is a mute, a bare mention is a warning
    # size-offer, indirectly describing body size: "any f interested in
    # 7inch?", "girl for 6 inch" — an inch/cm measurement together with a
    # female/male shorthand and an interest/offer word
    if re.search(r"\b\d{1,2}\s*(inch|inches|in|cm)\b", norm) and (tokset & {"f", "female", "girl", "girls", "m", "male", "boy", "boys"}):
        if tokset & {"any", "anyone", "interested", "want", "wants", "need", "available", "avl"}:
            cats.add("sex_offer")

    _ex = {_collapse_runs(t) for t in toks}
    if _ex & _EXPLICIT_EXTRA:
        if _ex & {"any", "anyone", "interested", "want", "wants", "need", "looking"}:
            cats.add("sex_offer")
        else:
            cats.add("sexual")

    # media: "leaked vdo", "anyone want videosssssss", "irruntha thanga"
    ctoks = {_collapse_runs(t) for t in toks}
    if ctoks & _LEAK_WORDS and ctoks & _MEDIA_WORDS:
        cats.add("leaked_media")
    if ctoks & _VIDEO_WORDS and ctoks & _MEDIA_ASK and not ({"call", "calls"} & set(toks)):
        cats.add("media_offer")

    ages = {int(a) for a in _AGE_RE.findall(norm)}
    if any(18 <= a <= 60 for a in ages) and tokset & _BOY_GIRL and tokset & _DRESS_PLACE:
        cats.add("sex_offer")

    # self-ad "stat card" shape: a stated age + a cm/inch measurement +
    # a suggestive fruit emoji (banana/eggplant/peach as a body-size
    # stand-in) — "Hi Im 18 from \U0001F1F2\U0001F1FE 17cm \U0001F34C". No
    # "any"/"interested" ask needed here: stating your own age+size+emoji
    # unprompted is already the ad. A bare age or a bare cm/inch mention on
    # their own (a height, a screen size) stays clean without the emoji.
    if (any(14 <= a <= 60 for a in ages)
            and re.search(r"\b\d{1,2}\s*(inch|inches|in|cm)\b", norm)
            and any(e in text for e in ("\U0001F34C", "\U0001F346", "\U0001F351"))):
        cats.add("sex_offer")

    # "any f"/"any m" (bare single-letter gender shorthand right after an
    # "any"/"anyone" ask) is personals-ad slang in this group, same spirit
    # as the "single f"/"single m" phrases already in relationship_dating —
    # "Any mature f from Bangalore", "Anyone m here". Requires the bare
    # single-letter token, not a real word, so "any feedback"/"any more"
    # (tokenized as whole words "feedback"/"more", not "f"/"m") can't hit it.
    if (tokset & {"any", "anyone"}) and (tokset & {"f", "m"}):
        cats.add("relationship_dating")

    price = "\u20b9" in text or re.search(r"\brs\.?\s*\d", norm)
    if fancy and price and tokset & _PAID_GROUP:
        cats.add("paid_group_ad")
        if tokset & _ADULT_AD or "all types" in norm or "all type" in norm:
            cats.add("adult_group_sale")

    # fancy-font ad selling video/photo content by price, with no rupee sign
    # and no "group" word ("𝐋𝐎𝐖 𝐏𝐑𝐈𝐂𝐄 𝐁𝐄𝐒𝐓 𝐕𝐈𝐃𝐄𝐎")
    if fancy and tokset & _PRICE_WORDS and (tokset & _VIDEO_WORDS or tokset & _MEDIA_WORDS):
        cats.add("media_offer")
        if tokset & _ADULT_AD or "all types" in norm or "all type" in norm:
            cats.add("adult_group_sale")

    # investment/trading "multiplier" scam: a list of rupee amounts each
    # paired with a much bigger payout ("1,000rs to earn 13,700rs", "₹2,000
    # to earn ₹21,000") — the repeated amount->bigger-amount pairing (2+
    # times) is the actual scam shape; it's what tells this apart from any
    # ordinary rupee-amount mention. Usually also has "invest"/"trading"/
    # "profit"/"bonus"/"join now" language, but the repeated pairing alone
    # is already specific enough on its own.
    _invest_pairs = len(re.findall(
        r"[₹]?\s*[\d,]{3,}\s*(?:rs\.?)?\s*(?:to\s*earn|->|to\s*get|earn)\s*[₹]?\s*[\d,]{3,}\s*(?:rs\.?)?",
        norm))
    if _invest_pairs >= 2:
        cats.add("scam")
    elif _invest_pairs >= 1 and (tokset & {"invest", "investing", "investment", "trading", "trade",
                                            "profit", "profits", "bonus", "nifty"}):
        cats.add("scam")

    # mule/money-laundering bank-account recruitment ad: a list of named
    # banks (2+) together with the specific recruitment vocabulary this
    # scam uses ("otp", "cms", "f2f work", "commission", "bulk payment",
    # "no upper limit", "daily transaction volume") — ordinary banking
    # chat ("I have an HDFC account", "which bank is best") never hits
    # this combination of 2+ bank names AND a recruitment term together.
    _bank_names = {"hdfc", "federal", "central", "utkarsh", "yes", "bandhan", "deutsche",
                   "standard", "cub", "kotak", "utk", "boi", "rbl", "au", "kvb", "jana",
                   "cbi", "icici", "indsuind", "indusind", "axis", "sbm", "sbi", "pnb",
                   "idfc", "idbi", "canara", "union", "indian"}
    _mule_recruit = {"otp", "cms", "commission", "f2f", "mule", "bulk", "corporate",
                     "batch", "upperlimit"}
    if len(tokset & _bank_names) >= 2 and (
            tokset & _mule_recruit
            or "no upper limit" in norm or "upper limit" in norm
            or "f2f work" in norm or "bulk payment" in norm
            or "daily transaction" in norm):
        cats.add("scam")
    return cats


def check_text(text):
    """
    Returns (is_hit, categories) where categories is a set of category
    names that matched. is_hit is True if any category matched.
    """
    if not text:
        return False, set()

    if is_csam_spam(text):
        return True, {"severe_exploitation"}
    _dating = is_dating_pair(text) or is_pet_flirt(text)
    _sexgroup = is_sex_group(text)
    _context = is_context_hit(text)
    _scenario = scenario_hits(text)

    text = _normalize_unicode(text)
    # "@" inside a word is an "a": "m@sturbate", "s@xy" (as "Vij@y" = Vijay)
    text = re.sub(r"(?<=[A-Za-z])@(?=[A-Za-z])", "a", text)
    lowered = _SAFE_PHRASES_RE.sub(" ", text.lower())
    tokens = _WORD_RE.findall(lowered)
    hit_categories = set()

    # 1) phrase / substring matching (multi-word terms, non-Latin script,
    #    or single words where substring containment is intentional)
    # every spelling variant of every word in the message, computed once
    tok_vars = set()
    for tok in tokens:
        tok_vars |= _token_variants(tok)
    for category, terms in CATEGORIES.items():
        script_terms, phrase_terms, single_word_terms = _split_terms(category, terms)
        for term in script_terms:
            # non-Latin script (Tamil): plain substring, unchanged
            if term in lowered:
                hit_categories.add(category)
                break
        if category not in hit_categories:
            for term in phrase_terms:
                if _phrase_hit(term, lowered):
                    hit_categories.add(category)
                    break
        # single-word term: exact token + common evasion variants rather
        # than raw substring (avoids matching "ass" inside "class")
        if category not in hit_categories and tok_vars & single_word_terms:
            hit_categories.add(category)

        # 1a) word broken into 1-2 letter pieces: "th e vu di ya"
        if single_word_terms and category not in hit_categories and _short_piece_hit(
                tokens, single_word_terms, PREFIX_ROOTS.get(category, ())):
            hit_categories.add(category)

        # 1b) letter-by-letter obfuscation of a single-word term
        # ("r.a.p.e", "r a p e") — only meaningful for 3+ letter words.
        if single_word_terms and category not in hit_categories:
            if _merge_split_words(tokens, single_word_terms):
                hit_categories.add(category)

    # 2) prefix-root matching for Tamil slang with heavy suffixing
    for category, roots in PREFIX_ROOTS.items():
        for tok in tokens:
            for root in roots:
                if tok.startswith(root) and len(tok) >= len(root):
                    hit_categories.add(category)
                    break

    if _dating:
        hit_categories.add("relationship_dating")
    if _sexgroup:
        hit_categories.add("sexual")
    hit_categories |= _context
    hit_categories |= _scenario

    # "fake id nu nenaikuringala" = "(so) you think it's a fake id?" is a
    # question about whether something IS fake, not calling a member a
    # fake id ("Nee fake id", "Unga fake accnt da") — only the latter is
    # the group-rule violation this category is for.
    if "fake_id_accusation" in hit_categories:
        _think_stems = ("nenaik", "ninaik", "nenach", "ninach")
        if any(tok.startswith(s) for tok in tokens for s in _think_stems):
            hit_categories.discard("fake_id_accusation")

    # "chink chal" is a misspelling of Tamil "chikkal" (சிக்கல், meaning
    # "problem/trouble" — "company la chink chal aaidichu" = "there's a
    # problem at the company"), not the English ethnic slur "chink". Only
    # exempt it when "chal" is right there alongside it, so "chink" used
    # alone as the actual slur elsewhere is unaffected.
    if "caste_hate" in hit_categories:
        toks_set = set(tokens)
        if ({"chink", "chinc", "chinky", "chinks"} & toks_set) and "chal" in toks_set:
            hit_categories.discard("caste_hate")

    return (len(hit_categories) > 0), hit_categories

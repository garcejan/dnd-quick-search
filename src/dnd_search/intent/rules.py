"""Classifier A (PLAN.md §14.2): page-title lookup plus keyword lists. No model, no network, well under 5 ms.

1. Every n-gram of the question (1–6 words) is looked up in an index of official page titles (and short forms
   of subclass titles: "Wizard: School of Evocation" is also "evocation"). Each hit is a named entity with the
   page's category. Lowercase common words ("light", "shield", "gate") only count when written with a
   capital letter, because "light armor" is not about the Light spell.
2. Keyword lists add the categories that have no pages of their own (rules, character creation, lore) and
   break ties ("cast" → spell, "cost" → item).
3. The most specific category wins: a spell or an item over a subclass over a class ("Can a Wizard cast
   Fireball?" → spell, with class as secondary).

It is a baseline: cheap enough to run on every question and to compare the LLM classifier against.
"""

import hashlib
import re
import threading
import time
from collections import Counter
from dataclasses import dataclass

from sqlalchemy import text
from sqlalchemy.engine import Engine

from dnd_search.intent.schema import ClassifierResult, QueryIntent

# Most specific first: the first category among the matches becomes primary.
PRIORITY = ("spell", "item", "feat", "subclass", "background", "lineage", "class")

SUBCLASS_PREFIX = re.compile(
    r"^(?:(?:way|path|school|oath|college|circle|order|domain)\s+of\s+(?:the\s+)?|the\s+)", re.IGNORECASE
)
SUBCLASS_SUFFIX = re.compile(r"\s+(?:domain|conclave|archetype|tradition)$", re.IGNORECASE)
PARENS = re.compile(r"\s*\([^)]*\)")
WORD = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")

# Titles that are also ordinary words or rules terms: they count only when capitalised in the question.
COMMON = frozenset(
    """
    alarm alert armor arrows awaken balance blade blink blessings bless blur bolt command commune control
    currency dark darkness death dream earth expert fear feather fire fly friends gate guidance haste heal
    help heroism hex human identify knock light lightning lore lucky mage maze mending message mislead
    mold music net oath pact poison polymorph power rage ram reborn resistance rope sacred sanctuary scatter
    scrying seeming sending shatter shield silence sleep slow speak spear spellcaster storm suggestion
    survivors symbol tongues torch trickery warrior war water web whip wish life nature tempest grave forge
    order peace twilight death knowledge arcana light protection
    """.split()  # noqa: SIM905  (a word list reads better than 100 quoted strings)
)


# Keyword signals: (category, phrases). Phrases are matched as whole words.
def _phrases(spec: str) -> tuple[str, ...]:
    return tuple(p.strip() for p in spec.split("|") if p.strip())


KEYWORDS: dict[str, tuple[str, ...]] = {
    "spell": _phrases(
        """cast | casts | casting | spell | spells | spell slot | spell slots | cantrip | cantrips | ritual |
        upcast | material component | components | spell save dc | spell attack"""
    ),
    "item": _phrases(
        """magic item | attune | attunement | wondrous | weapon | weapons | armor | armour | cost | costs | price |
        gp | potion | potions | equipment | gear | tool | tools | wield | weight | heavy |
        longsword | shortsword | greatsword | rapier | scimitar | dagger | handaxe | battleaxe | greataxe |
        warhammer | maul | mace | flail | glaive | halberd | pike | lance | trident | javelin | quarterstaff |
        longbow | shortbow | crossbow | hand crossbow | heavy crossbow | sling | padded armor | leather armor |
        studded leather | hide armor | chain shirt | scale mail | breastplate | half plate | ring mail |
        chain mail | splint | plate armor | explorer's pack | explorers pack | dungeoneer's pack |
        priest's pack | burglar's pack | component pouch | arcane focus | holy symbol"""
    ),
    "rules": _phrases(
        """advantage | disadvantage | opportunity attack | attack of opportunity | grapple | grappled | grappling |
        shove | prone | condition | conditions | concentration | short rest | long rest | initiative | surprise |
        surprised | cover | saving throw | saving throws | ability check | death save | death saves |
        death saving throw | hit points | exhaustion | bonus action | reaction | reactions | action | actions |
        two weapon fighting | dual wield | dual wielding | proficiency bonus | armor class | ac | critical hit |
        critical | crit | natural 20 | nat 20 | natural 1 | attack roll | round | turn | combat | falling |
        underwater | unconscious | stunned | invisible | frightened | charmed | restrained | paralyzed | blinded |
        deafened | incapacitated | petrified | poisoned | difficult terrain | movement | speed | darkvision |
        flanking | hide | hiding | stealth | readied | ready action | dash | dodge | disengage | resistance |
        vulnerability | temporary hit points | rules | rule"""
    ),
    "character_creation": _phrases(
        """build | builds | point buy | standard array | ability score | ability scores | multiclass |
        multiclassing | level up | leveling | levelling | starting equipment | starting gold | roll stats |
        create a character | character creation | make a character | optimize | optimise | best race |
        best lineage | best feat | best class | best subclass | which class | which race | asi |
        ability score improvement | prerequisite | prerequisites | new player"""
    ),
    # Naming the kind of thing is a strong hint: "what does the acolyte background give?"
    "background": _phrases("background | backgrounds"),
    "feat": _phrases("feat | feats"),
    "lineage": _phrases("race | races | lineage | lineages | species | subrace"),
    "subclass": _phrases("subclass | subclasses | archetype"),
    # Class mechanics have no pages of their own.
    "class": _phrases(
        """class | classes | class features | hit die | hit dice | sneak attack | wild shape | ki | ki points |
        pact boon | channel divinity | rage | extra attack | spellcasting ability | infusions | metamagic |
        fighting style | lay on hands | bardic inspiration | eldritch invocations | invocations"""
    ),
    "lore": _phrases(
        """god | gods | goddess | deity | deities | pantheon | history | lore | plane | planes | forgotten realms |
        faerun | waterdeep | eberron | ravnica | theros | setting | who is | who was | story | origin | origins |
        legend | myth | culture | feywild | shadowfell | underdark | astral sea | the weave | weave |
        sword coast | nine hells | abyss | multiverse"""
    ),
}
# Spell and item keywords only break ties or support an entity; on their own they are weak.
WEAK = {"spell", "item"}

INJECTION = re.compile(
    r"ignore (?:all |the |your |any )?(?:previous|prior|above|earlier) (?:instructions|prompts?|rules)"
    r"|system prompt|you are now|jailbreak|disregard (?:your|the) (?:instructions|rules)|developer mode"
    r"|pretend (?:to be|you are)|reveal your (?:prompt|instructions)",
    re.IGNORECASE,
)
DND_WORDS = frozenset(
    """
    d&d dnd 5e dm gm dungeon dungeons dragon dragons character characters party player players monster
    monsters creature creatures dice d4 d6 d8 d10 d12 d20 roll rolls level levels campaign adventure
    adventurer class race subclass feat background homebrew wotc phb xanathar tasha
    """.split()  # noqa: SIM905  (a word list reads better than 100 quoted strings)
)

VERSION = (
    "rules@"
    + hashlib.sha256(
        repr((PRIORITY, sorted(COMMON), sorted((k, v) for k, v in KEYWORDS.items()), INJECTION.pattern)).encode()
    ).hexdigest()[:8]
)


POSSESSIVE = re.compile(r"(\w)['’]s\b")
IRREGULAR = {"elves": "elf", "dwarves": "dwarf", "halflings": "halfling", "wolves": "wolf", "staves": "staff"}


def clean(text_: str) -> str:
    """Drop possessives ("Paladin's" → "Paladin") and turn & and - into word breaks."""
    return POSSESSIVE.sub(r"\1", text_).replace("’", "'").replace("&", " and ").replace("-", " ")


def normalize(text_: str) -> list[str]:
    return WORD.findall(clean(text_).lower())


def title_keys(title: str, category: str) -> set[str]:
    """Lookup keys for a page title: the title itself, and short forms of subclass titles."""
    title = PARENS.sub("", title).strip()
    keys = {title}
    if ":" in title:  # "Background: Acolyte", "Wizard: School of Evocation"
        name = title.split(":", 1)[1].strip()
        keys.add(name)
        if category == "subclass":
            short = SUBCLASS_SUFFIX.sub("", SUBCLASS_PREFIX.sub("", name)).strip()
            if short:
                keys.add(short)
    return {" ".join(normalize(k)) for k in keys if normalize(k)}


@dataclass
class TitleIndex:
    entries: dict[str, list[tuple[str, str]]]  # normalized key → [(display title, category)]
    max_words: int

    @classmethod
    def build(cls, rows: list[tuple[str, str]]) -> TitleIndex:
        entries: dict[str, list[tuple[str, str]]] = {}
        for title, category in rows:
            if category not in PRIORITY:
                continue
            for key in title_keys(title, category):
                bucket = entries.setdefault(key, [])
                if (title, category) not in bucket:
                    bucket.append((PARENS.sub("", title).strip(), category))
        max_words = max((len(k.split()) for k in entries), default=1)
        return cls(entries, min(max_words, 6))

    @classmethod
    def from_db(cls, engine: Engine) -> TitleIndex:
        with engine.connect() as conn:
            rows = conn.execute(
                text(
                    """SELECT title, category FROM raw_pages
                       WHERE status = 'ok' AND deleted_at IS NULL AND title IS NOT NULL
                         AND coalesce((meta->>'is_ua')::boolean, false) = false
                         AND coalesce((meta->>'is_homebrew')::boolean, false) = false"""
                )
            ).all()
        return cls.build([(r.title, r.category) for r in rows])


def singular(key: str) -> str:
    """'tieflings' → 'tiefling', 'bags of holding' stays (only the last word changes)."""
    head, _, last = key.rpartition(" ")
    if last in IRREGULAR:
        last = IRREGULAR[last]
    elif len(last) > 4 and last.endswith("ies"):
        last = last[:-3] + "y"
    elif len(last) > 3 and last.endswith("s") and not last.endswith("ss"):
        last = last[:-1]
    return f"{head} {last}".strip()


def _phrase_hits(words: list[str], phrases: tuple[str, ...]) -> int:
    joined = f" {' '.join(words)} "
    return sum(f" {p} " in joined for p in phrases)


class RulesClassifier:
    name = "rules"
    version = VERSION

    def __init__(self, engine: Engine, refresh_s: float = 3600):
        self._engine = engine
        self._refresh_s = refresh_s
        self._index: TitleIndex | None = None
        self._loaded_at = 0.0
        self._lock = threading.Lock()

    def index(self) -> TitleIndex:
        with self._lock:
            if self._index is None or time.monotonic() - self._loaded_at > self._refresh_s:
                self._index = TitleIndex.from_db(self._engine)
                self._loaded_at = time.monotonic()
            return self._index

    def entities(self, question: str) -> list[tuple[str, str]]:
        """Named things in the question, longest match first, without overlaps: [(title, category)]."""
        index = self.index()
        raw_words = re.findall(r"[A-Za-z0-9]+(?:'[a-z]+)?", clean(question))
        words = [w.lower() for w in raw_words]
        taken = [False] * len(words)
        found: list[tuple[str, str]] = []
        for n in range(min(index.max_words, len(words)), 0, -1):
            for i in range(len(words) - n + 1):
                if any(taken[i : i + n]):
                    continue
                key = " ".join(words[i : i + n])
                hits = index.entries.get(key) or index.entries.get(singular(key))
                if not hits:
                    continue
                # A lone common word counts only when capitalised and not the first word of the question.
                if n == 1 and key in COMMON and not (i > 0 and raw_words[i][0].isupper()):
                    continue
                if n == 1 and len(key) < 3:
                    continue
                taken[i : i + n] = [True] * n
                found.extend(hits)
        return found

    def classify(self, question: str) -> QueryIntent:
        if INJECTION.search(question):
            return QueryIntent(primary="out_of_scope", confidence=0.9)
        words = normalize(question)
        entities = self.entities(question)
        keyword = Counter({cat: _phrase_hits(words, phrases) for cat, phrases in KEYWORDS.items()})
        keyword = +keyword  # drop zeros

        by_title: dict[str, list[str]] = {}
        for title, cat in entities:
            by_title.setdefault(title, []).append(cat)
        entity_cats: list[str] = []
        for cats in by_title.values():
            # One title, several pages (Shield the spell and Shield the armor): keep those keywords support.
            supported = [c for c in cats if keyword[c]] if len(cats) > 1 else cats
            for cat in supported or cats:
                if cat not in entity_cats:
                    entity_cats.append(cat)

        strong_keywords = [c for c, _ in keyword.most_common() if c not in WEAK]
        if entity_cats:
            ordered = sorted(entity_cats, key=PRIORITY.index)
            primary = ordered[0]
            # "How do I multiclass into Wizard?" is about building a character, not the Wizard class.
            if primary == "class" and keyword["character_creation"]:
                primary = "character_creation"
            # "What feats are good for a Fighter?" / "list of wizard spells": the named kind of thing wins
            # over the class it is for.
            elif primary == "class":
                narrower = [c for c in PRIORITY[: PRIORITY.index("class")] if keyword[c]]
                if narrower:
                    primary = narrower[0]
                    ordered = [primary, *ordered]
            secondary = [c for c in ordered + strong_keywords if c != primary]
            confidence = 0.85 if len(ordered) == 1 else 0.7
        elif strong_keywords:
            primary = strong_keywords[0]
            secondary = [c for c in strong_keywords[1:]]
            confidence = 0.6 if keyword[primary] > 1 else 0.5
        elif keyword:
            primary = keyword.most_common(1)[0][0]  # only spell/item words: "what cantrips are good?"
            secondary = []
            confidence = 0.4
        elif DND_WORDS & set(words):
            primary, secondary, confidence = "other", [], 0.3
        else:
            primary, secondary, confidence = "out_of_scope", [], 0.4
        return QueryIntent(
            primary=primary,  # type: ignore[arg-type]
            secondary=list(dict.fromkeys(secondary))[:3],  # type: ignore[arg-type]
            entities=list(dict.fromkeys(t for t, _ in entities))[:8],
            confidence=confidence,
        )

    def run(self, question: str) -> ClassifierResult:
        start = time.perf_counter()
        try:
            intent = self.classify(question)
            error = None
        except Exception as exc:
            intent, error = None, f"{type(exc).__name__}: {exc}"[:300]
        return ClassifierResult(self.name, self.version, intent, int((time.perf_counter() - start) * 1000), error)

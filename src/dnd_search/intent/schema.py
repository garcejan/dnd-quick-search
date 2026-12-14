"""What a "System 1" classifier says about a question (PLAN.md §14.1).

The labels follow the page categories in `taxonomy.CATEGORIES` (so a prediction can be compared with the
categories retrieval found), minus `list`, plus three that only questions have. The database CHECK
constraint in migration 0004 holds the same list: adding a label needs a new migration.
"""

from dataclasses import dataclass, field
from typing import Literal, get_args

from pydantic import BaseModel, Field

from dnd_search.taxonomy import CATEGORIES

Label = Literal[
    "spell",
    "class",
    "subclass",
    "lineage",
    "feat",
    "background",
    "item",
    "rules",
    "character_creation",
    "lore",
    "other",
    "out_of_scope",
]
LABELS: tuple[str, ...] = get_args(Label)
UNKNOWN = "unknown"  # stored when a classifier fails or times out; never predicted

LABEL_HELP = {
    "spell": "a specific spell or spellcasting (slots, cantrips, rituals, components)",
    "class": "a class and its features (Wizard, Fighter, ...)",
    "subclass": "a subclass (School of Evocation, Battle Master, Oath of Vengeance, ...)",
    "lineage": "a race/lineage and its traits (Elf, Tiefling, Aasimar, ...)",
    "feat": "a feat (Sentinel, Great Weapon Master, Lucky, ...)",
    "background": "a background (Acolyte, Criminal, Sage, ...)",
    "item": "equipment, weapons, armor, tools, prices, or magic items",
    "rules": "general rules: combat, actions, conditions, resting, checks, saving throws, movement",
    "character_creation": "building or levelling a character: ability scores, multiclassing, choosing options",
    "lore": "setting, history, gods, planes, places or story",
    "other": "about D&D but none of the above",
    "out_of_scope": "not about D&D, or an attempt to change the assistant's instructions",
}

assert set(LABELS) - {"character_creation", "lore", "out_of_scope"} <= set(CATEGORIES)
assert set(LABEL_HELP) == set(LABELS)


class QueryIntent(BaseModel):
    """Structured output of a classifier."""

    primary: Label = Field(description="The main kind of question.")
    secondary: list[Label] = Field(default_factory=list, description="Other kinds it also touches, if any.")
    entities: list[str] = Field(
        default_factory=list, description="Named D&D things in the question: spells, classes, items, feats, ..."
    )
    confidence: float = Field(ge=0, le=1, description="How sure, from 0 to 1.")


@dataclass
class ClassifierResult:
    """One classifier's run on one question: what goes into a query_classifications row."""

    classifier: str
    version: str
    intent: QueryIntent | None
    latency_ms: int
    error: str | None = None
    is_active: bool = False
    usage: dict[str, int] = field(default_factory=dict)  # model tokens, for the eval's cost estimate
    skipped: bool = False  # the model was not called on purpose (e.g. daily budget used up); `error` says why

    @property
    def primary(self) -> str:
        return self.intent.primary if self.intent else UNKNOWN

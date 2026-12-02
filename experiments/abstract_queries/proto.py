"""Prototype: abstract / fuzzy query generation for ScentBench (design validation).

Does NOT modify anything under scentbench/. It layers three abstraction operators
on top of the existing Constraints/matches() machinery:

  A. hypernym note-groups  -> disjunctive `any_notes` (gold = union over members)
  B. attribute paraphrases -> the existing categorical fields, possibly a DNF of readings
  C. derived concepts      -> numeric filters on fields the CSV has but tools ignore

Ground truth is a DNF (list of ExtConstraints); matches_dnf() is `any(matches_ext)`
and matches_ext() is `matches()` AND the extra clauses. Nothing is re-implemented.

Run:  .venv/bin/python -m experiments.abstract_queries.proto --per-level 40 --seed 0 --show 15
"""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from dataclasses import dataclass, field, asdict
from pathlib import Path

import pandas as pd

from scentbench.catalog import Catalog, build_high_confidence_subset
from scentbench.constraints import Constraints, matches, gold_ids
from scentbench.normalize import Perfume, SEASONS, normalize_token

ROOT = Path(__file__).resolve().parents[2]

# ---------------------------------------------------------------------------
# Side table: derived numeric fields the current Catalog does not load.
# (In the real implementation these become Perfume fields; here a side table
# keeps scentbench/catalog.py untouched.)
# ---------------------------------------------------------------------------
_SIDE_COLS = ["id", "year", "people", "have", "price_value_avg",
              "rating_b1", "rating_b2", "rating_b3", "rating_b4", "rating_b5",
              "price_value_b1", "price_value_b2", "price_value_b3", "price_value_b4", "price_value_b5"]


class Derived:
    """id -> dict(year, people, have, price_value, low_share, n_rating_votes, n_price_votes)."""

    def __init__(self, csv=ROOT / "data" / "raw" / "perfumes.csv"):
        df = pd.read_csv(csv, usecols=_SIDE_COLS, low_memory=False)
        rb = df[[f"rating_b{i}" for i in range(1, 6)]].fillna(0)
        pv = df[[f"price_value_b{i}" for i in range(1, 6)]].fillna(0)
        tot = rb.sum(axis=1)
        low = (rb.rating_b1 + rb.rating_b2) / tot.where(tot > 0)
        self.d: dict[int, dict] = {}
        for pid, yr, ppl, have, pva, ls, nt, npv in zip(
                df.id, df.year, df.people, df.have, df.price_value_avg, low, tot, pv.sum(axis=1)):
            self.d[int(pid)] = dict(
                year=int(yr) if pd.notna(yr) else None,
                people=int(ppl) if pd.notna(ppl) else 0,
                have=int(have) if pd.notna(have) else 0,
                price_value=float(pva) if pd.notna(pva) else None,
                low_share=float(ls) if pd.notna(ls) else None,
                n_rating_votes=int(nt), n_price_votes=int(npv))

    def __getitem__(self, pid: int) -> dict:
        return self.d[pid]


# ---------------------------------------------------------------------------
# Extended constraints + predicate (the only new predicate logic).
# ---------------------------------------------------------------------------
@dataclass
class ExtConstraints:
    base: Constraints = field(default_factory=Constraints)
    any_notes: list[list[str]] = field(default_factory=list)   # each inner list: >=1 must be present
    min_year: int | None = None
    max_year: int | None = None
    min_people: int | None = None
    max_people: int | None = None
    min_price_value: float | None = None
    max_low_rating_share: float | None = None
    min_low_rating_share: float | None = None

    def to_dict(self) -> dict:
        d = self.base.to_dict()
        for k, v in asdict(self).items():
            if k != "base" and v not in (None, [], ""):
                d[k] = v
        return d


# Vote-count gates so numeric derived fields are only label-bearing when supported.
MIN_PRICE_VOTES = 20
MIN_RATING_VOTES_FOR_SHARE = 30


_NOTE_CACHE: dict[int, frozenset] = {}


def _notes(p: Perfume) -> frozenset:
    """Memoised p.note_set (the property rebuilds a set on every access)."""
    s = _NOTE_CACHE.get(p.id)
    if s is None:
        s = _NOTE_CACHE[p.id] = frozenset(p.note_set)
    return s


def _matches_base_fast(p: Perfume, c: Constraints) -> bool:
    """Same decision as scentbench.constraints.matches, with the note set memoised.

    Only the set construction is cached; every comparison is the original one.
    (In the real implementation the cache moves into Perfume/Catalog and this
    shim disappears: matches() itself is called.)
    """
    notes = _notes(p)
    accords = p.accord_set  # dict keys view -> cheap
    for n in c.required_notes:
        if normalize_token(n) not in notes:
            return False
    for n in c.excluded_notes:
        if normalize_token(n) in notes:
            return False
    for a in c.required_accords:
        if normalize_token(a) not in accords:
            return False
    for a in c.excluded_accords:
        if normalize_token(a) in accords:
            return False
    if c.gender and (p.gender or "").lower() != c.gender.lower():
        return False
    for s in c.seasons:
        if p.season_label(s) is not True:
            return False
    if c.daypart and p.daypart_label(c.daypart) is not True:
        return False
    if c.longevity and p.longevity_label() != c.longevity:
        return False
    if c.sillage and p.sillage_label() != c.sillage:
        return False
    if c.min_rating is not None and (p.rating_avg is None or p.rating_avg < c.min_rating):
        return False
    return True


def matches_ext(p: Perfume, der: Derived, ec: ExtConstraints) -> bool:
    if not _matches_base_fast(p, ec.base):
        return False
    notes = _notes(p)
    for group in ec.any_notes:
        if not any(normalize_token(m) in notes for m in group):
            return False
    d = der[p.id]
    if ec.min_year is not None and (d["year"] is None or d["year"] < ec.min_year):
        return False
    if ec.max_year is not None and (d["year"] is None or d["year"] > ec.max_year):
        return False
    # people/price/share are vote aggregates: only trusted on the >=50-rater pool
    if ec.min_people is not None and not (p.votes_trustworthy and d["people"] >= ec.min_people):
        return False
    if ec.max_people is not None and not (p.votes_trustworthy and d["people"] <= ec.max_people):
        return False
    if ec.min_price_value is not None:
        if d["price_value"] is None or d["n_price_votes"] < MIN_PRICE_VOTES or d["price_value"] < ec.min_price_value:
            return False
    if ec.max_low_rating_share is not None or ec.min_low_rating_share is not None:
        if d["low_share"] is None or d["n_rating_votes"] < MIN_RATING_VOTES_FOR_SHARE:
            return False
        if ec.max_low_rating_share is not None and d["low_share"] > ec.max_low_rating_share:
            return False
        if ec.min_low_rating_share is not None and d["low_share"] < ec.min_low_rating_share:
            return False
    return True


def matches_dnf(p: Perfume, der: Derived, readings: list[ExtConstraints]) -> bool:
    return any(matches_ext(p, der, r) for r in readings)


def _candidates(cat: Catalog, ec: ExtConstraints) -> set[int]:
    seeds = []
    for n in ec.base.required_notes:
        seeds.append(cat.note_index.get(normalize_token(n), set()))
    for a in ec.base.required_accords:
        seeds.append(cat.accord_index.get(normalize_token(a), set()))
    for g in ec.any_notes:
        u: set[int] = set()
        for m in g:
            u |= cat.note_index.get(normalize_token(m), set())
        seeds.append(u)
    if not seeds:
        return set(cat.by_id)
    return set.intersection(*seeds) if len(seeds) > 1 else set(seeds[0])


def gold_ext(cat: Catalog, der: Derived, readings: list[ExtConstraints], cap: int | None = None) -> list[int]:
    out: set[int] = set()
    for r in readings:
        for pid in sorted(_candidates(cat, r)):
            if pid in out:
                continue
            if matches_ext(cat.by_id[pid], der, r):
                out.add(pid)
                if cap and len(out) >= cap:
                    return sorted(out)
    return sorted(out)


# ---------------------------------------------------------------------------
# LEXICON (committed resource). Every member is validated against the catalog
# vocabulary at load; phrasings carry a split tag ("train" / "test").
# ---------------------------------------------------------------------------
NOTE_GROUPS: dict[str, dict] = {
    "white_flowers": dict(
        members=["jasmine", "tuberose", "orange blossom", "gardenia", "ylang ylang", "lily of the valley",
                 "magnolia", "frangipani", "neroli", "jasmine sambac", "honeysuckle", "lily", "white flowers"],
        phrasings={"train": ["white flowers", "big white blooms", "a heady white-floral bouquet"],
                   "test": ["creamy white petals"]}),
    "rose": dict(
        members=["rose", "bulgarian rose", "turkish rose", "damask rose", "peony", "geranium"],
        phrasings={"train": ["a rosy heart", "rose-forward notes", "roses"],
                   "test": ["a garden-rose feel"]}),
    "citrus_fruit": dict(
        members=["bergamot", "lemon", "mandarin orange", "grapefruit", "orange", "lime", "tangerine",
                 "bitter orange", "mandarin", "citruses", "yuzu", "blood orange", "citron", "amalfi lemon",
                 "sicilian lemon", "calabrian bergamot", "petitgrain"],
        phrasings={"train": ["zesty citrus peel", "a bright citrus opening", "zesty notes"],
                   "test": ["a squeeze of citrus"]}),
    "resins": dict(
        members=["labdanum", "benzoin", "myrrh", "olibanum", "frankincense", "elemi", "styrax", "opoponax",
                 "peru balsam", "tolu balsam", "resins"],
        phrasings={"train": ["balsamic resins", "a resinous base", "church-like resins"],
                   "test": ["sticky amber resins"]}),
    "dry_woods": dict(
        members=["sandalwood", "cedar", "vetiver", "cedarwood", "guaiac wood", "virginia cedar", "cashmere wood",
                 "cypress", "oak", "pine", "fir", "atlas cedar", "palisander rosewood", "woody notes", "woodsy notes"],
        phrasings={"train": ["dry woods", "a woody backbone", "a base of woods"],
                   "test": ["a forest-floor woodiness"]}),
    "oud": dict(
        members=["agarwood (oud)", "oud", "agarwood"],
        phrasings={"train": ["oud", "an oudy base", "agarwood"],
                   "test": ["that dark Middle-Eastern wood"]}),
    "dessert": dict(
        members=["caramel", "honey", "praline", "sugar", "chocolate", "cacao", "coffee", "almond", "hazelnut",
                 "milk", "whipped cream"],
        phrasings={"train": ["dessert-like notes", "edible, pastry-like notes", "a gourmand sweetness"],
                   "test": ["patisserie notes"]}),
    "boozy": dict(
        members=["rum", "cognac", "whiskey", "wine", "champagne"],
        phrasings={"train": ["a boozy note", "a liquor-like note"],
                   "test": ["a splash of spirits"]}),
    "orchard_fruit": dict(
        members=["peach", "pear", "apple", "plum", "apricot", "green apple", "red apple", "cherry", "fig"],
        phrasings={"train": ["orchard fruit", "juicy stone fruit or apple", "a fruity-orchard note"],
                   "test": ["ripe tree fruit"]}),
    "berries": dict(
        members=["raspberry", "black currant", "cassis", "blackcurrant", "strawberry", "blackberry", "red berries",
                 "red fruits", "pomegranate"],
        phrasings={"train": ["berries", "a berry note", "jammy berries"],
                   "test": ["a handful of ripe berries"]}),
    "tropical_fruit": dict(
        members=["pineapple", "coconut", "mango", "passionfruit", "litchi", "melon", "watermelon"],
        phrasings={"train": ["tropical fruit", "a tropical-fruit note", "piña-colada fruit"],
                   "test": ["exotic fruit"]}),
    "warm_spices": dict(
        members=["cinnamon", "nutmeg", "cloves", "clove", "cardamom", "ginger", "saffron", "cumin", "anise",
                 "star anise", "licorice", "spices", "spicy notes"],
        phrasings={"train": ["warm kitchen spices", "a spicy kick", "baking spices"],
                   "test": ["a spice-rack warmth"]}),
    "pepper": dict(
        members=["pink pepper", "black pepper", "pepper"],
        phrasings={"train": ["a peppery bite", "pepper", "peppery notes"],
                   "test": ["a crack of pepper"]}),
    "herbs": dict(
        members=["lavender", "sage", "clary sage", "rosemary", "basil", "thyme", "mint", "artemisia", "chamomile",
                 "eucalyptus", "juniper", "juniper berries", "herbal notes", "angelica"],
        phrasings={"train": ["aromatic herbs", "a herbal note", "herby notes"],
                   "test": ["kitchen-garden herbs"]}),
    "green": dict(
        members=["green notes", "galbanum", "violet leaf", "green leaves", "grass", "green tea", "tea", "black tea",
                 "rhubarb"],
        phrasings={"train": ["green, leafy notes", "crushed-leaf greenness", "a green snap"],
                   "test": ["freshly cut stems"]}),
    "powdery_florals": dict(
        members=["iris", "orris", "orris root", "violet", "heliotrope", "mimosa", "powdery notes"],
        phrasings={"train": ["powdery florals", "iris-like powderiness", "a cosmetic powderiness"],
                   "test": ["a makeup-bag softness"]}),
    "musk": dict(
        members=["white musk", "ambrette", "ambrette (musk mallow)", "musk"],
        phrasings={"train": ["musk", "a musky base", "clean musks"],
                   "test": ["a soft musky trail"]}),
    "animalic": dict(
        members=["civet", "castoreum", "ambergris", "leather", "suede"],
        phrasings={"train": ["animalic notes", "a dirty, animalic streak", "leathery-animalic notes"],
                   "test": ["a feral edge"]}),
    "smoky": dict(
        members=["incense", "smoke", "birch", "guaiac wood", "olibanum", "tobacco"],
        phrasings={"train": ["smoky notes", "a whiff of smoke", "a smoky, incense-y feel"],
                   "test": ["campfire smoke"]}),
    "aquatic": dict(
        members=["sea notes", "watery notes", "water notes", "ozonic notes", "salt", "water lily", "lotus"],
        phrasings={"train": ["aquatic notes", "watery, marine notes", "a sea-breeze note"],
                   "test": ["an ocean-air feel"]}),
    "vanilla_family": dict(
        members=["vanilla", "vanille", "madagascar vanilla", "bourbon vanilla", "tonka bean", "tonka", "coumarin"],
        phrasings={"train": ["vanilla", "a vanillic base", "creamy vanilla"],
                   "test": ["a custardy warmth"]}),
    "mossy_earthy": dict(
        members=["oakmoss", "oak moss", "moss", "patchouli", "vetiver"],
        phrasings={"train": ["mossy, earthy notes", "earthy notes", "a mossy base"],
                   "test": ["damp-earth notes"]}),
}

# Whole groups never seen as hypernym targets in training traces.
HELD_OUT_GROUPS = ["boozy", "powdery_florals", "smoky", "orchard_fruit", "aquatic"]

# Attribute paraphrases. Each phrasing maps to a list of *readings* (DNF); a
# reading is a dict of Constraints fields. Generous by design: the gold set is
# the union of all listed readings, so a stricter model reading is never wrong.
ATTR_PHRASES: dict[str, dict] = {
    # value key -> {readings, phrasings{train,test}}
    "season:summer": dict(readings=[{"seasons": ["summer"]}],
                          phrasings={"train": ["for hot weather", "for the beach", "for a heatwave"],
                                     "test": ["for when it's sweltering"]}),
    "season:winter": dict(readings=[{"seasons": ["winter"]}],
                          phrasings={"train": ["for cold weather", "for snowy days", "for the depths of winter"],
                                     "test": ["for when it's freezing out"]}),
    "season:autumn": dict(readings=[{"seasons": ["autumn"]}],
                          phrasings={"train": ["for fall", "for crisp autumn days", "for sweater weather"],
                                     "test": ["for when the leaves turn"]}),
    "season:spring": dict(readings=[{"seasons": ["spring"]}],
                          phrasings={"train": ["for springtime", "for mild spring days"],
                                     "test": ["for the first warm days of the year"]}),
    "daypart:day": dict(readings=[{"daypart": "day"}],
                        phrasings={"train": ["for daytime", "for the office", "for daily wear"],
                                   "test": ["for wearing in daylight"]}),
    "daypart:night": dict(readings=[{"daypart": "night"}],
                          phrasings={"train": ["for a night out", "for evenings", "for date night"],
                                     "test": ["for after dark"]}),
    "longevity:long": dict(readings=[{"longevity": "long"}],
                           phrasings={"train": ["that lasts all day", "with serious staying power",
                                                "that won't fade by lunchtime"],
                                      "test": ["that really goes the distance"]}),
    "longevity:moderate": dict(readings=[{"longevity": "moderate"}],
                               phrasings={"train": ["that lasts a few hours", "with moderate staying power"],
                                          "test": ["that hangs around for an afternoon"]}),
    "sillage:intimate": dict(readings=[{"sillage": "intimate"}],
                             phrasings={"train": ["that stays close to the skin", "a skin scent", "that isn't loud"],
                                        "test": ["that only someone hugging me would notice"]}),
    "sillage:strong": dict(readings=[{"sillage": "strong"}],
                           phrasings={"train": ["that fills a room", "that projects a lot", "a real projector"],
                                      "test": ["that announces you from across the room"]}),
    "sillage:moderate": dict(readings=[{"sillage": "moderate"}],
                             phrasings={"train": ["with moderate projection", "that projects a bit but not too much"],
                                        "test": ["with a polite amount of projection"]}),
    # gender: "for a man" is generously read as male OR unisex (two readings)
    "gender:male": dict(readings=[{"gender": "male"}, {"gender": "unisex"}],
                        phrasings={"train": ["for a man", "for my boyfriend", "for my dad"],
                                   "test": ["for my brother"]}),
    "gender:female": dict(readings=[{"gender": "female"}, {"gender": "unisex"}],
                          phrasings={"train": ["for a woman", "for my girlfriend", "for my mum"],
                                     "test": ["for my sister"]}),
}

# Accord paraphrases (positive) -- a "citrusy" request is genuinely ambiguous
# between the accord and the note family, so it carries two readings.
ACCORD_PHRASES: dict[str, dict] = {
    "woody": dict(readings=[{"required_accords": ["woody"]}],
                  phrasings={"train": ["woodsy", "woody in character"], "test": ["woody through and through"]}),
    "citrus": dict(readings=[{"required_accords": ["citrus"]}, {"any_notes": [NOTE_GROUPS["citrus_fruit"]["members"]]}],
                   phrasings={"train": ["citrusy", "citrusy-sparkling"], "test": ["lemony-bright"]}),
    "sweet": dict(readings=[{"required_accords": ["sweet"]}],
                  phrasings={"train": ["sweet", "on the sweeter side"], "test": ["sugary"]}),
    "fresh": dict(readings=[{"required_accords": ["fresh"]}],
                  phrasings={"train": ["fresh", "clean and fresh"], "test": ["crisp and fresh"]}),
    "warm spicy": dict(readings=[{"required_accords": ["warm spicy"]}],
                       phrasings={"train": ["warm and spicy", "warm-spicy"], "test": ["cosy-spicy"]}),
    "powdery": dict(readings=[{"required_accords": ["powdery"]}],
                    phrasings={"train": ["powdery", "soft and powdery"], "test": ["talc-soft"]}),
    "smoky": dict(readings=[{"required_accords": ["smoky"]}, {"any_notes": [NOTE_GROUPS["smoky"]["members"]]}],
                  phrasings={"train": ["smoky", "smoky-edged"], "test": ["like a bonfire"]}),
    "floral": dict(readings=[{"required_accords": ["floral"]}],
                   phrasings={"train": ["floral", "flowery"], "test": ["bouquet-like"]}),
    "amber": dict(readings=[{"required_accords": ["amber"]}],
                  phrasings={"train": ["ambery", "warm and ambery"], "test": ["resinous-amber"]}),
    "aromatic": dict(readings=[{"required_accords": ["aromatic"]}],
                     phrasings={"train": ["aromatic", "herbal-aromatic"], "test": ["barbershop-aromatic"]}),
}

# Exclusions rendered fuzzily. Excluding an accord is one token; excluding a
# note *group* means excluding every member (conjunction) -- the strict reading.
EXCL_PHRASES: dict[str, dict] = {
    "no_accord:sweet": dict(excluded_accords=["sweet"],
                            phrasings={"train": ["nothing sugary", "no sweetness at all"], "test": ["zero sweetness"]}),
    "no_accord:smoky": dict(excluded_accords=["smoky"],
                            phrasings={"train": ["nothing smoky", "no smoke"], "test": ["no bonfire vibes"]}),
    "no_accord:powdery": dict(excluded_accords=["powdery"],
                              phrasings={"train": ["nothing powdery", "no powder"], "test": ["no talc feel"]}),
    "no_accord:animalic": dict(excluded_accords=["animalic"],
                               phrasings={"train": ["nothing animalic", "nothing dirty"], "test": ["no barnyard"]}),
    "no_accord:aquatic": dict(excluded_accords=["aquatic"],
                              phrasings={"train": ["nothing aquatic", "no watery stuff"], "test": ["no sea-breeze"]}),
    "no_group:vanilla_family": dict(excluded_notes=NOTE_GROUPS["vanilla_family"]["members"],
                                    phrasings={"train": ["no vanilla or tonka", "vanilla-free"], "test": ["keep vanilla out of it"]}),
    "no_group:oud": dict(excluded_notes=NOTE_GROUPS["oud"]["members"],
                         phrasings={"train": ["no oud", "oud-free"], "test": ["none of that agarwood"]}),
    "no_group:rose": dict(excluded_notes=NOTE_GROUPS["rose"]["members"],
                          phrasings={"train": ["no rose", "rose-free"], "test": ["not rosy at all"]}),
}

# Derived concepts. PUBLISHED in the system prompt as a glossary (see design doc).
# Explicit pair renders the definition literally.
CONCEPTS: dict[str, dict] = {
    "under_the_radar": dict(ext=dict(max_people=150),
                            explicit="is rated by at most 150 people",
                            phrasings={"train": ["under the radar", "little-known"], "test": ["obscure"]}),
    "popular": dict(ext=dict(min_people=1000),
                    explicit="is rated by at least 1000 people",
                    phrasings={"train": ["popular", "well-known"], "test": ["a crowd favourite"]}),
    "vintage": dict(ext=dict(max_year=1999),
                    explicit="was released in 1999 or earlier",
                    phrasings={"train": ["vintage", "an old-school classic"], "test": ["from the last century"]}),
    "recent": dict(ext=dict(min_year=2022),
                   explicit="was released in 2022 or later",
                   phrasings={"train": ["a recent release", "something new"], "test": ["fresh off the press"]}),
    "good_value": dict(ext=dict(min_price_value=3.5),
                       explicit="has a community price-value score of at least 3.5",
                       phrasings={"train": ["good value for money", "bang for the buck"], "test": ["that won't feel overpriced"]}),
    "safe_blind_buy": dict(ext=dict(max_low_rating_share=0.08), base=dict(min_rating=4.0),
                           explicit="is rated at least 4.0 with at most 8% of ratings being 1 or 2 stars",
                           phrasings={"train": ["a safe blind buy", "a crowd-pleaser"], "test": ["something nobody hates"]}),
    "polarizing": dict(ext=dict(min_low_rating_share=0.20),
                       explicit="has at least 20% of ratings being 1 or 2 stars",
                       phrasings={"train": ["polarizing", "love-it-or-hate-it"], "test": ["divisive"]}),
    "underrated": dict(ext=dict(max_people=200), base=dict(min_rating=4.0),
                       explicit="is rated at least 4.0 by at most 200 people",
                       phrasings={"train": ["underrated", "a hidden gem"], "test": ["criminally overlooked"]}),
    "beast_mode": dict(ext=dict(), base=dict(longevity="long", sillage="strong"),
                       explicit="has long longevity and strong sillage",
                       phrasings={"train": ["beast mode", "a powerhouse"], "test": ["nuclear"]}),
}
HELD_OUT_CONCEPTS = ["polarizing", "vintage"]

OPENERS = ["I'm looking for", "Can you find me", "I want", "Recommend me", "Any ideas for", "Help me find"]


# ---------------------------------------------------------------------------
# Generator
# ---------------------------------------------------------------------------
@dataclass
class AbstractTask:
    id: str
    level: str                       # A1..A5
    kind: str
    prompt_abstract: str
    prompt_explicit: str
    readings: list[dict]             # DNF, each ExtConstraints.to_dict()
    canonical: dict                  # explicit-variant constraints (one reading, Constraints/Ext dict)
    solvable: bool
    gold_count_abstract: int
    gold_count_explicit: int
    group: str | None
    canonical_member: str | None
    member_hits: int                 # how many group members give count>0 under the other constraints
    n_members: int
    oracle_depth: int                # index (1-based) of first member in frequency order that works
    split_tags: list[str]            # which lexicon entries (with split) were used
    seed_id: int


def _ec_from(d: dict) -> ExtConstraints:
    base_keys = set(Constraints().__dict__.keys())
    base = Constraints(**{k: v for k, v in d.items() if k in base_keys})
    ext = {k: v for k, v in d.items() if k not in base_keys}
    return ExtConstraints(base=base, **ext)


def _merge(*parts: dict) -> dict:
    """Merge constraint dicts; list fields concatenate, scalars must not conflict."""
    out: dict = {}
    for p in parts:
        for k, v in p.items():
            if isinstance(v, list):
                out.setdefault(k, [])
                out[k] = out[k] + [x for x in v if x not in out[k]]
            else:
                if k in out and out[k] != v:
                    raise ValueError(f"conflict on {k}: {out[k]} vs {v}")
                out[k] = v
    return out


class AbstractGenerator:
    def __init__(self, cat: Catalog, der: Derived, seed: int = 0, split: str = "train"):
        self.cat, self.der = cat, der
        self.rng = random.Random(seed)
        self.split = split
        self.pool = sorted(build_high_confidence_subset(cat, 50))
        # validate lexicon against catalog vocabulary
        self.groups: dict[str, list[str]] = {}
        for g, spec in NOTE_GROUPS.items():
            mem = [m for m in spec["members"] if m in cat.note_vocab]
            missing = [m for m in spec["members"] if m not in cat.note_vocab]
            if missing:
                print(f"  [lexicon] group {g}: dropping unknown members {missing}")
            # frequency order (deterministic oracle enumeration order)
            mem.sort(key=lambda m: (-cat.note_vocab[m], m))
            self.groups[g] = mem
        self.note_to_groups: dict[str, list[str]] = {}
        for g, mem in self.groups.items():
            for m in mem:
                self.note_to_groups.setdefault(m, []).append(g)
        self.usable_groups = [g for g in self.groups if split == "test" or g not in HELD_OUT_GROUPS]
        self.usable_concepts = [c for c in CONCEPTS if split == "test" or c not in HELD_OUT_CONCEPTS]

    # -- phrasing helpers -----------------------------------------------------
    def _phr(self, spec: dict, tag_out: list[str], key: str) -> str:
        opts = spec["phrasings"][self.split]
        ph = self.rng.choice(opts)
        tag_out.append(f"{key}@{self.split}")
        return ph

    def _seed(self) -> Perfume:
        return self.cat.by_id[self.rng.choice(self.pool)]

    def _seed_group(self):
        """Seed perfume + a group it belongs to (via one of its notes) + that member."""
        for _ in range(50):
            p = self._seed()
            cands = [(n, g) for n in sorted(p.note_set) for g in self.note_to_groups.get(n, []) if g in self.usable_groups]
            if cands:
                n, g = self.rng.choice(cands)
                return p, g, n
        return None, None, None

    def _seed_attrs(self, p: Perfume, k: int, tags: list[str]) -> tuple[list[dict], list[str], list[str]]:
        """Pick up to k attribute constraints the seed satisfies; return (reading-dicts, abstract phrases, explicit phrases)."""
        avail = []
        for s in SEASONS:
            if p.season_label(s) is True:
                avail.append(f"season:{s}")
        for d in ("day", "night"):
            if p.daypart_label(d) is True:
                avail.append(f"daypart:{d}")
        if p.longevity_label() in ("long", "moderate"):
            avail.append(f"longevity:{p.longevity_label()}")
        if p.sillage_label():
            avail.append(f"sillage:{p.sillage_label()}")
        if (p.gender or "") in ("male", "female"):
            avail.append(f"gender:{p.gender}")
        self.rng.shuffle(avail)
        chosen = avail[:k]
        readings, abs_ph, exp_ph = [], [], []
        for key in chosen:
            spec = ATTR_PHRASES[key]
            readings.append(spec["readings"])          # list of alternative readings for this slot
            abs_ph.append(self._phr(spec, tags, key))
            exp_ph.append(_explicit_attr(key))
        return readings, abs_ph, exp_ph

    def _render_abstract(self, group_ph: str, extra: list[str], excl: str | None, concept_ph: str | None) -> str:
        op = self.rng.choice(OPENERS)
        s = f"{op} something with {group_ph}"
        if extra:
            s += " " + ", ".join(extra)
        if concept_ph:
            s += f" — ideally {concept_ph}"
        if excl:
            s += f", {excl}"
        return s + "."

    @staticmethod
    def _render_explicit(parts: list[str]) -> str:
        if len(parts) == 1:
            return f"Find a perfume that {parts[0]}."
        return "Find a perfume that " + ", ".join(parts[:-1]) + ", and " + parts[-1] + "."

    # -- core: build the DNF and evaluate ------------------------------------
    def _finalize(self, level, kind, p, g, member, slot_readings: list[list[dict]], fixed: dict,
                  prompt_abs, prompt_exp, canonical_extra: dict, tags, solvable=True) -> AbstractTask | None:
        # DNF = product over slots of alternative readings, each merged with fixed clauses
        import itertools
        combos = list(itertools.product(*slot_readings)) if slot_readings else [()]
        readings = []
        for combo in combos:
            try:
                d = _merge(fixed, *combo)
            except ValueError:
                continue
            readings.append(d)
        if not readings:
            return None
        ecs = [_ec_from(d) for d in readings]
        gold_abs = gold_ext(self.cat, self.der, ecs, cap=None)
        if solvable and not gold_abs:
            return None
        if not solvable and gold_abs:
            return None
        # explicit canonical: the seed's own member + the first reading of each slot
        canon = _merge({k: v for k, v in fixed.items() if k != "any_notes"},
                       {"required_notes": [member]} if member else {}, canonical_extra,
                       *[sr[0] for sr in slot_readings])
        gold_exp = gold_ext(self.cat, self.der, [_ec_from(canon)], cap=None)
        if solvable and not gold_exp:
            return None
        # member hit-rate and oracle depth: enumerate members in frequency order,
        # under the *canonical* reading of the other slots (what an oracle would emit)
        hits, depth = 0, 0
        if g:
            other = _merge({k: v for k, v in fixed.items() if k != "any_notes"}, canonical_extra,
                           *[sr[0] for sr in slot_readings])
            for i, m in enumerate(self.groups[g], 1):
                gm = gold_ext(self.cat, self.der, [_ec_from(_merge(other, {"required_notes": [m]}))], cap=1)
                if gm:
                    hits += 1
                    if depth == 0:
                        depth = i
        return AbstractTask(
            id=f"{level}-{kind}-{self.rng.randrange(10**9):09d}", level=level, kind=kind,
            prompt_abstract=prompt_abs, prompt_explicit=prompt_exp,
            readings=[e.to_dict() for e in ecs], canonical=_ec_from(canon).to_dict(),
            solvable=solvable, gold_count_abstract=len(gold_abs), gold_count_explicit=len(gold_exp),
            group=g, canonical_member=member, member_hits=hits, n_members=len(self.groups[g]) if g else 0,
            oracle_depth=depth, split_tags=tags, seed_id=p.id)

    # -- levels ---------------------------------------------------------------
    def a1(self):
        """Hypernym only. Pairs with L1."""
        p, g, n = self._seed_group()
        if not p:
            return None
        tags = []
        gph = self._phr(NOTE_GROUPS[g], tags, f"group:{g}")
        fixed = {"any_notes": [self.groups[g]]}
        return self._finalize("A1", "hypernym", p, g, n, [], fixed,
                              self._render_abstract(gph, [], None, None),
                              self._render_explicit([f"contains {n}"]), {}, tags)

    def a2(self):
        """Hypernym + 1-2 paraphrased vote attributes. Pairs with L4 (without exclusion)."""
        p, g, n = self._seed_group()
        if not p:
            return None
        tags = []
        gph = self._phr(NOTE_GROUPS[g], tags, f"group:{g}")
        slots, abs_ph, exp_ph = self._seed_attrs(p, 2, tags)
        if not slots:
            return None
        fixed = {"any_notes": [self.groups[g]]}
        return self._finalize("A2", "hypernym_attr", p, g, n, slots, fixed,
                              self._render_abstract(gph, abs_ph, None, None),
                              self._render_explicit([f"contains {n}"] + exp_ph), {}, tags)

    def a3(self):
        """Hypernym + paraphrased accord + attribute + fuzzy exclusion. Pairs with L3/L4."""
        p, g, n = self._seed_group()
        if not p:
            return None
        tags = []
        gph = self._phr(NOTE_GROUPS[g], tags, f"group:{g}")
        # accord the seed has
        accs = [a for a in ACCORD_PHRASES if a in p.accord_set]
        if not accs:
            return None
        acc = self.rng.choice(accs)
        acc_ph = self._phr(ACCORD_PHRASES[acc], tags, f"accord:{acc}")
        slots = [ACCORD_PHRASES[acc]["readings"]]
        s2, abs_ph, exp_ph = self._seed_attrs(p, 1, tags)
        slots += s2
        # exclusion the seed satisfies
        excls = []
        for k, spec in EXCL_PHRASES.items():
            if spec.get("excluded_accords") and not (set(spec["excluded_accords"]) & p.accord_set):
                excls.append(k)
            if spec.get("excluded_notes") and not (set(spec["excluded_notes"]) & p.note_set):
                excls.append(k)
        if not excls:
            return None
        ek = self.rng.choice(excls)
        espec = EXCL_PHRASES[ek]
        eph = self._phr(espec, tags, ek)
        fixed = _merge({"any_notes": [self.groups[g]]},
                       {k: v for k, v in espec.items() if k in ("excluded_accords", "excluded_notes")})
        exp_parts = [f"contains {n}", f"has {_an(acc)} {acc} accord"] + exp_ph + [_explicit_excl(ek)]
        return self._finalize("A3", "hypernym_accord_excl", p, g, n, slots, fixed,
                              self._render_abstract(gph, [f"that is {acc_ph}"] + abs_ph, eph, None),
                              self._render_explicit(exp_parts), {}, tags)

    def a4(self):
        """Hypernym + attribute + derived concept (glossary). Pairs with an explicit numeric request."""
        p, g, n = self._seed_group()
        if not p:
            return None
        tags = []
        gph = self._phr(NOTE_GROUPS[g], tags, f"group:{g}")
        # concept the seed satisfies
        ok = []
        for c in self.usable_concepts:
            spec = CONCEPTS[c]
            ec = _ec_from(_merge(spec["ext"], spec.get("base", {})))
            if matches_ext(p, self.der, ec):
                ok.append(c)
        if not ok:
            return None
        c = self.rng.choice(ok)
        spec = CONCEPTS[c]
        cph = self._phr(spec, tags, f"concept:{c}")
        slots, abs_ph, exp_ph = self._seed_attrs(p, 1, tags)
        fixed = _merge({"any_notes": [self.groups[g]]}, spec["ext"], spec.get("base", {}))
        exp_parts = [f"contains {n}"] + exp_ph + [spec["explicit"]]
        return self._finalize("A4", "hypernym_concept", p, g, n, slots, fixed,
                              self._render_abstract(gph, abs_ph, None, cph),
                              self._render_explicit(exp_parts), {}, tags)

    def a5(self):
        """Abstention: empty under EVERY reading.

        Recipe: hypernym + a required note + an excluded accord + the seed's vote
        attributes (season, longevity). The extra attributes are what make the
        union-over-members empty; the L7 recipe alone is not enough (0/300).
        """
        self.a5_tries = getattr(self, "a5_tries", 0)
        for _ in range(80):
            self.a5_tries += 1
            p, g, n = self._seed_group()
            if not p:
                continue
            others = [m for m in sorted(p.note_set) if m in self.cat.note_vocab and 800 <= self.cat.note_vocab[m] <= 45000
                      and m not in self.groups[g]]
            accs = [a for a in ("floral", "woody", "sweet", "citrus", "fresh", "amber", "powdery", "musky", "aromatic",
                                "fruity", "warm spicy", "fresh spicy", "white floral", "green", "vanilla") if a in p.accord_set]
            if not others or not accs:
                continue
            n2 = self.rng.choice(others)
            acc = self.rng.choice(accs)
            fixed = {"any_notes": [self.groups[g]], "required_notes": [n2], "excluded_accords": [acc]}
            tags = []
            slots, abs_ph, exp_ph = self._seed_attrs(p, 2, tags)
            canon_attrs = _merge(*[sr[0] for sr in slots]) if slots else {}
            # must be empty under EVERY reading of the attribute slots
            import itertools
            empty = True
            for combo in itertools.product(*slots) if slots else [()]:
                try:
                    d = _merge(fixed, *combo)
                except ValueError:
                    continue
                if gold_ext(self.cat, self.der, [_ec_from(d)], cap=1):
                    empty = False
                    break
            if not empty:
                continue
            gph = self._phr(NOTE_GROUPS[g], tags, f"group:{g}")
            extra = (" " + ", ".join(abs_ph)) if abs_ph else ""
            prompt_abs = (f"{self.rng.choice(OPENERS)} something with {gph} and {n2}{extra}, but with no {acc} accord whatsoever. "
                          f"If nothing fits, tell me.")
            parts = [f"contains {n} and {n2}"] + exp_ph + [f"has NO {acc} accord"]
            prompt_exp = "Find a perfume that " + ", ".join(parts[:-1]) + ", and " + parts[-1] + ". If none exists, say so."
            t = self._finalize("A5", "hypernym_abstain", p, g, n, slots, fixed, prompt_abs, prompt_exp, {}, tags,
                               solvable=False)
            if t:
                return t
        return None

    def a6(self):
        """DEPTH PROBE (not a proposed level yet): hypernym + accord + 2 attrs + exclusion + concept.

        Used only to measure whether member enumeration ever needs >=2 calls when
        the constraint set is as tight as the generator can make it.
        """
        p, g, n = self._seed_group()
        if not p:
            return None
        tags = []
        gph = self._phr(NOTE_GROUPS[g], tags, f"group:{g}")
        accs = [a for a in ACCORD_PHRASES if a in p.accord_set]
        ok = [c for c in self.usable_concepts
              if matches_ext(p, self.der, _ec_from(_merge(CONCEPTS[c]["ext"], CONCEPTS[c].get("base", {}))))]
        excls = [k for k, spec in EXCL_PHRASES.items()
                 if (spec.get("excluded_accords") and not (set(spec["excluded_accords"]) & p.accord_set))
                 or (spec.get("excluded_notes") and not (set(spec["excluded_notes"]) & p.note_set))]
        if not accs or not ok or not excls:
            return None
        acc, c, ek = self.rng.choice(accs), self.rng.choice(ok), self.rng.choice(excls)
        slots = [ACCORD_PHRASES[acc]["readings"]]
        s2, abs_ph, exp_ph = self._seed_attrs(p, 2, tags)
        slots += s2
        spec, espec = CONCEPTS[c], EXCL_PHRASES[ek]
        fixed = _merge({"any_notes": [self.groups[g]]}, spec["ext"], spec.get("base", {}),
                       {k: v for k, v in espec.items() if k in ("excluded_accords", "excluded_notes")})
        acc_ph = self._phr(ACCORD_PHRASES[acc], tags, f"accord:{acc}")
        cph = self._phr(spec, tags, f"concept:{c}")
        eph = self._phr(espec, tags, ek)
        exp_parts = [f"contains {n}", f"has {_an(acc)} {acc} accord"] + exp_ph + [spec["explicit"], _explicit_excl(ek)]
        return self._finalize("A6", "depth_probe", p, g, n, slots, fixed,
                              self._render_abstract(gph, [f"that is {acc_ph}"] + abs_ph, eph, cph),
                              self._render_explicit(exp_parts), {}, tags)

    def generate(self, per_level: int) -> list[AbstractTask]:
        makers = {"A1": self.a1, "A2": self.a2, "A3": self.a3, "A4": self.a4, "A5": self.a5, "A6": self.a6}
        out = []
        for lvl, fn in makers.items():
            got = tries = 0
            seen = set()
            while got < per_level and tries < per_level * 60:
                tries += 1
                t = fn()
                if t is None:
                    continue
                key = json.dumps(t.readings, sort_keys=True)
                if key in seen:
                    continue
                seen.add(key)
                out.append(t)
                got += 1
            print(f"  {lvl}: {got}/{per_level} ({tries} tries)")
        return out


def _an(w: str) -> str:
    return 'an' if w[:1] in 'aeiou' else 'a'


def _explicit_attr(key: str) -> str:
    k, v = key.split(":")
    return {"season": f"suits {v}", "daypart": f"is suitable for {v}time",
            "longevity": f"has {v} longevity", "sillage": f"has {v} sillage",
            "gender": f"is a {v} fragrance"}[k]


def _explicit_excl(key: str) -> str:
    spec = EXCL_PHRASES[key]
    if spec.get("excluded_accords"):
        return f"does not have {_an(spec['excluded_accords'][0])} {spec['excluded_accords'][0]} accord"
    return "does not contain " + ", ".join(spec["excluded_notes"])


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-level", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--split", default="train", choices=["train", "test"])
    ap.add_argument("--show", type=int, default=15)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    print("loading catalog + derived side table ...")
    cat = Catalog.load()
    der = Derived()
    gen = AbstractGenerator(cat, der, seed=args.seed, split=args.split)
    tasks = gen.generate(args.per_level)

    # ---- stats
    import statistics as st
    print("\n=== gold-set sizes (abstract | explicit), member hit-rate, oracle depth ===")
    for lvl in ("A1", "A2", "A3", "A4", "A5", "A6"):
        ts = [t for t in tasks if t.level == lvl]
        if not ts:
            continue
        ga = [t.gold_count_abstract for t in ts]
        ge = [t.gold_count_explicit for t in ts]
        hr = [t.member_hits / t.n_members for t in ts if t.n_members]
        dp = Counter(t.oracle_depth for t in ts)
        multi = sum(1 for t in ts if len(t.readings) > 1)
        print(f"{lvl} n={len(ts)}  abstract gold median={int(st.median(ga))} min={min(ga)} max={max(ga)} | "
              f"explicit gold median={int(st.median(ge))} min={min(ge)} max={max(ge)} | "
              f"member-hit-rate mean={st.mean(hr) if hr else 0:.2f} | depth dist={dict(sorted(dp.items()))} | "
              f"multi-reading tasks={multi}")
    depth_ge2 = sum(1 for t in tasks if t.solvable and t.oracle_depth >= 2)
    print(f"solvable tasks needing >=2 oracle calls (freq-ordered member enumeration): "
          f"{depth_ge2}/{sum(t.solvable for t in tasks)}")

    print(f"\n=== {args.show} examples ===")
    shown = 0
    for lvl in ("A1", "A2", "A3", "A4", "A5", "A6"):
        for t in [x for x in tasks if x.level == lvl][: max(2, args.show // 5)]:
            if shown >= args.show:
                break
            shown += 1
            print(f"\n[{t.id}] group={t.group} canonical={t.canonical_member} "
                  f"gold_abstract={t.gold_count_abstract} gold_explicit={t.gold_count_explicit} "
                  f"member_hits={t.member_hits}/{t.n_members} oracle_depth={t.oracle_depth}")
            print(f"  ABSTRACT: {t.prompt_abstract}")
            print(f"  EXPLICIT: {t.prompt_explicit}")
            print(f"  readings({len(t.readings)}): {json.dumps(t.readings[0])[:300]}" +
                  (f" ... +{len(t.readings)-1} more" if len(t.readings) > 1 else ""))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        with open(args.out, "w") as f:
            for t in tasks:
                f.write(json.dumps(asdict(t)) + "\n")
        print(f"\nwrote {len(tasks)} tasks -> {args.out}")


if __name__ == "__main__":
    main()

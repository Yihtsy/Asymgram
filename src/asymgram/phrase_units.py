"""Rule-based phrase units and treebank statistics for UD-style trees."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping

from .conllu import SentenceList, SentenceLists, Token, TokenList, parse_incr
from .query import iter_sentences


def _base_deprel(deprel: Any) -> str:
    return str(deprel).split(":", 1)[0] if deprel not in (None, "_") else ""


@dataclass(frozen=True)
class PhraseRule:
    """A dependency-relation filter for one rule-based phrase unit."""

    unit_type: str
    head_upos: frozenset[str]
    include_deprels: frozenset[str] | None = None
    exclude_deprels: frozenset[str] = frozenset()
    require_dependent: bool = False
    require_deprels: frozenset[str] = frozenset()

    def accepts_head(self, token: Token) -> bool:
        return token.get("upos") in self.head_upos

    def accepts_child(self, token: Token) -> bool:
        relation = _base_deprel(token.get("deprel"))
        if relation in self.exclude_deprels:
            return False
        return self.include_deprels is None or relation in self.include_deprels


@dataclass(frozen=True)
class UDPhraseProfile:
    """Named collection of phrase rules for one annotation framework."""

    name: str
    rules: Mapping[str, PhraseRule]

    def rule_for(self, unit_type: str) -> PhraseRule:
        normalized = normalize_phrase_unit_type(unit_type)
        try:
            return self.rules[normalized]
        except KeyError as exc:
            raise ValueError(
                f"Profile {self.name!r} does not define unit_type={normalized!r}."
            ) from exc


@dataclass(frozen=True)
class PhraseUnit:
    """A rule-based phrase unit, which may be discontinuous after exclusions."""

    sentence: TokenList
    unit_type: str
    head_id: int
    token_ids: tuple[int, ...]
    profile: str = "ud_basic"
    sent_index: int | None = None

    @property
    def tokens(self) -> list[Token]:
        wanted = set(self.token_ids)
        return [
            token
            for token in self.sentence
            if isinstance(token.get("id"), int) and token.get("id") in wanted
        ]

    @property
    def head(self) -> Token:
        for token in self.sentence:
            if token.get("id") == self.head_id:
                return token
        raise ValueError(f"Phrase head ID not found: {self.head_id}")

    @property
    def text(self) -> str:
        return " ".join(str(token.get("form", "")) for token in self.tokens)

    @property
    def span(self) -> tuple[int, int]:
        return min(self.token_ids), max(self.token_ids)

    @property
    def size(self) -> int:
        return len(self.token_ids)

    @property
    def is_continuous(self) -> bool:
        return list(self.token_ids) == list(range(*self.span)) + [self.span[1]]


@dataclass(frozen=True)
class ClauseRule:
    """A UD dependency-relation rule for one clause type."""

    clause_type: str
    relations: frozenset[str]
    head_upos: frozenset[str] = frozenset({"VERB", "AUX", "ADJ", "NOUN", "PROPN", "PRON"})

    def accepts(self, token: Token, relation: str) -> bool:
        return token.get("upos") in self.head_upos and relation in self.relations


@dataclass(frozen=True)
class ClauseUnit:
    """A typed clause represented by the complete dependency subtree of its head."""

    sentence: TokenList
    clause_type: str
    head_id: int
    token_ids: tuple[int, ...]
    sent_index: int | None = None

    @property
    def tokens(self) -> list[Token]:
        wanted = set(self.token_ids)
        return [
            token
            for token in self.sentence
            if isinstance(token.get("id"), int) and token.get("id") in wanted
        ]

    @property
    def head(self) -> Token:
        for token in self.sentence:
            if token.get("id") == self.head_id:
                return token
        raise ValueError(f"Clause head ID not found: {self.head_id}")

    @property
    def text(self) -> str:
        return " ".join(str(token.get("form", "")) for token in self.tokens)

    @property
    def span(self) -> tuple[int, int]:
        return min(self.token_ids), max(self.token_ids)

    @property
    def size(self) -> int:
        return len(self.token_ids)

    @property
    def is_continuous(self) -> bool:
        return list(self.token_ids) == list(range(*self.span)) + [self.span[1]]


@dataclass(frozen=True)
class ConjunctUnit:
    """One branch of a UD coordination."""

    sentence: TokenList
    coordination_head_id: int
    head_id: int
    token_ids: tuple[int, ...]
    sent_index: int | None = None

    @property
    def tokens(self) -> list[Token]:
        wanted = set(self.token_ids)
        return [
            token
            for token in self.sentence
            if isinstance(token.get("id"), int) and token.get("id") in wanted
        ]

    @property
    def head(self) -> Token:
        for token in self.sentence:
            if token.get("id") == self.head_id:
                return token
        raise ValueError(f"Conjunct head ID not found: {self.head_id}")

    @property
    def text(self) -> str:
        return " ".join(str(token.get("form", "")) for token in self.tokens)

    @property
    def span(self) -> tuple[int, int]:
        return min(self.token_ids), max(self.token_ids)

    @property
    def size(self) -> int:
        return len(self.token_ids)


@dataclass(frozen=True)
class CoordinationUnit:
    """A UD coordination with its first conjunct and direct ``conj`` branches."""

    sentence: TokenList
    head_id: int
    member_ids: tuple[int, ...]
    branch_token_ids: tuple[tuple[int, ...], ...]
    marker_ids: tuple[int, ...] = ()
    sent_index: int | None = None

    @property
    def head(self) -> Token:
        for token in self.sentence:
            if token.get("id") == self.head_id:
                return token
        raise ValueError(f"Coordination head ID not found: {self.head_id}")

    @property
    def conjuncts(self) -> list[ConjunctUnit]:
        return [
            ConjunctUnit(self.sentence, self.head_id, member_id, token_ids, self.sent_index)
            for member_id, token_ids in zip(self.member_ids, self.branch_token_ids)
        ]

    @property
    def markers(self) -> list[Token]:
        wanted = set(self.marker_ids)
        return [
            token
            for token in self.sentence
            if isinstance(token.get("id"), int) and token.get("id") in wanted
        ]

    @property
    def size(self) -> int:
        return len(self.member_ids)

    @property
    def text(self) -> str:
        wanted = {token_id for branch in self.branch_token_ids for token_id in branch}
        wanted.update(self.marker_ids)
        return " ".join(
            str(token.get("form", ""))
            for token in self.sentence
            if isinstance(token.get("id"), int) and token.get("id") in wanted
        )

    @property
    def span(self) -> tuple[int, int]:
        all_ids = [token_id for branch in self.branch_token_ids for token_id in branch]
        return min(all_ids), max(all_ids)


_COMMON_EXCLUDED = frozenset({"case", "punct", "cc", "conj", "discourse", "vocative"})

UD_BASIC_PROFILE = UDPhraseProfile(
    name="ud_basic",
    rules={
        "np": PhraseRule(
            "np",
            frozenset({"NOUN", "PROPN", "PRON", "NUM"}),
            include_deprels=frozenset({
                "det", "amod", "nmod", "compound", "flat", "fixed", "nummod",
                "clf", "appos", "acl",
            }),
            exclude_deprels=_COMMON_EXCLUDED,
        ),
        "pp": PhraseRule(
            "pp",
            frozenset({"NOUN", "PROPN", "PRON", "NUM"}),
            include_deprels=frozenset({
                "case", "det", "amod", "nmod", "compound", "flat", "fixed", "nummod",
                "clf", "appos", "acl",
            }),
            exclude_deprels=_COMMON_EXCLUDED - frozenset({"case"}),
            require_deprels=frozenset({"case"}),
        ),
        "vp": PhraseRule(
            "vp",
            frozenset({"VERB", "AUX"}),
            include_deprels=frozenset({
                "aux", "cop", "obj", "iobj", "obl", "nmod", "xcomp", "ccomp",
                "advcl", "advmod", "neg", "mark", "compound", "flat", "fixed",
                "det", "amod", "nummod", "clf", "appos", "acl",
            }),
            exclude_deprels=_COMMON_EXCLUDED | frozenset({
                "nsubj", "csubj", "dislocated", "expl", "parataxis",
            }),
        ),
        "verb_group": PhraseRule(
            "verb_group",
            frozenset({"VERB", "AUX", "ADJ", "NOUN", "PROPN"}),
            include_deprels=frozenset({"aux", "cop"}),
            exclude_deprels=_COMMON_EXCLUDED,
            require_dependent=True,
        ),
        "adjp": PhraseRule(
            "adjp",
            frozenset({"ADJ"}),
            include_deprels=frozenset({"advmod", "nmod", "obl", "xcomp", "aux", "cop"}),
            exclude_deprels=_COMMON_EXCLUDED,
        ),
        "advp": PhraseRule(
            "advp",
            frozenset({"ADV"}),
            include_deprels=frozenset({"advmod", "nmod", "obl", "xcomp", "aux"}),
            exclude_deprels=_COMMON_EXCLUDED,
        ),
    },
)


PHRASE_PROFILES = {UD_BASIC_PROFILE.name: UD_BASIC_PROFILE, "ud": UD_BASIC_PROFILE}


UD_CLAUSE_RULES = {
    "main_clause": ClauseRule("main_clause", frozenset({"root"})),
    "relative_clause": ClauseRule("relative_clause", frozenset({"acl:relcl", "advcl:relcl"})),
    "adnominal_clause": ClauseRule("adnominal_clause", frozenset({"acl"})),
    "adverbial_clause": ClauseRule("adverbial_clause", frozenset({"advcl"})),
    "complement_clause": ClauseRule("complement_clause", frozenset({"ccomp"})),
    "subject_clause": ClauseRule("subject_clause", frozenset({"csubj"})),
    "open_complement_clause": ClauseRule("open_complement_clause", frozenset({"xcomp"})),
    "paratactic_clause": ClauseRule("paratactic_clause", frozenset({"parataxis"})),
    "coordinate_clause": ClauseRule(
        "coordinate_clause",
        frozenset({"conj"}),
        head_upos=frozenset({"VERB", "AUX", "ADJ"}),
    ),
}

CLAUSE_TYPE_ALIASES = {
    "main": "main_clause",
    "root": "main_clause",
    "acl": "adnominal_clause",
    "acl:relcl": "relative_clause",
    "relative": "relative_clause",
    "relcl": "relative_clause",
    "adnominal": "adnominal_clause",
    "advcl": "adverbial_clause",
    "advcl:relcl": "relative_clause",
    "adverbial": "adverbial_clause",
    "ccomp": "complement_clause",
    "complement": "complement_clause",
    "content": "complement_clause",
    "csubj": "subject_clause",
    "subject": "subject_clause",
    "xcomp": "open_complement_clause",
    "open_complement": "open_complement_clause",
    "parataxis": "paratactic_clause",
    "paratactic": "paratactic_clause",
    "conj": "coordinate_clause",
    "coordinate": "coordinate_clause",
}


def normalize_phrase_unit_type(unit_type: str) -> str:
    normalized = str(unit_type).lower().replace("-", "_").replace(" ", "_")
    aliases = {
        "noun_phrase": "np",
        "noun_phrases": "np",
        "nominal_phrase": "np",
        "verb_phrase": "vp",
        "verb_phrases": "vp",
        "verbal_phrase": "vp",
        "verb_groups": "verb_group",
        "verbal_group": "verb_group",
        "prepositional_phrase": "pp",
        "preposition_phrase": "pp",
        "adposition_phrase": "pp",
        "adjective_phrase": "adjp",
        "adjectival_phrase": "adjp",
        "adverb_phrase": "advp",
        "adverbial_phrase": "advp",
    }
    return aliases.get(normalized, normalized)


def resolve_phrase_profile(profile: str | UDPhraseProfile = "ud_basic") -> UDPhraseProfile:
    if isinstance(profile, UDPhraseProfile):
        return profile
    try:
        return PHRASE_PROFILES[str(profile).lower()]
    except KeyError as exc:
        raise ValueError(f"Unknown phrase profile: {profile!r}") from exc


def _word_tokens(sentence: TokenList, include_punct: bool) -> list[Token]:
    return [
        token
        for token in sentence
        if isinstance(token.get("id"), int)
        and (include_punct or token.get("upos") != "PUNCT")
    ]


def _dependency_children(sentence: TokenList) -> dict[int, list[Token]]:
    children: dict[int, list[Token]] = {}
    for token in _word_tokens(sentence, include_punct=True):
        head = token.get("head")
        if isinstance(head, int):
            children.setdefault(head, []).append(token)
    return children


def _collect_unit_ids(
    sentence: TokenList,
    head_id: int,
    rule: PhraseRule,
    children: dict[int, list[Token]],
    include_punct: bool,
    cache: dict[int, tuple[int, ...]] | None = None,
) -> tuple[int, ...]:
    if cache is not None and head_id in cache:
        return cache[head_id]
    included = {head_id}
    for child in children.get(head_id, []):
        if not rule.accepts_child(child):
            continue
        if not include_punct and child.get("upos") == "PUNCT":
            continue
        child_id = child.get("id")
        if not isinstance(child_id, int):
            continue
        included.update(
            _collect_unit_ids(sentence, child_id, rule, children, include_punct, cache)
        )
    result = tuple(sorted(included))
    if cache is not None:
        cache[head_id] = result
    return result


def _iter_ud_phrase_specs(
    data: Any,
    unit_type: str | Iterable[str] | None = None,
    profile: str | UDPhraseProfile = "ud_basic",
    include_punct: bool = False,
    min_size: int = 1,
) -> Iterator[tuple[TokenList, int, str, int, tuple[int, ...], str]]:
    """Yield lightweight phrase specifications before materializing units."""
    if min_size < 1:
        raise ValueError("min_size must be at least 1.")
    resolved = resolve_phrase_profile(profile)
    if unit_type is None:
        unit_types = list(resolved.rules)
    elif isinstance(unit_type, str):
        unit_types = [normalize_phrase_unit_type(unit_type)]
    else:
        unit_types = [normalize_phrase_unit_type(item) for item in unit_type]
    for current_type in unit_types:
        resolved.rule_for(current_type)

    for sent_index, sentence in enumerate(iter_sentences(data)):
        children = _dependency_children(sentence)
        for current_type in unit_types:
            rule = resolved.rule_for(current_type)
            cache: dict[int, tuple[int, ...]] = {}
            for token in _word_tokens(sentence, include_punct=include_punct):
                if not rule.accepts_head(token):
                    continue
                candidate_ids = _collect_unit_ids(
                    sentence,
                    token["id"],
                    rule,
                    children,
                    include_punct=include_punct,
                    cache=cache,
                )
                if rule.require_dependent and len(candidate_ids) == 1:
                    continue
                if rule.require_deprels and not any(
                    _base_deprel(child.get("deprel")) in rule.require_deprels
                    for child in children.get(token["id"], [])
                ):
                    continue
                if len(candidate_ids) < min_size:
                    continue
                yield sentence, sent_index, current_type, token["id"], candidate_ids, resolved.name


def iter_ud_phrase_units(
    data: Any,
    unit_type: str | Iterable[str] | None = None,
    profile: str | UDPhraseProfile = "ud_basic",
    include_punct: bool = False,
    min_size: int = 1,
) -> Iterator[PhraseUnit]:
    """Yield rule-based UD phrase units from sentences or a supported path."""
    for sentence, sent_index, current_type, head_id, token_ids, profile_name in _iter_ud_phrase_specs(
        data, unit_type, profile, include_punct, min_size
    ):
        yield PhraseUnit(
            sentence=sentence,
            unit_type=current_type,
            head_id=head_id,
            token_ids=token_ids,
            profile=profile_name,
            sent_index=sent_index,
        )


def find_ud_phrase_units(
    data: Any,
    unit_type: str,
    profile: str | UDPhraseProfile = "ud_basic",
    include_punct: bool = False,
    min_size: int = 1,
) -> list[PhraseUnit]:
    """Return rule-based UD phrase units as a list."""
    return list(iter_ud_phrase_units(data, unit_type, profile, include_punct, min_size))


def extract_ud_phrase(
    sentence: TokenList,
    node: int | str | Token,
    unit_type: str,
    profile: str | UDPhraseProfile = "ud_basic",
    include_punct: bool = False,
    min_size: int = 1,
    strict: bool = True,
) -> PhraseUnit | None:
    """Extract one rule-based phrase unit headed by ``node``."""
    resolved = resolve_phrase_profile(profile)
    rule = resolved.rule_for(unit_type)
    if isinstance(node, Token):
        token = node
    elif isinstance(node, int):
        token = next((item for item in sentence if item.get("id") == node), None)
    else:
        matches = [item for item in sentence if item.get("form") == node or item.get("lemma") == node]
        token = matches[0] if matches else None
    if token is None or not rule.accepts_head(token):
        if strict:
            raise ValueError(f"Node does not match UD phrase type {unit_type!r}.")
        return None
    token_ids = _collect_unit_ids(
        sentence,
        token["id"],
        rule,
        _dependency_children(sentence),
        include_punct,
    )
    if rule.require_dependent and len(token_ids) == 1:
        if strict:
            raise ValueError(f"Node does not have a dependent for UD phrase type {unit_type!r}.")
        return None
    if len(token_ids) < min_size:
        if strict:
            raise ValueError(f"Extracted unit is shorter than min_size={min_size}.")
        return None
    return PhraseUnit(sentence, normalize_phrase_unit_type(unit_type), token["id"], token_ids, resolved.name)


def extract_verb_group(
    sentence: TokenList,
    node: int | str | Token,
    profile: str | UDPhraseProfile = "ud_basic",
    include_punct: bool = False,
    strict: bool = True,
) -> PhraseUnit | None:
    """Extract a UD verb group without objects or other lexical complements."""
    return extract_ud_phrase(
        sentence,
        node,
        "verb_group",
        profile=profile,
        include_punct=include_punct,
        strict=strict,
    )


def _normalize_clause_type(clause_type: str) -> str:
    normalized = str(clause_type).lower().replace("-", "_").replace(" ", "_")
    return CLAUSE_TYPE_ALIASES.get(normalized, normalized)


def _clause_rule_for(clause_type: str) -> ClauseRule:
    normalized = _normalize_clause_type(clause_type)
    try:
        return UD_CLAUSE_RULES[normalized]
    except KeyError as exc:
        raise ValueError(f"Unknown UD clause type: {clause_type!r}") from exc


def _subtree_ids(
    head_id: int,
    children: dict[int, list[Token]],
    include_punct: bool,
    cache: dict[int, tuple[int, ...]] | None = None,
) -> tuple[int, ...]:
    if cache is not None and head_id in cache:
        return cache[head_id]
    included = {head_id}
    for child in children.get(head_id, []):
        if not include_punct and child.get("upos") == "PUNCT":
            continue
        child_id = child.get("id")
        if isinstance(child_id, int):
            included.update(_subtree_ids(child_id, children, include_punct, cache))
    result = tuple(sorted(included))
    if cache is not None:
        cache[head_id] = result
    return result


def iter_ud_clauses(
    data: Any,
    clause_type: str | Iterable[str] | None = None,
    include_punct: bool = False,
    min_size: int = 1,
) -> Iterator[ClauseUnit]:
    """Yield typed clause units from UD dependency trees."""
    if min_size < 1:
        raise ValueError("min_size must be at least 1.")
    if clause_type is None:
        clause_types = list(UD_CLAUSE_RULES)
    elif isinstance(clause_type, str):
        clause_types = [_normalize_clause_type(clause_type)]
    else:
        clause_types = [_normalize_clause_type(item) for item in clause_type]
    rules = [_clause_rule_for(item) for item in clause_types]

    for sent_index, sentence in enumerate(iter_sentences(data)):
        children = _dependency_children(sentence)
        subtree_cache: dict[int, tuple[int, ...]] = {}
        for token in _word_tokens(sentence, include_punct=include_punct):
            relation = "root" if token.get("head") == 0 else str(token.get("deprel", ""))
            for rule in rules:
                if not rule.accepts(token, relation):
                    continue
                token_ids = _subtree_ids(token["id"], children, include_punct, subtree_cache)
                if len(token_ids) < min_size:
                    continue
                yield ClauseUnit(sentence, rule.clause_type, token["id"], token_ids, sent_index)


def find_ud_clauses(
    data: Any,
    clause_type: str,
    include_punct: bool = False,
    min_size: int = 1,
) -> list[ClauseUnit]:
    """Return typed UD clause units as a list."""
    return list(iter_ud_clauses(data, clause_type, include_punct, min_size))


def extract_ud_clause(
    sentence: TokenList,
    node: int | str | Token,
    clause_type: str,
    include_punct: bool = False,
    min_size: int = 1,
    strict: bool = True,
) -> ClauseUnit | None:
    """Extract one typed UD clause headed by ``node``."""
    rule = _clause_rule_for(clause_type)
    if isinstance(node, Token):
        token = node
    elif isinstance(node, int):
        token = next((item for item in sentence if item.get("id") == node), None)
    else:
        matches = [item for item in sentence if item.get("form") == node or item.get("lemma") == node]
        token = matches[0] if matches else None
    if token is None:
        if strict:
            raise ValueError(f"No token matching clause head {node!r}.")
        return None
    relation = "root" if token.get("head") == 0 else str(token.get("deprel", ""))
    if not rule.accepts(token, relation):
        if strict:
            raise ValueError(f"Node does not match UD clause type {clause_type!r}.")
        return None
    token_ids = _subtree_ids(token["id"], _dependency_children(sentence), include_punct, {})
    if len(token_ids) < min_size:
        if strict:
            raise ValueError(f"Extracted clause is shorter than min_size={min_size}.")
        return None
    return ClauseUnit(sentence, rule.clause_type, token["id"], token_ids)


def clause_unit_statistics(
    data: Any,
    clause_types: Iterable[str] | None = None,
    include_punct: bool = False,
    min_size: int = 1,
) -> dict[str, Any]:
    """Summarize typed UD clause units in one corpus-like input."""
    normalized_types = (
        list(UD_CLAUSE_RULES)
        if clause_types is None
        else [_normalize_clause_type(item) for item in clause_types]
    )
    accumulators = {
        current_type: {"units": 0, "size_sum": 0, "max_size": 0}
        for current_type in normalized_types
    }
    sentence_count = 0
    token_count = 0
    for sentence in iter_sentences(data):
        sentence_count += 1
        token_count += len(_word_tokens(sentence, include_punct))
        for unit in iter_ud_clauses(sentence, normalized_types, include_punct, min_size):
            stats = accumulators[unit.clause_type]
            stats["units"] += 1
            stats["size_sum"] += unit.size
            stats["max_size"] = max(stats["max_size"], unit.size)
    rows = {}
    for current_type in normalized_types:
        stats = accumulators[current_type]
        rows[current_type] = {
            "units": stats["units"],
            "mean_size": stats["size_sum"] / stats["units"] if stats["units"] else 0.0,
            "max_size": stats["max_size"],
            "mean_units_per_sentence": stats["units"] / sentence_count if sentence_count else 0.0,
        }
    return {"sentences": sentence_count, "tokens": token_count, "clause_types": rows}


def _coordination_member_heads(
    head_id: int,
    children: dict[int, list[Token]],
    include_chained: bool,
) -> tuple[int, ...]:
    members = [head_id]
    pending = [head_id]
    while pending:
        parent_id = pending.pop(0)
        for child in children.get(parent_id, []):
            if _base_deprel(child.get("deprel")) != "conj":
                continue
            child_id = child.get("id")
            if not isinstance(child_id, int) or child_id in members:
                continue
            members.append(child_id)
            if include_chained:
                pending.append(child_id)
    return tuple(members)


def _branch_token_ids(
    head_id: int,
    children: dict[int, list[Token]],
    include_punct: bool,
    cache: dict[int, tuple[int, ...]],
) -> tuple[int, ...]:
    if head_id in cache:
        return cache[head_id]
    included = {head_id}
    for child in children.get(head_id, []):
        relation = _base_deprel(child.get("deprel"))
        if relation in {"conj", "cc"}:
            continue
        if not include_punct and child.get("upos") == "PUNCT":
            continue
        child_id = child.get("id")
        if isinstance(child_id, int):
            included.update(_branch_token_ids(child_id, children, include_punct, cache))
    result = tuple(sorted(included))
    cache[head_id] = result
    return result


def iter_coordination_units(
    data: Any,
    include_chained: bool = False,
    include_punct: bool = False,
    min_members: int = 2,
) -> Iterator[CoordinationUnit]:
    """Yield UD coordination groups headed by their first conjunct."""
    if min_members < 2:
        raise ValueError("min_members must be at least 2.")
    for sent_index, sentence in enumerate(iter_sentences(data)):
        children = _dependency_children(sentence)
        branch_cache: dict[int, tuple[int, ...]] = {}
        for token in _word_tokens(sentence, include_punct=include_punct):
            direct_conj = [
                child.get("id")
                for child in children.get(token["id"], [])
                if _base_deprel(child.get("deprel")) == "conj" and isinstance(child.get("id"), int)
            ]
            if not direct_conj:
                continue
            if not include_chained and _base_deprel(token.get("deprel")) == "conj":
                continue
            member_ids = _coordination_member_heads(token["id"], children, include_chained)
            if len(member_ids) < min_members:
                continue
            branch_token_ids = tuple(
                _branch_token_ids(member_id, children, include_punct, branch_cache)
                for member_id in member_ids
            )
            marker_ids = tuple(sorted({
                child.get("id")
                for member_id in member_ids
                for child in children.get(member_id, [])
                if _base_deprel(child.get("deprel")) == "cc" and isinstance(child.get("id"), int)
            }))
            yield CoordinationUnit(
                sentence=sentence,
                head_id=token["id"],
                member_ids=member_ids,
                branch_token_ids=branch_token_ids,
                marker_ids=marker_ids,
                sent_index=sent_index,
            )


def find_coordination_units(
    data: Any,
    include_chained: bool = False,
    include_punct: bool = False,
    min_members: int = 2,
) -> list[CoordinationUnit]:
    """Return UD coordination groups as a list."""
    return list(iter_coordination_units(data, include_chained, include_punct, min_members))


def iter_conjunct_units(
    data: Any,
    include_chained: bool = False,
    include_punct: bool = False,
    min_members: int = 2,
) -> Iterator[ConjunctUnit]:
    """Yield individual conjunct branches from UD coordination groups."""
    for coordination in iter_coordination_units(data, include_chained, include_punct, min_members):
        yield from coordination.conjuncts


def extract_coordination(
    sentence: TokenList,
    node: int | str | Token,
    include_chained: bool = False,
    include_punct: bool = False,
    min_members: int = 2,
    strict: bool = True,
) -> CoordinationUnit | None:
    """Extract a coordination group headed by its first conjunct."""
    if isinstance(node, Token):
        token = node
    elif isinstance(node, int):
        token = next((item for item in sentence if item.get("id") == node), None)
    else:
        matches = [item for item in sentence if item.get("form") == node or item.get("lemma") == node]
        token = matches[0] if matches else None
    if token is None:
        if strict:
            raise ValueError(f"No token matching coordination head {node!r}.")
        return None
    for coordination in iter_coordination_units(sentence, include_chained, include_punct, min_members):
        if coordination.head_id == token.get("id"):
            return coordination
    if strict:
        raise ValueError(f"Node does not head a UD coordination: {node!r}.")
    return None


def coordination_statistics(
    data: Any,
    include_chained: bool = False,
    include_punct: bool = False,
    min_members: int = 2,
) -> dict[str, Any]:
    """Summarize coordination groups and conjunct branches."""
    sentences = 0
    tokens = 0
    groups = 0
    branches = 0
    branch_sizes: list[int] = []
    for sentence in iter_sentences(data):
        sentences += 1
        tokens += len(_word_tokens(sentence, include_punct))
        for coordination in iter_coordination_units(sentence, include_chained, include_punct, min_members):
            groups += 1
            branches += coordination.size
            branch_sizes.extend(branch.size for branch in coordination.conjuncts)
    return {
        "sentences": sentences,
        "tokens": tokens,
        "coordination_groups": groups,
        "conjunct_branches": branches,
        "mean_branches_per_group": branches / groups if groups else 0.0,
        "mean_branch_size": sum(branch_sizes) / len(branch_sizes) if branch_sizes else 0.0,
        "max_branch_size": max(branch_sizes, default=0),
    }


def phrase_unit_statistics(
    data: Any,
    unit_types: Iterable[str] = ("np", "vp", "verb_group"),
    profile: str | UDPhraseProfile = "ud_basic",
    include_punct: bool = False,
    min_size: int = 1,
) -> dict[str, Any]:
    """Summarize rule-based phrase units in one corpus-like input."""
    normalized_types = [normalize_phrase_unit_type(unit) for unit in unit_types]
    sentence_count = 0
    token_count = 0
    accumulators = {
        current_type: {"units": 0, "multiword_units": 0, "size_sum": 0, "max_size": 0}
        for current_type in normalized_types
    }
    for source_sentence in iter_sentences(data):
        sentence_count += 1
        token_count += len(_word_tokens(source_sentence, include_punct))
        for _unit_sentence, _sent_index, current_type, _head_id, token_ids, _profile_name in _iter_ud_phrase_specs(
            source_sentence,
            unit_type=normalized_types,
            profile=profile,
            include_punct=include_punct,
            min_size=min_size,
        ):
            if current_type not in accumulators:
                continue
            stats = accumulators[current_type]
            unit_size = len(token_ids)
            stats["units"] += 1
            stats["multiword_units"] += unit_size > 1
            stats["size_sum"] += unit_size
            stats["max_size"] = max(stats["max_size"], unit_size)
    rows: dict[str, dict[str, Any]] = {}
    for current_type in normalized_types:
        stats = accumulators[current_type]
        unit_count = stats["units"]
        rows[current_type] = {
            "units": unit_count,
            "multiword_units": stats["multiword_units"],
            "single_token_units": unit_count - stats["multiword_units"],
            "mean_size": stats["size_sum"] / unit_count if unit_count else 0.0,
            "max_size": stats["max_size"],
            "mean_units_per_sentence": unit_count / sentence_count if sentence_count else 0.0,
        }
    return {
        "profile": resolve_phrase_profile(profile).name,
        "sentences": sentence_count,
        "tokens": token_count,
        "unit_types": rows,
    }


def _treebank_name(path: Path) -> tuple[str, str]:
    name = path.parent.name
    value = name[3:] if name.startswith("UD_") else name
    language = value.split("-", 1)[0]
    return language, name


def treebank_phrase_statistics(
    path: str | Path,
    unit_types: Iterable[str] = ("np", "vp", "verb_group"),
    profile: str | UDPhraseProfile = "ud_basic",
    include_punct: bool = False,
    min_size: int = 1,
    recursive: bool = True,
) -> dict[str, Any]:
    """Scan one UD file or a UD treebank directory without storing all sentences."""
    source = Path(path)
    if source.is_file():
        files = [source]
    elif source.is_dir():
        pattern = "**/*.conllu" if recursive else "*.conllu"
        files = sorted(source.glob(pattern))
    else:
        raise FileNotFoundError(source)

    by_file = []
    by_language: dict[str, dict[str, Any]] = {}
    total_sentences = 0
    total_tokens = 0
    total_units = Counter()
    for file_path in files:
        with file_path.open("r", encoding="utf-8") as handle:
            file_stats = phrase_unit_statistics(
                parse_incr(handle),
                unit_types=unit_types,
                profile=profile,
                include_punct=include_punct,
                min_size=min_size,
            )
        language, treebank = _treebank_name(file_path)
        row = {"path": str(file_path), "language": language, "treebank": treebank, **file_stats}
        by_file.append(row)
        total_sentences += file_stats["sentences"]
        total_tokens += file_stats["tokens"]
        for current_type, stats in file_stats["unit_types"].items():
            total_units[current_type] += stats["units"]
        lang_row = by_language.setdefault(language, {"files": 0, "sentences": 0, "tokens": 0, "units": Counter()})
        lang_row["files"] += 1
        lang_row["sentences"] += file_stats["sentences"]
        lang_row["tokens"] += file_stats["tokens"]
        for current_type, stats in file_stats["unit_types"].items():
            lang_row["units"][current_type] += stats["units"]

    languages = {}
    for language, row in by_language.items():
        languages[language] = {**row, "units": dict(row["units"])}
    return {
        "path": str(source),
        "profile": resolve_phrase_profile(profile).name,
        "files": len(files),
        "sentences": total_sentences,
        "tokens": total_tokens,
        "units": dict(total_units),
        "by_language": languages,
        "by_file": by_file,
    }


__all__ = [
    "PhraseRule",
    "UDPhraseProfile",
    "PhraseUnit",
    "ClauseRule",
    "ClauseUnit",
    "ConjunctUnit",
    "CoordinationUnit",
    "UD_BASIC_PROFILE",
    "UD_CLAUSE_RULES",
    "PHRASE_PROFILES",
    "normalize_phrase_unit_type",
    "resolve_phrase_profile",
    "iter_ud_phrase_units",
    "find_ud_phrase_units",
    "extract_ud_phrase",
    "extract_verb_group",
    "iter_ud_clauses",
    "find_ud_clauses",
    "extract_ud_clause",
    "clause_unit_statistics",
    "iter_coordination_units",
    "find_coordination_units",
    "iter_conjunct_units",
    "extract_coordination",
    "coordination_statistics",
    "phrase_unit_statistics",
    "treebank_phrase_statistics",
]

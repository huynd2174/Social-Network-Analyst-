"""
Deterministic fact checking on the knowledge graph.

Handles the closed-form questions the chatbot receives most often (membership,
managing company, same company, same group, labelmates). Each one is answered by
comparing sets of graph neighbours. When a question cannot be parsed with
confidence the methods return None and the chatbot falls back to its original
GraphRAG / multi-hop pipeline.
"""

import re
from typing import Dict, List, Optional, Set, Tuple

COMPANY_PREFIX = "Company_"
SUFFIX_RE = re.compile(r"\s*\([^)]*\)\s*$")
# Legal suffixes that do not distinguish one company from another.
COMPANY_SUFFIXES = (" entertainment", " ent")

SAME_COMPANY = ("cùng công ty", "chung công ty", "đồng công ty", "cùng thuộc một công ty",
                "chung hãng", "cùng hãng", "labelmate")
SAME_GROUP = ("cùng nhóm", "chung nhóm", "cùng một nhóm", "cùng là thành viên")


def normalize_company(name: str) -> str:
    """'Company_Cube' and 'Company_Cube Entertainment' -> 'cube'."""
    value = name[len(COMPANY_PREFIX):] if name.startswith(COMPANY_PREFIX) else name
    value = re.sub(r"\s+", " ", value).strip().lower()
    for suffix in COMPANY_SUFFIXES:
        if value.endswith(suffix):
            return value[: -len(suffix)].strip()
    return value


class FactChecker:
    """Answers closed-form questions by set operations on graph neighbours."""

    def __init__(self, knowledge_graph):
        self.kg = knowledge_graph
        self._names: Dict[str, List[str]] = {}
        for label in ("Artist", "Group", "Song", "Company"):
            for node in self.kg.get_entities_by_type(label):
                for alias in {node, SUFFIX_RE.sub("", node)}:
                    key = alias.strip().lower()
                    if len(key) >= 2:
                        self._names.setdefault(key, []).append(node)
        # Membership comes from MEMBER_OF edges plus the member list in each infobox.
        self._member_of: Dict[str, Set[str]] = {}
        for artist in self.kg.get_entities_by_type("Artist"):
            self._member_of[artist] = set(self.kg.get_artist_groups(artist))
        for group in self.kg.get_entities_by_type("Group"):
            for artist in self.kg.get_group_members(group):
                self._member_of.setdefault(artist, set()).add(group)
        # Longest first, so "T-ara N4" is linked before "T-ara".
        ordered = sorted(self._names, key=len, reverse=True)
        self._pattern = re.compile(
            r"(?<!\w)(?:" + "|".join(re.escape(n) for n in ordered) + r")(?!\w)",
            re.IGNORECASE,
        )

    # ------------------------------------------------------------------ linking
    def link(self, text: str) -> List[Tuple[str, List[str]]]:
        """Return (surface form, candidate nodes) in order of appearance."""
        return [(m.group(0), self._names[m.group(0).lower()]) for m in self._pattern.finditer(text)]

    def _mentions(self, text: str) -> Dict[str, List[List[str]]]:
        """Group linked mentions by type; each mention keeps all its candidates."""
        found: Dict[str, List[List[str]]] = {"Artist": [], "Group": [], "Song": [], "Company": []}
        # "Company_X" is unambiguous, so companies are read from that marker first.
        for surface, nodes in self.link(text.replace(COMPANY_PREFIX, " " + COMPANY_PREFIX + " ")):
            exact = [n for n in nodes if n.lower() == surface.lower()] or nodes
            for label in found:
                typed = [n for n in exact if self.kg.get_entity_type(n) == label]
                if typed and typed not in found[label]:
                    found[label].append(typed)
                    break
        return found

    # ---------------------------------------------------------------- neighbours
    def _aliases(self, node: str) -> Set[str]:
        """Nodes of the same type that differ only by a '(ca sĩ)'-style suffix."""
        same = self._names.get(SUFFIX_RE.sub("", node).strip().lower(), [])
        label = self.kg.get_entity_type(node)
        return {node} | {n for n in same if self.kg.get_entity_type(n) == label}

    def groups_of(self, artist: str) -> Set[str]:
        return {g for a in self._aliases(artist) for g in self._member_of.get(a, ())}

    def companies_of(self, node: str) -> Set[str]:
        """Normalized companies of a group, or of an artist directly and via groups."""
        if self.kg.get_entity_type(node) == "Group":
            raw = self.kg.get_group_companies(node)
        else:
            raw = [c for a in self._aliases(node) for c in self.kg.get_artist_companies(a)]
            raw += [c for g in self.groups_of(node) for c in self.kg.get_group_companies(g)]
        return {normalize_company(c) for c in raw}

    # ------------------------------------------------------------------- answers
    def check_statement(self, question: str) -> Optional[Dict]:
        """Yes/no and true/false questions. Returns {'holds', 'explanation'} or None."""
        text = question.lower()
        found = self._mentions(question)
        company = self._asked_company(question)
        artists = [m[0] for m in found["Artist"]]
        groups = [m[0] for m in found["Group"]]
        subjects = groups + artists

        if any(k in text for k in SAME_GROUP) or ("thành viên" in text or "thuộc nhóm" in text) and len(artists) >= 2:
            if len(artists) < 2:
                return None
            shared = self.groups_of(artists[0]) & self.groups_of(artists[1])
            if groups:  # "A and B are both in G?"
                shared &= self._aliases(groups[0])
            return self._verdict(bool(shared), f"{artists[0]} / {artists[1]}: common groups {sorted(shared)}")

        if any(k in text for k in SAME_COMPANY) or ("đều" in text and company):
            if len(subjects) < 2:
                return None
            shared = self.companies_of(subjects[0]) & self.companies_of(subjects[1])
            if company:
                shared &= {company}
            return self._verdict(bool(shared), f"{subjects[0]} / {subjects[1]}: common companies {sorted(shared)}")

        if company and subjects:
            # A named group is the subject ("X via group G"), otherwise the artist is.
            target = subjects[0]
            holds = company in self.companies_of(target)
            if groups and artists:
                holds = holds and bool(self.groups_of(artists[0]) & self._aliases(groups[0]))
            return self._verdict(holds, f"{target}: companies {sorted(self.companies_of(target))}")

        if "thành viên" in text and artists and groups:
            shared = self.groups_of(artists[0]) & self._aliases(groups[0])
            return self._verdict(bool(shared), f"{artists[0]}: groups {sorted(self.groups_of(artists[0]))}")
        return None

    def choose(self, question: str, choices: List[str]) -> Optional[int]:
        """Multiple choice. Returns the index of the only matching choice, else None."""
        text = question.lower()
        found = self._mentions(question)
        groups = [m[0] for m in found["Group"]]
        artists = [m[0] for m in found["Artist"]]
        subjects = groups + artists
        if not subjects:
            return None

        if re.search(r"nhóm( nhạc)? nào", text) and (
            any(k in text for k in SAME_COMPANY) or "giống" in text or COMPANY_PREFIX.lower() in text
        ):
            wanted = self.companies_of(subjects[0])
            company = self._asked_company(question)
            if company:
                wanted = {company}
            hits = []
            for i, choice in enumerate(choices):
                nodes = [n for n in self._names.get(choice.strip().lower(), [])
                         if self.kg.get_entity_type(n) == "Group"]
                if any(self.companies_of(n) & wanted for n in nodes):
                    hits.append(i)
        elif any(k in text for k in ("công ty nào", "hãng nào", "công ty chủ quản")):
            companies = self.companies_of(subjects[0])
            hits = [i for i, c in enumerate(choices) if normalize_company(c) in companies]
        else:
            return None
        return hits[0] if len(hits) == 1 else None

    # ------------------------------------------------------------------- helpers
    def _asked_company(self, question: str) -> Optional[str]:
        """Company named in the question, as the longest known name after 'Company_'."""
        position = question.find(COMPANY_PREFIX)
        if position < 0:
            return None
        rest = question[position + len(COMPANY_PREFIX):].lower()
        names = [c[len(COMPANY_PREFIX):] if c.startswith(COMPANY_PREFIX) else c
                 for c in self.kg.get_entities_by_type("Company")]
        matches = [n for n in names if re.match(re.escape(n.lower()) + r"(?!\w)", rest)]
        return normalize_company(max(matches, key=len)) if matches else None

    @staticmethod
    def _verdict(holds: bool, explanation: str) -> Dict:
        return {"holds": holds, "explanation": explanation}

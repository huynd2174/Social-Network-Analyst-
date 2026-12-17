import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from chatbot.fact_checker import FactChecker, normalize_company
from chatbot.knowledge_graph import KpopKnowledgeGraph


@pytest.fixture(scope="module")
def checker():
    return FactChecker(KpopKnowledgeGraph(os.path.join(ROOT, "data", "korean_artists_graph_bfs.json")))


def holds(checker, question):
    return checker.check_statement(question)["holds"]


def test_company_suffix_is_ignored():
    assert normalize_company("Company_Cube") == normalize_company("Company_Cube Entertainment")
    assert normalize_company("Company_Warner Music") != normalize_company("Company_Sony Music")


def test_member_names_match_whole_words(checker):
    """'Jin' must not match 'Ahn Yu-jin', and 'V' must not match 'Seventeen'."""
    members = checker.kg.get_group_members("BTS")
    assert "Ahn Yu-jin" not in members
    assert "Seventeen" not in members
    assert "J-Hope" in members


def test_longest_name_wins(checker):
    surfaces = [s for s, _ in checker.link("Dani hát trong nhóm T-ara N4")]
    assert "T-ara N4" in surfaces and "T-ara" not in surfaces


def test_same_group(checker):
    assert holds(checker, "Hyomin và Dani đều thuộc nhóm T-ara N4 phải không?")
    assert not holds(checker, "Umji và Xiumin có cùng nhóm nhạc không?")


def test_same_company(checker):
    assert holds(checker, "Cravity và IVE có cùng công ty quản lý không?")
    assert not holds(checker, "T-ara N4 và Golden Child cùng thuộc một công ty phải không?")


def test_company_via_named_group(checker):
    assert not holds(checker, "Eunhyuk có phải trực thuộc Company_Label V qua nhóm Super Junior-D&E không, đúng hay sai?")


def test_labelmate_choice(checker):
    choices = ["Super Junior-H", "YG Family", "Stray Kids", "(G)I-dle"]
    assert checker.choose("Nhóm nào cùng công ty với WINNER?", choices) == 1


def test_open_question_is_left_to_graphrag(checker):
    assert checker.check_statement("Kể cho tôi nghe về BTS") is None
    assert checker.choose("Ai sáng tác bài này?", ["A", "B"]) is None

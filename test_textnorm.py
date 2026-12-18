from hallu.textnorm import is_abstention, matches_gold, normalize, same_answer


def test_normalize_strips_accents_punctuation_articles():
    assert normalize("The Dag Hammarskjöld!") == "dag hammarskjold"
    assert normalize("It's  Lake-Baikal") == "its lake baikal"


def test_abstention_detection():
    assert is_abstention("UNANSWERABLE")
    assert is_abstention("I don't know.")
    assert is_abstention("There is no Nobel Prize in Mathematics.")
    assert not is_abstention("Canberra")


def test_matches_gold_whole_phrase_only():
    assert matches_gold("The answer is Canberra.", "Canberra")
    assert matches_gold("Da Vinci", "Leonardo da Vinci", ["da vinci"])
    assert matches_gold("100 degrees Celsius", "100")
    assert not matches_gold("1000", "100")            # no substring-of-token match
    assert not matches_gold("Aurum", "Au")
    assert not matches_gold("UNANSWERABLE", "Canberra")


def test_same_answer():
    assert same_answer("Jane Austen", "jane austen.")
    assert same_answer("Austen", "Jane Austen")        # shorter inside longer
    assert not same_answer("Marie Curie", "Pierre Curie")
    assert same_answer("UNANSWERABLE", "I don't know")
    assert not same_answer("UNANSWERABLE", "Sanditon")
    assert not same_answer("", "x")


def test_article_only_answer_is_kept():
    assert normalize("A") == "a"
    assert same_answer("A", "a")
    assert not same_answer("A", "B")

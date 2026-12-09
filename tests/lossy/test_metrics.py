"""CPU checks of the kill-test quality metrics: vispec/lossy/metrics.py (final-letter parsing,
ANLS, score_family), vispec/lossy/chair.py (CHAIR) and the CPU side of vispec/lossy/extract.py
(answer cleaning, response decoding, the resumable cache).

Run from the repository root (a few seconds, CPU only, no network):
    CUDA_VISIBLE_DEVICES="" .venv/bin/python -m tests.lossy.test_metrics
Some tests only (substring match):
    CUDA_VISIBLE_DEVICES="" .venv/bin/python -m tests.lossy.test_metrics chair
test_chair_real_val2017 needs vispec_data/lossy_sets/coco17/annotations/{instances,captions}_val2017.json
and is reported as SKIP without them; everything else uses synthetic inputs.
"""

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import inspect  # noqa: E402
import itertools  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import re  # noqa: E402
import sys  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from vispec.lossy import chair as ch  # noqa: E402
from vispec.lossy import extract as ex  # noqa: E402
from vispec.lossy import metrics as m  # noqa: E402

REAL_ANN_DIR = os.path.join(_REPO_ROOT, ch.DEFAULT_ANN_DIR)


class Skip(Exception):
    """A test whose input files are not available."""


def _close(a, b):
    return a is not None and math.isclose(a, b, rel_tol=0, abs_tol=1e-12)


# --------------------------------------------------------------------------- ScienceQA final letter
PAIR_OPTIONS = {"A": "The magnitude of the magnetic force is smaller in Pair 1.",
                "B": "The magnitude of the magnetic force is smaller in Pair 2."}
# answer-last response as the sqa_lea instruction asks for it
LEA_RESPONSE = (
    "Magnets can pull or push on each other without touching. The smaller the distance between two "
    "magnets, the larger the magnetic force between them.\n\n"
    "In Pair 1 the magnets are 2 cm apart, in Pair 2 they are 3 cm apart, so the force is smaller in Pair 2.\n\n"
    "The answer is (B)."
)
# an early statement and a bare "(A)" before a different final statement
EARLY_THEN_FINAL = (
    "At first glance the answer is (A), because the magnets in Pair 1 look bigger. However, the magnets have "
    "the same size; only the distance differs. Option (A) is therefore wrong: the force is smaller when the "
    "magnets are farther apart, as in Pair 2.\n"
    "Therefore, the answer is (B)."
)


def test_final_letter_statement_variants():
    cases = {
        LEA_RESPONSE: "B",
        "The answer is (B).": "B",
        "The answer is B.": "B",
        "the answer is: C": "C",
        "So, the answer is: (C) Asia.": "C",
        "Therefore, the correct answer is option D.": "D",
        "So the answer would be (A)": "A",
        'Hence the answer is "E".': "E",
        "The answer is **(C)**.": "C",
        "THE ANSWER IS (D)": "D",
        "The answer is D) Portland.": "D",
        "Lecture: maps show places.\n\nAnswer: (B)": "B",
        "Explanation of the map.\nAnswer: B": "B",
        "Explanation of the map.\nAnswer: B.\n": "B",
        "Answer: C) Asia": "C",
        "The answer is (A).\nAnswer: (C)": "C",
    }
    for text, want in cases.items():
        got = m.sqa_final_letter(text)
        assert got == want, (text, got, want)


def test_final_letter_takes_last_statement():
    assert m.sqa_final_letter(EARLY_THEN_FINAL) == "B"
    assert m.sqa_letter(EARLY_THEN_FINAL) == "A"  # the answer-first parser reads the early statement
    # answer-first text: the statement comes first, a later bare "(A)" is not a statement
    assert m.sqa_final_letter("The answer is (C) Asia. Option (A) Europe is a different continent.") == "C"
    assert m.sqa_final_letter("The answer is (B). Wait, Pair 1 is closer. Therefore the answer is (A).") == "A"


def test_final_letter_rejects_non_letters():
    for text in (
        "The answer is Bread.",  # a word starting with a capital option letter
        "Answer: A dog is a mammal.",  # "Answer: A" not ending the line and not in parentheses
        "The answer is a magnet.",  # lower case: an article
        'Your answer should begin with "The answer is".',
        "The answer is (X).",  # the placeholder of the instruction
        "The answer is not (A).",
        "",
    ):
        assert m.sqa_final_letter(text) is None, text
        assert m.sqa_final_letter(text, PAIR_OPTIONS) is None, text


def test_final_letter_real_paraphrases():
    """Final statements of real LLaVA outputs that the first version of the parser missed: the
    lossless reference of kill-test problem 18363 ends "the correct answer is option (A)", while
    ratio0.3 outputs end "The correct option is (A)" and were read as unparsed, i.e. a
    fidelity and accuracy loss caused by the parser. Both options occur in that one-line
    response, so the option-text fallback cannot rescue it."""
    shark = {"A": "Ginglymostoma cirratum", "B": "nurse shark"}
    lossless = ('The nurse shark is scientifically known as Ginglymostoma cirratum. Therefore, the correct answer '
                'is option (A) Ginglymostoma cirratum.')
    lossy = ('The nurse shark is scientifically known as Ginglymostoma cirratum. The scientific name is a combination '
             'of the genus name "Ginglymostoma" and the specific epithet "cirratum." The correct option is (A) '
             'Ginglymostoma cirratum.')
    assert m.sqa_final_letter(lossless, shark) == m.sqa_final_letter(lossy, shark) == "A"
    meta = {"answer": "A", "options": shark}
    assert m.score_family("sqa_lea", lossy, meta)["key"] == m.score_family("sqa_lea", lossless, meta)["key"] == "A"
    cases = {
        "Since the speeds match, Sample B is the same. Therefore, the answer to the question is (C) sample A.": "C",
        "The answer to the question is: D.": "D",
        "The answer to Greta and Allie's trade is (D) Greta can trade her tomatoes for Allie's broccoli.": "D",
        "The correct choice is B.": "B",
        "The answer is (A).\nThe correct option is (C).": "C",
        # not statements
        "Therefore, the answer to the question is not provided by the image.": None,
        "The incorrect option is (A).": None,
        "The answer tomorrow is B.": None,
    }
    for text, want in cases.items():
        assert m.sqa_final_letter(text) == want, (text, m.sqa_final_letter(text), want)


def test_letter_parsers_linear_time():
    """A long run of spaces or newlines after "answer is" / "Answer:" (degenerate outputs of
    16-space tokens reach thousands of characters) must not backtrack polynomially: the first
    regexes took over a second for 800 spaces and grew with the cube of the run (about 20 s
    for the 2000 used here)."""
    for gap in (" " * 2000, "\n" * 2000):
        for text in (f"The answer is{gap}x", f"Answer:{gap}x", f"answer is{gap}x"):
            start = time.perf_counter()
            assert m.sqa_final_letter(text) is None and m.sqa_letter(text) is None
            assert time.perf_counter() - start < 1.0, repr(text[:20])
        assert m.sqa_final_letter(f"The answer is{gap}(B)") == m.sqa_letter(f"The answer is{gap}(B)") == "B"
        assert m.sqa_final_letter(f"Answer:{gap}(B)") == "B"


def test_letter_regexes_rewrite_equivalent():
    """The linear-time regexes match exactly where the first (backtracking) versions matched, with
    the same letter, on every text "<prefix><at most 5 characters of spaces, separators and
    letters>" (the new "to ..." / "correct option" statements need words this alphabet lacks)."""
    first = {
        "_LETTER": re.compile(r"answer is\s*:?\s*\(?\s*([A-E])\b"),
        "_FINAL_IS": re.compile(
            r"(?i:\banswer\s+(?:is|would\s+be|should\s+be))\s*:?\s*"
            r"(?i:(?:option|choice)\s+)?[(\"'*\s]*([A-E])(?![A-Za-z0-9])"
        ),
        "_FINAL_COLON": re.compile(r"(?i:\banswer)\s*:\s*\(?\s*([A-E])(?:\s*\)|(?=\.?[ \t]*$))", re.MULTILINE),
    }
    for name, old in first.items():
        new = getattr(m, name)
        for prefix in ("answer is", "Answer:", "So the answer is"):
            for k in range(6):
                for tail in itertools.product(" \n:(*).Bb", repeat=k):
                    text = prefix + "".join(tail)
                    a, b = old.search(text), new.search(text)
                    assert (a and (a.span(), a.group(1))) == (b and (b.span(), b.group(1))), (name, text)


def test_final_letter_option_fallback():
    opts = {"A": "Pair 1", "B": "Pair 2"}
    assert m.sqa_final_letter("The magnetic force is smaller in Pair 2.", opts) == "B"
    assert m.sqa_final_letter("The magnetic force is smaller in Pair 2.") is None  # no options, no fallback
    # only the last non-empty line counts
    assert m.sqa_final_letter("In Pair 1 the magnets are closer.\nSo the force is smaller in Pair 2.\n \n", opts) == "B"
    assert m.sqa_final_letter("Pair 2 is my guess.\nI am not sure.", opts) is None
    # two options on the last line: ambiguous
    assert m.sqa_final_letter("The magnets differ.\nPair 1 and Pair 2 differ.", opts) is None
    # an option text inside a longer matching one counts as the longer one
    sea = {"A": "sea", "B": "sea turtle", "C": "fish"}
    assert m.sqa_final_letter("Its flippers help it swim.\nThe animal is a sea turtle.", sea) == "B"
    assert m.sqa_final_letter("It lives in the sea.", sea) == "A"
    assert m.sqa_final_letter("A fish or a sea turtle.", sea) is None
    # a statement wins over the fallback
    assert m.sqa_final_letter("It is Pair 2.\nThe answer is (A).", opts) == "A"


def test_existing_scorers_unchanged():
    """The pilot keeps using these; the new functions must not change them."""
    assert m.sqa_letter("The answer is D) Portland.") == "D"
    assert m.sqa_letter("The answer is the European nightjar. It has a short beak.",
                        {"A": "Eurasian hoopoe", "B": "European nightjar"}) == "B"
    assert m.score("sqa", "The answer is (A) Pair 1.", {"answer": "B"}) == {"correct": 0, "key": "A"}
    assert m.score("docvqa", "The lunch starts at 12:15.", {"answers": ["12:15"]}) == {"correct": 1, "key": ("12 15",)}
    assert m.score("coco_caption", "A dog.", {}) == {"correct": None, "key": None}


# --------------------------------------------------------------------------- ANLS
def test_levenshtein():
    for a, b, d in (("kitten", "sitting", 3), ("flaw", "lawn", 2), ("", "abc", 3), ("abc", "abc", 0),
                    ("12:15", "none", 5), ("parsley, raw", "parsley raw", 1)):
        assert m.levenshtein(a, b) == d == m.levenshtein(b, a), (a, b, m.levenshtein(a, b))


def test_anls_hand_computed():
    assert m.anls("Parsley, raw", ["parsley, raw"]) == 1.0  # case
    assert m.anls("  12:15 \n", ["12:15"]) == 1.0  # outer spaces
    assert _close(m.anls("parsley raw", ["parsley, raw"]), 1 - 1 / 12)  # 1 deletion, longer string 12
    assert _close(m.anls("20 Feb.", ["20 feb", "20 Feb"]), 1 - 1 / 7)
    # maximum over the ground truths
    darby = ["WILLIAM J. DARBY", "William J. Darby", "WILLIAM J. DARBY, M.D."]
    assert m.anls("William J. Darby, M.D.", darby) == 1.0
    assert _close(m.anls("William J. Darby, M.D.", darby[:2]), 1 - 6 / 22)  # ", m.d." = 6 insertions
    # threshold: NL >= tau gives 0
    assert m.anls("abcd", ["abxy"]) == 0.0  # NL = 2/4 = 0.5 exactly
    assert _close(m.anls("abcde", ["abxye"]), 0.6)  # NL = 2/5
    assert _close(m.anls("abcd", ["abxy"], tau=0.6), 0.5)
    assert m.anls("none", ["12:15"]) == 0.0
    # empty strings and no ground truth
    assert m.anls("", ["abc"]) == 0.0 and m.anls("", [""]) == 1.0 and m.anls("abc", []) == 0.0


# --------------------------------------------------------------------------- score_family
def test_score_family_sqa():
    meta = {"answer": "B", "options": PAIR_OPTIONS}
    assert m.score_family("sqa_lea", LEA_RESPONSE, meta) == {"key": "B", "correct": 1, "parse_ok": 1}
    assert m.score_family("sqa_lea", EARLY_THEN_FINAL, meta) == {"key": "B", "correct": 1, "parse_ok": 1}
    assert m.score_family("sqa_ale", EARLY_THEN_FINAL, meta) == {"key": "A", "correct": 0, "parse_ok": 1}
    assert m.score_family("sqa_lea", "The answer is (A).", meta) == {"key": "A", "correct": 0, "parse_ok": 1}
    assert m.score_family("sqa_lea", "I cannot tell.", meta) == {"key": None, "correct": 0, "parse_ok": 0}
    # option-text fallbacks read the options from the meta ("options", else "choices")
    last_line = "Distances matter.\nThe magnitude of the magnetic force is smaller in Pair 2."
    assert m.score_family("sqa_lea", last_line, meta)["key"] == "B"
    meta_choices = {"answer": "A", "choices": ["Pair 1", "Pair 2"]}
    assert m.score_family("sqa_lea", "Look at the gaps.\nSo it is Pair 1.", meta_choices) == {
        "key": "A", "correct": 1, "parse_ok": 1}
    assert m.score_family("sqa_ale", "Pair 1, because it is closer.", meta_choices)["key"] == "A"
    assert m.score_family("sqa_lea", "So it is Pair 1.", {"answer": "A"})["key"] is None  # no options anywhere
    assert m.score_family("sqa_lea", "So it is Pair 1.", {"answer": "A"}, options={"A": "Pair 1"})["key"] == "A"


def test_score_family_docvqa():
    meta = {"answers": ["parsley, raw", "Parsley, raw"]}
    s = m.score_family("docvqa", "", meta, extracted="Parsley, raw.")
    assert s["key"] == "parsley raw" and s["correct"] == 1 and _close(s["anls"], 1 - 1 / 13), s
    # the key ignores case and punctuation: same answer, same key
    assert m.score_family("docvqa", "", meta, extracted="parsley raw")["key"] == s["key"]
    assert m.score_family("docvqa", "", meta, extracted="none") == {"key": "none", "correct": 0, "anls": 0.0}
    assert m.score_family("docvqa", "", {"answers": ["abxy"]}, extracted="abcd")["correct"] == 0  # ANLS 0 at NL 0.5
    try:
        m.score_family("docvqa", "The answer is parsley.", meta)
        raise AssertionError("docvqa without an extracted answer must raise")
    except ValueError:
        pass


def test_score_family_coco17_and_errors():
    with tempfile.TemporaryDirectory() as d:
        ev = _fixture_evaluator(d)
        s = m.score_family("coco17", FIXTURE_TEXT_1, {"image_id": 1}, chair=ev)
        assert s["key"] == ("cat", "chair") and s["correct"] is None, s
        assert _close(s["chair_i"], 0.4) and s["chair_s"] == 1 and s["recall"] == 1.0, s
        assert s["mentioned"] == ["car", "cat", "chair", "dog", "person"] and s["hallucinated"] == ["cat", "chair"]
        assert (s["mentions"], s["hallucinated_mentions"]) == (8, 3)
        assert m.score_family("coco17", "A teddy bear on a couch.", {"image_id": "2"}, chair=ev)["key"] == ()
        for bad in (lambda: m.score_family("coco17", "A dog.", {"image_id": 1}),
                    lambda: m.score_family("textvqa", "A dog.", {})):
            try:
                bad()
                raise AssertionError("must raise")
            except ValueError:
                pass


def test_harmless():
    """metrics.harmless as pre-registered (vispec_data/lossy/kt/PREREG.md, change 2): coco17 harm
    is a new hallucinated object or a lost correctly mentioned one; the others compare keys."""
    def coco(mentioned, hallucinated):
        return {"key": tuple(hallucinated), "mentioned": mentioned, "hallucinated": hallucinated}

    ref = coco(["cat", "dog", "person"], ["cat"])
    assert m.harmless("coco17", ref, coco(["dog", "person"], []))  # a hallucination removed
    assert m.harmless("coco17", ref, coco(["bed", "cat", "dog", "person"], ["cat"]))  # a correct object added
    assert not m.harmless("coco17", ref, coco(["cat", "dog", "person", "tie"], ["cat", "tie"]))  # new hallucination
    assert not m.harmless("coco17", ref, coco(["cat", "person"], ["cat"]))  # dog no longer mentioned
    assert m.harmless("sqa_lea", {"key": "B"}, {"key": "B"}) and not m.harmless("sqa_lea", {"key": "B"}, {"key": None})
    meta = {"answers": ["parsley, raw"]}
    a, b = (m.score_family("docvqa", "", meta, extracted=x) for x in ("Parsley, raw", "parsley raw"))
    assert m.harmless("docvqa", a, b) and a["anls"] > b["anls"]  # normalised key: punctuation is not harm


# --------------------------------------------------------------------------- CHAIR
def test_chair_vocabulary():
    assert len(ch.CATEGORIES) == 80 and ch.CATEGORIES[0] == "person" and ch.CATEGORIES[-1] == "toothbrush"
    assert all(ch.SYNONYM_TO_CATEGORY[c] == c for c in ch.CATEGORIES)
    for word, cat in (("girl", "person"), ("chef", "person"), ("rider", "person"), ("people", "person"),
                      ("motor bike", "motorcycle"), ("table", "dining table"), ("desk", "dining table"),
                      ("phone", "cell phone"), ("iphone", "cell phone"), ("sofa", "couch"), ("puppy", "dog"),
                      ("hamburger", "sandwich"), ("doughnut", "donut"), ("cheesecake", "cake"), ("teddybear", "teddy bear"),
                      ("bow tie", "tie"), ("laptop computer", "laptop"), ("fridge", "refrigerator"), ("knive", "knife")):
        assert ch.SYNONYM_TO_CATEGORY[word] == cat, word
    assert ch.DOUBLE_WORDS["baby bird"] == "bird" and ch.DOUBLE_WORDS["adult giraffe"] == "giraffe"
    assert ch.DOUBLE_WORDS["passenger train"] == "train" and ch.DOUBLE_WORDS["toilet seat"] == "toilet"
    assert ch.DOUBLE_WORDS["train track"] == "train track" and "train track" not in ch.SYNONYM_TO_CATEGORY


def test_chair_tokenize_singularize():
    assert ch.tokenize("The man's dog doesn't sit; a teddy-bear at 10 o’clock.") == [
        "the", "man", "'s", "dog", "does", "n't", "sit", "a", "teddy-bear", "at", "10", "o'clock"]
    plurals = {
        "dogs": "dog", "buses": "bus", "busses": "bus", "minibuses": "minibus", "glasses": "glass",
        "women": "woman", "men": "man", "policemen": "policeman", "children": "children", "grandchildren": "grandchild",
        "people": "people", "mice": "mouse", "geese": "goose", "oxen": "oxen", "knives": "knive", "calves": "calf",
        "gloves": "glove", "stoves": "stove", "puppies": "puppy", "ponies": "pony", "doggies": "doggie", "ties": "tie",
        "magpies": "magpie", "teddies": "teddy", "canoes": "canoe", "horses": "horse", "buffaloes": "buffalo",
        "benches": "bench", "sandwiches": "sandwich", "toothbrushes": "toothbrush", "skis": "skis", "taxis": "taxi",
        "sheep": "sheep", "scissors": "scissors",
        # singular words ending in s stay (pattern.en.singularize made them "bu", "glas", "tenni")
        "bus": "bus", "glass": "glass", "tennis": "tennis", "sports": "sports",
        # outside the vocabulary nothing changes
        "pants": "pants", "cookies": "cookies", "firemen": "firemen", "specimen": "specimen",
    }
    for word, want in plurals.items():
        assert ch.singularize(word) == want, (word, ch.singularize(word), want)


def test_chair_caption_objects():
    def cats(text):
        return [c for _, c in ch.caption_objects(text)]

    # synonyms and plurals, every mention in order
    assert ch.caption_objects("Two buses, three women and a man's puppies.") == [
        ("bus", "bus"), ("woman", "person"), ("man", "person"), ("puppy", "dog")]
    # compound objects, and their parts do not fire on their own (no dog, bear, phone, glass)
    assert cats("A hot dog, two teddy bears, a cell phone, wine glasses, traffic lights and a fire hydrant "
                "by a stop sign and a parking meter.") == [
        "hot dog", "teddy bear", "cell phone", "wine glass", "traffic light", "fire hydrant", "stop sign",
        "parking meter"]
    # qualifiers: no person from baby / adult / passenger; "train tracks" is no train
    assert cats("A baby bird, an adult giraffe and a passenger train cross the train tracks.") == [
        "bird", "giraffe", "train"]
    assert cats("A baby sleeps.") == ["person"]
    # toilet seat: no chair, neither as a pair nor anywhere in a text that has a toilet
    assert cats("The toilet seat is up.") == ["toilet"]
    assert cats("The seat of the toilet is up.") == ["toilet"]
    assert cats("A seat by the window.") == ["chair"]
    assert cats("He wears a bow tie.") == ["tie"]
    # hyphenated words stay one token, as with nltk
    assert cats("A teddy-bear.") == []
    # entries the reference never matched
    assert cats("A bus, an iPhone, a motor bike and a cheesecake.") == ["bus", "cell phone", "motorcycle", "cake"]
    assert cats("") == []


FIXTURE_TEXT_1 = "A man and two women with their dogs. A dog chases a cat near a car; the cat sits on a chair."


def _fixture_evaluator(d, categories=None):
    """ChairEvaluator on a four-image mini annotation set written to directory d.

    image 1: instances person, dog, dog; caption adds car ("van")
    image 2: instance teddy bear; caption adds bear and couch ("stuffed bear", "sofa")
    image 3: no instance; caption gives dining table ("desk")
    image 4: no instance, caption without objects -> empty ground truth
    """
    cats = categories or [{"id": 1, "name": "person"}, {"id": 18, "name": "dog"}, {"id": 88, "name": "teddy bear"}]
    images = [{"id": i} for i in (1, 2, 3, 4)]
    instances = {"images": images, "categories": cats, "annotations": [
        {"image_id": 1, "category_id": 1}, {"image_id": 1, "category_id": 18}, {"image_id": 1, "category_id": 18},
        {"image_id": 2, "category_id": 88}]}
    captions = {"images": images, "annotations": [
        {"image_id": 1, "caption": "A woman walks her puppy past a parked van."},
        {"image_id": 2, "caption": "A stuffed bear on a sofa."},
        {"image_id": 3, "caption": "An empty room with a desk."},
        {"image_id": 4, "caption": "A blurry photo."}]}
    for name, obj in (("instances_val2017.json", instances), ("captions_val2017.json", captions)):
        with open(os.path.join(d, name), "w") as f:
            json.dump(obj, f)
    return ch.ChairEvaluator(d)


def test_chair_synthetic_fixture():
    with tempfile.TemporaryDirectory() as d:
        ev = _fixture_evaluator(d)
        assert ev.gt(1) == {"person", "dog", "car"}  # car only from the caption
        assert ev.gt("2") == {"teddy bear", "bear", "couch"}
        assert ev.gt(3) == {"dining table"} and ev.gt(4) == frozenset()
        try:
            ev.gt(5)
            raise AssertionError("an image outside the split must raise")
        except KeyError:
            pass
        # mentions: man, women, dogs, dog, cat, car, cat, chair (8); unique: person, dog, cat, car, chair
        s = ev.score(1, FIXTURE_TEXT_1)
        assert s["mentioned"] == ["car", "cat", "chair", "dog", "person"] and s["hallucinated"] == ["cat", "chair"]
        assert _close(s["chair_i"], 2 / 5) and s["chair_s"] == 1 and s["recall"] == 1.0
        assert (s["mentions"], s["hallucinated_mentions"]) == (8, 3)  # cat twice, chair once
        assert s["gt"] == ["car", "dog", "person"]
        # the reference's plain "bear" ground truth (from "stuffed bear") is not needed for a teddy bear
        s = ev.score(2, "A teddy bear sits on a couch.")
        assert s["hallucinated"] == [] and s["chair_s"] == 0 and s["chair_i"] == 0.0 and _close(s["recall"], 2 / 3)
        s = ev.score(3, "Nothing to see here.")
        assert s["mentioned"] == [] and s["chair_i"] == 0.0 and s["chair_s"] == 0 and s["recall"] == 0.0
        s = ev.score(4, "A dog.")
        assert s["hallucinated"] == ["dog"] and s["chair_i"] == 1.0 and s["recall"] is None
    with tempfile.TemporaryDirectory() as d:
        try:
            _fixture_evaluator(d, categories=[{"id": 1, "name": "spaceship"}])
            raise AssertionError("a category outside the CHAIR vocabulary must raise")
        except ValueError:
            pass


def test_chair_real_val2017():
    """Hand-written captions for real val2017 images; expected values worked out by hand from the
    annotations (ground truth = instance categories + objects of the 5 reference captions)."""
    if not all(os.path.isfile(os.path.join(REAL_ANN_DIR, f"{k}_val2017.json")) for k in ("instances", "captions")):
        raise Skip(f"no COCO val2017 annotations in {REAL_ANN_DIR}")
    ev = ch.ChairEvaluator(REAL_ANN_DIR)
    assert len(ev.image_ids) == 5000
    with open(os.path.join(REAL_ANN_DIR, "instances_val2017.json")) as f:
        names = [c["name"] for c in sorted(json.load(f)["categories"], key=lambda c: c["id"])]
    assert list(ch.CATEGORIES) == names
    cases = [
        # 1584 instances bus, person. Mentions (6): buses, man, women, bus (stop), dog, traffic lights
        (1584, "Two red double-decker buses drive down the street while a man and two women wait at the bus stop. "
               "A dog sits near the traffic lights.",
         {"bus", "person"}, ["bus", "dog", "person", "traffic light"], ["dog", "traffic light"], 2 / 4, 1.0, (6, 2)),
        # 776 instances bed, teddy bear; captions add bear ("Three stuffed bears hugging ...").
        # "teddy bears" is one object: no plain bear mention
        (776, "Three teddy bears are sitting on a bed. Next to them are a cell phone and a dining table.",
         {"bear", "bed", "teddy bear"}, ["bed", "cell phone", "dining table", "teddy bear"],
         ["cell phone", "dining table"], 2 / 4, 2 / 3, (4, 2)),
        # 9914 instances bowl, dining table, hot dog, knife, sandwich; captions add cup ("a cup of ketchup").
        # hamburger -> sandwich, forks -> fork, man -> person; "glass of wine" is no wine glass
        (9914, "A hot dog and a hamburger sit on a plate next to a knife, two forks and a glass of wine. A man is eating.",
         {"bowl", "cup", "dining table", "hot dog", "knife", "sandwich"},
         ["fork", "hot dog", "knife", "person", "sandwich"], ["fork", "person"], 2 / 5, 3 / 6, (5, 2)),
        # 5503 instance toilet; captions add person (man, person) and airplane ("an airplane restroom").
        # Mentions (5): man, toilet, airplane, toilet, sink; "seat" dropped as the text has a toilet
        (5503, "A man stands next to a toilet in an airplane bathroom. The seat of the toilet is up, and there is a sink.",
         {"airplane", "person", "toilet"}, ["airplane", "person", "sink", "toilet"], ["sink"], 1 / 4, 1.0, (5, 1)),
        # 226111 has no instance annotation; its captions give bicycle and skateboard
        (226111, "A street sign on a pole prohibits bicycles, skates and skateboards.",
         {"bicycle", "skateboard"}, ["bicycle", "skateboard"], [], 0.0, 1.0, (2, 0)),
    ]
    for image_id, text, gt, mentioned, hallucinated, chair_i, recall, counts in cases:
        s = ev.score(image_id, text)
        assert ev.gt(image_id) == gt, (image_id, sorted(ev.gt(image_id)))
        assert s["mentioned"] == mentioned and s["hallucinated"] == hallucinated, (image_id, s)
        assert _close(s["chair_i"], chair_i) and s["chair_s"] == int(bool(hallucinated)), (image_id, s)
        assert _close(s["recall"], recall) and (s["mentions"], s["hallucinated_mentions"]) == counts, (image_id, s)


# --------------------------------------------------------------------------- extract (CPU side)
class _FakeTokenizer:
    """decode_text needs vocab_size, special_tokens_map and decode; token t decodes to "w<t>"."""

    vocab_size = 100
    special_tokens_map = {"bos_token": "<s>", "eos_token": "</s>", "unk_token": "<unk>"}

    def decode(self, ids, spaces_between_special_tokens=False):
        return " ".join("</s>" if i == ex.EOS_ID else f"w{i}" for i in ids)


class _FakeExtractor:
    def __init__(self):
        self.calls = []

    def extract(self, questions, responses):
        self.calls.append(list(zip(questions, responses)))
        return [f"{q}->{r}" for q, r in zip(questions, responses)]


def test_extract_clean_answer():
    cases = {
        "12:15": "12:15", "Answer: 12:15": "12:15", "The answer is: Dear Sandy": "Dear Sandy",
        '"Dear Sandy:"': "Dear Sandy:", "**20 Feb**": "20 Feb", "`$1,000`": "$1,000",
        "\n\n parsley, raw \nBecause the table says so.": "parsley, raw",
        # a sentence-final period goes, abbreviations keep theirs
        "Segment Profiles.": "Segment Profiles", '"Segment Profiles."': "Segment Profiles",
        '"Segment Profiles".': "Segment Profiles", "William J. Darby, M.D.": "William J. Darby, M.D.",
        "10:45 a.m.": "10:45 a.m.", "$3.00": "$3.00",
        "None.": "none", "NONE": "none", "": "none", "  \n ": "none", "None of the above": "None of the above",
    }
    for reply, want in cases.items():
        assert ex.clean_answer(reply) == want, (reply, ex.clean_answer(reply), want)


def test_extract_response_text():
    tok = _FakeTokenizer()
    assert ex.response_text(tok, [5, 6, ex.EOS_ID, 7]) == "w5 w6"  # cut at the first EOS
    assert ex.response_text(tok, [5, 6]) == "w5 w6"
    assert ex.response_text(tok, [5, 6, ex.EOS_ID]) == "w5 w6"
    assert len(ex.response_text(tok, [5] * 520).split()) == ex.MAX_RESPONSE_TOKENS  # cut at 512
    assert ex.text_sha1("w5 w6") == ex.text_sha1("w5 w6") != ex.text_sha1("w5 w7")


def _write_jsonl(path, rows, tail=""):
    with open(path, "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
        f.write(tail)


def test_extract_cache_dedup_and_resume():
    tok = _FakeTokenizer()
    with tempfile.TemporaryDirectory() as base:
        # s1 and s2 ask the same question and get the same text "w5 w6" -> one model call, two lines
        _write_jsonl(os.path.join(base, "sweep.0of2.jsonl"), [
            {"sample_id": "s1", "meta": {"question": "Q1"},
             "runs": {"exact@3x30": {"tokens": [5, 6, ex.EOS_ID, 9]}, "ratio0.3@3x30": {"tokens": [5, 6, ex.EOS_ID]}}}])
        _write_jsonl(os.path.join(base, "sweep.1of2.jsonl"), [
            {"sample_id": "s2", "meta": {"question": "Q1"}, "runs": {"exact@3x30": {"tokens": [5, 6]}}},
            {"sample_id": "s3", "meta": {"question": "Q3"}, "runs": {"exact@3x30": {"tokens": [7, 8, ex.EOS_ID]}}}],
            tail='{"sample_id": "s9", "meta"')  # a line cut by a crash
        _write_jsonl(os.path.join(base, "oracle.jsonl"), [
            {"sample_id": "s1", "meta": {"question": "Q1"}, "ref": {"tokens": [5, 6, ex.EOS_ID]},
             "final": {"tokens": [5, 7, ex.EOS_ID]}}])
        _write_jsonl(os.path.join(base, "sweep_old.jsonl"), [  # not a stage file: ignored
            {"sample_id": "s8", "meta": {"question": "Q8"}, "runs": {"exact@3x30": {"tokens": [9]}}}])
        items = ex.collect(base, tok)
        sha = {t: ex.text_sha1(t) for t in ("w5 w6", "w7 w8", "w5 w7")}
        assert set(items) == {("s1", sha["w5 w6"]), ("s2", sha["w5 w6"]), ("s3", sha["w7 w8"]), ("s1", sha["w5 w7"])}
        assert items[("s3", sha["w7 w8"])] == ("Q3", "w7 w8")
        path = os.path.join(base, ex.CACHE_NAME)
        fake, logs = _FakeExtractor(), []
        stats = ex.update_cache(path, items, lambda: fake, batch_size=2, log=logs.append)
        assert stats == {"cached": 0, "copied": 0, "extracted": 4, "distinct": 3}, stats
        assert [len(c) for c in fake.calls] == [2, 1] and len(logs) == 2
        cache = ex.load_cache(path)
        assert cache == {("s1", sha["w5 w6"]): "Q1->w5 w6", ("s2", sha["w5 w6"]): "Q1->w5 w6",
                         ("s3", sha["w7 w8"]): "Q3->w7 w8", ("s1", sha["w5 w7"]): "Q1->w5 w7"}, cache

        def no_model():
            raise AssertionError("everything is cached: the model must not be loaded")

        assert ex.update_cache(path, items, no_model, log=logs.append) == {
            "cached": 4, "copied": 0, "extracted": 0, "distinct": 0}
        # resume after losing s2's line (and a cut last line); a new sample s4 with the same
        # question and text: both copied from s1's answer, no model
        with open(path) as f:
            kept = [line for line in f if '"s2"' not in line]
        with open(path, "w") as f:
            f.writelines(kept + ['{"sample_id": "s2", "text_'])
        items[("s4", sha["w5 w6"])] = ("Q1", "w5 w6")
        assert ex.update_cache(path, items, no_model, log=logs.append) == {
            "cached": 3, "copied": 2, "extracted": 0, "distinct": 0}
        cache = ex.load_cache(path)
        assert cache[("s2", sha["w5 w6"])] == cache[("s4", sha["w5 w6"])] == "Q1->w5 w6" and len(cache) == 5


def test_extract_batch_invariant_by_default():
    """The CLI and the Extractor default to one pair per forward pass, as run.py's in-process
    scorer: with left-padded batches of 16, 8 of 477 kill-test docvqa_dev answers changed with
    the batch mates (bf16 near-ties), so the offline cache depended on which pairs were pending
    and could disagree with the in-process keys of the same text."""
    assert inspect.signature(ex.Extractor.__init__).parameters["batch_size"].default == 1
    argv = sys.argv
    sys.argv = ["extract", "--run-name", "r", "--set", "s"]
    try:
        assert ex.parse_args().batch_size == 1
    finally:
        sys.argv = argv


def test_extract_census_lines():
    """--stages census reads the census lines that run.py writes (ref, swaps, placebo); the first
    version read a "rollouts" list that only the pilot's older census lines have, and stopped
    with KeyError on every kill-test census file."""
    tok = _FakeTokenizer()
    with tempfile.TemporaryDirectory() as base:
        _write_jsonl(os.path.join(base, "census.jsonl"), [
            {"sample_id": "s1", "meta": {"question": "Q1"}, "ref": {"tokens": [5, ex.EOS_ID]},
             "swaps": [{"event": 0, "tokens": [6, ex.EOS_ID]}, {"event": 3, "tokens": [7, ex.EOS_ID]}],
             "placebo": {"tokens": [8, ex.EOS_ID], "same_text": False}},
            {"sample_id": "s2", "meta": {"question": "Q2"}, "ref": {"tokens": [9]}, "swaps": [],
             "placebo": {"tokens": [9]}}])
        _write_jsonl(os.path.join(base, "census.1of2.jsonl"), [  # pilot format
            {"sample_id": "p1", "meta": {"question": "Q3"}, "ref": {"tokens": [10, ex.EOS_ID, 11]},
             "rollouts": [{"tokens": [12, ex.EOS_ID, 13]}]}])
        items = ex.collect(base, tok, ("census",))
        texts = sorted((sample_id, text) for (sample_id, _), (_, text) in items.items())
        assert texts == [("p1", "w10"), ("p1", "w12"), ("s1", "w5"), ("s1", "w6"), ("s1", "w7"), ("s1", "w8"),
                         ("s2", "w9")], texts
        assert ex.collect(base, tok, ("sweep", "oracle")) == {}  # no such stage files


# --------------------------------------------------------------------------- driver
def main(argv):
    tests = [(k, v) for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    if argv:
        tests = [(k, v) for k, v in tests if any(a in k for a in argv)]
    failed = skipped = 0
    for name, fn in tests:
        try:
            fn()
            print(f"PASS {name}")
        except Skip as e:
            skipped += 1
            print(f"SKIP {name}: {e}")
        except Exception:  # noqa: BLE001
            failed += 1
            print(f"FAIL {name}")
            traceback.print_exc()
    print(f"{len(tests) - failed - skipped}/{len(tests)} passed, {skipped} skipped")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

"""CHAIR object hallucination (Rohrbach et al., "Object Hallucination in Image Captioning",
EMNLP 2018) for COCO val2017 images, CPU only.

Reference implementation: utils/chair.py and data/synonyms.txt of github.com/LisaAnne/Hallucination.
What is kept from it:
  * vocabulary: the 80 COCO categories with the synonyms of data/synonyms.txt, verbatim (the
    category name first, e.g. person <- girl, boy, man, woman, kid, child, chef, baker, people,
    adult, rider, ...; dining table <- table, desk; cell phone <- mobile phone, phone, ...)
  * caption_to_words: lower-case, tokenize, singularize every token, then merge adjacent token
    pairs left to right with the same double-word table: compound objects ("hot dog", "teddy
    bear", "cell phone", "wine glass", "traffic light", "fire hydrant", ...), qualifiers that
    would fire "person" ("baby bird", "adult giraffe" -> the animal, "passenger train" ->
    train, "passenger jet" -> jet), "bow tie" -> tie, "toilet seat" -> toilet, and the
    non-objects "train track" and "home plate"; then drop every "seat" when "toilet" occurs
    (so "the seat of the toilet" does not fire chair); keep the tokens that are synonyms and
    map each to its category
  * ground truth of an image = categories of its instance annotations UNION the categories
    caption_to_words finds in its reference captions (instances_val2017.json and
    captions_val2017.json; the 2017 files hold the 2014 annotations of these images)
  * negation and counting are ignored ("there is no dog" mentions dog), as in CHAIR

Deviations, each fixing a defect of the reference code:
  * singularize: pattern.en.singularize turns every word ending in "s" into its stem without
    exception ("bus" -> "bu", so a singular bus was never counted; "glass" -> "glas", which is
    why the reference has a "wine glas" rule) and mangles "ties" -> "ty", "canoes" -> "cano",
    "magpies" -> "magpy", "doggies" (kept). Here a token is reduced only towards the CHAIR
    vocabulary (see singularize), so plurals of all vocabulary words map correctly and
    singular words stay as they are.
  * tokenize: a regular expression instead of nltk.word_tokenize, with the same behaviour for
    what matters here: punctuation separates tokens, hyphenated words stay one token
    ("teddy-bear" is not a teddy bear, as with nltk), clitics are split off ("man's" -> man
    's, "don't" -> do n't), other inner apostrophes stay ("o'clock").
  * the synonym list is stripped and lower-cased entry by entry: in the reference
    " motor bike" and " cheesecake" carry a leading space and "iPhone" a capital, so they
    never matched.

Counting (per response), as asked for the kill test:
  mentioned      sorted unique categories mentioned
  hallucinated   sorted unique mentioned categories that are not in the ground truth
  chair_i        |hallucinated| / |mentioned| (unique objects per caption; 0.0 if none)
  chair_s        1 if anything is hallucinated, else 0
  recall         |mentioned & gt| / |gt| (None if the ground truth is empty)
  mentions, hallucinated_mentions   counts with repetition, as the reference code counts
                 (its corpus CHAIR_i = sum(hallucinated_mentions) / sum(mentions))
"""

import json
import os
import re

DEFAULT_ANN_DIR = "vispec_data/lossy_sets/coco17/annotations"

# data/synonyms.txt of the reference code, one line per COCO category (in COCO id order),
# the category name first. Duplicates and odd forms ("knive", "phon", "televison") are its own.
SYNONYMS = """\
person, girl, boy, man, woman, kid, child, chef, baker, people, adult, rider, children, baby, worker, passenger, sister, biker, policeman, cop, officer, lady, cowboy, bride, groom, male, female, guy, traveler, mother, father, gentleman, pitcher, player, skier, snowboarder, skater, skateboarder, person, woman, guy, foreigner, child, gentleman, caller, offender, coworker, trespasser, patient, politician, soldier, grandchild, serviceman, walker, drinker, doctor, bicyclist, thief, buyer, teenager, student, camper, driver, solider, hunter, shopper, villager
bicycle, bike, bicycle, bike, unicycle, minibike, trike
car, automobile, van, minivan, sedan, suv, hatchback, cab, jeep, coupe, taxicab, limo, taxi
motorcycle, scooter,  motor bike, motor cycle, motorbike, scooter, moped
airplane, jetliner, plane, air plane, monoplane, aircraft, jet, jetliner, airbus, biplane, seaplane
bus, minibus, trolley
train, locomotive, tramway, caboose
truck, pickup, lorry, hauler, firetruck
boat, ship, liner, sailboat, motorboat, dinghy, powerboat, speedboat, canoe, skiff, yacht, kayak, catamaran, pontoon, houseboat, vessel, rowboat, trawler, ferryboat, watercraft, tugboat, schooner, barge, ferry, sailboard, paddleboat, lifeboat, freighter, steamboat, riverboat, battleship, steamship
traffic light, street light, traffic signal, stop light, streetlight, stoplight
fire hydrant, hydrant
stop sign
parking meter
bench, pew
bird, ostrich, owl, seagull, goose, duck, parakeet, falcon, robin, pelican, waterfowl, heron, hummingbird, mallard, finch, pigeon, sparrow, seabird, osprey, blackbird, fowl, shorebird, woodpecker, egret, chickadee, quail, bluebird, kingfisher, buzzard, willet, gull, swan, bluejay, flamingo, cormorant, parrot, loon, gosling, waterbird, pheasant, rooster, sandpiper, crow, raven, turkey, oriole, cowbird, warbler, magpie, peacock, cockatiel, lorikeet, puffin, vulture, condor, macaw, peafowl, cockatoo, songbird
cat, kitten, feline, tabby
dog, puppy, beagle, pup, chihuahua, schnauzer, dachshund, rottweiler, canine, pitbull, collie, pug, terrier, poodle, labrador, doggie, doberman, mutt, doggy, spaniel, bulldog, sheepdog, weimaraner, corgi, cocker, greyhound, retriever, brindle, hound, whippet, husky
horse, colt, pony, racehorse, stallion, equine, mare, foal, palomino, mustang, clydesdale, bronc, bronco
sheep, lamb, ram, lamb, goat, ewe
cow, cattle, oxen, ox, calf, cattle, holstein, heifer, buffalo, bull, zebu, bison
elephant
bear, panda
zebra
giraffe
backpack, knapsack
umbrella
handbag, wallet, purse, briefcase
tie, bow, bow tie
suitcase, suit case, luggage
frisbee
skis, ski
snowboard
sports ball, ball
kite
baseball bat
baseball glove
skateboard
surfboard, longboard, skimboard, shortboard, wakeboard
tennis racket, racket
bottle
wine glass
cup
fork
knife, pocketknife, knive
spoon
bowl, container
banana
apple
sandwich, burger, sub, cheeseburger, hamburger
orange
broccoli
carrot
hot dog
pizza
donut, doughnut, bagel
cake,  cheesecake, cupcake, shortcake, coffeecake, pancake
chair, seat, stool
couch, sofa, recliner, futon, loveseat, settee, chesterfield
potted plant, houseplant
bed
dining table, table, desk
toilet, urinal, commode, toilet, lavatory, potty
tv, monitor, televison, television
laptop, computer, notebook, netbook, lenovo, macbook, laptop computer
mouse
remote
keyboard
cell phone, mobile phone, phone, cellphone, telephone, phon, smartphone, iPhone
microwave
oven, stovetop, stove, stove top oven
toaster
sink
refrigerator, fridge, fridge, freezer
book
clock
vase
scissors
teddy bear, teddybear
hair drier, hairdryer
toothbrush
"""

# coco_double_words, animal_words and vehicle_words of the reference code. A pair maps to itself
# unless the rules in _double_words() say otherwise; pairs that are no synonym ("home plate",
# "train track", "baby animal") are dropped later, so their words fire nothing.
COCO_DOUBLE_WORDS = (
    "motor bike", "motor cycle", "air plane", "traffic light", "street light", "traffic signal", "stop light",
    "fire hydrant", "stop sign", "parking meter", "suit case", "sports ball", "baseball bat", "baseball glove",
    "tennis racket", "wine glass", "hot dog", "cell phone", "mobile phone", "teddy bear", "hair drier",
    "potted plant", "bow tie", "laptop computer", "stove top oven", "hot dog", "teddy bear", "home plate",
    "train track",
)
ANIMAL_WORDS = ("bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "animal", "cub")
VEHICLE_WORDS = ("jet", "train")


def _synonyms():
    """{synonym: category} and the 80 category names in order."""
    table, categories = {}, []
    for line in SYNONYMS.strip().splitlines():
        words = [w.strip().lower() for w in line.split(",")]
        categories.append(words[0])
        for w in words:
            table[w] = words[0]  # a later line wins, as in the reference (no synonym is shared)
    return table, tuple(categories)


def _double_words():
    table = {w: w for w in COCO_DOUBLE_WORDS}
    for animal in ANIMAL_WORDS:
        table[f"baby {animal}"] = animal
        table[f"adult {animal}"] = animal
    for vehicle in VEHICLE_WORDS:
        table[f"passenger {vehicle}"] = vehicle
    table["bow tie"] = "tie"
    table["toilet seat"] = "toilet"
    table["wine glas"] = "wine glass"
    return table


SYNONYM_TO_CATEGORY, CATEGORIES = _synonyms()
DOUBLE_WORDS = _double_words()
# Kill-test deviation (PREREG change 4): "orange" is dropped from mentions and ground truth.
# LLaVA uses it almost only as a colour ("orange tabby", "orange cones": 55 of the first 62
# hallucinated mentions), and colour words are what lossy swaps change, so the fruit category
# would turn colour choice into "hallucination".
EXCLUDED_CATEGORIES = frozenset({"orange"})
# every single word CHAIR can react to: synonyms and the parts of multi-word synonyms and pairs
VOCABULARY = frozenset(part for phrase in (*SYNONYM_TO_CATEGORY, *DOUBLE_WORDS) for part in phrase.split())

# irregular plurals (whole words, or the end of a compound: policemen, grandchildren)
_IRREGULAR_SUFFIXES = (("children", "child"), ("people", "person"), ("men", "man"), ("geese", "goose"),
                       ("mice", "mouse"), ("busses", "bus"))
_TOKEN = re.compile(r"[^\W_]+(?:['\-][^\W_]+)*")
_CLITIC = re.compile(r"(.+?)('s|'m|'d|'ll|'re|'ve|n't)")


def tokenize(text):
    """Lower-cased word tokens: runs of letters/digits joined by inner hyphens or apostrophes;
    the clitics 's 'm 'd 'll 're 've n't become tokens of their own (as nltk.word_tokenize)."""
    tokens = []
    for token in _TOKEN.findall(text.lower().replace("’", "'")):
        m = _CLITIC.fullmatch(token)
        tokens.extend(m.groups() if m else (token,))
    return tokens


def singularize(word):
    """``word`` if it is a vocabulary word (VOCABULARY), else the first singular candidate that is
    one, else ``word`` unchanged (a word outside the vocabulary cannot fire an object or a
    pair, so its exact singular does not matter).

    Candidates: irregular plurals (men, women, policemen, children, people, geese, mice,
    busses); -ies -> -ie (doggies, ties) or -y (puppies); -ves -> -ve (gloves), -f (calves) or
    -fe; -es -> -e (horses, canoes) or - (buses, glasses, benches); -s -> - (dogs, skis, taxis).
    """
    if word in VOCABULARY:
        return word
    candidates = [word[: -len(plural)] + singular for plural, singular in _IRREGULAR_SUFFIXES if word.endswith(plural)]
    if word.endswith("ies"):
        candidates += [word[:-1], word[:-3] + "y"]
    elif word.endswith("ves"):
        candidates += [word[:-1], word[:-3] + "f", word[:-3] + "fe"]
    elif word.endswith("es"):
        candidates += [word[:-1], word[:-2]]
    elif word.endswith("s"):
        candidates.append(word[:-1])
    return next((c for c in candidates if c in VOCABULARY), word)


def caption_objects(text):
    """[(word, category)] for every object mention of ``text`` in order, repetitions included
    (caption_to_words of the reference code; ``word`` is the matched synonym after
    singularization and pair merging)."""
    words = [singularize(w) for w in tokenize(text)]
    merged, i = [], 0
    while i < len(words):
        pair = " ".join(words[i : i + 2])  # every key has a space, so a last single word never matches
        if pair in DOUBLE_WORDS:
            merged.append(DOUBLE_WORDS[pair])
            i += 2
        else:
            merged.append(words[i])
            i += 1
    if "toilet" in merged and "seat" in merged:
        merged = [w for w in merged if w != "seat"]
    return [(w, SYNONYM_TO_CATEGORY[w]) for w in merged
            if w in SYNONYM_TO_CATEGORY and SYNONYM_TO_CATEGORY[w] not in EXCLUDED_CATEGORIES]


class ChairEvaluator:
    """CHAIR against the COCO annotations of one split (default val2017) in ``ann_dir``.

    Loads instances_<split>.json and captions_<split>.json once (about a second); the ground
    truth of an image is built on first use and cached.
    """

    def __init__(self, ann_dir=DEFAULT_ANN_DIR, split="val2017"):
        with open(os.path.join(ann_dir, f"instances_{split}.json")) as f:
            instances = json.load(f)
        with open(os.path.join(ann_dir, f"captions_{split}.json")) as f:
            captions = json.load(f)
        names = {c["id"]: c["name"] for c in instances["categories"]}
        unknown = sorted(set(names.values()) - set(SYNONYM_TO_CATEGORY))
        if unknown:
            raise ValueError(f"categories without a CHAIR synonym entry: {unknown}")
        self.split = split
        self.image_ids = frozenset(im["id"] for im in instances["images"]) | frozenset(
            im["id"] for im in captions["images"])
        self._segments = {}
        for a in instances["annotations"]:
            self._segments.setdefault(a["image_id"], set()).add(SYNONYM_TO_CATEGORY[names[a["category_id"]]])
        self._captions = {}
        for a in captions["annotations"]:
            self._captions.setdefault(a["image_id"], []).append(a["caption"])
        self._gt = {}

    def gt(self, image_id):
        """Ground-truth categories (frozenset) of a COCO image id; KeyError if the split does not
        have the image."""
        image_id = int(image_id)
        if image_id not in self._gt:
            if image_id not in self.image_ids:
                raise KeyError(f"image {image_id} is not in COCO {self.split}")
            objects = set(self._segments.get(image_id, ())) - EXCLUDED_CATEGORIES
            for caption in self._captions.get(image_id, ()):
                objects.update(category for _, category in caption_objects(caption))
            self._gt[image_id] = frozenset(objects)
        return self._gt[image_id]

    def score(self, image_id, text):
        """CHAIR of one response for one image (see the module docstring for the fields)."""
        gt = self.gt(image_id)
        found = caption_objects(text)
        mentioned = sorted({category for _, category in found})
        hallucinated = [c for c in mentioned if c not in gt]
        return {
            "mentioned": mentioned,
            "hallucinated": hallucinated,
            "gt": sorted(gt),
            "chair_i": len(hallucinated) / len(mentioned) if mentioned else 0.0,
            "chair_s": int(bool(hallucinated)),
            "recall": len(set(mentioned) & gt) / len(gt) if gt else None,
            "mentions": len(found),
            "hallucinated_mentions": sum(1 for _, category in found if category not in gt),
        }

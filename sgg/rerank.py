"""Scene-Graph Consistency, Anti-Hallucination Beam Reranking, and CHAIR Metrics.

Shared across:
1. Inference (Change D): `rerank_beams(...)` for Scene-Graph Guided Beam Reranking.
2. RL Training (Change C): `compute_graph_consistency(...)` for SCST Graph Consistency Reward.
3. Evaluation (Step 5): `compute_chair_metrics(...)` for Reference-Grounded CHAIR_s / CHAIR_i / Obj_Recall.
"""

import re
from typing import Dict, List, Optional, Sequence, Set, Tuple

from sgg.reltr.classes import CLASSES, REL_CLASSES

# Multi-word phrases checked before single-token normalization
PHRASE_CANONICAL: List[Tuple[str, str]] = [
    ('tennis ball', 'ball'),
    ('soccer ball', 'ball'),
    ('beach ball', 'ball'),
    ('basketball', 'ball'),
    ('volleyball', 'ball'),
    ('football', 'ball'),
    ('baseball', 'ball'),
    ('stuffed animal', 'toy'),
    ('water gun', 'toy'),
    ('squirt gun', 'toy'),
    ('dirt bike', 'motorcycle'),
    ('mountain bike', 'bicycle'),
    ('bmx bike', 'bicycle'),
    ('four wheeler', 'atv'),
    ('all terrain vehicle', 'atv'),
    ('rock wall', 'rock'),
    ('climbing wall', 'wall'),
    ('ice wall', 'ice'),
    ('ice cream', 'food'),
    ('hot dog', 'food'),
    ('life jacket', 'vest'),
    ('life vest', 'vest'),
    ('swimming pool', 'pool'),
    ('wading pool', 'pool'),
    ('diving board', 'diving_board'),
    ('picnic table', 'table'),
    ('park bench', 'bench'),
    ('railroad track', 'track'),
    ('train track', 'track'),
    ('hot air balloon', 'balloon'),
    ('tire swing', 'swing'),
    ('swing set', 'swing'),
    ('monkey bars', 'playground'),
    ('jungle gym', 'playground'),
    ('cell phone', 'phone'),
    ('cellphone', 'phone'),
    ('mobile phone', 'phone'),
    ('fire hydrant', 'hydrant'),
    ('stop sign', 'sign'),
    ('bathing suit', 'swimsuit'),
    ('swim trunks', 'swimsuit'),
    ('t shirt', 'shirt'),
    ('t-shirt', 'shirt'),
    ('sweat shirt', 'shirt'),
    ('tank top', 'shirt'),
]

# Canonical object lexicon covering COCO-80 + Visual Genome / Flickr8k/30k entities
CANONICAL_OBJECTS: Dict[str, str] = {
    # People (unified to 'person' per COCO CHAIR convention)
    'person': 'person', 'people': 'person', 'human': 'person', 'someone': 'person',
    'man': 'person', 'men': 'person', 'woman': 'person', 'women': 'person',
    'boy': 'person', 'boys': 'person', 'girl': 'person', 'girls': 'person',
    'child': 'person', 'children': 'person', 'kid': 'person', 'kids': 'person',
    'baby': 'person', 'babies': 'person', 'infant': 'person', 'toddler': 'person',
    'guy': 'person', 'guys': 'person', 'lady': 'person', 'ladies': 'person',
    'gentleman': 'person', 'crowd': 'person', 'group': 'person', 'couple': 'person',
    'adult': 'person', 'adults': 'person', 'teen': 'person', 'teens': 'person',
    'teenager': 'person', 'teenagers': 'person', 'skier': 'person', 'skiers': 'person',
    'player': 'person', 'players': 'person', 'rider': 'person', 'riders': 'person',
    'biker': 'person', 'bikers': 'person', 'cyclist': 'person', 'cyclists': 'person',
    'climber': 'person', 'climbers': 'person', 'hiker': 'person', 'hikers': 'person',
    'surfer': 'person', 'surfers': 'person', 'swimmer': 'person', 'swimmers': 'person',
    'skateboarder': 'person', 'skateboarders': 'person', 'skater': 'person',
    'snowboarder': 'person', 'snowboarders': 'person', 'kayaker': 'person',
    'worker': 'person', 'workers': 'person', 'spectator': 'person', 'spectators': 'person',
    'bride': 'person', 'groom': 'person', 'male': 'person', 'female': 'person',

    # Animals
    'dog': 'dog', 'dogs': 'dog', 'puppy': 'dog', 'puppies': 'dog',
    'hound': 'dog', 'terrier': 'dog', 'retriever': 'dog', 'poodle': 'dog',
    'husky': 'dog', 'shepherd': 'dog', 'lab': 'dog', 'collie': 'dog', 'pug': 'dog',
    'cat': 'cat', 'cats': 'cat', 'kitten': 'cat', 'kittens': 'cat',
    'horse': 'horse', 'horses': 'horse', 'pony': 'horse', 'ponies': 'horse', 'foal': 'horse',
    'bird': 'bird', 'birds': 'bird', 'duck': 'bird', 'ducks': 'bird', 'egret': 'bird',
    'cow': 'cow', 'cows': 'cow', 'cattle': 'cow',
    'sheep': 'sheep', 'lamb': 'sheep',
    'bear': 'bear', 'bears': 'bear',
    'elephant': 'elephant', 'elephants': 'elephant',
    'giraffe': 'giraffe', 'giraffes': 'giraffe',
    'zebra': 'zebra', 'zebras': 'zebra',
    'fish': 'fish', 'goldfish': 'fish',
    'animal': 'animal', 'animals': 'animal',

    # Vehicles
    'bicycle': 'bicycle', 'bicycles': 'bicycle', 'bike': 'bicycle', 'bikes': 'bicycle',
    'tricycle': 'bicycle', 'tricycles': 'bicycle', 'unicycle': 'bicycle',
    'motorcycle': 'motorcycle', 'motorcycles': 'motorcycle', 'motorbike': 'motorcycle',
    'motorbikes': 'motorcycle', 'scooter': 'motorcycle', 'scooters': 'motorcycle',
    'atv': 'atv', 'atvs': 'atv', 'quad': 'atv', 'snowmobile': 'snowmobile',
    'car': 'car', 'cars': 'car', 'sedan': 'car', 'suv': 'car', 'taxi': 'car',
    'vehicle': 'car', 'vehicles': 'car', 'cart': 'cart', 'carriage': 'cart', 'wagon': 'cart',
    'truck': 'truck', 'trucks': 'truck', 'pickup': 'truck', 'van': 'truck', 'jeep': 'truck',
    'firetruck': 'truck',
    'bus': 'bus', 'buses': 'bus',
    'train': 'train', 'trains': 'train', 'subway': 'train',
    'boat': 'boat', 'boats': 'boat', 'kayak': 'boat', 'kayaks': 'boat',
    'canoe': 'boat', 'canoes': 'boat', 'raft': 'boat', 'ship': 'boat',
    'yacht': 'boat', 'barge': 'boat', 'watercraft': 'boat',
    'airplane': 'airplane', 'airplanes': 'airplane', 'plane': 'airplane', 'planes': 'airplane',

    # Sports & Outdoor Gear
    'surfboard': 'surfboard', 'surfboards': 'surfboard', 'wakeboard': 'surfboard',
    'skateboard': 'skateboard', 'skateboards': 'skateboard',
    'ski': 'skis', 'skis': 'skis',
    'snowboard': 'snowboard', 'snowboards': 'snowboard',
    'sled': 'sled', 'sleds': 'sled', 'sledge': 'sled',
    'ball': 'ball', 'balls': 'ball', 'football': 'ball', 'soccer': 'ball',
    'baseball': 'ball', 'basketball': 'ball', 'volleyball': 'ball', 'softball': 'ball',
    'frisbee': 'frisbee', 'frisbees': 'frisbee', 'disc': 'frisbee',
    'kite': 'kite', 'kites': 'kite',
    'bat': 'bat', 'bats': 'bat',
    'racket': 'racket', 'rackets': 'racket', 'racquet': 'racket',
    'paddle': 'paddle', 'paddles': 'paddle', 'oar': 'paddle',
    'stick': 'stick', 'sticks': 'stick', 'branch': 'stick', 'branches': 'stick',
    'log': 'stick', 'logs': 'stick',
    'toy': 'toy', 'toys': 'toy', 'doll': 'toy',

    # Clothing & Accessories
    'hat': 'hat', 'hats': 'hat', 'cap': 'hat', 'caps': 'hat', 'beanie': 'hat',
    'helmet': 'helmet', 'helmets': 'helmet',
    'glasses': 'glasses', 'sunglasses': 'glasses', 'goggles': 'glasses', 'eyeglasses': 'glasses',
    'shirt': 'shirt', 'shirts': 'shirt', 'tshirt': 'shirt', 'tee': 'shirt',
    'blouse': 'shirt', 'top': 'shirt', 'sweater': 'shirt', 'sweatshirt': 'shirt', 'hoodie': 'shirt',
    'jacket': 'jacket', 'jackets': 'jacket', 'coat': 'jacket', 'coats': 'jacket',
    'vest': 'vest', 'vests': 'vest',
    'dress': 'dress', 'dresses': 'dress', 'gown': 'dress', 'skirt': 'skirt', 'skirts': 'skirt',
    'pants': 'pants', 'pant': 'pants', 'jeans': 'pants', 'jean': 'pants', 'trousers': 'pants',
    'shorts': 'shorts', 'short': 'shorts', 'trunks': 'shorts',
    'swimsuit': 'swimsuit', 'bikini': 'swimsuit', 'wetsuit': 'swimsuit',
    'suit': 'suit', 'uniform': 'uniform', 'uniforms': 'uniform', 'costume': 'costume',
    'shoe': 'shoe', 'shoes': 'shoe', 'boot': 'shoe', 'boots': 'shoe',
    'sneaker': 'shoe', 'sneakers': 'shoe', 'sandal': 'shoe', 'sandals': 'shoe',
    'sock': 'sock', 'socks': 'sock', 'glove': 'glove', 'gloves': 'glove', 'tie': 'tie',
    'scarf': 'scarf', 'headscarf': 'scarf', 'bandanna': 'scarf', 'towel': 'towel',
    'backpack': 'backpack', 'backpacks': 'backpack',
    'bag': 'bag', 'bags': 'bag', 'purse': 'bag', 'handbag': 'bag', 'luggage': 'bag',
    'suitcase': 'bag',
    'umbrella': 'umbrella', 'umbrellas': 'umbrella',

    # Furniture & Playground
    'bench': 'bench', 'benches': 'bench',
    'chair': 'chair', 'chairs': 'chair', 'seat': 'chair', 'seats': 'chair', 'stool': 'chair',
    'couch': 'couch', 'couches': 'couch', 'sofa': 'couch',
    'bed': 'bed', 'beds': 'bed', 'crib': 'bed', 'playpen': 'playpen',
    'table': 'table', 'tables': 'table', 'desk': 'table',
    'swing': 'swing', 'swings': 'swing',
    'slide': 'slide', 'slides': 'slide',
    'trampoline': 'trampoline', 'playground': 'playground',
    'tent': 'tent', 'tents': 'tent',
    'stroller': 'stroller', 'strollers': 'stroller', 'carriage': 'stroller',
    'diving_board': 'diving_board',

    # Instruments & Electronics & Misc Objects
    'guitar': 'guitar', 'guitars': 'guitar',
    'trumpet': 'trumpet', 'saxophone': 'saxophone', 'violin': 'violin', 'drum': 'drum',
    'microphone': 'microphone', 'microphones': 'microphone',
    'camera': 'camera', 'cameras': 'camera',
    'phone': 'phone', 'phones': 'phone', 'cellphone': 'phone',
    'laptop': 'laptop', 'computer': 'laptop',
    'tv': 'tv', 'television': 'tv', 'screen': 'tv', 'monitor': 'tv',
    'book': 'book', 'books': 'book', 'newspaper': 'book', 'paper': 'paper', 'brochure': 'book',
    'cup': 'cup', 'cups': 'cup', 'mug': 'cup',
    'bottle': 'bottle', 'bottles': 'bottle',
    'glass': 'glass', 'plate': 'plate', 'bowl': 'bowl', 'fork': 'fork', 'spoon': 'spoon',
    'knife': 'knife',
    'food': 'food', 'pizza': 'food', 'cake': 'cake', 'bread': 'food', 'apple': 'fruit',
    'banana': 'fruit', 'orange': 'fruit', 'fruit': 'fruit', 'vegetable': 'vegetable',
    'drink': 'drink', 'coffee': 'drink', 'soda': 'drink', 'beer': 'drink',
    'flag': 'flag', 'flags': 'flag',
    'balloon': 'balloon', 'balloons': 'balloon',
    'sign': 'sign', 'signs': 'sign',
    'rope': 'rope', 'ropes': 'rope', 'leash': 'rope', 'net': 'net',
    'fire': 'fire', 'smoke': 'smoke',
    'hydrant': 'hydrant',
    'lamp': 'lamp', 'clock': 'clock', 'basket': 'basket', 'box': 'box',
    'flower': 'flower', 'flowers': 'flower', 'plant': 'plant', 'plants': 'plant',
    'blanket': 'blanket', 'pillow': 'pillow', 'carpet': 'rug', 'rug': 'rug',
    'statue': 'statue', 'sculpture': 'statue', 'painting': 'painting', 'picture': 'painting',

    # Scene / Environment Nouns (grounded across COCO-Stuff & Flickr8k/30k)
    'water': 'water', 'ocean': 'water', 'sea': 'water', 'lake': 'water',
    'river': 'water', 'stream': 'water', 'creek': 'water', 'pond': 'water',
    'wave': 'water', 'waves': 'water', 'surf': 'water', 'puddle': 'water',
    'pool': 'pool', 'fountain': 'fountain', 'waterfall': 'waterfall', 'sprinkler': 'sprinkler',
    'beach': 'beach', 'shore': 'beach', 'sand': 'sand',
    'grass': 'grass', 'lawn': 'grass', 'field': 'grass', 'meadow': 'grass',
    'snow': 'snow', 'ice': 'ice',
    'mountain': 'mountain', 'mountains': 'mountain', 'hill': 'hill', 'hills': 'hill',
    'cliff': 'cliff', 'cliffs': 'cliff', 'rock': 'rock', 'rocks': 'rock', 'stone': 'rock',
    'tree': 'tree', 'trees': 'tree', 'forest': 'tree', 'woods': 'tree', 'trunk': 'tree',
    'leaf': 'leaf', 'leaves': 'leaf',
    'street': 'street', 'road': 'street', 'sidewalk': 'sidewalk', 'pavement': 'sidewalk',
    'path': 'path', 'trail': 'path', 'bridge': 'bridge', 'track': 'track', 'tracks': 'track',
    'building': 'building', 'buildings': 'building', 'house': 'building', 'skyscraper': 'building',
    'store': 'building', 'shop': 'building', 'restaurant': 'building',
    'wall': 'wall', 'fence': 'fence', 'railing': 'fence', 'gate': 'fence',
    'stairs': 'stairs', 'steps': 'stairs', 'ladder': 'ladder',
    'window': 'window', 'windows': 'window', 'door': 'door', 'doors': 'door',
    'dock': 'dock', 'pier': 'dock', 'boardwalk': 'dock', 'deck': 'dock',
    'cage': 'cage', 'bowl': 'bowl', 'bucket': 'bucket',
    'board': 'board', 'cabinet': 'cabinet', 'counter': 'counter', 'curtain': 'curtain',
    'pole': 'pole', 'post': 'pole', 'roof': 'roof', 'room': 'room',
    'shelf': 'shelf', 'sink': 'sink', 'tire': 'wheel', 'wheel': 'wheel',
    'toilet': 'toilet', 'tower': 'tower', 'vase': 'vase',
}

# Bridge Visual Genome predicates to common caption surface cues
PREDICATE_SYNONYMS: Dict[str, Set[str]] = {
    'riding': {'ride', 'rides', 'riding', 'on'},
    'wearing': {'wear', 'wears', 'wearing', 'in', 'with'},
    'wears': {'wear', 'wears', 'wearing', 'in', 'with'},
    'holding': {'hold', 'holds', 'holding', 'with', 'carrying'},
    'carrying': {'carry', 'carries', 'carrying', 'holding', 'with'},
    'sitting on': {'sit', 'sits', 'sitting', 'on', 'at'},
    'standing on': {'stand', 'stands', 'standing', 'on', 'at'},
    'walking on': {'walk', 'walks', 'walking', 'on', 'along', 'down'},
    'walking in': {'walk', 'walks', 'walking', 'in', 'through'},
    'laying on': {'lay', 'lays', 'laying', 'lie', 'lies', 'lying', 'on'},
    'lying on': {'lay', 'lays', 'laying', 'lie', 'lies', 'lying', 'on'},
    'looking at': {'look', 'looks', 'looking', 'at', 'watch', 'watching'},
    'watching': {'watch', 'watches', 'watching', 'look', 'looking'},
    'playing': {'play', 'plays', 'playing', 'with'},
    'eating': {'eat', 'eats', 'eating'},
    'flying in': {'fly', 'flies', 'flying', 'in'},
    'hanging from': {'hang', 'hangs', 'hanging', 'from'},
    'in front of': {'front', 'before', 'near'},
    'behind': {'behind', 'back'},
    'under': {'under', 'beneath', 'below'},
    'above': {'above', 'over'},
    'over': {'over', 'across', 'above'},
    'across': {'across', 'over'},
    'along': {'along', 'down', 'beside'},
    'near': {'near', 'next', 'beside', 'by', 'at'},
    'on': {'on', 'upon', 'atop'},
    'in': {'in', 'inside', 'into'},
    'with': {'with', 'holding', 'carrying'},
    'at': {'at', 'near', 'by'},
    'parked on': {'parked', 'on'},
    'mounted on': {'mounted', 'on'},
    'attached to': {'attached', 'to', 'on'},
    'covered in': {'covered', 'in', 'with'},
    'covering': {'cover', 'covers', 'covering', 'on'},
    'using': {'use', 'uses', 'using', 'with'},
}

_WORD_RE = re.compile(r"[a-z]+")


def canonicalize_object_token(word: str) -> Optional[str]:
    """Map a raw surface token (or VG class) to its canonical object label, or None."""
    w = (word or '').strip().lower()
    if not w:
        return None
    if w in CANONICAL_OBJECTS:
        return CANONICAL_OBJECTS[w]
    if w.endswith('ies') and len(w) > 4:
        cand = w[:-3] + 'y'
        if cand in CANONICAL_OBJECTS:
            return CANONICAL_OBJECTS[cand]
    if w.endswith('es') and len(w) > 3 and w[:-2] in CANONICAL_OBJECTS:
        return CANONICAL_OBJECTS[w[:-2]]
    if w.endswith('s') and len(w) > 3 and w[:-1] in CANONICAL_OBJECTS:
        return CANONICAL_OBJECTS[w[:-1]]
    return None


def extract_caption_objects(caption: str) -> List[str]:
    """Extract canonical visual object mentions from an English caption (ordered, keeping duplicates)."""
    text = (caption or '').lower()
    mentions: List[str] = []

    # Check multi-word phrases first and mask matched spans
    for phrase, canon in PHRASE_CANONICAL:
        pattern = r'\b' + re.escape(phrase) + r's?\b'
        matches = list(re.finditer(pattern, text))
        if matches:
            for _ in matches:
                mentions.append(canon)
            text = re.sub(pattern, ' ', text)

    for tok in _WORD_RE.findall(text):
        canon = canonicalize_object_token(tok)
        if canon is not None:
            mentions.append(canon)

    return mentions


_EYEWEAR_ANCHORS = {
    'person', 'man', 'men', 'woman', 'boy', 'girl', 'child', 'kid', 'guy', 'lady',
    'skier', 'player', 'face', 'head', 'eye', 'nose',
}
_EYEWEAR_RELS = {'wearing', 'wears', 'on', 'has', 'of', 'with'}


def extract_graph_concepts(
    graph_dict: Optional[dict],
    min_edge_score: float = 0.15,
) -> Tuple[Set[str], List[Tuple[str, str, str]], List[str]]:
    """Extract canonical object set, triplets, and salient ordered objects from a scene graph dict."""
    if not graph_dict:
        return set(), [], []

    node_cls = graph_dict.get('node_cls')
    if node_cls is None or len(node_cls) == 0:
        return set(), [], []

    raw_names: List[str] = []
    canon_nodes: List[Optional[str]] = []
    for cid in node_cls:
        cid_int = int(cid)
        raw_name = CLASSES[cid_int].lower() if 0 <= cid_int < len(CLASSES) else ''
        raw_names.append(raw_name)
        canon_nodes.append(canonicalize_object_token(raw_name))

    edge_src = graph_dict.get('edge_src', [])
    edge_dst = graph_dict.get('edge_dst', [])
    edge_rel = graph_dict.get('edge_rel', [])
    edge_scores = graph_dict.get('edge_scores', [])

    # Disambiguate Visual Genome singular 'glass' -> 'glasses' when worn on a person/face
    for idx in range(len(edge_rel)):
        u = int(edge_src[idx])
        v = int(edge_dst[idx])
        r = int(edge_rel[idx])
        if u < 0 or v < 0 or u >= len(raw_names) or v >= len(raw_names):
            continue
        rel_name = REL_CLASSES[r].lower() if 0 <= r < len(REL_CLASSES) else ''
        if rel_name in _EYEWEAR_RELS:
            if raw_names[u] == 'glass' and raw_names[v] in _EYEWEAR_ANCHORS:
                canon_nodes[u] = 'glasses'
            elif raw_names[v] == 'glass' and raw_names[u] in _EYEWEAR_ANCHORS:
                canon_nodes[v] = 'glasses'

    canon_set: Set[str] = set()
    salient_unique: List[str] = []
    for canon in canon_nodes:
        if canon is not None:
            if canon not in canon_set:
                salient_unique.append(canon)
            canon_set.add(canon)

    triplets: List[Tuple[str, str, str]] = []
    for idx in range(len(edge_rel)):
        score = float(edge_scores[idx]) if idx < len(edge_scores) else 1.0
        if score < min_edge_score:
            continue
        u = int(edge_src[idx])
        v = int(edge_dst[idx])
        r = int(edge_rel[idx])
        if u < 0 or v < 0 or u >= len(canon_nodes) or v >= len(canon_nodes):
            continue
        sub_c = canon_nodes[u]
        obj_c = canon_nodes[v]
        rel_name = REL_CLASSES[r].lower() if 0 <= r < len(REL_CLASSES) else ''
        if sub_c is not None and obj_c is not None and rel_name and rel_name != '__background__':
            triplets.append((sub_c, rel_name, obj_c))

    return canon_set, triplets, salient_unique


def compute_graph_consistency(caption: str, graph_dict: Optional[dict]) -> Dict[str, float]:
    """Measure how faithful and complete a caption is against its RelTR scene graph."""
    graph_objs, triplets, salient_objs = extract_graph_concepts(graph_dict)
    if not graph_objs:
        return {
            'obj_precision': 1.0,
            'obj_recall': 0.0,
            'rel_recall': 0.0,
            'hallucination_rate': 0.0,
            'graph_score': 0.0,
        }

    cap_objs = extract_caption_objects(caption)
    cap_obj_set = set(cap_objs)
    cap_words = set(_WORD_RE.findall((caption or '').lower()))

    if cap_objs:
        supported = sum(1 for o in cap_objs if o in graph_objs)
        obj_precision = supported / float(len(cap_objs))
        hallucination_rate = 1.0 - obj_precision
    else:
        obj_precision = 0.0
        hallucination_rate = 0.0

    top_salient = salient_objs[:5]
    obj_recall = (
        sum(1 for o in top_salient if o in cap_obj_set) / float(len(top_salient))
        if top_salient else 0.0
    )

    if triplets:
        rel_hits = 0.0
        considered = triplets[:6]
        for sub_c, pred, obj_c in considered:
            if sub_c in cap_obj_set and obj_c in cap_obj_set:
                cues = PREDICATE_SYNONYMS.get(pred, set(pred.split()))
                has_pred = bool(cap_words & cues)
                rel_hits += 1.0 if has_pred else 0.5
        rel_recall = rel_hits / float(len(considered))
    else:
        rel_recall = obj_recall

    graph_score = 0.45 * obj_precision + 0.25 * obj_recall + 0.30 * rel_recall
    return {
        'obj_precision': float(obj_precision),
        'obj_recall': float(obj_recall),
        'rel_recall': float(rel_recall),
        'hallucination_rate': float(hallucination_rate),
        'graph_score': float(graph_score),
    }


def rerank_beams(
    beam_candidates: Sequence[Tuple[str, List[int], float]],
    graph_dict: Optional[dict],
    w_obj: float = 0.25,
    w_rel: float = 0.20,
    w_hal: float = 0.30,
) -> Tuple[str, List[int]]:
    """Re-rank Top-K beam captions by combining LM log-prob with scene-graph grounding."""
    if not beam_candidates:
        return 'No caption generated', []
    if len(beam_candidates) == 1 or not graph_dict:
        return beam_candidates[0][0], beam_candidates[0][1]

    graph_objs, _, _ = extract_graph_concepts(graph_dict)
    if not graph_objs:
        return beam_candidates[0][0], beam_candidates[0][1]

    best_score = float('-inf')
    best_item = (beam_candidates[0][0], beam_candidates[0][1])

    for cap, tok_ids, lm_score in beam_candidates:
        stats = compute_graph_consistency(cap, graph_dict)
        total = (
            float(lm_score)
            + w_obj * (0.5 * stats['obj_precision'] + 0.5 * stats['obj_recall'])
            + w_rel * stats['rel_recall']
            - w_hal * stats['hallucination_rate']
        )
        if total > best_score:
            best_score = total
            best_item = (cap, tok_ids)

    return best_item


def compute_chair_metrics(
    gts: Dict[str, List[str]],
    res: Dict[str, List[str]],
) -> Dict[str, float]:
    """Compute reference-grounded CHAIR_s, CHAIR_i (lower is better) and Obj_Recall (higher is better)."""
    total_images = 0
    hallucinated_images = 0
    total_gen_mentions = 0
    total_hal_mentions = 0
    recalls: List[float] = []

    for img_id, refs in gts.items():
        hyp = res[img_id][0] if img_id in res and res[img_id] else ''
        gt_objs: Set[str] = set()
        for ref in refs:
            gt_objs.update(extract_caption_objects(ref))

        gen_objs = extract_caption_objects(hyp)
        total_images += 1

        if gen_objs:
            hal_count = sum(1 for o in gen_objs if o not in gt_objs)
            total_gen_mentions += len(gen_objs)
            total_hal_mentions += hal_count
            if hal_count > 0:
                hallucinated_images += 1

        if gt_objs:
            recalls.append(len(set(gen_objs) & gt_objs) / float(len(gt_objs)))

    chair_s = hallucinated_images / float(max(1, total_images))
    chair_i = total_hal_mentions / float(max(1, total_gen_mentions))
    obj_recall = sum(recalls) / float(len(recalls)) if recalls else 0.0

    return {
        'CHAIR_s': float(chair_s),
        'CHAIR_i': float(chair_i),
        'Obj_Recall': float(obj_recall),
    }


__all__ = [
    'CANONICAL_OBJECTS',
    'canonicalize_object_token',
    'extract_caption_objects',
    'extract_graph_concepts',
    'compute_graph_consistency',
    'rerank_beams',
    'compute_chair_metrics',
]

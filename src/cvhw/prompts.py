"""Prompt sets for zero-shot classification (E1).

`ensemble8` are the DTD templates from the CLIP paper's prompt engineering notebook. `describe8` appends a one-line
visual description to each of those 8 prompts, so the only difference between the two is the description.
The descriptions were drafted with an LLM and checked by hand against the DTD definitions (Cimpoi et al., 2014).
"""

CLIP_DTD_TEMPLATES = [
    "a photo of a {} texture.",
    "a photo of a {} pattern.",
    "a photo of a {} thing.",
    "a photo of a {} object.",
    "a photo of the {} texture.",
    "a photo of the {} pattern.",
    "a photo of the {} thing.",
    "a photo of the {} object.",
]

DTD_DESCRIPTIONS = {
    "banded": "with broad parallel bands of different colours",
    "blotchy": "with irregular blotches of uneven colour",
    "braided": "made of strands woven into a braid or plait",
    "bubbly": "covered with many round bubbles",
    "bumpy": "with a surface covered in small raised bumps",
    "chequered": "with a checkerboard of alternating coloured squares",
    "cobwebbed": "covered with a spider web of thin silk threads",
    "cracked": "with a surface split by a network of cracks",
    "crosshatched": "with two sets of fine parallel lines crossing each other",
    "crystalline": "made of sharp, faceted, glittering crystals",
    "dotted": "with small dots scattered on a plain background",
    "fibrous": "made of many thin fibres or hair-like strands",
    "flecked": "with small specks and flecks of colour scattered across it",
    "freckled": "skin covered with small brown freckles",
    "frilly": "with ruffled, wavy frills like the edge of a dress",
    "gauzy": "a thin, sheer, translucent fabric",
    "grid": "with a regular grid of straight horizontal and vertical lines",
    "grooved": "with long parallel grooves cut into the surface",
    "honeycombed": "with a pattern of hexagonal cells like a honeycomb",
    "interlaced": "with strips that weave over and under each other",
    "knitted": "a knitted wool fabric with interlocking loops of yarn",
    "lacelike": "with an openwork floral pattern like lace",
    "lined": "with many thin straight lines",
    "marbled": "with swirling veins of colour like polished marble",
    "matted": "with dense, tangled, matted fibres or hair",
    "meshed": "a net or mesh with regular open holes",
    "paisley": "with a paisley pattern of curved teardrop shapes",
    "perforated": "a sheet pierced with a regular pattern of small holes",
    "pitted": "with a surface covered in small pits and hollows",
    "pleated": "fabric folded into regular parallel pleats",
    "polka-dotted": "with a regular pattern of large round polka dots",
    "porous": "with many tiny pores and holes like a sponge",
    "potholed": "a road surface with large potholes",
    "scaly": "covered with overlapping scales like a fish or a reptile",
    "smeared": "with paint or dirt smeared in streaks",
    "spiralled": "with a spiral winding outward from the centre",
    "sprinkled": "covered with colourful sprinkles like on a cake",
    "stained": "with discoloured stains and spots on a surface",
    "stratified": "with horizontal layers of rock or sediment",
    "striped": "with regular stripes",
    "studded": "covered with protruding metal studs or rivets",
    "swirly": "with swirling, curving lines",
    "veined": "with a network of veins like a leaf",
    "waffled": "with a grid of square indentations like a waffle",
    "woven": "a woven material with interlaced threads, like a basket",
    "wrinkled": "with a creased, wrinkled surface like crumpled fabric or skin",
    "zigzagged": "with a zigzag pattern of sharp alternating angles",
}

PROMPT_SETS = ["name", "photo", "texture", "ensemble8", "describe8"]


def prompts_for(prompt_set: str, classname: str) -> list[str]:
    if prompt_set == "name":
        return [classname]
    if prompt_set == "photo":
        return [f"a photo of a {classname}."]
    if prompt_set == "texture":
        return [f"a photo of a {classname} texture."]
    if prompt_set == "ensemble8":
        return [t.format(classname) for t in CLIP_DTD_TEMPLATES]
    if prompt_set == "describe8":
        d = DTD_DESCRIPTIONS[classname]
        return [t.format(classname)[:-1] + f", {d}." for t in CLIP_DTD_TEMPLATES]
    raise ValueError(prompt_set)


PETS_TEMPLATES = ["a photo of a {}, a type of pet."]

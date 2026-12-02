"""Error taxonomy: hand labels for the 60 sampled errors of the best model (errors_sheet_*.png, judged against the
class galleries), then counts. Labels were assigned by looking at each image with these rules, in this order:

  label doubtful      the image fits the predicted class's definition better than its own label
  multi-texture       the image visibly contains both textures (prediction is true of the image, but not the label)
  object/scene        the texture is on an object or in a scene; the object/scene drives the prediction
  atypical/synthetic  a valid but unusual example: rendered/synthetic pattern, odd scale, label barely visible
  image quality       dark, blurry or low-contrast image
  look-alike classes  overlapping class definitions that differ by degree (stripe width, dot size, ...)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd
import torch

from cvhw.utils import RESULTS

OUT = RESULTS / "dtd" / "error_analysis"
LABELS = {
    0: ("label doubtful", "thin diagonal stripes: lined/striped rather than banded"),
    1: ("label doubtful", "pinstripe shirt: thin lines, not bands"),
    2: ("look-alike classes", "wide vertical bands; banded vs lined differ by stripe width"),
    3: ("look-alike classes", "horizontal bands"),
    4: ("multi-texture", "water/ice with visible bubbles"),
    5: ("object/scene", "pears; blotchy skin, speckles look sprinkled"),
    6: ("look-alike classes", "watercolour sea; blotchy vs smeared"),
    7: ("atypical/synthetic", "rendered Voronoi cells look like honeycomb"),
    8: ("atypical/synthetic", "wood close-up, blotches barely visible"),
    9: ("look-alike classes", "black ink blotches; blotchy vs smeared"),
    10: ("look-alike classes", "large round dots; dotted vs polka-dotted"),
    11: ("look-alike classes", "hair: fibrous vs matted"),
    12: ("multi-texture", "tweed knit with flecks: both true"),
    13: ("multi-texture", "knit with sequin flecks: both true"),
    14: ("look-alike classes", "grid paper; grid = lines in two directions"),
    15: ("label doubtful", "frontal grooves look like flat black/white lines"),
    16: ("multi-texture", "shower wall: grooves plus hexagon tiles"),
    17: ("look-alike classes", "basket: interlaced vs braided"),
    18: ("look-alike classes", "striped tape rolls: lined vs banded"),
    19: ("look-alike classes", "marbled meat: marbled vs veined"),
    20: ("atypical/synthetic", "rendered purple marble pattern"),
    21: ("look-alike classes", "dry needles: matted vs fibrous"),
    22: ("object/scene", "pencil drawing of a dog; hatching strokes"),
    23: ("look-alike classes", "cane webbing: meshed vs woven"),
    24: ("look-alike classes", "wire mesh: meshed vs grid"),
    25: ("look-alike classes", "slotted metal: perforated vs meshed"),
    26: ("look-alike classes", "holes in a regular lattice: perforated vs grid"),
    27: ("multi-texture", "concrete with pits and flecks"),
    28: ("multi-texture", "rusty riveted metal: pitted and stained"),
    29: ("multi-texture", "sandstone with layers and holes"),
    30: ("multi-texture", "corroded pipe: pits and stains"),
    31: ("look-alike classes", "rough rock: pitted vs porous"),
    32: ("multi-texture", "pleats folded in zigzags"),
    33: ("look-alike classes", "polka dots on a shirt: polka-dotted vs dotted"),
    34: ("object/scene", "ceramic spheres: shape reads as bumpy"),
    35: ("multi-texture", "cracked asphalt with a pothole"),
    36: ("look-alike classes", "rusty paint: smeared vs blotchy"),
    37: ("look-alike classes", "paper: smeared vs stained"),
    38: ("look-alike classes", "twisted rope: spiralled vs braided"),
    39: ("image quality", "dark, low contrast; sprinkles hardly visible"),
    40: ("look-alike classes", "white specks: sprinkled vs flecked"),
    41: ("multi-texture", "petal with droplets and veins"),
    42: ("object/scene", "old forks and spoon"),
    43: ("object/scene", "mine shaft scene"),
    44: ("multi-texture", "crumpled stained paper"),
    45: ("look-alike classes", "agate layers: stratified vs marbled"),
    46: ("look-alike classes", "thin woven stripes: striped vs lined"),
    47: ("object/scene", "striped bug"),
    48: ("object/scene", "lichen-covered rocky landscape"),
    49: ("look-alike classes", "rough rock: bumpy vs porous"),
    50: ("object/scene", "desert with round stones"),
    51: ("atypical/synthetic", "meringue peaks"),
    52: ("atypical/synthetic", "rendered fractal swirl"),
    53: ("atypical/synthetic", "rendered vein network"),
    54: ("look-alike classes", "chunky yarn rug: woven vs knitted"),
    55: ("look-alike classes", "tartan: chequered vs lined"),
    56: ("atypical/synthetic", "tree bark fissures"),
    57: ("multi-texture", "dried mud: crosshatch formed by cracks"),
    58: ("look-alike classes", "plaid-like fabric: crosshatched vs grid"),
    59: ("multi-texture", "faint scratches plus stains on wood"),
}
ORDER = ["look-alike classes", "multi-texture", "object/scene", "atypical/synthetic", "label doubtful", "image quality"]


def main():
    df = pd.read_csv(OUT / "errors_sample.csv")
    assert len(df) == len(LABELS) and df.sheet_pos.tolist() == sorted(LABELS)
    df["category"] = df.sheet_pos.map(lambda i: LABELS[i][0])
    df["note"] = df.sheet_pos.map(lambda i: LABELS[i][1])
    df["true_in_top3"] = [t in s.split(", ") for t, s in zip(df.true, df.top3)]
    df.to_csv(OUT / "errors_sample.csv", index=False)
    g = df.groupby("category").agg(n=("conf", "size"), median_conf=("conf", "median"),
                                   true_in_top3=("true_in_top3", "mean")).reindex(ORDER)
    g["share"] = g.n / len(df)
    g.to_csv(OUT / "taxonomy_counts.csv")
    print(g.round(2).to_string())
    print(f"\nall sampled errors: true class in top-3 {df.true_in_top3.mean():.2f}, median confidence {df.conf.median():.2f}")
    src = (OUT / "source.txt").read_text().strip()
    print("source:", src)


if __name__ == "__main__":
    main()

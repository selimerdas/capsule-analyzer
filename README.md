# capsule-analyzer

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24625695.svg)](https://doi.org/10.5281/zenodo.24625695)

**Size and sphericity of capsules/beads photographed on millimetre graph paper.**

[Türkçe](README.tr.md) · [tests](.github/workflows/tests.yml)

`capsule-analyzer` measures every capsule (e.g. Ca-alginate beads produced by extrusion dripping) in a photograph taken on ordinary millimetre graph paper. It detects the image scale from the paper itself, separates touching capsules, and reports the size and shape descriptors used in the encapsulation literature, including the **sphericity factor (SF)**. A study mode compares formulations on **batch means** with ANOVA and Tukey HSD, which avoids pseudo-replication.

![example](docs/example_overlay.png)

*Left: synthetic test image. Right: detected capsules. Blue ids are isolated capsules; red ids are touching capsules, whose shared boundary was cut by the algorithm.*

## Features

- **Automatic scale from graph paper.** The tool reads the periodicity of the 1/5/10 mm lines with a Fourier comb and an autocorrelation check. It corrects grid rotation (±12°) and mild camera tilt with a planar px/mm model. Line colour does not matter. You can set px/mm manually instead.
- **Robust segmentation.** The tool finds the capsule colour automatically and is unaffected by uneven lighting, grey capsule shadows, grid lines, specular highlights and pen marks. It also works with dark or black capsules.
- **Touching capsules** are separated with a watershed, falling back to k-means. They are flagged so that shape statistics can use isolated capsules only.
- **Measurements** for each capsule: equivalent diameter, Feret max/min, the diameter perpendicular to d_max, SF, sphericity (%), aspect ratio, circularity, roundness and solidity. Distributions are summarised with CV, D10/D50/D90 and span.
- **Study statistics.** Group and batch are read from file names or entered in the UI. Statistics are one-way ANOVA with Tukey HSD and compact letter display, run on batch means. Shapiro–Wilk, Levene and Kruskal–Wallis are reported alongside.
- **Outputs:** Excel workbook (with a Methods sheet), CSV, overlay images with a scale bar, and distribution plots.
- **Two interfaces:** a browser app (Turkish/English) and a command line for whole folders.

## Installation

Python 3.9 or newer.

```bash
pip install "capsule-analyzer[app] @ git+https://github.com/selimerdas/capsule-analyzer"
```

or, from a local clone:

```bash
git clone https://github.com/selimerdas/capsule-analyzer
cd capsule-analyzer
pip install -e ".[app]"
```

## Usage

### Browser interface

```bash
capsule-analyzer app
# Windows: if the command is not found (Scripts folder not on PATH)
python -m capsule_analyzer app
```

The steps in the browser are:

1. Upload photographs.
2. Check or edit the group and batch of each photo.
3. Press **Analyse**.
4. Inspect the overlays. If a capsule was detected wrongly, enter its id to exclude it.
5. Download the Excel/zip results.

### Command line

Name your files `GROUP_BATCH_anything.jpg`, for example `ALG2_B1_photo1.jpg` and `ALG2_B2_photo1.jpg`. Then run:

```bash
capsule-analyzer analyze photos/ -o results/
```

This writes the following files:

| file | content |
|---|---|
| `results.xlsx` | sheets Images, Capsules, Batches, Group_summary, Tukey_pairs, Methods |
| `capsules.csv` | one row per capsule |
| `statistics.txt` | ANOVA / Tukey report |
| `overlays/*.png` | contour images with ids and a 10 mm scale bar |
| `distributions.png` | diameter and SF by group |

Useful options: `--px-per-mm 25.3` (fixed scale), `--sf-threshold 0.07`, `--pattern REGEX` (named groups `group` and `batch`), `--min-diameter 0.5`, `--max-diameter 8`, `--keep-edge`.

To try the tool without your own photos, generate synthetic demo images and analyse them:

```bash
capsule-analyzer demo -o demo_images
capsule-analyzer analyze demo_images -o demo_images/results
```

### Python

```python
from capsule_analyzer import analyze_image
r = analyze_image("ALG2_B1_photo1.jpg")      # or px_per_mm=25.3
print(r.scale.mean, len(r.capsules), r.isolated.SF.mean())
r.capsules.to_csv("capsules.csv")
```

## Definitions

| parameter | formula | note |
|---|---|---|
| equivalent diameter | d = √(4A/π) | main size measure |
| sphericity factor | SF = (d_max − d_⊥)/(d_max + d_⊥) | 0 = sphere; SF < 0.05 spherical [1,2]; 0.07 used for liquid-core capsules [3] |
| sphericity (%) | 100 (1 − SF) = 200 d_⊥/(d_max + d_⊥) | form used e.g. in [4] |
| aspect ratio | Feret_max / Feret_min | |
| circularity | 4πA/P² | resolution dependent: a perfect digital disc of 50 px gives ≈ 0.885; the limit is reported in the Methods sheet |
| roundness | 4A/(π Feret_max²) | |
| solidity | A / A_convex hull | |
| span | (D90 − D10)/D50 | |

Shape descriptors follow ISO 9276-6:2008.

## Validation

The repository includes a synthetic benchmark with known ground truth (`python examples/validate_synthetic.py`). It uses 5 images per resolution with 43 capsules each, including touching pairs, cast shadows, an illumination gradient and noise:

| px/mm | capsule ⌀ (px) | detected / true | scale error | diameter error (mean ± SD) | SF error, isolated (bias / MAE) |
|---:|---:|---|---|---|---|
| 8 | 32 | 215 / 215 | ≤ 0.02 % | +2.2 ± 1.8 % | +0.007 / 0.024 |
| 12.5 | 50 | 215 / 215 | ≤ 0.01 % | +0.7 ± 0.7 % | +0.002 / 0.012 |
| 25 | 100 | 215 / 215 | ≤ 0.01 % | −0.2 ± 0.3 % | −0.001 / 0.005 |

**Recommendation:** use at least 50 px, preferably at least 100 px, per capsule diameter. A 12 MP phone photo of a 90 mm Petri dish gives about 35–40 px/mm. Always use original files, not copies sent through messaging apps.

For real samples, also validate against reference spheres of known diameter and against calliper measurements (Bland–Altman).

## Photographing capsules

- Mount the camera on a tripod or copy stand, perpendicular to the paper. Turn off flash and HDR, do not use digital zoom, and keep the distance fixed.
- Use diffuse or back lighting. Blot surface water off the capsules.
- Spread the capsules so they do not touch, away from the image border.
- Put a scale reference at capsule height (e.g. a strip of laminated graph paper inside the dish). Otherwise objects closer to the camera are magnified by about h/D, for example 1 % for 3 mm at 30 cm.
- Name files `GROUP_BATCH_photoN`. Produce at least 3 independent batches per formulation and measure at least 50 isolated capsules per batch.

## Citing

If you use this software, please cite it:

> Erdaş, S. (2026). *capsule-analyzer: Size and sphericity analysis of capsules photographed on graph paper* (Version 0.1.1) [Computer software]. Zenodo. https://doi.org/10.5281/zenodo.24625695

GitHub's **Cite this repository** button (from [CITATION.cff](CITATION.cff)) gives the same reference in APA and BibTeX. Please also cite the method references below.

## References

1. Chan, E.-S., Lee, B.-B., Ravindra, P., Poncelet, D. (2009). Prediction models for shape and size of ca-alginate macrobeads produced through extrusion–dripping method. *J. Colloid Interface Sci.* 338, 63–72. https://doi.org/10.1016/j.jcis.2009.05.027
2. Lee, B.-B., Chan, E.-S., Ravindra, P. (2014). Calcium pectinate beads formation: shape and size analysis. *J. Eng. Technol. Sci.* 46(1). https://doi.org/10.5614/j.eng.technol.sci.2014.46.1.5
3. Lee, B.-B. et al. (2015). Alginate liquid core capsule formation using the simple extrusion dripping method. *J. Polym. Eng.* 35, 311–318. https://doi.org/10.1515/polyeng-2014-0174
4. Demircan, S. et al. (2025). Fabrication and characterization of calcium alginate beads with a specially designed magnetic pulse encapsulator. *ChemistrySelect* 10, e04272. https://doi.org/10.1002/slct.202404272
5. ISO 9276-6:2008. Representation of results of particle size analysis — Part 6: Descriptive and quantitative representation of particle shape and morphology.
6. van der Walt, S. et al. (2014). scikit-image: image processing in Python. *PeerJ* 2, e453. https://doi.org/10.7717/peerj.453
7. Bland, J. M., Altman, D. G. (1986). Statistical methods for assessing agreement between two methods of clinical measurement. *Lancet* 327, 307–310.
8. Lazic, S. E. (2010). The problem of pseudoreplication in neuroscientific studies. *BMC Neurosci.* 11, 5. https://doi.org/10.1186/1471-2202-11-5

## License

MIT, see [LICENSE](LICENSE).

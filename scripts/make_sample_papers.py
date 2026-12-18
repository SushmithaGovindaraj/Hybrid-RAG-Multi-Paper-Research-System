"""
Generate the synthetic sample papers in data/sample_papers/.

The papers are fictional (invented models, datasets and numbers) and exist only so that the
project can be run and evaluated without copyrighted material. Re-run after editing PAPERS:

    python scripts/make_sample_papers.py
"""

import sys
from pathlib import Path

import pymupdf  # PyMuPDF >= 1.24.3

OUTPUT_DIR = Path(__file__).resolve().parent.parent / "data" / "sample_papers"

PAPERS = {
    "rivet.pdf": [
        """RIVET: Retrieval-Informed Variational Encoders for Demand Forecasting
(synthetic sample paper)

Abstract
We present RIVET, a variational encoder that retrieves similar historical sales windows before forecasting weekly retail demand. On the StoreMix-12 benchmark RIVET lowers the mean absolute percentage error (MAPE) from 14.8 to 11.3 compared with a gradient boosting baseline. The approach is most helpful for products with short sales histories.

1. Introduction
Retailers must predict demand for thousands of products with irregular promotions. New products have little history, which makes statistical models unreliable. We therefore borrow information from products with similar sales patterns.""",
        """2. Method
RIVET encodes a 26-week sales window into a 32-dimensional latent vector. The k=8 nearest windows are retrieved from a memory bank by cosine distance, and their futures are averaged with learned attention weights. The decoder predicts the next 4 weeks. We train with the Adam optimiser, a learning rate of 3e-4 and a KL weight annealed from 0 to 0.1 over 20 epochs.""",
        """3. Results
On StoreMix-12 RIVET reaches a MAPE of 11.3 and a weighted quantile loss of 0.081. For cold-start products with fewer than 8 weeks of history the MAPE improves from 22.4 to 15.9. Removing the retrieval step raises the MAPE to 13.1.

4. Conclusion
Retrieval of similar sales windows gives the largest gains for new products. Limitations: the memory bank must be refreshed weekly, and holiday effects are modelled only through a calendar feature.""",
    ],
    "glint.pdf": [
        """GLINT: Graph-Level Interaction Networks for Traffic Forecasting
(synthetic sample paper)

Abstract
GLINT is a graph network that forecasts traffic flow on urban road networks by modelling interactions at junction level. On the Metro-LA-Lite dataset it reduces the 60-minute mean absolute error to 3.42 vehicles per minute.

1. Introduction
Accurate short-term traffic prediction supports signal control and routing. Existing graph models treat each sensor independently and ignore how queues at one junction spill back onto its neighbours.""",
        """2. Method
The road network is a graph with 207 sensors as nodes. GLINT adds a junction interaction layer that passes messages along upstream and downstream edges with separate weights. A temporal convolution with kernel size 3 captures the daily pattern. Training uses a batch size of 64 and early stopping after 10 epochs without improvement.""",
        """3. Results
On Metro-LA-Lite GLINT achieves a 60-minute MAE of 3.42, compared with 3.71 for a plain graph convolution baseline. The improvement is largest during the evening rush hour.

4. Conclusion
Modelling queue spillback between neighbouring junctions improves congestion forecasts. A limitation is that sensor failures are not handled: missing readings are filled with the last observed value.""",
    ],
    "sparrow7b.pdf": [
        """SPARROW-7B: A Small Language Model for On-Device Summarisation
(synthetic sample paper)

Abstract
SPARROW-7B is a compact language model fine-tuned for summarising news and meeting notes directly on a phone. After 4-bit quantisation the model needs 4.1 GB of memory and produces about 18 tokens per second on a mid-range smartphone processor. Human raters preferred its summaries over a larger cloud model in 41 percent of comparisons.

1. Introduction
Sending private documents to a cloud service raises privacy concerns. On-device summarisation keeps text on the user's phone but demands a small, efficient model.""",
        """2. Method
We start from a 7 billion parameter base model and apply low-rank adaptation with rank 16 on all attention layers. The training set contains 180,000 article-summary pairs. After fine-tuning we quantise the weights to INT4 using group-wise scaling with a group size of 128 and keep the embedding layer in 16-bit precision.""",
        """3. Results
Quantisation to INT4 reduces the ROUGE-L score from 38.9 to 38.1, a small loss. Memory use falls from 14.2 GB to 4.1 GB.

4. Conclusion
Aggressive quantisation makes a 7B model practical on phones with little quality loss. Limitation: summaries of documents longer than 4,000 tokens degrade because the context window is short.""",
    ],
    "aegis.pdf": [
        """AEGIS: Adversarial Evaluation of Gradient-Inversion Safeguards in Federated Learning
(synthetic sample paper)

Abstract
AEGIS is an evaluation framework that measures how well defences protect training images in federated learning against gradient inversion attacks. We benchmark five defences and find that gradient clipping alone leaves reconstructable images, while combining clipping with noise reduces reconstruction quality (PSNR) from 24.6 dB to 11.2 dB.

1. Introduction
In federated learning clients share model updates instead of raw data, yet an attacker who sees an update can sometimes rebuild the original images. Defences are often judged with different attacks, so results are hard to compare.""",
        """2. Method
AEGIS runs a fixed gradient inversion attack with 300 optimisation steps against clients that train on 48 images per round. Reconstruction quality is measured by PSNR and by a learned perceptual similarity score. Each defence is tested at three privacy budgets.""",
        """3. Results
Without any defence the attacker recovers images with a PSNR of 24.6 dB. Gradient clipping reaches 21.3 dB. Clipping combined with Gaussian noise at a noise multiplier of 1.1 lowers the PSNR to 11.2 dB, at a cost of 3.4 points of test accuracy.

4. Conclusion
A single defence is not enough. Stronger privacy costs accuracy, and the trade-off should always be reported together.""",
    ],
    "helixnet.pdf": [
        """HELIX-Net: Protein Fold Classification with Equivariant Convolutions
(synthetic sample paper)

Abstract
HELIX-Net classifies protein structures into fold families using rotation-equivariant convolutions on three-dimensional atomic coordinates. It reaches 92.7 percent accuracy on the FoldBench-Fam test split with 2.1 million parameters, fewer than half of the closest competitor.

1. Introduction
The shape of a protein determines its function, and fold classification helps annotate newly sequenced proteins. A model should give the same answer when the molecule is rotated, which standard convolutions do not guarantee.""",
        """2. Method
Atoms are represented as points with element-type features. HELIX-Net applies equivariant convolutions over a radius of 8 angstroms and pools features per residue before a classification head. Data augmentation by random rotations is therefore unnecessary. We train for 60 epochs with the AdamW optimiser and a weight decay of 0.01.""",
        """3. Results
HELIX-Net reaches 92.7 percent accuracy on FoldBench-Fam, compared with 90.4 percent for a non-equivariant baseline of similar size.

4. Conclusion
Building rotation symmetry into the network improves accuracy and removes the need for augmentation. A limitation is the high memory use for proteins with more than 2,000 residues.""",
    ],
}


def build_pdf(path: Path, pages: list) -> None:
    """Write one PDF where each list item becomes one page."""
    doc = pymupdf.open()
    for text in pages:
        page = doc.new_page(width=595, height=842)  # A4 in points
        leftover = page.insert_textbox(pymupdf.Rect(50, 60, 545, 780), text, fontsize=10.5, fontname="helv")
        if leftover < 0:
            raise ValueError(f"Text does not fit on a page of {path.name}")
    doc.set_metadata({"title": pages[0].splitlines()[0], "author": "Synthetic sample"})
    doc.save(path)
    doc.close()


def main() -> int:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, pages in PAPERS.items():
        build_pdf(OUTPUT_DIR / name, pages)
        print(f"wrote {OUTPUT_DIR / name} ({len(pages)} pages)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

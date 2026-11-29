==============================================================================
 CAPS-Net: A Consistency-Aware Progressive Supervision Network
           for Remote Sensing Image Scene Classification
==============================================================================

1. OVERVIEW AND OBJECTIVES
------------------------------------------------------------------------------
Proposed method: CAPS-Net (consistency-aware progressive supervision network).
It trains a ResNet-50 on four views of each image (8x8, 4x4 and 2x2 shuffled
patches + the intact image), puts a classifier on every stage, links adjacent
stages with a contrastive (NT-Xent) loss, and adds intact-view consistency
supervision (ICS): the shallow heads are also trained on the intact image's
features, which the network already computes. It is trained with a cosine
learning-rate schedule. The inference network is the same as MMPC-Net's.
Baseline: MMPC-Net (S. Li, M. Dai, B. Li, IEEE GRSL vol. 21, 2024, Art. 2502505).

This project:
  1. Proposes CAPS-Net (= multigranularity progressive contrastive learning
     + ICS + cosine learning-rate schedule).
  2. Builds a faithful MMPC-Net baseline with every unstated or ambiguous
     detail made explicit (labelled PAPER / PAPER_AMBIGUOUS / PAPER_UNSPECIFIED
     in the config cell); open values are chosen on a VALIDATION split carved
     from the training data, never on the test set.
  3. Evaluates both on 6 standard settings (UCM 50/80 %, AID 20/50 %,
     NWPU 10/20 %) with 3 seeds each, reporting FINAL-epoch overall accuracy (OA).
  4. Measures each component with paired runs (same seed = same split), a
     schedule-only control (D_cos) and significance tests.

2. PROJECT STRUCTURE & DELIVERABLES
------------------------------------------------------------------------------
The repository is organised as follows:

Presentation/                        Presentation Slides (LaTeX Source + PDF):
  presentation.tex                   Beamer LaTeX source code (20 slides)
  presentation.pdf                   Compiled Presentation Deck in PDF format
  figures/                           Figures and diagrams included in slides
Presentation_Overleaf.zip            Complete Overleaf-ready ZIP archive of slides

IEEE_Paper/                          Research Paper (LaTeX Source + PDF):
  main.tex                           IEEE Transactions/GRSL style LaTeX source
  main.pdf                           Compiled Research Paper in PDF format
  figures/                           High-resolution figures used in the paper
IEEE_Paper_Overleaf.zip              Complete Overleaf-ready ZIP archive of paper

Complete Source Code:
  MMPC_CAPS_v2.ipynb                 Complete end-to-end Jupyter Notebook (31 cells):
                                     - cell 1: environment setup & GPU verification
                                     - cell 2: THE master config cell (explicit hyperparameters)
                                     - cell 3: dataset caching, stratifying & reproducible splits
                                     - cells 4-8: multi-granularity patch views, models, losses,
                                       cosine optimizer, evaluation metrics, resumable runner
                                     - sanity checks, exact-resume verification, runtime estimates
                                     - Phase 1, 1.5, 2, 3, 4a, 4b, 4c experiment execution
                                     - Automated results tabulation
  analysis/make_results.py           Automated evaluation and table/figure generation script
  analysis/significance_test.py      Statistical significance script (paired t-test, Wilcoxon)

Results & Experimental Logs (in .txt and structured formats):
  Results/
    Results.txt                      Console execution log of runs (txt format)
    Results_Summary.txt              Comprehensive tabulated results, ablation study,
                                     and statistical tests summary (.txt format)
    Results_1.png, Results_2.png     Visual summary plots of experimental outcomes
    Log_files/                       57 full experimental runs across all 6 settings x 3 seeds:
      <DATASET>_Tr<ratio>/<variant>__<config-hash>/seed<k>/
        config.json                  Full configuration dictionary for the run
        train_log.csv                Per-epoch losses (CE1-4, CL1-3, ICS1-3), LR, epoch time
        eval_log.csv                 Periodic test OA per stage, fused, logit-avg, AA
        confusion_matrix.csv         Final-epoch confusion matrix
        summary.json                 Final + best-epoch metrics, split md5, GPU, runtime
  analysis/results/
    significance_test_output.txt     Detailed statistical test log (.txt format)
    latex_rows.txt                   LaTeX formatted table rows (.txt format)
    stats.json                       Consolidated numerical statistics in JSON
    tables/*.csv                     CSVs for Table II (main), Table III (ablation), etc.

Important Links Document:
  Important links.pdf                Single-page PDF with all clickable project & dataset links

MMPC_CAPS_v2/                        Local cache, search logs, and hyperparameter selections:
  cache/                             Preprocessed uint8 .npy images + metadata .json
  caps_selected.json                 Phase 4a choice: scheduler cosine + ics_weight 0.5
  selected_hparams.json              Phase 1.5 choice: backbone_lr_mult 0.1, lambdas
  selection_history.csv              Phase 1.5 coordinate-search log
  tables/                            Intermediate summary tables generated by notebook


3. OVERLEAF & REPOSITORY PROJECT LINKS (LINK SHARING ENABLED)
------------------------------------------------------------------------------
The project code, paper, and presentation are accessible at the following links:

  1. GitHub Repository Link (All Deliverables):
     https://github.com/Deepak-Anuragi/BTP
     (Contains full source code, Dataset, Jupyter notebook, log files, evaluation scripts, and all deliverables)

  2. Presentation Slides Overleaf Project Link:
     https://www.overleaf.com/project/6b075992d1e57a71e7da66c2/share#87545d1a9c0d7359fe4120e98fe414c8a43fd621c251f1ac
     (Beamer LaTeX presentation deck - Link sharing enabled)

  3. IEEE Paper Overleaf Project Link:
     https://www.overleaf.com/project/6b075a8822db3a3e7efc6a6e/share#1d082cdf6d503e0cc1ade30264f99b136cf29a38bf6ef19c
     (IEEE Transactions/GRSL style LaTeX paper - Link sharing enabled)

  * Pre-packaged Archives:
    In addition to the online links, standalone self-contained archives are
    included directly in the root directory:
    - Presentation_Overleaf.zip (can be uploaded directly to Overleaf: New Project -> Upload Project)
    - IEEE_Paper_Overleaf.zip (can be uploaded directly to Overleaf: New Project -> Upload Project)


4. DATASET LINKS AND SPECIFICATIONS
------------------------------------------------------------------------------
This project uses three standard remote sensing benchmark datasets, hosted
directly in our GitHub repository under Full_Dataset/:

1. UC Merced Land Use Dataset (UCM)
   - Specs: 2,100 images, 21 classes (100 images/class), 256x256 resolution
   - Train ratios evaluated: 50%, 80%
   - GitHub Repository Dataset Link:
     https://github.com/Deepak-Anuragi/BTP/tree/main/Full_Dataset/UCM
   - Official Dataset Link:
     http://weegee.vision.ucmerced.edu/datasets/landuse.html
   - Public / Kaggle Download Link:
     https://www.kaggle.com/datasets/apollo2506/landuse-scene-classification

2. Aerial Image Dataset (AID)
   - Specs: 10,000 images, 30 classes (220 to 420 images/class), 600x600 resolution
   - Train ratios evaluated: 20%, 50%
   - GitHub Repository Dataset Link:
     https://github.com/Deepak-Anuragi/BTP/tree/main/Full_Dataset/AID
   - Official Dataset Link (CAPTAIN Group, Wuhan University):
     https://captain-whu.github.io/AID/
   - Public / Kaggle Download Link:
     https://www.kaggle.com/datasets/jiayuanchengala/aid-scene-classification

3. NWPU-RESISC45 Dataset (NWPU)
   - Specs: 31,500 images, 45 classes (700 images/class), 256x256 resolution
   - Train ratios evaluated: 10%, 20%
   - GitHub Repository Dataset Link:
     https://github.com/Deepak-Anuragi/BTP/tree/main/Full_Dataset/NWPU
   - Official Benchmark Reference:
     https://arxiv.org/abs/1703.00121 (G. Cheng et al., Proc. IEEE)
   - Public / Kaggle Download Link:
     https://www.kaggle.com/datasets/gpiosenka/aerial-scene-classification-resisc45
   - Public / Hugging Face Repository:
     https://huggingface.co/datasets/blanchon/NWPU-RESISC45

Expected Directory Layout:
  <PROJECT_ROOT>/Full_Dataset/UCM/<class>/*.tif
  <PROJECT_ROOT>/Full_Dataset/AID/<class>/*.jpg
  <PROJECT_ROOT>/Full_Dataset/NWPU/<class>/*.jpg


5. TECHNOLOGIES AND DEPENDENCIES
------------------------------------------------------------------------------
Python 3.10+; PyTorch 2.x with torchvision (ImageNet ResNet-50 weights are
 downloaded automatically); numpy, pandas, Pillow, scipy, matplotlib, pymupdf.

Installation:
  pip install torch torchvision numpy pandas pillow scipy matplotlib pymupdf

Hardware Requirements:
  - Training requires an NVIDIA CUDA GPU.
  - Reported experiments were run on an NVIDIA Tesla T4 on Google Colab (AMP fp16).
    Ampere or newer GPUs (L4, A100) automatically utilize bf16.
  - Wall-clock time: ~40 minutes (UCM 50%) to ~4.5 hours (NWPU 20%) per 200-epoch run.
    The 57 reported runs take ~123 GPU-hours in total.


6. RESULTS SUMMARY (OUTPUT IN .TXT FORMAT)
------------------------------------------------------------------------------
The numerical results and output logs are provided in human-readable .txt files
in the Results/ and analysis/results/ directories:

  - Results/Results.txt:
    Real-time execution log from the runner confirming that all 57 evaluation
    runs across Phase 3 and Phase 4 were executed and checked.
  - Results/Results_Summary.txt:
    Consolidated text-format summary of:
    1. Table I: Main Results (Final-epoch OA % comparison across all 6 settings)
    2. Table II: Ablation Study on NWPU-RESISC45 (10% ratio)
    3. Table III: Complete Statistical Significance Tests (Paired t-tests & Wilcoxon)
  - analysis/results/significance_test_output.txt:
    Detailed output of the exact two-sided Wilcoxon signed-rank test and paired
    t-tests with Holm step-down procedure.
  - analysis/results/latex_rows.txt:
    Formatted LaTeX table rows for direct paper/slides generation.


7. HOW TO RUN (Google Colab Execution)
------------------------------------------------------------------------------
1. Place the notebook and datasets on Google Drive under MyDrive/BTP7/
   (set as PROJECT_ROOT in cell 2; locally configured via env var BTP7_ROOT).
2. Select Runtime -> Change runtime type -> T4 GPU.
3. Execute Cells 1 to 3 (Environment setup, master configuration, data caching).
4. Run the Sanity-Check cell (verify that all checks report PASS).
5. Run the experimental phases in sequence:
     Phase 1   ResNet-50 optimizer check (UCM 50 %, 30 epochs, 3 recipes)
     Phase 1.5 Validation search for MMPC-Net settings -> selected_hparams.json
     Phase 2   Ablation study A/B/C/D on NWPU 10 % (seed 0, 200 epochs)
     Phase 3   D_mmpc_full on all 6 settings x seeds 0, 1, 2
     Phase 4a  Validation selection of CAPS components -> caps_selected.json
     Phase 4b  G_caps_full and D_cos on all 6 settings x seeds 0, 1, 2
     Phase 4c  Single-component test runs on NWPU 10 %
6. Execute the "Results tables" cell to aggregate results into MMPC_CAPS_v2/tables/.

Fast Smoke Test Mode:
  Set env variable MMPC_QUICK=1 (1 epoch / batch) or MMPC_SYNTHETIC=1 (synthetic data, CPU)
  before running to test the complete pipeline end-to-end in under 2 minutes.


8. REPRODUCING NUMBERS, FIGURES AND STATISTICS
------------------------------------------------------------------------------
All reported numbers, figures, and statistical tests can be recomputed directly
from the logged runs without retraining:

  python analysis/make_results.py --runs Results/Log_files --out analysis/results
  python analysis/significance_test.py

Outputs generated:
  - tables/table_main.csv (Table II: Main comparison vs Paper)
  - tables/table_ablation_nwpu10.csv (Table III: Ablation study)
  - tables/table_paired_stats.csv (Table IV: Paired differences & significance)
  - stats.json & significance_test_output.txt (Statistical test results)
  - figures/ (High-resolution PDF figures for the paper)
  - figures_slides/ (Figures formatted for the Beamer slides)

To compile the LaTeX documents:
  - IEEE Paper: Compile IEEE_Paper/main.tex using pdfLaTeX.
  - Presentation Slides: Compile Presentation/presentation.tex using pdfLaTeX.
  - Alternatively, upload IEEE_Paper_Overleaf.zip or Presentation_Overleaf.zip to Overleaf.


9. REPRODUCIBILITY NOTES
------------------------------------------------------------------------------
* Headline Metric: "Final OA" refers to the overall accuracy of the final (200th)
  epoch without test-set peak picking. "Best OA" evaluates the maximum across epochs.
* Seed Consistency: The split md5 hash is logged in every summary.json to ensure
  deterministic data partitions across paired runs.
* Full Datasets: The numbers reported in the paper and slides correspond to the
  57 full runs logged under Results/Log_files/ (full dataset sizes, Tesla T4 GPU).
* The 57 paired runs demonstrate that CAPS-Net outperforms the reproduced MMPC-Net
  across all 18 paired trials with statistical significance (Wilcoxon p = 7.6e-6).


==============================================================================
10. IMPORTANT LINKS & REPOSITORIES (ALL DELIVERABLES)
==============================================================================
Github repo link :
  https://github.com/Deepak-Anuragi/BTP
  (Complete project repository containing all source code, Colab notebook,
   experimental logs, results tables, and all project deliverables)

Dataset Links (GitHub Repository):
  - UCM Dataset:
    https://github.com/Deepak-Anuragi/BTP/tree/main/Full_Dataset/UCM
  - AID Dataset:
    https://github.com/Deepak-Anuragi/BTP/tree/main/Full_Dataset/AID
  - NWPU Dataset:
    https://github.com/Deepak-Anuragi/BTP/tree/main/Full_Dataset/NWPU

Overleaf presentation link :
  https://www.overleaf.com/project/6b075992d1e57a71e7da66c2/share#87545d1a9c0d7359fe4120e98fe414c8a43fd621c251f1ac
  (Presentation Slides Overleaf Project - Link sharing enabled)

overleaf paper link :
  https://www.overleaf.com/project/6b075a8822db3a3e7efc6a6e/share#1d082cdf6d503e0cc1ade30264f99b136cf29a38bf6ef19c
  (IEEE Research Paper Overleaf Project - Link sharing enabled)

Important Links Document:
  Important links.pdf
  (Single-page PDF summary file containing clickable hyperlinks to all
   project deliverables, Overleaf projects, and remote sensing datasets)
==============================================================================

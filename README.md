# Medical Intervention Text Classification

Automated screening of PubMed abstracts for systematic reviews on dementia and cognitive decline interventions. Classifies abstracts as relevant (include) or irrelevant (exclude) using logistic regression with ontology-based feature enrichment, with an extension to BiomedBERT on the Cohen et al. (2006) drug-class benchmark.

Developed as part of a Master's thesis in Linguistics, Computational Track at the University of Bergen (thesis 2023, degree conferred January 2024) and extended in 2026 with reproducibility infrastructure and a transformer-based comparison.

## What this project does

The project has two related strands.

The first is the original thesis pipeline (University of Bergen, Fall 2023). It takes 150 abstracts (89 included, 61 excluded) cited by a Cochrane systematic review of multi-domain interventions for preventing dementia and cognitive decline, tokenises them, optionally adds synonyms and parent concepts from the Neurologic Examination Ontology (NEO; 1,611 concepts, informed by UMLS and SNOMED CT terminology), and classifies them with logistic regression, trained with and without L2 regularisation. The enrichment was motivated by the hypothesis that ontology terms add context that a bag-of-words model misses in a small dataset.

The thesis compared eleven preprocessing configurations on a single split of 90 training, 30 development and 30 test abstracts. Test accuracy ranged from 0.77 to 0.93. The highest value, 0.93, came from configuration 1 (stopwords dropped, no n-grams, no enrichment), with precision, recall and F1 of 0.92 for the excluded class and 0.94 for the included class. The thesis found that parent concepts did not consistently help, and it noted that choosing a model on a 30-abstract test set risks overfitting that set.

A 2026 re-analysis of the same 150 abstracts with five-fold stratified cross-validation gives mean accuracies of 0.81 to 0.86 without L2 regularisation and 0.79 to 0.85 with it, with fold-to-fold standard deviations of roughly 0.03 to 0.09. Configuration 8 (trigrams, no stopword removal, no enrichment) has the joint-highest mean accuracy in that analysis, but the differences between configurations are comparable in size to the variation across folds, and enrichment does not improve accuracy consistently. The cross-validation therefore qualifies the single-split ranking.

The second strand extends the methodology to the Cohen et al. (2006) drug-class benchmark and adds a transformer-based classifier comparison. The Cohen benchmark provides 15 drug-class systematic review topics with PubMed identifiers, inclusion labels, and expert MeSH annotations from the NLM indexers. The extension uses three of those topics (Statins, Opioids, ADHD) to ask a specific question: when the input text is augmented with MeSH terms, does it matter whether those terms come from human expert annotation or from mechanical substring matching against the same vocabulary? Both classifier families are characterised as distributions across reruns and seeds rather than point estimates, and results are reported per topic, with pooled summaries for completeness. The manuscript is under review at the Northern European Journal of Language Technology (NEJLT), and a preprint is on arXiv ([2607.21685](https://arxiv.org/abs/2607.21685)).

## Project history

The original thesis code lives in the Jupyter notebooks at the repo root. These are the notebooks submitted with the thesis and they run the full experiment end-to-end.

In 2026 the notebook code was refactored into a Python package (`src/`) with tests, a CLI interface, and clearer separation between data loading, preprocessing, feature extraction, and evaluation. The refactor enabled the Cohen benchmark extension and the BiomedBERT comparison.

**Original thesis code (2023):**
- Main Classify Abstracts Code.ipynb — full classification pipeline
- Ontology Preferred Label Groupings.ipynb — NEO ontology processing
- `classify_abstracts_new.py` — standalone script version

**v2.0 refactor (2026):**
- `src/pipeline.py` — original thesis pipeline, refactored
- `src/cohen_pipeline.py` — Cohen benchmark BoW pipeline
- `src/cohen_bert_pipeline.py` — Cohen benchmark BiomedBERT pipeline
- `src/benchmark_loader.py` — NCBI Entrez fetcher with local caching
- `src/auto_mesh.py` — substring-match MeSH assignment
- `src/features.py` — feature extraction (sklearn CountVectorizer replacement for original Keras Tokenizer)
- `src/bert_models.py` — BiomedBERT classifier wrapping HuggingFace transformers
- `src/evaluation.py` — WSS@95% and other screening metrics
- `tests/` — pytest suite for preprocessing functions

## Cohen benchmark extension (2026)

The extension examines a related question in a different screening setting: how the source of MeSH annotations (NLM indexers or mechanical substring matching) affects classification performance, and whether the difference depends on the classifier (bag-of-words or BiomedBERT) and on the evaluation design. It does not retest the thesis's ontology enrichment.

The benchmark loader pulls article text and MeSH annotations from NCBI Entrez via Biopython, caches them locally, and matches them against the Cohen et al. (2006) inclusion labels. Three topics serve as the test set:

| Topic | Articles | Included | Inclusion rate |
|-------|----------|----------|----------------|
| Statins | 2,744 | 152 | 5.5% |
| Opioids | 1,772 | 43 | 2.4% |
| ADHD | 803 | 83 | 10.3% |

Counts are the articles for which an abstract could be retrieved; the benchmark lists 3,465 (Statins), 1,915 (Opioids) and 851 (ADHD) records. "Included" follows the benchmark's abstract-level label.

The bag-of-words pipeline runs Workflow 8 (trigrams, no stop-word removal, no ontology enrichment, 1,000 features; the configuration with the joint-highest mean accuracy in the 2026 cross-validation of the thesis data) on each topic with four text modes:

1. `abstract` — abstract text alone
2. `title_abstract` — title plus abstract
3. `title_abstract_mesh` — title plus abstract plus expert-assigned MeSH terms
4. `auto_mesh` — abstract plus mechanically-assigned MeSH terms via substring matching

The expert-vs-auto comparison is the central manipulation, and it is not perfectly isolated. The expert mode (3) includes the title and the mechanical mode (4) does not, and the two modes append different numbers of terms (about 19 expert terms per article against about 13 matched terms, of which about 3 are also expert-assigned). The mechanical vocabulary is built from all 6,216 cached records of the three topics (4,740 terms), including about 900 records that are not among the 5,319 classified articles, and matching is substring containment with a four-character minimum. To separate these effects, each augmentation is also compared with its own no-MeSH baseline: expert MeSH adds +0.084 over title plus abstract, mechanical MeSH adds -0.006 over the abstract alone, and the difference between the two increments is +0.090, against +0.096 for the direct comparison.

The BiomedBERT pipeline uses `microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract` with standard fine-tuning hyperparameters (learning rate 2e-5, batch size 16, 3 epochs, max length 512, fp16). Five-fold stratified cross-validation, balanced class weights and explicit `--seed` arguments are used, and the reported runs used `--batch-size 16 --fp16` (the command-line defaults are batch size 8 and fp16 off). Per-fold values are saved as JSON next to each text output, so downstream statistics can be recomputed without rerunning the GPU experiments; rerunning the pipeline reproduces run-level distributions, not the individual per-fold values.

**Results (canonical design: 5-fold stratified cross-validation at native topic size).** The statistic is expert-minus-mechanical WSS@95% per fold. On Statins the bag-of-words gap is +0.096 across seven reruns (run means +0.077 to +0.114, all seven positive; 32 of 35 fold-level differences positive; 95% bootstrap interval [+0.075, +0.116]). On Opioids and ADHD the mean gaps are +0.007 and +0.006, run-level signs are split, and fold-level gaps span both signs widely, so no gap is detectable at these sample sizes. A power analysis on a single canonical run per topic gives minimum detectable effects of 0.254 (Opioids) and 0.384 (ADHD), against a Statins effect of +0.125 in the same analysis, so that design could not have detected a Statins-sized effect at those two topics.

**Dependence on the evaluation design.** The Statins gap falls to +0.033 [-0.022, +0.092] when Statins is subsampled to ADHD's size (n = 803), and to +0.021 [+0.001, +0.041] under 10-fold cross-validation at full size.

**BiomedBERT** (five seeds, five folds each, canonical design) gives a Statins gap of +0.020 (95% bootstrap interval [-0.021, +0.062]), an Opioids gap of -0.048 ([-0.100, +0.003]) and an ADHD gap of +0.003 ([-0.038, +0.042]). All three intervals include zero. The Statins estimate is close to the bag-of-words estimate under 10-fold cross-validation (+0.020 against +0.021). These experiments do not separate a classifier effect from the effects of training volume or of 512-token truncation (15.1% of Statins inputs are truncated in the expert-MeSH mode). The intervals come from `outputs/bert_per_fold_bootstrap.json`; they treat folds as independent, which they are not, so they are descriptive, not tests. Some endpoints in the manuscript's Table 7 differ from these by up to 0.002.

## Reproducibility infrastructure (2026)

The BiomedBERT pipeline writes per-fold WSS@95%, AUC, and accuracy values to `.json` sibling files alongside the standard `.txt` outputs. This enables downstream statistical analysis (bootstrap intervals and paired permutation tests) without re-running the GPU pipeline. The `nb_t` and `nb_p` fields in `outputs/bert_per_fold_bootstrap.json` come from a Nadeau-Bengio computation that is known to be incorrect (see Known issues) and should not be used. The audit notebook (`notebooks/cohen_bert_audit.ipynb`) re-runs the three-topic single-seed analysis with explicit `--seed 42` and compares against pre-audit runs to document per-fold drift between implicit-RNG and explicit-seed conditions. The multi-seed notebook (`notebooks/cohen_bert_multiseed.ipynb`) extends the analysis to five seeds for the two central modes (`title_abstract_mesh` and `auto_mesh`) on each topic; the other two modes have a single seed-42 run, and the per-fold values for Opioids and ADHD seeds other than 42 are stored only in the multi-seed summary files.

The bag-of-words pipeline exhibits residual non-determinism between identical-command reruns on the current Windows TensorFlow build. Disabling oneDNN did not remove the variation; what remains is consistent with Keras Dense layer initialisation. In the auto-MeSH mode, the order of the appended terms (taken from an unsorted Python set) is a second possible source. The pipeline's existing `set_seeds()` function (which calls `np.random.seed()` and `tf.random.set_seed()`) does not fully control layer init. The methodological response is multi-run characterisation: seven reruns of the same configuration give a per-run mean and range for the central statistic, with the per-run variance reported alongside. Multi-run characterisation is complete for all three Cohen topics (Statins, Opioids, ADHD).

The analysis pipeline consists of:

- `paper_experiments/parse_bow_multirun.py` — parses BoW multi-run `.txt` outputs into per-topic summary JSONs.
- `bootstrap_paired_permutation.py` — computes per-topic and pooled bootstrap CIs and permutation p-values for the BiomedBERT multi-seed analysis from the per-fold JSONs. Produces the BERT statistics in the paper's Table 5.
- `scripts/make_fig1_gap_forest.py` — reads all three BoW multi-run summaries and all three BiomedBERT multi-seed summaries to render the canonical Figure 1 forest plot.
- `scripts/make_fig1_v2.py` — earlier figure generator that read only the BoW Statins summary and used hardcoded BERT values. Preserved as historical baseline; superseded by v3.
- `scripts/make_paper_artifacts.py` and `demo_statistical_analysis.py` — pre-audit historical baselines that assume filenames without the `_seed42` suffix. Preserved as research record. The CU 178 §6 patch making them audit-aware is documented but not executed; the canonical regeneration paths are the scripts above.

Per-claim-to-data mapping with regeneration commands is in [REPRODUCING.md](REPRODUCING.md).

## Repository layout

```
.
├── README.md                          # this file
├── REPRODUCING.md                     # paper claims mapped to data and commands
├── data/                              # benchmark data (raw files gitignored, see data/README.md)
├── src/                               # Python package
├── tests/                             # pytest suite
├── paper_experiments/                           # standalone analysis and figure scripts
├── notebooks/                         # Colab notebooks for BiomedBERT runs
├── outputs/                           # paper-cited data files
│   └── archive/                       # superseded outputs with provenance
└── paper/
    └── archive/                       # April analysis drafts, superseded
```

Active paper drafts live outside the repository as working state. They move into `paper/archive/` once superseded by the next version. Both archive directories contain a README documenting provenance of every file.

## Setup

```bash
git clone https://github.com/SamInMotion/Medical-intervention-text-classification.git
cd Medical-intervention-text-classification
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

Place the original thesis data files (abstracts.tsv, neo.json, med-stopwords.txt) in the `data/` directory. See `data/README.md` for details.

The Cohen benchmark loader fetches and caches abstracts on first run. An NCBI Entrez email address is required (passed via `--email` on the command line) to comply with the Entrez usage policy.

For reproducing specific paper claims, see [REPRODUCING.md](REPRODUCING.md).

## Usage

**Original thesis pipeline:**

```bash
# run the best-performing workflow on the dementia corpus
python -m src.pipeline

# run a specific workflow configuration (0-10)
python -m src.pipeline --workflow 6

# k-fold stratified cross-validation across all workflows with ROC AUC
python -m src.pipeline --kfold 5 --all-workflows
```

**Cohen benchmark BoW pipeline:**

```bash
# run all four text modes on the Statins topic
python -m src.cohen_pipeline \
  --topic Statins \
  --email your.email@example.com \
  --compare-text-modes \
  --output-file outputs/bow_statins.txt

# same for Opiods and ADHD (note the original Cohen TSV spelling of "Opiods")
python -m src.cohen_pipeline --topic Opiods --email your.email@example.com --compare-text-modes
python -m src.cohen_pipeline --topic ADHD --email your.email@example.com --compare-text-modes
```

**Cohen benchmark BiomedBERT pipeline (Colab T4 recommended):**

```bash
python -m src.cohen_bert_pipeline \
  --topic Statins \
  --email your.email@example.com \
  --text-mode title_abstract_mesh \
  --seed 42 \
  --output-file outputs/bert_statins_title_abstract_mesh_seed42.txt
```

The BiomedBERT pipeline writes per-fold raw values to a `.json` sibling next to the `.txt` output. The audit notebook (`notebooks/cohen_bert_audit.ipynb`) orchestrates the full three-topic by four-mode by single-seed audit run. The multi-seed notebook (`notebooks/cohen_bert_multiseed.ipynb`) extends to five seeds for the two central modes on each topic.

**Regenerate paper statistics and figure:**

```bash
# Table 5 BERT statistics from multi-seed JSONs
python bootstrap_paired_permutation.py

# Figure 1 forest plot from all six summary JSONs
python scripts/make_fig1_gap_forest.py
```

**Run tests:**

```bash
pytest
```

## Workflow configurations

Eleven preprocessing configurations testing the impact of each enrichment strategy on the dementia corpus.

| ID | Stopwords | Synonyms | Parents | N-grams | Features |
|----|-----------|----------|---------|---------|----------|
| 0 | No | No | No | No | 1000 |
| 1 | Yes | No | No | No | 1000 |
| 2 | Yes | Yes | No | No | 1000 |
| 3 | Yes | Yes | Yes | No | 1000 |
| 4 | Yes | No | No | 3 | 1000 |
| 5 | Yes | Yes | No | 3 | 1000 |
| 6 | Yes | Yes | Yes | 3 | 1000 |
| 7 | No | Yes | Yes | 3 | 1000 |
| 8 | No | No | No | 3 | 1000 |
| 9 | No | No | No | 3 | 2000 |
| 10 | Yes | Yes | Yes | 3 | 2000 |

The Cohen benchmark extension fixes Workflow 8 and varies the text mode and the classifier instead.

## What's next

- **Multi-seed BiomedBERT extended to all topic-mode combinations.** The current multi-seed analysis covers Statins across five seeds for the two H-Pub2-critical modes (`title_abstract_mesh` and `auto_mesh`). Multi-seed analysis is complete for all three topics (Statins, Opioids, ADHD) with five seeds each for the H-Pub2-critical modes. Extending to five seeds across all topic-mode combinations would tighten the null-finding CIs.

- **Audit-aware paper-artifact pipeline.** `scripts/make_paper_artifacts.py` and `demo_statistical_analysis.py` are preserved as pre-audit historical baselines and assume filenames without the `_seed42` suffix. The patch to read from `analysis_results_full_v2.json` and expose the multi-run BoW ribbon is documented but not executed; the canonical regeneration paths run through `bootstrap_paired_permutation.py` and `scripts/make_fig1_gap_forest.py` instead.

- **Extension to remaining Cohen topics.** Twelve more topics are available in the benchmark. Adding them would tighten the pooled CIs substantially and let the cross-classifier comparison rest on a wider topic base.

- **Alternative biomedical ontologies.** The thesis tested NEO. The Cohen extension tests MeSH. Whether the topic-stratified absorption finding holds with SNOMED-CT, UMLS, or domain-specific ontologies is an open question that requires either a new benchmark or a re-annotation of an existing one.

- **Alternative transformer architectures.** BiomedBERT-base is one model in a wider family. BioBERT, BiomedBERT-large, BioLinkBERT, and recent biomedical large language models would be natural comparators.

## Citation

If you use this work, please cite the manuscript:

> Okoe-Mensah, S. M. *Evaluation design conditions the expert-vs-auto MeSH gap: a controlled comparison of bag-of-words and BiomedBERT on the Cohen benchmark.* Submitted to the Northern European Journal of Language Technology (NEJLT). Preprint: [arXiv:2607.21685](https://arxiv.org/abs/2607.21685).

The code archived with the preprint (release `v1.0-arxiv`) is on Zenodo: [10.5281/zenodo.21626925](https://doi.org/10.5281/zenodo.21626925). This repository has changed since that release.

The original thesis:

> Okoe-Mensah, S. M. (2023). *Text Classification for the Automation of Article Selection on the Effectiveness of Medical Interventions.* Master's thesis, University of Bergen.

## Acknowledgements

The original thesis work was supervised by Prof. Koenraad De Smedt (University of Bergen). Christer Johansson (University of Bergen) served on the thesis evaluation committee. The thesis also credits Prof. De Smedt with helping to write some of the Python code for data acquisition and analysis. The abstracts were retrieved from PubMed and PubMed Central using the identifiers cited in a Cochrane systematic review of multi-domain interventions for preventing dementia and cognitive decline (Hafdi, Hoevenaar-Blom and Richard, 2021, doi:10.1002/14651858.CD013572.pub2); the Neurologic Examination Ontology (NEO) was obtained from NCBO BioPortal. The thesis acknowledges the people who helped with problem formulation, data selection and NEO guidance.

## License

The code is released under the MIT License; see [LICENSE](LICENSE). The Cohen benchmark labels, the cached PubMed records and the NEO ontology are third-party data and remain subject to their sources' terms of use.

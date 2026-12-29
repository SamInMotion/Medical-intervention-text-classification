# Medical Intervention Text Classification

[![tests](https://github.com/SamInMotion/Medical-intervention-text-classification/actions/workflows/tests.yml/badge.svg)](https://github.com/SamInMotion/Medical-intervention-text-classification/actions/workflows/tests.yml)

Automated screening of PubMed abstracts for systematic reviews on dementia and cognitive decline interventions. Classifies abstracts as relevant (include) or irrelevant (exclude) using logistic regression with ontology-based feature enrichment, with an extension to BiomedBERT on the Cohen et al. (2006) drug-class benchmark.

Developed as part of a Master's thesis in Linguistics, Computational Track at the University of Bergen (thesis 2023, degree conferred January 2024) and extended in 2026 with reproducibility infrastructure and a transformer-based comparison.

## What this project does

The project has two related strands.

The first is the original thesis pipeline (University of Bergen, Fall 2023). It takes 150 abstracts (89 included, 61 excluded) cited by a Cochrane systematic review of multi-domain interventions for preventing dementia and cognitive decline, tokenises them, optionally adds synonyms and parent concepts from the Neurologic Examination Ontology (NEO; 1,611 concepts, informed by UMLS and SNOMED CT terminology), and classifies them with logistic regression, trained with and without L2 regularisation. The enrichment was motivated by the hypothesis that ontology terms add context that a bag-of-words model misses in a small dataset.

The thesis compared eleven preprocessing configurations on a single split of 90 training, 30 development and 30 test abstracts. Test accuracy ranged from 0.77 to 0.93. The highest value, 0.93, came from configuration 1 (stopwords dropped, no n-grams, no enrichment), with precision, recall and F1 of 0.92 for the excluded class and 0.94 for the included class. The thesis found that parent concepts did not consistently help, and it noted that choosing a model on a 30-abstract test set risks overfitting that set.

A 2026 re-analysis of the same 150 abstracts with five-fold stratified cross-validation gives mean accuracies of 0.81 to 0.86 without L2 regularisation and 0.79 to 0.85 with it, with fold-to-fold standard deviations of roughly 0.03 to 0.09. Configuration 8 (trigrams, no stopword removal, no enrichment) has the joint-highest mean accuracy in that analysis, but the differences between configurations are comparable in size to the variation across folds, and enrichment does not improve accuracy consistently. The cross-validation therefore qualifies the single-split ranking.

The second strand extends the methodology to the Cohen et al. (2006) drug-class benchmark and adds a transformer-based classifier comparison. The Cohen benchmark provides 15 drug-class systematic review topics with PubMed identifiers, inclusion labels, and expert MeSH annotations from the NLM indexers. The extension uses three of those topics (Statins, Opioids, ADHD) to ask a specific question: when the input text is augmented with MeSH terms, does it matter whether those terms come from human expert annotation or from mechanical substring matching against the same vocabulary? Both classifier families are characterised as distributions across reruns and seeds rather than point estimates, and results are reported per topic, with pooled summaries for completeness. The manuscript is under review at the Northern European Journal of Language Technology (NEJLT), and a preprint is on arXiv ([2607.21685](https://arxiv.org/abs/2607.21685)).

## System overview

The repository is one evaluation pipeline with two front ends: the original thesis workflows (dementia abstracts, NEO enrichment) and the 2026 Cohen benchmark study. Both share the preprocessing, feature-extraction and evaluation code.

```mermaid
flowchart LR
  A["Cohen TSV: PMIDs and labels"] --> C["benchmark_loader: Entrez fetch and local cache"]
  B["PubMed records and expert MeSH via NCBI Entrez"] --> C
  C --> D["Four text modes: abstract, title + abstract, + expert MeSH, + mechanical MeSH"]
  M["auto_mesh: vocabulary and substring matching"] --> D
  D --> E1["Bag-of-words: trigram tokens, 1,000 binary features, logistic regression"]
  D --> E2["BiomedBERT: fine-tuned classifier, 5 folds x 5 seeds"]
  E1 --> F["Stratified k-fold evaluation: WSS@95%, AUC, accuracy per fold"]
  E2 --> F
  F --> G["Per-fold .txt and .json outputs"]
  G --> H["Statistics: bootstrap intervals, permutation tests, power analysis"]
  H --> I["Figures and tables"]
  I --> J["PROVENANCE.md and REPRODUCING.md"]
```

| Stage | What happens | Code | Output |
|---|---|---|---|
| Data | Cohen benchmark labels; PubMed records and expert MeSH fetched once through NCBI Entrez and cached | `src/benchmark_loader.py` | `data/cohen/pubmed_cache/` |
| Text modes | Four inputs per article: abstract, title plus abstract, plus expert MeSH, abstract plus mechanical MeSH | `src/cohen_pipeline.py`, `src/auto_mesh.py` | model input text |
| Features and models | Bag-of-words with 11 workflow configurations; fine-tuned BiomedBERT | `src/preprocessing.py`, `src/features.py`, `src/config.py`, `src/bert_models.py` | trained classifiers |
| Evaluation | Stratified k-fold cross-validation with WSS@95%, AUC and accuracy per fold | `src/evaluation.py`, `src/cohen_pipeline.py`, `src/cohen_bert_pipeline.py` | `outputs/*.txt` and per-fold `.json` |
| Repeats | Seven bag-of-words reruns, five BiomedBERT seeds, subsampling and 10-fold robustness runs | `scripts/run_bow_multirun.sh`, `notebooks/`, `paper_experiments/` | multi-run and multi-seed summaries |
| Statistics | Bootstrap intervals, permutation tests, power analysis | `parse_bow_multirun.py`, `scripts/bootstrap_bert_per_fold.py`, `paper_experiments/power_analysis.py` | `outputs/*.json` |
| Figures and ledgers | Forest plot, design-sensitivity figure, claim-to-source map | `scripts/make_fig1_gap_forest.py`, `scripts/fig_design_sensitivity.py` | `outputs/fig*`, `PROVENANCE.md` |

The thesis strand (`src/pipeline.py`) feeds the thesis abstracts through the same preprocessing and models with NEO enrichment; its data files are not in the repository.

## Project history

The original thesis code was written as Jupyter notebooks (Google Colab) and submitted with the thesis. They were at the repository root in the early `v2.0-infastructure` branch and are no longer there; `classify_abstracts_new.py` is a standalone script version of the thesis pipeline.

In 2026 the code was refactored into a Python package (`src/`) with tests, a command-line interface and a clearer separation between data loading, preprocessing, feature extraction and evaluation. The refactor enabled the Cohen benchmark extension and the BiomedBERT comparison.

**v2.0 refactor (2026):**

- `src/pipeline.py` — original thesis pipeline, refactored (needs the thesis data files, which are not in the repository)
- `src/cohen_pipeline.py` — Cohen benchmark BoW pipeline
- `src/cohen_bert_pipeline.py` — Cohen benchmark BiomedBERT pipeline
- `src/benchmark_loader.py` — NCBI Entrez fetcher with local caching
- `src/auto_mesh.py` — substring-match MeSH assignment
- `src/features.py` — feature extraction: Keras `Tokenizer` producing binary bag-of-words vectors (`num_words` = 1000 keeps the 999 most frequent tokens)
- `src/bert_models.py` — BiomedBERT classifier wrapping HuggingFace transformers
- `src/evaluation.py` — WSS@95% and other screening metrics
- `tests/` — pytest suite (preprocessing, benchmark loading and WSS@95%, automatic MeSH lookup, text-mode construction)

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

The BiomedBERT pipeline writes per-fold WSS@95%, AUC, and accuracy values to `.json` sibling files alongside the standard `.txt` outputs. This enables downstream statistical analysis (bootstrap intervals and paired permutation tests) without re-running the GPU pipeline. The audit notebook (`notebooks/cohen_bert_audit.ipynb`) re-runs the three-topic single-seed analysis with explicit `--seed 42` and compares against pre-audit runs to document per-fold drift between implicit-RNG and explicit-seed conditions. The multi-seed notebook (`notebooks/cohen_bert_multiseed.ipynb`) extends the analysis to five seeds for the two central modes (`title_abstract_mesh` and `auto_mesh`) on each topic; the other two modes have a single seed-42 run, and the per-fold values for Opioids and ADHD seeds other than 42 are stored only in the multi-seed summary files.

The bag-of-words pipeline exhibits residual non-determinism between identical-command reruns on the current Windows TensorFlow build. Disabling oneDNN did not remove the variation; what remains is consistent with Keras Dense layer initialisation. In the auto-MeSH mode, the order of the appended terms (taken from an unsorted Python set) is a second possible source. The pipeline's existing `set_seeds()` function (which calls `np.random.seed()` and `tf.random.set_seed()`) does not fully control layer init. The methodological response is multi-run characterisation: seven reruns of the same configuration give a per-run mean and range for the central statistic, with the per-run variance reported alongside. Multi-run characterisation is complete for all three Cohen topics (Statins, Opioids, ADHD).

The analysis pipeline consists of:

- `parse_bow_multirun.py` — parses BoW multi-run `.txt` outputs into per-topic summary JSONs (`outputs/bow_<topic>_multirun_summary.json`).
- `scripts/bootstrap_bert_per_fold.py` — bootstrap intervals and permutation p-values for the BiomedBERT multi-seed per-fold values (`outputs/bert_per_fold_bootstrap.json`).
- `paper_experiments/mesh_assignment_analysis.py` — expert versus mechanical assignment analysis.
- `paper_experiments/parse_bow_experiments.py` and `paper_experiments/power_analysis.py` — the subsampling and 10-fold results, and the power analysis.
- `paper_experiments/audit_token_lengths.py` — BiomedBERT token-length and truncation audit (downloads the BiomedBERT tokenizer on first use).
- `scripts/fig_design_sensitivity.py` — design-sensitivity figure (Figure 1 in the manuscript; values hardcoded from the summaries above).
- `scripts/make_fig1_gap_forest.py` — cross-topic forest plot (Figure 2 in the manuscript).
- Historical, not runnable on the current outputs because they expect filenames without the `_seed` suffix: `bootstrap_paired_permutation.py`, `demo_statistical_analysis.py`, `scripts/make_paper_artifacts.py`. Superseded generators are in `archive/`.

Per-claim-to-data mapping with regeneration commands is in [REPRODUCING.md](REPRODUCING.md).

## Repository layout

.

|-- README.md # this file

|-- REPRODUCING.md # paper claims mapped to data and commands

|-- PROVENANCE.md # claim-to-source ledger

|-- MANIFEST.md # why each tracked file is in the repository

|-- data/ # Cohen TSV and the tracked PubMed cache (see Setup)

|-- src/ # Python package

|-- tests/ # pytest suite

|-- scripts/ # analysis and figure scripts (see scripts/README.md)

|-- paper_experiments/ # robustness analyses, power analysis, token audit

|-- notebooks/ # Colab notebooks for the BiomedBERT runs

|-- outputs/ # paper-cited data files

| `-- archive/ # superseded outputs with provenance

|-- archive/ # superseded scripts and figures

|-- docs/ # working documents; superseded ones carry a banner

`-- parse_bow_multirun.py, bootstrap_paired_permutation.py, demo_statistical_analysis.py,
bow_stats_results.json, classify_abstracts_new.py # root-level scripts and data


Paper drafts are kept outside the repository. `outputs/archive/` has a README that documents its files; `archive/` does not.

## Setup

```bash
git clone https://github.com/SamInMotion/Medical-intervention-text-classification.git
cd Medical-intervention-text-classification
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

`requirements.txt` covers the bag-of-words pipeline and the shared utilities. `constraints.txt` records the exact versions used for the verified runs (the 55 tests and the quick start); install with `pip install -r requirements.txt -c constraints.txt` to reproduce that environment. The BiomedBERT pipeline also needs PyTorch and Hugging Face `transformers`; `requirements-bert.txt` lists them as minimum versions (the reported runs used Colab T4 GPUs).

The thesis workflows need the original thesis data files (`abstracts.tsv`, `neo.json`, `med-stopwords.txt`) in `data/`. They are not in this repository, so `python -m src.pipeline` cannot be run from a fresh clone. See `data/README.md`.

The Cohen pipelines read cached PubMed records from `data/cohen/cache/`, which is gitignored. The repository tracks the same 6,216 records in `data/cohen/pubmed_cache/`; copy them once to run offline on the records behind the reported results:

```bash
cp -r data/cohen/pubmed_cache data/cohen/cache
```

Without the copy the loader fetches current records from NCBI, which can differ from the cached ones because MeSH indexing changes over time. An NCBI Entrez email address (`--email`) is required in either case by the Entrez usage policy.

### Quick start

With the cache copied as above, the smallest topic runs end to end on a laptop CPU in about a minute:

```bash
python -m src.cohen_pipeline --topic ADHD --text-mode abstract --kfold 5 --email you@example.com
```

It prints per-fold accuracy, AUC and WSS@95% for the baseline and the L2-regularised model, then their means. One run on a Windows laptop (TensorFlow 2.21, CPU) took 56 seconds and gave a baseline WSS@95% of 0.445 (SD 0.235 across folds). Values change slightly between runs because of the non-determinism described below.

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
  --batch-size 16 --fp16 \
  --seed 42 \
  --output-file outputs/bert_statins_title_abstract_mesh_seed42.txt
```

The BiomedBERT pipeline writes per-fold raw values to a `.json` sibling next to the `.txt` output. The audit notebook (`notebooks/cohen_bert_audit.ipynb`) orchestrates the full three-topic by four-mode by single-seed audit run. The multi-seed notebook (`notebooks/cohen_bert_multiseed.ipynb`) extends to five seeds for the two central modes on each topic.

**Regenerate paper statistics and figures** (run from the repository root; each script overwrites its output files):

```bash
# BoW multi-run summaries from outputs/bow_<topic>_run<N>.txt
python parse_bow_multirun.py --all --runs-dir outputs --output-dir outputs

# BiomedBERT bootstrap intervals and permutation p-values from the multi-seed summaries
python scripts/bootstrap_bert_per_fold.py

# subsampling and 10-fold results, then the power analysis
python paper_experiments/parse_bow_experiments.py
python paper_experiments/power_analysis.py

# design-sensitivity figure
python scripts/fig_design_sensitivity.py

# cross-topic forest plot (Figure 2 in the manuscript)
python scripts/make_fig1_gap_forest.py

# expert-vs-mechanical assignment analysis (needs the cache copy above)
python -m paper_experiments.mesh_assignment_analysis --topic Statins --email you@example.com
```

These commands reproduce the committed outputs from the archived per-fold files, apart from line endings and PDF creation dates.

**Run tests:**

```bash
pytest
```

`tests/test_cohen_pipeline.py` imports TensorFlow; the other three test files run without it.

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

Possible extensions, none of them committed:

- **Matched designs.** Run BiomedBERT under 10-fold cross-validation, run learning curves at several training fractions, and add a title plus abstract plus mechanical-MeSH condition so that the expert and mechanical inputs differ only in how the terms were assigned.
- **More BiomedBERT coverage.** The multi-seed analysis covers all three topics with five seeds for the two central modes (`title_abstract_mesh` and `auto_mesh`); the `abstract` and `title_abstract` modes have a single seed-42 run.
- **More Cohen topics.** Twelve further topics are available in the benchmark. Whether they would narrow the pooled intervals depends on each topic's size and inclusion rate.
- **Other terminologies.** The thesis used NEO and this extension uses MeSH. Testing SNOMED CT, UMLS or other terminologies would need a benchmark with suitable annotations.
- **Other transformer architectures.** BiomedBERT-base is one model in a wider family; BioBERT, BioLinkBERT, larger biomedical models and recent biomedical large language models are natural comparators.

## Known limitations

- BoW per-fold results are not exactly reproducible between reruns (see above), so the archived outputs, not a rerun, are the reference for the reported numbers.
- The Nadeau-Bengio blocks stored in `bow_stats_results.json` (correction factor 1.0) and in `outputs/analysis_results_full_v2.json` (not checked), and the function in `notebooks/cohen_bert_audit.ipynb` (which uses the train/test ratio divided by n instead of n_test/n_train), do not apply the correction correctly. The manuscript does not use them. `scripts/bootstrap_bert_per_fold.py` holds a corrected implementation.

## Citation

If you use this work, please cite the manuscript:

> Okoe-Mensah, S. M. *Evaluation design conditions the expert-vs-auto MeSH gap: a controlled comparison of bag-of-words and BiomedBERT on the Cohen benchmark.* Submitted to the Northern European Journal of Language Technology (NEJLT). Preprint: [arXiv:2607.21685](https://arxiv.org/abs/2607.21685).

The code archived with the preprint (release `v1.0-arxiv`) is on Zenodo: [10.5281/zenodo.21626926](https://doi.org/10.5281/zenodo.21626926). All versions of the archive, including later ones, are listed under [10.5281/zenodo.21626925](https://doi.org/10.5281/zenodo.21626925).

The original thesis:

> Okoe-Mensah, S. M. (2023). *Text Classification for the Automation of Article Selection on the Effectiveness of Medical Interventions.* Master's thesis, University of Bergen.

## Acknowledgements

The original thesis work was supervised by Prof. Koenraad De Smedt (University of Bergen). Christer Johansson (University of Bergen) served on the thesis evaluation committee. The thesis also credits Prof. De Smedt with helping to write some of the Python code for data acquisition and analysis. The abstracts were retrieved from PubMed and PubMed Central using the identifiers cited in a Cochrane systematic review of multi-domain interventions for preventing dementia and cognitive decline (Hafdi, Hoevenaar-Blom and Richard, 2021, doi:10.1002/14651858.CD013572.pub2); the Neurologic Examination Ontology (NEO) was obtained from NCBO BioPortal. The thesis acknowledges the people who helped with problem formulation, data selection and NEO guidance.

## License

The code is released under the MIT License; see [LICENSE](LICENSE). The Cohen benchmark labels, the cached PubMed records and the NEO ontology are third-party data and remain subject to their sources' terms of use.

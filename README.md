# Check the Symbols First: Affect Rules and Label Validity in Meme Benchmarks

Code, rules and results of the paper

> Shivangam Soni, Ashima Sood, Sahil Sharma and Kushal Kanwar. *Check the Symbols First: Affect Rules and Label
> Validity in Meme Benchmarks.* Special Session on Emotions and Affective Agents (EAA 2027), ICAART 2027.

The paper asks whether rules over affect that recognisers read from a meme's picture and caption help a meme
classifier. Before rules are added, it checks whether the labels follow that affect.

**Content warning.** The datasets contain offensive and hateful memes. This repository has no meme image and no
caption.

## Quick check (no dataset, no GPU)

Python 3.12.

```
pip install numpy==2.4.4 pandas==3.0.2
python check_release.py
```

The script works in a temporary copy. It builds the rows of Tables 1, 2, 4, 5, 6 and 7 again from the files in
`results/`, compares them with the rows in the paper, and scores the pair check again. Nothing in this folder changes.

## Where to find each result

| Paper | Rows or numbers | Built by | From |
|---|---|---|---|
| Table 1 | `paper/tables/main_rows_compact.tex`; per-label scores in `main_rows.tex` | `paper/tables/make_tables.py` | `results/test_results.json`, `results/chance_baseline.json` |
| Table 2 (H1-H6) | `hyp_rows_compact.tex`; full version in `hyp_rows.tex` | `paper/tables/make_tables.py` | `results/test_results.json` |
| 5.2, same-seed differences | | `scripts/seed_paired.py` | `results/seed_paired.json` |
| Table 3 | `rules_rows_compact.tex`; confidences and p-values in `rules_rows.tex` | `scripts/11_tables_figures.py`, `scripts/paper_rules_compact.py` | `rules/rules_F2r.json`, `rules/rules_F3.json`, `rules/plausibility.json` |
| 5.1, rule candidates | | `scripts/04_mine_rules.py` | `rules/inventory.csv` |
| Table 4 (re-annotation) | `p1_rows.tex` | `scripts/p1_table6.py` | `results/p1/` |
| Table 5 (shared memes) | `shared_rows.tex` | `paper/tables/make_ext_tables.py` | `results/extension/shared_final.json` |
| Table 6 (audit, with Memotion 2) | `audit_rows.tex`; Memotion 2 rows in `results/extension/audit.csv` | `paper/tables/make_ext_tables.py` | `results/extension/audit.csv` |
| Table 7 (readability cost) | `cost_rows.tex` | `paper/tables/make_ext_tables.py` | `results/test_results.json`, `results/chance_baseline.json`, `results/extension/train_*.json`, `trace_share.json` |
| 6.1, label predictability | | `scripts/p4_label_predictability.py` | `results/p4_label_predictability.json` |
| 6.3, recogniser and VLM AUCs on further splits (supporting) | | `scripts/p2_recogniser_table.py`, `scripts/p3_decision_rule2.py` | `results/p2_recogniser_table.json`, `results/p3_decision_rule2.json` |
| 6.3, pair check | | `scripts/pair_check_score.py` | `annotation/pair_check/`, `results/extension/pair_check_human/` |
| 6.3, stricter sarcasm mapping | | `scripts/p1_sarcasm_strict.py` | `results/p1/p1_sarcasm_strict.json` |
| 6.3, annotators on MET-Meme | | `scripts/a6_analysis.py`, `scripts/a6_paired.py` | `results/extension/a6.json`, `a6_paired.json` |

The CLIP prompts are in `config/prompts.yaml`, the VLM prompts in `config/vlm_prompts.yaml`, the mismatch rules in
`config/rules_F3.json` and the chosen hyperparameters in `config/selected.json`. The annotation guideline is in
`annotation/GUIDELINE.md`.

## What is not included

- **Dataset images, captions and labels.** Get each dataset from its source, under its own terms.
- **The ids of the Memotion 1 test memes.** Their file names contain captions, so the files here have a hash of each
  id. If you have Memotion 1, run `scripts/01_prepare_data.py` and then `python restore_ids.py`. Do not publish the
  changed files.
- **The annotators' individual labels, notes and times.** Their consent does not cover publication. The combined
  results are in `results/p1/` and `results/extension/a6*.json`. Scripts that read the individual labels are included
  so that the method can be checked, but they cannot run here: `p1_analysis.py`, `p1_label_kappa.py`,
  `p1_sarcasm_strict.py`, `a6_analysis.py` and `a6_paired.py`.
- **Embeddings, predicate scores, model predictions, training-run records and the example decision traces.** They are
  large or contain dataset text or labels.
- **The annotation tools.**
- The guideline in `annotation/GUIDELINE.md` has no examples, because they quoted dataset captions.

In the released copies, only these things were changed:

- the dataset folder in `src/common.py` and in two scripts, and a folder name in a comment of `scripts/p1_analysis.py`
- the examples in the guideline
- caption and image-path columns in the pair lists and in `annotation/p1_items.csv`
- the ids of the Memotion 1 test memes
- the names of two keys in `results/test_results.json` and of one key in `results/p3_decision_rule2.json`, with the
  code that reads them; short notes in some result files and comments in the config files
- line endings.

## Run the full pipeline

1. Install the packages: `pip install -r requirements.txt`. For a GPU, install the matching PyTorch build first. The
   paper used PyTorch 2.6.0 with CUDA 12.4 and a GPU with 8 GB of memory.
2. Put the datasets in `datasets/`, or set the environment variable `MEME_DATA` to their folder:

```
datasets/
  Memotion1.0/      memotion_dataset_7k/  test/
  Memotion2.0/
  MET-Meme/         Eimages/
  HatefulMemes/     train.jsonl  dev.jsonl  (and the images that they name)
  MMSD2.0/          text_json_final/  (and the images)
```

   The loaders are in `scripts/01_prepare_data.py`, `scripts/ext01_metmeme.py` and `src/extdata.py`. If your copy has
   other folder or file names, change them there.

3. Use a separate copy of this folder, because the scripts write to `config/`, `rules/` and `results/`. Then run:

```
python scripts/01_prepare_data.py
python scripts/02_extract_embeddings.py
python scripts/03_extract_predicates.py
python scripts/04_mine_rules.py
python scripts/05_run_experiments.py --stage select     # then: base, sweep, ablate, lowdata
python scripts/09_rule_only.py
python scripts/10_evaluate.py                           # reads the test split; run it once, after every choice
```

4. Further analyses:

| Scripts | Content |
|---|---|
| `chance_baseline.py`, `p4_label_predictability.py` | random baseline, label predictability |
| `p3_vlm_scores.py`, `ext04_vlm.py` | VLM scores (the released scores are in `results/vlm/`) |
| `ext01_metmeme.py`, `ext02_extract.py`, `ext03_audit.py`, `ext06_train.py`, `ext09_trace_share.py` | further datasets |
| `shared_images.py` | the 2,657 shared memes (pair ids in `results/extension/shared_pairs_ids.csv`) |
| `pair_check_build.py`, `pair_check_score.py` | blind pair check by one author |
| `test_penalty.py` | unit tests of the rule penalty |

The start of each script says what it reads and writes. The last digits of new training runs can differ, because the
hardware and library versions differ.

## Names used in the code

- `E1` text only
- `E2` image only
- `E3` fusion
- `E4` label-dependency layer
- `E5` predicates as input
- `E6` label-label rules
- `E7` grounded rules with strict filters
- `E7r` grounded rules with relaxed filters
- `E8r` = E5 with relaxed rules
- `E9r` = E4 with relaxed rules
- `R1` and `R1r` rule-only model with strict and relaxed filters
- `F1` label-label rules
- `F2` strict grounded rules
- `F2r` relaxed grounded rules
- `F3` mismatch rules
- `P1` is the first re-annotation
- `A6` is the MET-Meme re-annotation.

## Citation

```bibtex
@inproceedings{soni2027check,
  author    = {Soni, Shivangam and Sood, Ashima and Sharma, Sahil and Kanwar, Kushal},
  title     = {Check the Symbols First: Affect Rules and Label Validity in Meme Benchmarks},
  booktitle = {Proceedings of the 19th International Conference on Agents and Artificial Intelligence (ICAART 2027)},
  note      = {Special Session on Emotions and Affective Agents (EAA 2027). To appear},
  year      = {2027}
}
```

## Licence

The code is under the MIT licence (see `LICENSE`). The rules and result files come from the datasets, so the terms of
the datasets also apply to them. Each dataset and model keeps its own licence.

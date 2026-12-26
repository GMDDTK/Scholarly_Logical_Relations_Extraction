# Scholarly Logical Relations Extraction

Code and supplementary data for *Tracing Knowledge Development through Logical Relations among Highly Cited Papers: A Full-Text Analysis*.

The study compares all within-topic pairs in three collections of Chinese-language journal articles on information literacy, health information, and digital humanities. The workflow uses full-text evidence to select one principal scholarly logical relation for each qualifying pair. A separate citation-matching workflow identifies recorded direct citations between the sampled publication versions.

## Data

| Resource | Contents |
| --- | --- |
| [Online Resource 1 · Publication dataset](data/ESM_1_Publication_Dataset.xlsx) | 150 topic-specific entries covering 146 distinct publications, with original bibliographic records, topic identifiers, and links to source articles. |
| [Online Resource 2 · Citation and logical relations](data/ESM_2_Citation_and_Logical_Relations.xlsx) | All 3,675 evaluated pairs, 132 directed citation edges, 379 positive logical decisions, and the associated evidence and provenance. |
| [Online Resource 3 · Review workflow](data/ESM_3_Review_workflow.xlsx) | Final decisions for all 3,675 pairs, matched intermediate records for 3,611 pairs and the label transitions for 227 revisions. |
| [Online Resource 4 · Interpretive agreement](data/ESM_4_Interpretive_agreement.xlsx) | Stratified sample of 220 pairs, two authors’ first-round ChatGPT-assisted judgments, evidence locators, rationales, cross-tabulations and agreement statistics. |

[Figure 2: worked example](data/Figure_2_notes.txt) follows IL-P001 and IL-P006 through profile review and the change from adoption to extension.

Join the files by topic-specific paper ID, for example `IL-P027`. The `PUB-` identifiers in the first workbook map shared publications across topics. Each workbook includes a Readme sheet.

## Reproduce the analyses

From the repository root, install `openpyxl` and `networkx`, or use the Conda environment below. Run:

```sh
python -X utf8 analysis/reproduce_summary.py
python -X utf8 analysis/reproduce_review.py
python -X utf8 analysis/reproduce_agreement.py
```

The first script rebuilds the citation and logical networks from the two workbooks and reports relation composition, citation overlap, connected components, and shortest citation paths. It checks that the reconstructed counts agree with the final pair records and workbook summary. The second checks the review stages and final labels against Resource 2. The third verifies the sampling strata and reproduces the agreement estimates, including Cohen’s kappa. All three run locally without model calls.

The 220 pairs were sampled from the 3,657 automatically accepted decisions. The authors worked separately with ChatGPT, each confirming or revising the label for every pair without seeing the workflow labels or the other author's decisions. Agreement estimates describe this stratified sample.

**Correction to Resource 4.** The first-round coding records, evidence and agreement tables replace the previous version. Before discussing differences, the authors agreed on the presence or absence of a relation in 150 of 220 pairs and on the exact label in 123 of 220. Among the 119 pairs both linked, they agreed on the type in 92. The discussion did not change these counts or the 379 relations used in the networks.

The network in Figure 4 includes the outcomes of 18 human referrals. The three added labels and directions were recovered from the archived network graph; the 15 referrals without a link have no separate final rationale in the archive. The author assessment in Figure 3 did not adjudicate these referrals.

The paper uses the final decisions recorded in the workbooks. The archived automated workflow accepted 376 relations. Human review added three. The final citation network excludes two matches to the English version of a report represented in the sample by its Chinese journal translation. The workbooks record these decisions and the underlying evidence. Citation paths and overlap use undirected within-topic projections. Directed logical edges run from the paper performing the scholarly action to the paper documenting the knowledge object. Complementarity is symmetric.

## Reading the network summaries

In the output from `analysis/reproduce_summary.py`:

- `topics.<topic>.paper_roles` separates degree from the role played by each paper. For example, 15 extensions point to DH-P044, while that paper makes one extension itself. A symmetric link counts once at each endpoint.
- `total.paths_by_type` reproduces Table 6. The 379 logical links comprise 77 pairs with a recorded direct citation, 94 connected only by an indirect path and 208 with no citation path in their collection. The direct coverage denominator is the total for that relation type.
- `total.all_pair_paths` gives the comparison group for Section 4.3.3. Among 3,543 pairs without a direct citation, 2,385 cross citation components (67.3%). Among the 302 logical links without a direct citation, 208 cross components (68.9%). These are descriptive comparisons within the sampled networks.

The counts retain topic membership. The 150 entries represent 146 publications; six pairs occur in two collections. A recorded link describes a comparison supported by the two texts, not proof of historical influence. A missing path refers only to the sampled publication versions and reference exports.

## Inspect or rerun the extraction workflow

- [Logical relation workflow](methods/generation/proposed/ma_lrnc__deepseek_official__deepseek_v4_flash) contains document profiling, pairwise inference, evidence review, targeted revision, validation, and network construction. Its [relation rules](methods/generation/proposed/ma_lrnc__deepseek_official__deepseek_v4_flash/prompts/shared/relation_rules.md) define the six categories.
- [Citation matching workflow](methods/generation/baselines/citation_network__deepseek_official__deepseek_v4_flash) matches references to the sampled publications and independently reviews the matches.
- [Tests](tests/generation) cover prompt assembly, output validation, orchestration, and network construction using offline fixtures.

Create the environment and run the offline tests:

```sh
conda env create -f environment.yml
conda run -n LogicalRelationshipNetworks python -X utf8 -m pytest -p no:cacheprovider
```

Full extraction requires the source PDFs, the source CNKI topic export, a reference workbook per article for citation matching, and a DeepSeek API account. Use Online Resource 1 to locate the publications. Copy `.env.example` to `.env` and enter your own API key. Use the repository root as the working directory and put your local inputs in the following paths:

- `data/题录/<topic>50高被引.xlsx`
- `data/论文/<topic>/` for source PDFs
- `data/参考文献/<topic>/` for the reference workbooks

The source topic names are `信息素养`, `健康信息`, and `数字人文`. Example for one collection:

```sh
conda run -n LogicalRelationshipNetworks python -X utf8 -m methods.generation.proposed.ma_lrnc__deepseek_official__deepseek_v4_flash.run run-topic --topic "信息素养"
conda run -n LogicalRelationshipNetworks python -X utf8 -m methods.generation.baselines.citation_network__deepseek_official__deepseek_v4_flash.run run-topic --topic "信息素养"
```

These commands make model calls. The supplied workbooks identify the pairwise outcomes used in the manuscript's analyses.

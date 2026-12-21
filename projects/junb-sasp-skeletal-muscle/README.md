# Skeletal Muscle Aging

**Question:** What drives aging muscle from regeneration toward fibrosis and inflammation, and can it be reversed?

**Status:** Active analysis, Cycle 2

- **Project page (findings, figures, and open questions):** [iluvatarlabs.com/public-corpus/junb-sasp-skeletal-muscle](https://iluvatarlabs.com/public-corpus/junb-sasp-skeletal-muscle/)
- **Full manuscript (PDF):** [manuscript/junb-sasp-skeletal-muscle.pdf](manuscript/junb-sasp-skeletal-muscle.pdf)
- **Hypothesis cards:** [hypotheses.md](hypotheses.md)
- **Dataset provenance:** [sources.md](sources.md)
- **Cycle record:** [manifest.md](manifest.md)
- **Analysis code index:** [code/README.md](code/README.md)

## Repository layout

- `hypotheses.md` — Structured Cycle 2 hypothesis cards (7 active/updated evidence cards plus all 8 original Cycle 1 cards preserved verbatim with current Cycle 2 dispositions)
- `sources.md` — Provenance across all 64 numbered catalog rows in `sources.md` (9 atlas/genetics, 13 endothelial perturbation/benchmark, 15 human exercise/myoblast/FAP/myobundle, 14 mouse in vivo/cautionary/refuted, and 13 clinical concordance cohorts; grouped into 36 thematic entries `D01`–`D36` in Supplementary Table S4; counting rule detailed in `sources.md`), software stack, and verified primary literature
- `manifest.md` — Per-cycle record of scope changes, dataset additions, hypothesis dispositions, and repository reorganization (Cycle 1 archived at GitHub tag `junb-sasp-skeletal-muscle/cycle-1`)
- `manuscript/` — Concise full manuscript PDF, markdown and LaTeX source, and supplementary tables archive (`supplementary_tables.zip`)
- `figures/` — Publication figures supporting the website page and manuscript
- `code/` — Nine-module analysis archive for inspection (`01_` through `09_`, 137 as-run scripts: 136 Python, 1 R) rebuilt from the internal originals with private infrastructure paths and internal review comments stripped and executed logic unchanged (one sequence-audit script is withheld while its result JSON is shipped)
- `results/` — 108 JSON files and 43 CSVs across the same nine modules. See [how to read the archived results](code/README.md#reading-the-archived-results) for the sample counts, superseded decisions and missing diagnostics.

## Contribute to this project

- [Critique a finding](https://github.com/IluvatarLabs/iluvatar-open-research/issues/new?template=scientific-critique.yml)
- [Suggest a dataset](https://github.com/IluvatarLabs/iluvatar-open-research/issues/new?template=new-data-source.yml)
- [Suggest a paper or direction](https://github.com/IluvatarLabs/iluvatar-open-research/issues/new?template=literature-suggestion.yml)
- [Offer to validate a hypothesis](https://github.com/IluvatarLabs/iluvatar-open-research/issues/new?template=validation-offer.yml)

Or email contact@publiccorpus.org.

# Running the analysis

The pipeline — anaTuples, observables, histograms, plots — is the **standard FLAF chain**; follow
the **[FLAF full-workflow walkthrough](https://cms-flaf.github.io/FLAF/workflow/walkthrough/)** for
the commands (`InputFileTask` → … → `HistPlotTask`). This page collects what is **specific to
H→μμ**.

```sh
ERA=Run3_2022
VER=dev

law run FLAF.Analysis.tasks.HistPlotTask \
  --era $ERA --version $VER --workflow local --branches 0 --test 1000
```

## No statistical-inference stage here

Unlike the HH analyses, H→μμ does **not** include a statistical-inference step in this repository —
there is no `StatInference`/`inference` submodule, and the pipeline ends at histograms/plots. Any
interpretation is done with separate tooling outside this repository.

## Categories

H→μμ is split into production-mode categories (e.g. VBF- and ggH-enriched selections). Category and
channel selection is driven by `config/global.yaml` (with era overrides in
`config/<era>/global.yaml`); adjust it there or via your
[`user_custom.yaml`](https://cms-flaf.github.io/FLAF/configuration/user-custom/).

## Run 3 baseline and corrections

The default Run 3 selection in `AnaProd/baseline.py`, `AnaProd/anaTupleDef.py`,
`Analysis/JetRelatedFunctions.py`, `Analysis/histTupleDef.py`, and `config/global.yaml` follows
the H→μμ Run 3 synchronization baseline:

- **Muon momentum & FSR recovery (`corrections.muScaRe`)**: hybrid beamspot-constrained/NanoAOD
  ScaRe (`mu_pt_for_ScaReApplication: hybrid`, using `bsConstrainedPt` when
  `0 <= bsConstrainedChi2 < 30`, otherwise NanoAOD `pt`) followed by FSR photon recovery
  (`fsr_min_pt: 2.0`, `fsr_max_dR: 0.4`, `fsr_max_relIso03: 1.8`). FSR-corrected relative isolation
  is stored as `mu{1,2}_newIso` with pre-FSR ScaRe `pT` in the denominator (`mu{1,2}_pt_preFSR`).
- **Lepton selection & vetoes**: two muons with `pT > 10 GeV`, `|eta| < 2.4`, `mediumId`, and
  `newIso < 0.25`; analysis baseline adds OS charge, `pT > 26 / 20 GeV`, trigger matching
  (`dRMatching: 0.1` in `config/<era>/triggers.yaml`), and `no_extra_muons`
  (`pT > 10`, `|eta| < 2.4`, `isGlobal || isTracker`, `mediumId`, `miniPFRelIso_all < 0.4`).
  Events with a veto electron (`eleES` `pT > 10`, `|eta| < 2.5` outside the ECAL crack
  `1.4442 < |superclusterEta| < 1.566`, `mvaIso_WP80`, `miniPFRelIso_all < 0.4`) are rejected.
- **2024–2026 low-`pT` working point and piecewise SFs**: `config/Run3_{2024,2025,2026}/global.yaml`
  enforce `tightId && newIso < 0.15` for muons with `pT < 30 GeV` (`muon_pt_lt30_sel`), set
  `use_piecewise_muon_sf: true` (Tight ID / Tight Iso for `pT < 30 GeV`, Medium ID / Loose Iso for
  `pT >= 30 GeV`), and evaluate `muonID_WP_for_triggerSF: [Medium, Tight]` for piecewise single-muon
  trigger SFs.
- **Jets & VBF**: `AnaTuple` stores JEC+JER-corrected `Jet_pt` / `Jet_mass` (keeping raw NanoAOD
  values in `Jet_pt_nano` / `Jet_mass_nano`). `SelectedJet` requires `pT > 25 GeV`, `|eta| < 4.7`,
  `Jet_passJetIdTight`, `!Jet_vetoMap`, strict horn veto (`|eta| <= 2.5 || |eta| >= 3.0 || pT > 50`),
  and `dR(jet, mu) > 0.4`, re-sorted by descending corrected `pT`. `HasVBF` tests the two leading
  selected jets (`j1_pt > 35`, `j2_pt > 25`, `m_jj > 400 GeV`, `|delta_eta_jj| > 2.5`).
- **Signal cross-sections**: Higgs datasets in `config/<era>/datasets.yaml` reference the explicit
  `_MH125` (YR5) entries in `FLAF/config/crossSections13p6TeV.yaml`.

## Running all eras

H→μμ targets every Run 3 era. One `law run` covers several eras with `--era Run3_2022,Run3_2022EE,...`
(see [FLAF → Eras](https://cms-flaf.github.io/FLAF/concepts/eras/#running-several-eras)), or run a stage
per era; in CI, list them in `H_mumu_eras` (see
[FLAF → Integration pipeline](https://cms-flaf.github.io/FLAF/ci/integration-pipeline/)).

## Choosing which variables to histogram

As for any FLAF analysis, the variable set is controlled by the `variables:` list in
`user_custom.yaml` (or `--variables`):

```yaml
variables:
  - mu1_pt
  - m_mumu
```

!!! note "Lower-case CI process names"
    H→μμ's CI process names are lower-case (`custom_CI_signal`, `custom_CI_background_TT`,
    `custom_CI_background_DY`, `custom_CI_data`) — unlike the capitalised names in the HH
    analyses. Use the exact name from `config/processes.yaml` when passing `--process`.

    There are two CI backgrounds: `custom_CI_background_TT` is one t̄t dataset (unstitched, like
    the real `TT` process) and `custom_CI_background_DY` is one DY dataset carrying the same
    stitcher the era's DY process uses — `DYMllStitcher` for 2022–2023BPix, the plain
    single-flavour `MCStitcher` for 2024 onwards. That is what runs the stitching over the
    whole anaTuple → merge chain in CI; keep them in step with the real processes.

## Blinded mass window

The plots of `m_mumu` and its variants (the `m_mumu(_.*)?` entry of `config/plot/histograms.yaml`)
show no data between 115 and 135 GeV, in every region: `blind_ranges: [ 115, 135 ]` hides the data
points of every bin that overlaps the window, in the plot and in the ratio panel. It acts on the
`m_mumu` axis only: events inside the window still enter the plots of the other variables in the
regions that select them (`Signal_Fit`, `Signal_ext`, `mass_inclusive`), the NN outputs included,
unless those variables are blinded themselves (`blind: true`). The key is
described under
[FLAF → HistPlotTask](https://cms-flaf.github.io/FLAF/reference/tasks/#histplottask).

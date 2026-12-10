# Papers

The research behind the platform's modules. Each paper defines one module version, and that version stays
selectable in the platform after a newer one becomes the default, so every paper can be rerun on the code it
describes. One idea runs through the series: **a robot should say only what it measured**, and say "unknown" or
nothing where its measurements do not settle the question.

```mermaid
flowchart LR
    subgraph R["Spatial relations"]
        direction LR
        V1["srm-v1<br/>paper 01<br/>rules on 2D boxes"] --> V2["srm-v2<br/>paper 02<br/>depth band and reliability"]
        V2 --> V3["srm-v3<br/>physical geometry"] --> V4["srm-v4 · default<br/>paper 03<br/>TRUE, FALSE or UNKNOWN"]
    end
    subgraph N["Naming"]
        N1["naming-v1<br/>label vote"] --> N2["naming-v2 · default<br/>paper 05<br/>guaranteed error rate"]
    end
    subgraph A["Answering"]
        A1["answer-v1<br/>lookup"] --> A2["answer-v2 · default<br/>paper 04<br/>premises checked first"]
    end
    R --> M["Scene memory"]
    N --> M
    M --> A
```

| | Paper | Module version |
|---|---|---|
| [<img src="01-real-time-spatial-relations/media/banner.png" width="420" alt="Paper 01 banner">](01-real-time-spatial-relations/) | **01** [A Real-time Spatial Relationship Modelling Framework for Autonomous Systems on Edge Devices](01-real-time-spatial-relations/)<br/>N. Islam, E. Arslan, A. Nait Chabane, J. Khan<br/>Seven relations from any detector's boxes, at a fraction of the detector's cost. | relation engine `srm-v1` |
| [<img src="02-depth-aware-spatial-relations/media/banner.png" width="420" alt="Paper 02 banner">](02-depth-aware-spatial-relations/) | **02** [Depth-Aware Spatial Relationship Modelling Framework for Real-time Perception and Decision](02-depth-aware-spatial-relations/)<br/>E. Arslan, N. Islam<br/>A depth band, a 3D position and a reliability state per object; thirteen relations, each decided only where its depth is reliable. | relation engine `srm-v2` |
| [<img src="03-selective-relation-extraction/media/banner.png" width="420" alt="Paper 03 banner">](03-selective-relation-extraction/) | **03** [Measured or Unknown: Selective Extraction of Spatial Relations between Objects from a Single RGB-D Image](03-selective-relation-extraction/)<br/>E. Arslan, N. Islam<br/>A support forest whose every edge is measured or inferred; relations that are TRUE, FALSE or UNKNOWN. | relation engine `srm-v4` (on `srm-v3`), the default |
| [<img src="04-measurement-grounded-abstention/media/banner.png" width="420" alt="Paper 04 banner">](04-measurement-grounded-abstention/) | **04** [Measurement-Grounded Abstention for Trustworthy Embodied Question Answering in Ambient Intelligence Environments](04-measurement-grounded-abstention/)<br/>E. Arslan, N. Islam<br/>The premises of a question checked against what the robot measured before any model answers. | answering engine `answer-v2`, the default |
| [<img src="05-hierarchical-object-naming/media/banner.png" width="420" alt="Paper 05 banner">](05-hierarchical-object-naming/) | **05** [Risk-Controlled Hierarchical Object Naming for Trustworthy Open-Vocabulary Perception](05-hierarchical-object-naming/)<br/>E. Arslan, N. Islam, W. Puech, M. Ihsan<br/>The most specific name the pooled evidence supports, calibrated so that wrong names stay below a declared rate. | naming engine `naming-v2`, the default |

All authors are with the University of Greater Manchester, except A. Nait Chabane (CESI Engineering School) and
J. Khan (Gachon University), paper 01, and in paper 05 E. Arslan (Historic Environment Scotland) and W. Puech
(University of Montpellier). Every number on the banners is read from the paper's stored results by
[`tools/studio/paper_pages`](../tools/studio/paper_pages/); each folder's `media/SOURCES.md` names the file and key.

## What a paper folder holds

| Path | Content |
|---|---|
| `README.md` | the paper's method mapped to the code, the module version it defines, which stored file each table and figure comes from, how to reproduce it, the datasets and their terms, the citation |
| `reproduce.sh` | the reproduction levels: every number from the stored results on a CPU; the experiments again from the public inputs; the expensive first stage (detection) on a GPU |
| `results/` | the stored outputs every number of the paper is read from, with `SHA256SUMS` and a README of their format |
| `figures/` | the figures' sources as the code draws them |
| `examples/` | a small worked example with its output |
| `media/` | the images of the README (banner, worked example, results), drawn from the stored results, with `SOURCES.md` |
| `data/` | scene lists, settings, input hashes and the scripts that fetch the public inputs |

The method itself is platform code (`src/`); the experiment harnesses are in [`tools/`](../tools/README.md). No
dataset file is in this repository: each folder lists where its datasets come from and checks them by hash. The
manuscripts are not included.

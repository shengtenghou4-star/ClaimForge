# ClaimForge literature map

**Scope:** recent work from 2021–2025, with older foundational references to be added only where necessary. Entries below were checked against publisher, conference, institutional, or DOI records. Reviews are used only to orient the field; technical claims should be grounded in the original studies.

## 1. Insurance fraud detection and investigation ranking

### Shi et al. (2023) — temporal, cost-sensitive medical insurance fraud

**Citation:** Haolun Shi, Mohammad A. Tayebi, Jian Pei, and Jiguo Cao. “Cost-Sensitive Learning for Medical Insurance Fraud Detection With Temporal Information.” *IEEE Transactions on Knowledge and Data Engineering* 35(10):10451–10463. DOI: `10.1109/TKDE.2023.3240431`.

**Relevance:** Closest recent methodological neighbor. It explicitly combines temporal information with cost-sensitive learning in medical insurance fraud.

**ClaimForge distinction:** ClaimForge studies evaluation credibility under feature-timing uncertainty, future-period testing, missingness, calibration, and fixed investigation budgets. It must compare its weaker public-data setting honestly rather than claim algorithmic superiority.

### Debener, Heinke, and Kriebel (2023) — field-tested precision-at-k

**Citation:** Jörn Debener, Volker Heinke, and Johannes Kriebel. “Detecting Insurance Fraud Using Supervised and Unsupervised Machine Learning.” *Journal of Risk and Insurance* 90(3):743–768. DOI: `10.1111/jori.12427`.

**Relevance:** Uses proprietary automobile claims, evaluates supervised and unsupervised methods, reports precision-at-k, and includes an insurer field experiment. It directly supports the view that fraud models should be judged as investigation queues rather than generic classifiers.

**ClaimForge distinction:** ClaimForge lacks a carrier field experiment but contributes reproducible public-data stress testing and explicit feature-timing and benchmark-artifact audits.

### Banulescu-Radu and Yankol-Schalck (2024) — operationally efficient household-fraud detection

**Citation:** Denisa Banulescu-Radu and Meryem Yankol-Schalck. “Practical Guideline to Efficiently Detect Insurance Fraud in the Era of Machine Learning: A Household Insurance Case.” *Journal of Risk and Insurance* 91:867–913. DOI: `10.1111/jori.12452`.

**Relevance:** Explicitly motivates scarce human, financial, and time resources for investigation and compares interpretable econometric and machine-learning methods on real French household-insurance data.

**ClaimForge distinction:** ClaimForge formalizes multiple budget cuts and separates fraud-count yield from amount-weighted value under shift.

### Tumminello et al. (2023) — statistically validated insurance networks

**Citation:** Michele Tumminello, Andrea Consiglio, Pietro Vassallo, Riccardo Cesari, and Fabio Farabullini. “Insurance Fraud Detection: A Statistically Validated Network Approach.” *Journal of Risk and Insurance* 90(2):381–419. DOI: `10.1111/jori.12415`.

**Relevance:** Demonstrates that claim-level tabular classification is not the only useful fraud representation; validated relational structures can reveal suspicious communities and are compared with out-of-sample cases under investigation.

**ClaimForge distinction:** The current paper is deliberately limited to tabular investigation triage and should identify graph/network information as an important omitted source of signal.

### Gomes, Jin, and Yang (2021) — unsupervised deep learning

**Citation:** Chamal Gomes, Zhuo Jin, and Hailiang Yang. “Insurance Fraud Detection With Unsupervised Deep Learning.” *Journal of Risk and Insurance* 88(3):591–624. DOI: `10.1111/jori.12359`.

**Relevance:** Addresses label scarcity with unsupervised methods and provides an important counterpoint to purely supervised benchmarks.

**ClaimForge distinction:** ClaimForge focuses on auditable supervised ranking where labels exist, while explicitly acknowledging selective labeling and the limited number of investigated claims.

### Zhang et al. (2024) — online adaptation to evolving fraud

**Citation:** Rui Zhang, Dawei Cheng, Jie Yang, Yi Ouyang, Xian Wu, Yefeng Zheng, and Changjun Jiang. “Pre-trained Online Contrastive Learning for Insurance Fraud Detection.” *Proceedings of the AAAI Conference on Artificial Intelligence* 38(20):22511–22519. DOI: `10.1609/aaai.v38i20.30259`.

**Relevance:** Treats evolving medical-insurance fraud as an online-learning and catastrophic-forgetting problem.

**ClaimForge distinction:** ClaimForge evaluates whether historical models survive shift before proposing online adaptation. It provides a lower-complexity baseline and an evaluation protocol that an adaptive system should also pass.

## 2. Temporal distribution shift and prospective validation

### Han, Huang, and Wang (2024) — model selection under temporal shift

**Citation:** Elise Han, Chengpiao Huang, and Kaizheng Wang. “Model Assessment and Selection under Temporal Distribution Shift.” *Proceedings of the 41st International Conference on Machine Learning*, PMLR 235:17374–17392.

**Relevance:** Provides a rigorous basis for rolling-window assessment and pairwise model comparison under unknown temporal shift.

**ClaimForge use:** Supports the separation between model selection on an earlier period and evaluation on a later period, and motivates paired comparisons rather than post-hoc champion reporting.

### Ji, Alaa, and Sontag (2023) — temporal shift in health-insurance claims

**Citation:** Christina X. Ji, Ahmed M. Alaa, and David Sontag. “Large-Scale Study of Temporal Shift in Health Insurance Claims.” *Proceedings of the Conference on Health, Inference, and Learning*, PMLR 209:243–278.

**Relevance:** Demonstrates that temporal non-stationarity can be population-wide or concentrated in subpopulations across health-insurance claims tasks.

**ClaimForge use:** Supports rolling and subgroup analyses and cautions against reducing shift to one overall AUC difference.

### Otles et al. (2021) — temporal versus infrastructure shift

**Citation:** Erkin Otles et al. “Mind the Performance Gap: Examining Dataset Shift During Prospective Validation.” *Proceedings of the 6th Machine Learning for Healthcare Conference*, PMLR 149:506–534.

**Relevance:** Separates temporal change from infrastructure and data-pipeline change, showing that prospective degradation need not be caused by population drift alone.

**ClaimForge use:** Closely matches the feature-availability and benchmark-artifact findings: when and how variables are recorded can dominate apparent model performance.

### Cai and Ye (2025) — tabular methods under temporal shift

**Citation:** Haorun Cai and Han-Jia Ye. “Understanding the Limits of Deep Tabular Methods with Temporal Shift.” *Proceedings of the 42nd International Conference on Machine Learning*, PMLR 267:6366–6386.

**Relevance:** Shows that temporal splitting and validation lag materially affect tabular-model conclusions.

**ClaimForge use:** Reinforces that random-split benchmark performance is not a suitable substitute for deployment-aligned chronological testing.

## 3. Selective labels and investigation policy

### Wei (2021) — decisions under selectively observed labels

**Citation:** Dennis Wei. “Decision-Making Under Selective Labels: Optimal Finite-Domain Policies and Beyond.” *Proceedings of the 38th International Conference on Machine Learning*, PMLR 139:11035–11046.

**Relevance:** Studies policies when outcomes are observed only following certain decisions and explicitly balances learning costs with future utility.

**ClaimForge use:** Provides the theoretical context for the limitation that only investigated claims receive credible fraud outcomes.

### Chang and Wiens (2024) — learning from biased decisions

**Citation:** Trenton Chang and Jenna Wiens. “From Biased Selective Labels to Pseudo-Labels: An Expectation-Maximization Framework for Learning from Biased Decisions.” *Proceedings of the 41st International Conference on Machine Learning*, PMLR 235:6286–6324.

**Relevance:** Shows how historical decision processes can censor labels and create subgroup-varying biases.

**ClaimForge use:** Supports treating public fraud labels as policy-dependent observations rather than a complete ground truth and limits fairness claims from the current data.

### Chen, Li, and Mao (2025) — cost-sensitive learning with multiple decision-makers

**Citation:** Jian Chen, Zhehao Li, and Xiaojie Mao. “Learning with Selectively Labeled Data from Multiple Decision-makers.” *Proceedings of the 42nd International Conference on Machine Learning*, PMLR 267:8480–8519.

**Relevance:** Connects selective labeling, multiple historical decision rules, risk identification, and cost-sensitive learning.

**ClaimForge use:** Defines an important future extension if reviewer or investigator identity can be observed; the current public datasets cannot identify this mechanism.

## 4. Imbalance, budget metrics, and model behavior

### Brant and Haff (2021) — fraud loss under limited investigation capacity

**Citation:** Simon Bøge Brant and Ingrid Hobæk Haff. “The Fraud Loss for Selecting the Model Complexity in Fraud Detection.” arXiv:`2101.11907`.

**Relevance:** Directly formulates fraud detection as selecting a restricted number of cases and argues that model selection should target the investigation objective rather than generic AUC alone.

**ClaimForge use:** Supports reporting precision, capture, and lift at fixed budgets and motivates selection objectives aligned with investigation yield.

### Stando, Cavus, and Biecek (2024) — balancing changes model behavior

**Citation:** Adrian Stando, Mustafa Cavus, and Przemyslaw Biecek. “The Effect of Balancing Methods on Model Behavior in Imbalanced Classification Problems.” *Proceedings of the Fifth International Workshop on Learning with Imbalanced Domains*, PMLR 241:16–30.

**Relevance:** Shows that balancing can alter model behavior beyond point-estimate performance.

**ClaimForge use:** Supports the current choice to avoid synthetic resampling in the primary experiments and to keep class weighting and calibration effects visible.

## 5. Dataset and benchmark credibility

The Vehicle Claims sentinel collapse makes benchmark construction a central issue rather than a minor limitation. Relevant work on dataset shortcuts and synthetic-data artifacts will be added in the next search pass. The manuscript should distinguish:

- a valid immutable test split;
- a valid prediction-time feature boundary;
- a valid label-generation mechanism;
- a dataset whose anomalies are not deterministic generator markers.

Passing the first condition does not guarantee the others.

## 6. Reviews used only for field orientation

- “Automobile Insurance Fraud Detection in the Age of Big Data — A Systematic and Comprehensive Literature Review.” DOI: `10.1108/JFRC-11-2021-0102`.
- “Automobile Insurance Fraud Detection Using Data Mining: A Systematic Literature Review.” DOI: `10.1016/j.iswa.2024.200340`.

These reviews support the broad observations that public automobile-fraud datasets are scarce and repeated heavily, and that much of the literature emphasizes supervised structured-data methods. The manuscript should cite original studies for specific technical claims.

## 7. Positioning gap

The reviewed literature contains strong individual treatments of temporal information, online adaptation, cost sensitivity, precision-at-k, selective labels, networks, and prospective shift. The gap ClaimForge can credibly occupy is narrower but coherent:

> Existing insurance-fraud studies rarely combine a conservative prediction-time feature boundary, chronological model selection and confirmation, fixed-capacity queue metrics, probability calibration, missingness and shift stress tests, explicit selective-label limitations, and dataset-generator artifact audits in one reproducible evaluation protocol.

The contribution is the **evaluation and evidence discipline**, supported by two moderate positive replications and one decisive negative benchmark audit—not a new high-capacity fraud architecture.

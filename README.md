# Modèle de Score Crédit IFRS 9

**Projet** : Modèle de Score Crédit IFRS 9 — Simulation pédagogique  
**Résumé** : Pipeline complet IFRS 9 (data prep → modélisation → recalibration → ECL → validation).  
**Licence** : MIT. Données publiques (Kaggle) — usage pédagogique uniquement.

---

## Table des matières

1. [Vue d'ensemble](#1-vue-densemble)
2. [Contexte réglementaire](#2-contexte-réglementaire)
3. [Architecture du projet](#3-architecture-du-projet)
4. [Données](#4-données)
5. [Résultats clés](#5-résultats-clés)
6. [Installation et utilisation](#6-installation-et-utilisation)
7. [Structure du dépôt](#7-structure-du-dépôt)
8. [Détail des notebooks](#8-détail-des-notebooks)
9. [Choix méthodologiques](#9-choix-méthodologiques)
10. [Limites et perspectives](#10-limites-et-perspectives)
11. [Références](#11-références)

---

## 1. Vue d'ensemble

Ce projet implémente une **chaîne de modélisation crédit IFRS 9 de bout en bout** sur un portefeuille
retail de 307 511 contrats. Il couvre l'ensemble des étapes requises par les standards bancaires européens :

| Étape | Notebook | Livrable |
|-------|----------|----------|
| Préparation & qualité des données | `NB-01` | `dataset_clean.parquet` — 57 colonnes |
| Analyse exploratoire & IV | `NB-02` | Tableau de priorisation — 38 variables |
| Feature Engineering WOE | `NB-03` | `dataset_woe.parquet` — bins ChiMerge + WOE |
| Modélisation & calibration | `NB-04` | 3 modèles recalibrés + scorecard PDO |
| Validation réglementaire IFRS 9 | `NB-05` | Rapport de validation — **Verdict : VALIDE** |

**Stack :** Python · scikit-learn · statsmodels · pandas · numpy · matplotlib · seaborn · joblib · Parquet

**Résultat clé**: Random Forest recalibré retenu — ECL recalibré = **2.44%** (vs LR brut 49.35%).

---

## 2. Contexte réglementaire

| Référence | Exigence couverte |
|-----------|------------------|
| **IFRS 9** (IASB 2014, amend. 2017) | Norme ECL — pertes de crédit attendues (PD × LGD × EAD) |
| **EBA/GL/2017/16** | Validation des modèles internes de risque de crédit |
| **EBA/GL/2017/06** | Définition réglementaire du défaut (art. 178 CRR) |
| **BCBS Bâle III, art. 178** | Critère défaut : DPD ≥ 90 jours ou improbabilité remboursement |
| **EBA/GL/2020/06** | Sound practices pour les données de modélisation |

**Références :**
- IFRS 9 — https://www.ifrs.org ;
- EBA/GL/2017/16 — https://www.eba.europa.eu

### Distinctions IFRS 9 vs Bâle III

```
                Bâle III (IRB)               IFRS 9
Horizon PD    : 1 an — TTC long-run         12 mois (S1) ou lifetime (S2) — PIT
Approche      : Through-the-cycle lissé      Point-in-time forward-looking
Staging       : Non requis                   Obligatoire S1 / S2 / S3 (SICR)
Provisionnement: Fonds propres réglementaires ECL = PD × LGD × EAD
```

---

## 3. Architecture du projet

```
┌─────────────────────────────────────────────────────────────────────┐
│  NB-01 Data Quality                                                  │
│  46 var. brutes → pipeline nettoyage → 57 colonnes documentées       │
│  Flags MNAR · sentinelle DAYS_EMPLOYED · log JSON auditable          │
└───────────────────────────┬─────────────────────────────────────────┘
                            │ dataset_clean.parquet
┌───────────────────────────▼─────────────────────────────────────────┐
│  NB-02 EDA / IV                                                      │
│  38 variables analysées · IV préliminaire · détection data leakage   │
│  19 candidates transmises à NB-03 (IV ≥ 0,02)                       │
└───────────────────────────┬─────────────────────────────────────────┘
                            │ variable_prioritization.csv
┌───────────────────────────▼─────────────────────────────────────────┐
│  NB-03 Feature Engineering                                           │
│  Binning ChiMerge supervisé (train set only) · monotonie enforced    │
│  WOE / IV définitifs · 22 num. + 11 cat. + 4 binaires               │
└───────────────────────────┬─────────────────────────────────────────┘
                            │ dataset_woe_[split].parquet · bins.json · woe_mappings.json
┌───────────────────────────▼─────────────────────────────────────────┐
│  NB-04 Modélisation                                                  │
│  Scorecard LR (PDO) · Random Forest · Gradient Boosting             │
│  Recalibration Platt / Isotonique sur les 3 modèles                  │
└───────────────────────────┬─────────────────────────────────────────┘
                            │ model_*.joblib · calibrator_*.joblib · NB04_modelling_report.json
┌───────────────────────────▼─────────────────────────────────────────┐
│  NB-05 Validation IFRS 9                                             │
│  Discrimination · Stabilité · Calibration · Staging S1/S2/S3        │
│  SICR · ECL · Stress test · Verdict VALIDE (EBA/GL/2017/16)         │
└─────────────────────────────────────────────────────────────────────┘
                            │ validation_report.json
```

---

## 4. Données

**Source :** Base publique Home Credit Group (Kaggle) — simulation pédagogique.

```
Dataset brut  : 307 511 clients × 46 variables
Dataset propre: 307 511 clients × 57 colonnes (−4 supprimées + 15 créées)
```

### Splits

| Split | N observations | Part | Taux défaut (IFRS 9) | Usage |
|-------|---------------|------|---------------------|-------|
| Train | 147 523 | 48 % | 3,04 % | Ajustement modèle |
| Validation | 49 175 | 16 % | 3,04 % | Réglage hyperparamètres |
| Test | 49 175 | 16 % | 3,04 % | Évaluation performance |
| OOT | 61 638 | 20 % | 2,72 % | Stabilité temporelle |

### Variables cibles

```python
TARGET_SIMPLE  : GOOD_PAYER == 0  →  taux 8,07 %  (usage EDA uniquement)
TARGET_IFRS9   : FLAG_DPD_90 == 1  →  taux 2,97 %  (cible réglementaire PD)
```

### Décisions de préparation clés (NB-01)

| Traitement | Variable(s) | Justification |
|-----------|------------|---------------|
| Suppression (NA > 50 %) | 3 variables revolving (90,5 %) + `TOTALAREA_MODE` | Incompatibles modèle généraliste |
| Flag MNAR + NA conservés | `EXT_SOURCE_1` (56,4 %), `EXT_SOURCE_3` (19,8 %), `OWN_CAR_AGE` (66,0 %) | Signal MNAR informatif |
| Sentinelle `DAYS_EMPLOYED` | `IS_EMPLOYMENT_UNKNOWN` (18,0 %) | 365 243 = emploi non déclaré |
| Imputation médiane segment | `AMT_GOODS_PRICE` (0,09 % NA) | Par `NAME_CONTRACT_TYPE` — évite leakage |
| KNN k=5 | `AMT_REQ_CREDIT_BUREAU_YEAR` (13,5 %) | Ajusté sur actifs (IS_EMPLOYMENT_UNKNOWN = 0) |
| Winsorisation P99,9 | `AMT_INCOME_TOTAL` | 278 outliers — signal préservé via flag |

---

## 5. Résultats clés

### 5.1 Performances de discrimination (test set)

| Modèle | AUC | Gini | KS | Brier recal. | Statut EBA |
|--------|-----|------|-----|-------------|-----------|
| Scorecard LR | 0,7081 | 0,4162 | 0,2848 | 0,0295 | ⚠️ Minimum |
| **Random Forest** | **0,9723** | **0,9446** | **0,9458** | **0,0198** | **✅ Bon** |
| Gradient Boosting | 0,9727 | 0,9454 | 0,9458 | 0,0219 | ✅ Bon |

> **Modèle retenu :** Random Forest recalibré (Platt Scaling).
> Critères de sélection satisfaits : ΔAUC = +0,2646 ≥ 0,04 et ΔBrier = +0,0097 ≥ 0,002.

### 5.2 Calibration de la PD

```
                    PD brute LR   Après Isotonique   Après Platt (RF/GB)
PD moyenne          0,9696         0,0304             0,0304
Biais               +0,939         ≈ 0,000            ≈ 0,000
HL p-value          ≈ 0            1,000 ✅            0,9997 ✅
Déciles rouges      10 / 10        0 / 10  ✅          0 / 10  ✅
```

> Sans recalibration, l'ECL serait surestimé d'un **facteur ~30**.

### 5.3 Validation réglementaire (NB-05)

| Dimension | Métrique | Valeur | Statut |
|-----------|---------|--------|--------|
| Discrimination | AUC (test — RF) | 0,9723 | ✅ Bon |
| Discrimination | Gini (test — RF) | 0,9446 | ✅ Bon |
| Discrimination | KS (test — RF) | 0,9458 | ✅ Bon |
| Stabilité | PSI score (train/test) | 0,0003 | ✅ Stable |
| Stabilité | PSI score (train/OOT) | 0,0005 | ✅ Stable |
| Calibration | Brier recal. (RF) | 0,0198 | ✅ Bon |
| Calibration | HL p-value (RF) | 0,9997 | ✅ Acceptable |
| Robustesse | Std(AUC) — CV k=5 | 0,0060 | ✅ Très stable |
| Stress test | Hausse ECL (PD × 1,25) | +1,3 % | ✅ Maîtrisé |

### 5.4 Segmentation IFRS 9 et ECL

```
Seuils calibrés (score LR, test set) :
  Stage 2  →  score < 807,6 pts  (P30)
  Stage 1  →  score > 823,0 pts  (P60)

Règles SICR (4 critères combinés) :
  1. Score < 808 (P30 test)
  2. PD recal. > 2× PD à l'origination
  3. CHANGE_IN_EMPLOYMENT = 1
  4. MACRO_REGION_RISK ≥ 4

ECL total (Random Forest recalibré) : 2,44 %
ECL LR brut (sans recalibration)   : 49,35 %
Stress test (PD × 1,25)            : ECL → +1,3 %
```

---

## 6. Installation et utilisation

### Prérequis

```bash
python >= 3.9
```

### Installation

```bash
git clone https://github.com/<votre-username>/credit-scoring-ifrs9.git
cd credit-scoring-ifrs9
pip install -r requirements.txt
```

### Contenu de `requirements.txt`

```
pandas>=2.0
numpy>=1.24
scikit-learn>=1.3
statsmodels>=0.14
matplotlib>=3.7
seaborn>=0.12
joblib>=1.3
pyarrow>=12.0       # lecture/écriture Parquet
jupyter>=1.0
```

### Exécution

Lancer les notebooks **dans l'ordre** depuis le répertoire racine :

```bash
jupyter notebook notebooks/NB-01_DataQuality.ipynb
jupyter notebook notebooks/NB-02_EDA.ipynb
jupyter notebook notebooks/NB-03_FeatureEngineering.ipynb
jupyter notebook notebooks/NB-04_Modelisation.ipynb
jupyter notebook notebooks/NB-05_Validation.ipynb
```

> ⚠️ **Données non incluses** dans ce dépôt.
> Télécharger le dataset depuis [Kaggle — Home Credit Default Risk](https://www.kaggle.com/c/home-credit-default-risk)
> et le placer dans `data/raw/raw_data_ifrs9_credit_scoring.csv`.

---

## 7. Structure du dépôt

```
credit-scoring-ifrs9/
│
├── data/
│   ├── raw/                        # Dataset brut (non versionné — voir .gitignore)
│   ├── processed/                  # dataset_clean.parquet · data_quality_log.json
│   └── features/                   # dataset_woe_[split].parquet
│
├── notebooks/
│   ├── NB-01_DataQuality.ipynb
│   ├── NB-02_EDA.ipynb
│   ├── NB-03_FeatureEngineering.ipynb
│   ├── NB-04_Modelisation.ipynb
│   └── NB-05_Validation.ipynb
│
├── src/
│   ├── config.py                   # Paramètres centralisés (chemins, seuils, hyperparamètres)
│   ├── data_prep.py                # Pipeline de préparation des données
│   ├── feature_eng.py              # WOE, IV, ChiMerge, Cramér V
│   ├── scoring_utils.py            # Scorecard PDO, compute_score, KS threshold
│   ├── validation.py               # Métriques réglementaires, HL test, PSI, ECL, stress test
│   └── reporting.py                # Fonctions de visualisation
│
├── outputs/
│   ├── models/                     # model_logistic.joblib · model_rf.joblib · model_gb.joblib
│   │                               # calibrator_lr_platt.joblib · calibrator_lr_iso.joblib
│   ├── scorecards/                 # scorecard.csv (grille PDO 73 lignes)
│   ├── reports/                    # NB04_modelling_report.json · validation_report.json
│   └── figures/                    # Toutes les figures générées par les notebooks
│
├── docs/
│   ├── executive_summary_v2.docx
│   └── methodology_v2.docx
│
├── requirements.txt
├── .gitignore
└── README.md
```

---

## 8. Détail des notebooks

### NB-01 — Data Quality

**Objectif :** produire un dataset nettoyé, documenté et auditable.

- Inventaire complet (307 511 × 46 variables brutes)
- Analyse MNAR vs MAR avec test de corrélation NA × TARGET
- Pipeline de traitement : flags MNAR, sentinelle `DAYS_EMPLOYED`, imputations KNN/médiane segment
- Création de 15 variables dérivées (ratios financiers, variables temporelles, flags outliers)
- Log d'audit JSON traçant chaque décision (motif, impact, auteur)

**Sortie :** `data/processed/dataset_clean.parquet` — 307 511 × 57 colonnes

---

### NB-02 — Analyse Exploratoire (EDA)

**Objectif :** comprendre la structure statistique du portefeuille et prioriser les variables.

- Distributions univariées et bivariées (corrélations point-bisériales, V de Cramér)
- IV préliminaire (binning quantiles rapide) sur 38 variables
- Détection de **data leakage** : `BUREAU_STRESS_INDEX` (IV = 15,18) et `AMT_CREDIT_MAX_OVERDUE` (IV = 6,29) exclus
- Analyses IFRS 9 spécifiques : DPD, SICR forward-looking, stabilité temporelle (PSI = 0,006)

**Sortie :** `outputs/reports/NB02_variable_prioritization.csv` — 19 candidates pour NB-03

---

### NB-03 — Feature Engineering WOE

**Objectif :** transformer les variables en WOE calibrés sur la cible réglementaire.

- **ChiMerge supervisé** exclusivement sur le train set (max 10 bins, min 1 %, monotonie enforced)
- Coarse classing catégoriel + WOE direct pour les binaires
- Vérification anti-leakage : application des mappings train sur val/test/OOT

| Type | Variables | Méthode |
|------|-----------|---------|
| Numériques | 22 | ChiMerge + WOE |
| Catégorielles | 11 | Coarse classing + WOE |
| Binaires | 4 | WOE direct (2 modalités) |

**Sorties :** `bins.json` · `woe_mappings.json` · `binary_woe_mappings.json` · `dataset_woe_[split].parquet`

---

### NB-04 — Modélisation

**Objectif :** développer et recalibrer trois modèles complémentaires.

#### Scorecard Logistique PDO

```
Sélection backward  : 19 candidats → 12 retenus (p-value ≤ 0,05, VIF ≤ 5,0, 8 itérations)
Paramètres PDO      : PDO=20, Score₀=600, Odds₀=50:1 → A=712,88 · B=28,85
Grille              : 73 lignes × 12 caractéristiques
Score médian (test) : 818 pts | plage [715–1025]
AUC test            : 0,7081 (niveau Minimum EBA)
```

#### Challengers ML

```
Random Forest    : n=300, max_depth=8, class_weight=balanced → AUC 0,9723
Gradient Boosting: n=200, max_depth=4, lr=0,05, subsample=0,8 → AUC 0,9727
Features         : 35 (24 numériques + 11 catégorielles encodées)
```

#### Recalibration

```
LR               : Isotonique — biais +0,939 → 0,000 | HL p = 1,000 ✅
Random Forest    : Platt Scaling → biais ≈ 0 | HL p = 0,9997 ✅
Gradient Boosting: Platt Scaling → biais ≈ 0 | HL p = 0,7125 ✅
Modèle retenu    : Random Forest (ΔAUC +0,26, ΔBrier +0,010)
```

---

### NB-05 — Validation IFRS 9

**Objectif :** valider le modèle retenu selon le standard EBA/GL/2017/16.

```
Discrimination   : AUC 0,972 | Gini 0,945 | KS 0,946  → Bon ✅
Stabilité        : PSI 0,0003 (test) · 0,0005 (OOT)   → Stable ✅
Calibration      : Brier 0,020 | HL p=0,9997           → Bon ✅
Robustesse CV    : Std(AUC) = 0,006 (k=5 folds)        → Très stable ✅
Stress test      : ECL +1,3 % sous PD × 1,25           → Maîtrisé ✅

VERDICT          : ✅ VALIDE (EBA/GL/2017/16)
```

Calcul ECL par modèle :

| Modèle | ECL total |
|--------|-----------|
| LR brut (sans recalibration) | 49,35 % |
| LR recalibré | — |
| **Random Forest recalibré** | **2,44 %** |
| Gradient Boosting recalibré | 2,46 % |

---

## 9. Choix méthodologiques

### Pourquoi la recalibration est-elle indispensable ?

La régression logistique produit des **scores discriminants**, non des probabilités calibrées.
Sur ce dataset, les PD brutes moyennent 0,97 pour un taux de défaut réel de 0,03 (biais +0,94).
Sans recalibration, l'ECL serait surestimé d'un facteur ~30 — un provisionnement IFRS 9 totalement
inexploitable. La recalibration isotonique supprime intégralement ce biais.

### Pourquoi WOE/ChiMerge plutôt que les features brutes pour la LR ?

Le WOE transforme toutes les variables en une échelle commune (log-odds), garantit la monotonie
du signal et facilite l'interprétation réglementaire de chaque caractéristique. Il est la méthode
standard en scoring crédit (Siddiqi, 2006 ; EBA/GL/2020/06).

### Pourquoi conserver la Scorecard LR malgré un AUC de 0,71 ?

La scorecard est le **modèle de référence réglementaire** : grille PDO interprétable, explication
individuelle de chaque décision, conformité native EBA. Le Random Forest assure la performance
pour le calcul ECL. Les deux modèles sont complémentaires.

### Anti-leakage

Tous les mappings WOE (bins, encodages catégoriels) sont calculés **exclusivement sur le train set**
puis appliqués à val/test/OOT sans réajustement. L'imputation KNN exclut les cas `IS_EMPLOYMENT_UNKNOWN`.
Les calibrateurs Platt/Isotonique sont ajustés sur le train set uniquement.

---

## 10. Limites et perspectives

### Limites (simulation pédagogique)

| Limite | Impact | Action en production |
|--------|--------|---------------------|
| Données simulées Kaggle | Performances non représentatives d'un vrai portefeuille | Recalibrer intégralement sur données réelles |
| LGD forfaitaires (45 %/75 %) | Incertitude ECL ±15-20 % | Modèle LGD empirique sur historique recouvrement ≥ 5 ans |
| Absence de critère UTP | Sous-estimation défauts précoces | Ajouter critère art. 178 CRR |
| Variables forward-looking simulées | Signal macro non certifié | Indicateurs officiels BCE/Eurostat |
| Modèle unique | Sous-optimal pour segments extrêmes | Segmentation salariés / indépendants / revolving |

### Perspectives

- [ ] Modèles LGD et EAD dédiés (régression sur historiques de recouvrement)
- [ ] Intégration scénarios macro forward-looking certifiés (BCE, FMI)
- [ ] XGBoost / LightGBM avec SHAP values pour l'explicabilité réglementaire
- [ ] Architecture MLOps : drift detection, re-training automatisé, monitoring temps réel
- [ ] Backtesting sur plusieurs cycles économiques complets

---

## 11. Références

```
IASB (2014, amend. 2017)  — IFRS 9 Financial Instruments
EBA/GL/2017/16            — Guidelines on internal models — Risk assessment and governance
EBA/GL/2017/06            — Guidelines on the application of the definition of default
BCBS (2006)               — Basel II: International Convergence — art. 178 (définition défaut)
EBA/GL/2020/06            — Guidelines on loan origination and monitoring
BCBS (2005)               — Studies on validation of internal rating systems
Siddiqi, N. (2006)        — Credit Risk Scorecards (Wiley)
```

---

## Auteur

Alexandra MILLOT

---

<div align="center">
  <sub>
    Python · scikit-learn · statsmodels · pandas · IFRS 9 · EBA/GL/2017/16
  </sub>
</div>

<div align="center">

# ⚽ HIGFormer

### Player-Team Heterogeneous Interaction Graph Transformer for Soccer Outcome Prediction (KDD 2025 - Official Repo)

[![Paper](https://img.shields.io/badge/📄_Paper-KDD_2025-blue?style=for-the-badge)](https://dl.acm.org/doi/pdf/10.1145/3711896.3737082)
[![Python](https://img.shields.io/badge/Python-3.10-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-1.13-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![PyG](https://img.shields.io/badge/PyG-2.5-3C2179?style=for-the-badge&logo=pyg&logoColor=white)](https://pyg.org/)
[![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)](LICENSE)

A heterogeneous graph transformer models multi-type player–team interactions in soccer matches to improve outcome prediction by capturing fine-grained relational dynamics.

[Overview](#-overview) · [Installation](#-installation) · [Quick Start](#-quick-start) · [Configuration](#%EF%B8%8F-configuration) · [Dataset](#-dataset) · [Citation](#-citation)

</div>

---

## 📖 Overview

HIGFormer takes a multi-stage approach to match outcome prediction:

1. **Player Interaction Graphs** — Each match is represented as a heterogeneous graph where nodes are players and edges capture passing and possession interactions between them.
2. **Pretrained Player Embeddings** — Graph encoders (HeteroGNN for local context, TokenGT for global context) learn player representations from historical match graphs.
3. **Match Prediction** — A transformer-based model combines pretrained player embeddings, team context from a GCN-based team interaction network, and player/team metadata to predict 3-class outcomes (win / draw / loss).

### Architecture

![Architecture](figures/arch.png)

---

## 📁 Project Structure

```
HIGFormer/
├── 📂 data/
│   ├── dataset/                # ⬇️ Raw Wyscout data (download separately, see below)
│   ├── processed_data/         # Preprocessed DataFrames and player histories
│   ├── graph_save/             # Serialized heterogeneous graphs per match
│   └── dataloader/             # Cached PyTorch DataLoader objects
├── 📂 models/
│   ├── pretrain.py             # PretrainedModel (HIGFormer main model)
│   ├── tokengt.py              # TokenGT graph transformer for global pretraining
│   └── gcn.py                  # GCN / HeteroGNN for local pretraining
├── 📂 modules/
│   ├── draftrec.py             # Core prediction module with MoE routing
│   ├── graph_conv.py           # GCN-based team interaction network
│   ├── transformer_block.py    # Transformer layers and positional encoding
│   ├── encoder.py              # Multi-layer transformer encoder
│   ├── attn.py                 # Multi-head attention
│   ├── encoding.py             # Laplacian positional encoding
│   ├── batch_obj.py            # Graph batching utilities
│   └── batch_module.py         # Batch processing
├── 📂 dataloaders/
│   ├── het_wyscout_dataset.py  # Main dataset class (ConstructHetDataset)
│   ├── het_split_helper.py     # Train/test splitting strategies
│   └── dummy_graph.py          # Learnable padding graph for missing data
├── 📂 preprocess/
│   ├── df_helper.py            # DataFrame loading and ID transformations
│   ├── hetgraph_helper.py      # Heterogeneous graph construction
│   └── graph_helper.py         # Team-level graph construction
├── 📂 utils/
│   ├── trainers.py             # Training and validation loops
│   ├── output.py               # Results saving and per-division evaluation
│   ├── evaluate.py             # Accuracy metrics
│   └── utils.py                # Early stopping, loss functions, utilities
├── 📂 templates/               # YAML configuration files
│   ├── pre-local.yaml          # Local pretraining config
│   ├── pre-global.yaml         # Global pretraining config
│   └── higformer2.yaml         # Match prediction config
├── 🚀 main.py                  # Entry point: match outcome prediction
├── 🚀 pretrain_local.py        # Entry point: local embedding pretraining
├── 🚀 pretrain_global.py       # Entry point: global embedding pretraining
├── environment.yml             # Conda environment specification
├── requirements.txt            # Python dependencies
└── installation_script.sh      # Environment setup script
```

---

## 🔧 Installation

### Prerequisites

| Requirement | Version |
|:-----------:|:-------:|
| Python | 3.10 |
| CUDA | 11.6 |
| PyTorch | 1.13.1 |
| PyG | 2.5.0 |

### Option A: Step-by-Step Setup

**1. Create the conda environment**

```bash
conda create -n soccer python=3.10
conda activate soccer
```

**2. Install PyTorch with CUDA 11.6**

```bash
pip install torch==1.13.1+cu116 torchvision==0.14.1+cu116 torchaudio==0.13.1 \
    --extra-index-url https://download.pytorch.org/whl/cu116
```

**3. Install PyTorch Geometric and dependencies**

```bash
TORCH_VERSION=$(python -c "import torch; print(torch.__version__.split('+')[0])")
CUDA_VERSION=$(python -c "import torch; print('cu' + torch.version.cuda.replace('.', ''))")

pip install torch-geometric torch-sparse torch-scatter torch-cluster torch-spline-conv \
    -f https://data.pyg.org/whl/torch-${TORCH_VERSION}+${CUDA_VERSION}.html
```

**4. Install remaining dependencies**

```bash
pip install pandas scikit-learn scipy pyyaml tqdm dotmap seaborn matplotlib
```

### Option B: Conda Environment File

```bash
conda env create -f environment.yml
conda activate soccer
```

---

## 🚀 Quick Start

The full pipeline consists of three sequential steps. Each step is driven by a YAML config file in `templates/`.

### Step 1 — Pretrain Local Player Embeddings

> Trains a **HeteroGNN** on per-match heterogeneous graphs to learn local player interaction patterns.

```bash
python pretrain_local.py pre-local
```

| | |
|---|---|
| **Config** | `templates/pre-local.yaml` |
| **Model** | `outputs/pre_ckpt/pretrained_local_best_<dim>_<timestamp>.pt` |
| **Embeddings** | `outputs/pembed_local_<dim>_<timestamp>.pickle` |

### Step 2 — Pretrain Global Player Embeddings

> Trains a **TokenGT** (heterogeneous graph transformer) to learn global player interaction patterns with attention-based graph tokenization.

```bash
python pretrain_global.py pre-global
```

| | |
|---|---|
| **Config** | `templates/pre-global.yaml` |
| **Model** | `outputs/pre_ckpt/pretrained_global_best_<dim>_<timestamp>.pt` |
| **Embeddings** | `outputs/pembed_global_<dim>_<timestamp>.pickle` |
| **Visualization** | `outputs/val_logs/Player-Interaction_Attention_*.png` |

### Step 3 — Train Match Prediction Model

> Trains the full **HIGFormer** model using pretrained embeddings to predict match outcomes.

```bash
python main.py higformer2
```

| | |
|---|---|
| **Config** | `templates/higformer2.yaml` |
| **Model** | `outputs/model_ckpt/<exp_name>_<timestamp>.pt` |
| **Train logs** | `outputs/train_logs/<exp_name>_<timestamp>` |
| **Eval results** | `outputs/val_logs/<exp_name>_<timestamp>` |
| **Per-division** | `outputs/val_logs/<exp_name>_<timestamp>_division` |

> [!IMPORTANT]
> Before running Step 3, update the embedding paths in `templates/higformer2.yaml` to point to the outputs from Steps 1 and 2:
> ```yaml
> global_env:
>   local_embed_path: pembed_local_16_<your_timestamp>.pickle
>   global_embed_path: pembed_global_16_<your_timestamp>.pickle
> ```

---

## 📊 Data Preparation

### Download the Wyscout Dataset

> [!NOTE]
> The raw Wyscout dataset is **not included** in this repository due to licensing restrictions. You must download it separately.

**1. Download** the dataset from [figshare](https://figshare.com/collections/Soccer_match_event_dataset/4415000):

| File to Download | Description |
|:-----------------|:------------|
| `players.json` | Player profiles (height, weight, birthdate, role) |
| `coaches.json` | Coach information |
| `teams.json` | Team metadata |
| `matches.zip` | Match data for all leagues |
| `events.zip` | Event-level data for all leagues |

**2. Place and extract** the files into the `data/dataset/` directory:

```bash
mkdir -p data/dataset
# Move downloaded files into data/dataset/, then:
cd data/dataset
unzip matches.zip -d matches/
unzip events.zip -d events/
```

**3. Verify** the expected directory structure:

```
data/dataset/
├── players.json
├── coaches.json
├── teams.json
├── matches/
│   ├── matches_England.json
│   ├── matches_France.json
│   ├── matches_Germany.json
│   ├── matches_Italy.json
│   ├── matches_Netherlands.json
│   ├── matches_Portugal.json
│   └── matches_Spain.json
└── events/
    ├── events_England.json
    ├── events_France.json
    ├── events_Germany.json
    ├── events_Italy.json
    ├── events_Netherlands.json
    ├── events_Portugal.json
    └── events_Spain.json
```

### Preprocessed Artifacts

> [!TIP]
> Pre-built preprocessed artifacts are available for direct download from [Google Drive](https://drive.google.com/drive/folders/1Dw2hwpNLbQ8WTG4j7Ht5zbcJ6LrBdT9j?usp=sharing). Place the downloaded files into the corresponding `data/` subdirectories to skip the preprocessing step.

The preprocessing pipeline transforms raw data into model-ready formats, saved under `data/processed_data/` and `data/graph_save/`:

| File | Description |
|:-----|:------------|
| `processed_data/matches_df_full.csv` | Consolidated match data with lineups (23 players/team), coaches, scores |
| `processed_data/pass_count_df.csv` | Player-to-player passing interaction counts per match |
| `processed_data/grab_count_df.csv` | Player-to-player possession transition counts per match |
| `processed_data/player_to_history.pickle` | Mapping of each player to their historical match event counts |
| `graph_save/hetgraph_dict_full.pkl` | Heterogeneous graphs for all matches |
| `graph_save/A_nodemap_full.pkl` | Team A player-to-node-index mapping |
| `graph_save/B_nodemap_full.pkl` | Team B player-to-node-index mapping |
| `graph_save/A_id2index_full.pkl` | Team A encoded-ID-to-graph-index mapping |
| `graph_save/B_id2index_full.pkl` | Team B encoded-ID-to-graph-index mapping |
---

## ⚙️ Configuration

All experiments are configured via YAML files in `templates/`. Key parameters for match prediction (`higformer2.yaml`):

<details>
<summary><b>🏋️ Training Parameters</b></summary>

| Parameter | Default | Description |
|:----------|:-------:|:------------|
| `loss_type` | `mse` | Loss function: `ce` (CrossEntropy), `mse` (MSE), `fl` (Focal) |
| `lr` | `0.001` | Learning rate |
| `weight_decay` | `0.0005` | L2 regularization |
| `num_epochs` | `50` | Maximum training epochs |
| `scheduler` | `cosine` | LR scheduler: `cosine`, `plateau`, or `none` |
| `label_smoothing` | `0.1` | Label smoothing for CE loss |

</details>

<details>
<summary><b>📦 Data Parameters</b></summary>

| Parameter | Default | Description |
|:----------|:-------:|:------------|
| `split_type` | `wtimenation` | Data split strategy (see below) |
| `batch_size` | `8` | Training batch size |
| `max_seq_len` | `10` | Player history sequence length |
| `augment_swap` | `true` | Home/away swap augmentation |

</details>

<details>
<summary><b>🧠 Model Parameters</b></summary>

| Parameter | Default | Description |
|:----------|:-------:|:------------|
| `model_type` | `pt` | Model variant: `pt` (pretrained), `to`, `e2e` |
| `value_head` | `oc` | Prediction target: `oc` (3-class outcome) |
| `hidden_dim` | `64` | Transformer hidden dimension |
| `num_blocks` | `1` | Number of transformer blocks |
| `num_heads` | `4` | Attention heads |
| `dropout` | `0.5` | Dropout rate |
| `attn_drop` | `0.3` | Attention dropout rate |
| `pt_embdim` | `16` | Pretrained embedding dimension |

</details>

### Data Split Strategies

| Strategy | Description |
|:---------|:------------|
| `rs` | Random 80/20 split |
| `wrs` | Weighted random sampling for class balance |
| `wtime` | Temporal split preserving chronological order |
| `wtimenation` | Temporal split per league with weighted sampling |

---

## 🏟️ Dataset

The model is trained and evaluated on the [Wyscout](https://figshare.com/collections/Soccer_match_event_dataset/4415000) soccer match event dataset, containing **~1,900 matches** with full event-level data across **7 European leagues**:

| League | Country | |
|:-------|:--------|:-:|
| Serie A | Italy | 🇮🇹 |
| La Liga | Spain | 🇪🇸 |
| Bundesliga | Germany | 🇩🇪 |
| Ligue 1 | France | 🇫🇷 |
| Premier League | England | 🏴󠁧󠁢󠁥󠁮󠁧󠁿 |
| Eredivisie | Netherlands | 🇳🇱 |
| Primeira Liga | Portugal | 🇵🇹 |

Each match includes passes, tackles, shots, and other on-ball actions, along with complete team lineups (23 players per team).

---

## 📝 Citation

If you find this work useful, please cite our paper:

```bibtex
@inproceedings{wang2025higformer,
  title={Player-Team Heterogeneous Interaction Graph Transformer for Soccer Outcome Prediction},
  author={Wang, Lintao and Xu, Shiwen and Horton, Michael and Gudmundsson, Joachim and Wang, Zhiyong},
  booktitle={Proceedings of the 31st ACM SIGKDD Conference on Knowledge Discovery and Data Mining V. 2},
  pages={2974--2984},
  year={2025}
}
```

---

## 📜 License

This project is licensed under the [MIT License](LICENSE).

---

## 🙏 Acknowledgements

Parts of this codebase are adapted from the following repositories:

- [TokenGT](https://github.com/jw9730/tokengt) — Heterogeneous graph transformer architecture
- [DraftRec](https://github.com/dojeon-ai/draftrec) — Sequential prediction module and transformer blocks

We thank the authors for making their code publicly available.

---

## ⭐ Star History

<!-- Replace OWNER/REPO with your actual GitHub repository path -->

<div align="center">

[![Star History Chart](https://api.star-history.com/svg?repos=OWNER/REPO&type=Date)](https://star-history.com/zaxbu/HIGFormer)

</div>
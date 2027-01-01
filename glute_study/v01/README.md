# GluteStudy v0.1 — 臀部多層有限要素モデルによる能動変形・受動振動の分離

本ディレクトリ（`glute_study/v01/`）は、二足移動時の臀部表面変位に含まれる複数の発生機構（骨盤剛体運動、股関節屈伸に伴う幾何学的筋変形、筋収縮による能動隆起・剛性上昇、深筋膜拘束、皮下脂肪の受動慣性追従、皮膚伸縮）を分離し、次期MuJoCo人体近似モデルの縮約パラメータ同定（`G6`）へ接続するための独立三次元FEM研究実験系である。

既存の `FlexStudy`（`v05`〜`v010` 胸部2D FEM）および `gait/v01`（P0/P1二足移動実験結果・学習済み重み・既存依存関係）には一切変更を加えず、完全に独立したディレクトリとして構成されている。

---

## 1. ディレクトリ構成

```text
glute_study/v01/
├── README.md                 # 本概要・再現実行手順
├── SPEC.md                   # 研究仕様書（H1〜H5, L0〜L3, G0〜G6, 変位分解規約, §9検査仕様）
├── REFERENCES.md             # 公開査読論文25編およびA〜D出典分類・測定条件台帳
├── config.yaml               # 形状・5領域分割・メッシュ階層・非混合物性セット・実験設定
├── requirements-lock.txt     # 実行環境バージョンロック（Python 3.12 / NumPy / SciPy / g++）
├── geometry/
│   └── glute_geometry.py     # 片側臀部3次元簡略解剖形状・骨格付着境界・5領域分類・38°筋線維場
├── materials/
│   └── constitutive.py       # A/B/C/D出典管理・非混合物性セット（SetA / SetB / L0 / P1対照）
├── meshes/
│   └── mesh_generator.py     # 適合筋膜界面を持つ構造化3D六面体（Hex8）および比較用四面体（Tet4）生成
├── solvers/
│   ├── fem3d_core.cpp        # C++ (-O3) 3D Total-Lagrangian Hex8-Fbar / Hex8-Full / Tet4 カーネル
│   └── fem3d_solver.py       # 静的平衡（G0）・固有値/有効質量（G1）・陰的Newmark粘弾性積分ソルバー
├── validation/
│   └── sanity_suite.py       # §9 必須10項目数値健全性検査スイート
├── experiments/
│   ├── run_stage1_g0_g1.py   # 第一段階 L0/L1 モデルによる G0・G1 CPU予備実験ランナー
│   └── plot_stage1_figures.py# 三面図・断面図・P1スペクトル・健全性・G0応力・G1固有モード描画
├── reduction/
│   └── effective_mass_preview.py # P1実測1 msスペクトル解析および方向別有効質量集計
├── results/                  # 再現可能なCSV・JSON数値結果
├── figures/                  # 第一段階可視化図版（PNG）
└── reports/
    └── STAGE1_REPORT.md      # 第一段階（項目1〜10）技術報告書・計算資源見積
```

---

## 2. 第一段階（Stage 1: G0・G1 CPU予備実験）再現手順

リポジトリルートから追加パッケージ導入なしでそのまま実行可能（初回実行時に `g++ -O3 -shared -fPIC` により `solvers/fem3d_core.cpp` が自動ビルドされる）：

```bash
# 1. §9 数値健全性検査（全10項目）の実行
PYTHONPATH=. python3 -m glute_study.v01.validation.sanity_suite

# 2. L0・L1モデルによる G0（静的1G重力平衡）・G1（固有値解析・自由減衰）予備実験
PYTHONPATH=. python3 -m glute_study.v01.experiments.run_stage1_g0_g1

# 3. 三面図・断面図・固有振動モード等の図版生成
PYTHONPATH=. python3 -m glute_study.v01.experiments.plot_stage1_figures
```

---

## 3. 進行管理ステータス

- **Stage 1（完了対象）**: 既存胸部FEM調査、文献・物性調査（`REFERENCES.md`）、ソルバー比較選定、3D簡略形状設計、`SPEC.md` 作成、§9数値健全性10項目検証、`L0`・`L1` による `G0`・`G1` CPU予備実験、可視化および `G2`〜`G6` 計算資源見積（`reports/STAGE1_REPORT.md`）。
- **Stage 2以降（結果確認後に着手）**: `G2`（股関節受動屈伸）、`G3`（能動筋収縮 `L3`）、`G4`（骨盤6自由度周期加振 `0.5–30/40 Hz`）、`G5`（P1軌道入力）、`G6`（MuJoCo縮約モデル同定と未学習波形検証）。

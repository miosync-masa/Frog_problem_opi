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
│   ├── mesh_generator.py     # Stage 1 適合筋膜界面 3D Hex8 / Tet4 メッシュ生成（凍結維持）
│   └── mesh_stage2.py        # Stage 2 二重節点（Split-Node）滑走界面・筋膜/皮膚膜・股関節境界メッシュ
├── solvers/
│   ├── fem3d_core.cpp        # C++ (-O3) Hex8-Fbar + L3異方性能動収縮 + C2張力場膜 + SO(3)滑走界面カーネル
│   ├── fem3d_solver.py       # Stage 1 G0・G1 ソルバー（凍結維持）
│   └── fem3d_stage2.py       # Stage 2 L2/L3 多層能動・滑走・6自由度厳密複素周波数応答・非線形陰的Newmarkソルバー
├── validation/
│   ├── sanity_suite.py       # §9 必須10項目数値健全性検査スイート
│   ├── test_stage1_invariants.py # Stage 1 数学的不変量単体テスト
│   └── test_stage2_invariants.py # Stage 2 勾配/接線対称・SO(3)回転不変・滑走2定義・非二重計上単体テスト
├── experiments/
│   ├── run_stage1_g0_g1.py   # Stage 1 L0/L1 モデルによる G0・G1 CPU予備実験（凍結維持）
│   ├── plot_stage1_figures.py# Stage 1 図版生成（凍結維持）
│   ├── run_stage2_stiffness_ratio_sensitivity.py # Stage 2 層間剛性比独立感度解析（分類D・2系列分離）
│   ├── run_stage2_g2_g3_factorial.py             # Stage 2 G2/G3 要因分離・機構別アブレーション・5領域3方向分解
│   ├── run_stage2_g4_periodic.py                 # Stage 2 G4 骨盤周期加振・2D応答マップ・人間vsP1素体分離
│   └── plot_stage2_figures_and_video.py          # Stage 2 図版4枚＋正面・側面・背面・断面4画面同期MP4動画生成
├── reduction/
│   └── effective_mass_preview.py # P1実測1 msスペクトル解析および方向別有効質量集計
├── results/                  # Stage 1（凍結保存）および Stage 2 CSV・JSON数値結果
├── figures/                  # Stage 1（凍結保存）および Stage 2 図版（PNG）・4画面同期動画（MP4）
└── reports/
    ├── STAGE1_REPORT.md      # 第一段階（G0・G1）技術報告書（凍結保存）
    └── STAGE2_REPORT.md      # 第二段階（L2・L3拡張およびG2〜G4実験）技術報告書
```

---

## 2. 第一段階（Stage 1: G0・G1 CPU予備実験 — 凍結保存済）再現手順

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

## 3. 第二段階（Stage 2: L2・L3拡張および G2〜G4 CPU実験）再現手順

```bash
# 1. Stage 1 + Stage 2 数学的不変量単体テスト（8項目）
PYTHONPATH=. python3 -m unittest glute_study.v01.validation.test_stage1_invariants glute_study.v01.validation.test_stage2_invariants -v

# 2. 層間剛性比（0.1〜10）独立感度解析（分類D：筋剛性固定系列 vs 脂肪剛性固定系列）
PYTHONPATH=. python3 -m glute_study.v01.experiments.run_stage2_stiffness_ratio_sensitivity

# 3. G2・G3 要因分離（2x2・機構分離アブレーション・皮膚非二重計上監査・5領域×3方向＋法線分解）
PYTHONPATH=. python3 -m glute_study.v01.experiments.run_stage2_g2_g3_factorial

# 4. G4 骨盤6自由度周期加振（2〜7 Hz重点2D応答マップ・人間移動 vs P1球形足素体条件の分離）
PYTHONPATH=. python3 -m glute_study.v01.experiments.run_stage2_g4_periodic

# 5. Stage 2 図版および 4画面（正面・側面・背面・断面）同期MP4動画の生成（要 ffmpeg）
PYTHONPATH=. python3 -m glute_study.v01.experiments.plot_stage2_figures_and_video
```

---

## 4. 進行管理ステータス

- **Stage 1（凍結完了: `061d49f`）**: 既存胸部FEM調査、文献・物性調査（`REFERENCES.md`）、ソルバー比較選定、3D簡略形状設計、`SPEC.md` 作成、§9数値健全性10項目検証、`L0`・`L1` による `G0`・`G1` CPU予備実験（`reports/STAGE1_REPORT.md`）。
- **Stage 2（完了対象）**: `L2`（深筋膜・皮膚張力場膜・ヒアルロン酸滑走界面・純粋皮下脂肪分離）・`L3`（筋線維受動異方性・能動収縮応力・活動依存剛性）拡張、層間剛性比独立感度解析（分類D）、`G2`・`G3` 要因分離と5成分表面運動分解、`G4` 周期加振二次元応答マップと人間移動/P1素体条件の分離、正面・側面・背面・断面4画面同期動画（`reports/STAGE2_REPORT.md`）。
- **Stage 3以降（承認待ち停止境界）**: `G5`（P1移動軌道入力）、`G6`（MuJoCo縮約モデル同定と未学習波形検証）、および全身移動学習 `P2`。

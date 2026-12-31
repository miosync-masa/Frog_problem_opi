# Gait Study v0.1 ｜ 胸部・臀部の可動性と二足歩行（素体 `B0` / P0・P0.1 力学検証 & P1 凍結制御器転移実験）

[研究趣旨](../README.md)、[実験仕様 v0.1](SPEC.md)、および [追加実験計画 P4〜P6](EXTENDED_PLAN.md) に基づく、素体 `B0`（Gymnasium `Humanoid-v5` / MuJoCo `4.2.0`）の条件生成（`M0`〜`M5`）、**P0 / P0.1（案C：慣性・可視化・衝突形状の3層分離）力学検証**、および **P1 本実験（`M1` 5シード学習・検証シード選出・`M0`〜`M5` 凍結制御器比較・同一トルク再生・`NatuPy` 1 ms 接続出力）** の再現パッケージです。

## ファイル構成

| パス | 内容 |
|---|---|
| `SPEC.md` | 実験仕様 v0.1（条件 `M0`〜`M5`、物理定数、観測定義、P0 合格条件、P1/P2 評価指標） |
| `ANTIGRAVITY.md` | P0 作業指示書 |
| `EXTENDED_PLAN.md` | 追加実験計画 P4〜P6（ハイヒールと履き替え、関節出力余裕、発熱・休憩） |
| `P0_REPORT.md` | P0 初版力学検証報告書（保存証拠：数値は `results/p0_baseline/` に凍結保持） |
| `P0_1_REPORT.md` | **P0.1 検証報告書**（案C 臀部扁平楕円体による初期貫通解消・P0 回帰試験 `575/575 PASS`） |
| `P1_SPEC.md` | **P1 学習・評価仕様書 v1.2**（62次元観測、報酬、検証シード選出、実滑り分離、同時刻交互作用、`NatuPy` 1 ms 出力仕様） |
| `P1_SMOKE_REPORT.md` | P1 スモーク試験報告書（`seed=0`・25更新・`204,800` 制御ステップ・証拠保持、重み流用なし） |
| `P1_REPORT.md` | **P1 本実験報告書**（`M1` 5シード各 `1,221` 更新完走、`M0`〜`M5` 全 300 試行評価、同一トルク再生、`NatuPy` 1 ms 接続出力） |
| `requirements-lock.txt` | Python 3.12 固定依存関係（MuJoCo `4.2.0` / Gymnasium `1.4.0` / PyTorch ほか） |
| `config.yaml` | 系列 `gait-v01`（素体 `B0`）の単一設定ファイル（案C 3層分離、`1 ms × 15` 制御周期、`contact_cost_weight = 0.0`） |
| `generate_models.py` | 素体 `B0` XML 検証・メタデータ抽出・`models/M0.xml`〜`M5.xml` 生成 |
| `observables.py` | 条件不変 62 次元観測・17 次元駆動、`1 ms` 接触力積＋球形足接触点接線方向実滑り記録器、重心まわり取付反力モーメント計測 |
| `natupy_export.py` | `NatuPy` 接続用 `1 ms`（`1000 Hz`）胸郭位置・姿勢・固有加速度・角速度・角加速度および左右上腕姿勢レコーダ |
| `gait_env.py` | 単一・並列 PPO 環境ラッパ（`SingleGaitEnv`, `SubprocGaitVecEnv`）、歩行候補判定、134 ステップ開ループ同一トルク再生 |
| `ppo_train.py` | `M1` PPO 学習・60更新ごと原子的保存・検証専用シード `50..54` 代表選出・立位停滞監視ランナー |
| `p1_evaluate.py` | 凍結 `M1` 代表チェックポイントの `M0`〜`M5` 全条件対評価（300閉ループ試行＋30開ループ再生＋`NatuPy` 1 ms 出力） |
| `verify_p0.py` | P0 全項目回帰検査 ＋ P0.1 案C 楕円体候補比較・初期貫通ゼロ・1 ms 力積検査（`575/575 PASS`） |
| `verify_p1_eval.py` | P1 評価改修 5 項目（純転がり vs 滑走、`NaN` 分離、同一トルク交互作用、検証シード遮断、`NatuPy` 1 ms）＋軌道不変性試験（`6/6 PASS`） |
| `plot_static_views.py` | P0 / P0.1 三面静止配置図・自由減衰波形・案C クリアランス比較図の作図 |
| `plot_p1.py` | P1 本学習5シード推移図・`M0`〜`M5` 凍結制御器転移比較図・反力モーメント／同一トルク交互作用／`NatuPy` 1 ms 波形図の作図 |

## 新規環境からの再現手順

Python 3.12 環境（Linux、日本語表示には `Noto Sans CJK JP` フォント推奨）で、リポジトリルートから以下を実行します。既存の FlexStudy 系列（ルートの `requirements.txt`）を壊さないよう、仮想環境の利用を推奨します。

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r gait/v01/requirements-lock.txt

# 1. P0 / P0.1 モデル生成・力学回帰検査 (575/575 PASS) と P1 評価系単体試験 (6/6 PASS)
python gait/v01/generate_models.py
python gait/v01/verify_p0.py
python gait/v01/verify_p1_eval.py
python gait/v01/plot_static_views.py

# 2. P1 本学習（M1, seed=0..4, 各 1,221 更新 = 10,002,432 制御ステップ）
for s in 0 1 2 3 4; do
  python gait/v01/ppo_train.py --mode full --seed "$s" --condition M1 --out-dir "gait/v01/results/p1_M1_seed${s}"
done

# 3. 検証選出済み凍結制御器による M0..M5 全評価・NatuPy 1 ms 出力・P1 作図
python gait/v01/p1_evaluate.py
python gait/v01/plot_p1.py
```

## 主な生成先一覧

- `models/M0.xml` 〜 `models/M5.xml` — 素体 `B0` 全身歩行用の浮遊基部 MuJoCo XML（案C 3層分離、主比較の追加形状衝突 OFF）
- `results/p0_baseline/` — P0 初版（半径 `78 mm` 単一球時点、コミット `66cf5b3`）の凍結基準データ一式
- `results/p0_summary.csv`, `results/p0_checks.csv`, `results/p01_*.csv` — P0 / P0.1 力学検証データ（`575 / 575 PASS`）
- `results/p1_smoke_seed0/` — P1 スモーク試験（25更新、コミット `6398ca3`）の凍結証拠データ一式
- `results/p1_eval_verification.json` — P1 評価改修 5 項目および軌道ビット不変性（`6 / 6 PASS`）の検証記録
- `results/p1_colab_cu_accounting.json` — Colab Pro+ `T4 High-RAM` における 5 シード学習の CU 消費実績（`26.54 / 30.00 CU`）
- `results/p1_M1_seed0/` 〜 `results/p1_M1_seed4/` — 各学習シードの学習推移 CSV、検証シード `50..54` 選出表、`M1` 本評価・同一トルク再生 CSV、メタデータ JSON（`.pt` 重みは `.gitignore` 除外）
- `results/p1_eval/` — `M0`〜`M5` 全 300 閉ループ試行 CSV、シード内集約表、条件別要約表、定常区間同一トルク再生・同時刻骨盤交互作用 CSV、`NatuPy` 1 ms スキーマ＆マニフェスト JSON、`M4` 定常 1 秒抜粋 CSV
- `figures/p1_training_5seeds_curves.png`, `figures/p1_cross_condition_transfer.png`, `figures/p1_moments_openloop_and_natupy.png` — P1 本実験検証図一式

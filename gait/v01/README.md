# Gait Study v0.1 ｜ 胸部・臀部の可動性と二足歩行（素体 `B0` / P0・P0.1 検証 & P1 仕様案）

[研究趣旨](../README.md)、[実験仕様 v0.1](SPEC.md)、および [追加実験計画 P4〜P6](EXTENDED_PLAN.md) に基づく、素体 `B0`（Gymnasium `Humanoid-v5` / MuJoCo CPU）の条件生成（`M0`〜`M5`）、**P0 / P0.1（案C：慣性・可視化・衝突形状の3層分離）力学検証**、および **P1 学習仕様案** の再現パッケージです。

## ファイル構成

| パス | 内容 |
|---|---|
| `SPEC.md` | 実験仕様 v0.1（条件 `M0`〜`M5`、物理定数、観測定義、P0 合格条件） |
| `ANTIGRAVITY.md` | P0 作業指示書 |
| `EXTENDED_PLAN.md` | 追加実験計画 P4〜P6（ハイヒールと履き替え、関節出力余裕、発熱・休憩） |
| `P0_REPORT.md` | P0 初版力学検証報告書（保存証拠：数値は `results/p0_baseline/` に凍結保持） |
| `P0_1_REPORT.md` | **P0.1 検証報告書**（案C 臀部扁平楕円体による初期貫通解消・P0 回帰試験 `575/575 PASS`） |
| `P1_SPEC.md` | **P1 学習仕様案**（62次元固有受容観測、報酬関数、初期化、終了条件、1,000万ステップ予算、評価法、Colab Pro+ GPU 見積） |
| `requirements-lock.txt` | Python 3.12 固定依存関係（MuJoCo CPU / Gymnasium ほか） |
| `config.yaml` | 系列 `gait-v01`（素体 `B0`）の単一設定ファイル（案C 3層分離、`1 ms × 15` 制御周期、`contact_cost_weight = 0.0`） |
| `generate_models.py` | 素体 `B0` XML 検証・メタデータ抽出・`models/M0.xml`〜`M5.xml` 生成 |
| `observables.py` | 条件不変の観測・駆動インターフェース、`1 ms` 物理ステップ単位の接触力・力積記録器（`PhysicsStepContactRecorder`）、運動学計測関数 |
| `verify_p0.py` | P0 全項目回帰検査 ＋ P0.1 案C 楕円体候補比較・初期貫通ゼロ・1 ms 力積検査（刻み幅 `1 ms` / `0.5 ms`） |
| `plot_static_views.py` | 直立基準姿勢の正面・側面・上面図、自由減衰・反作用波形図、および案C 臀部クリアランス比較図の作図 |

## 新規環境からの再現手順

Python 3.12 環境（Linux CPU、日本語表示には `Noto Sans CJK JP` フォント推奨）で、リポジトリルートから以下を実行します。既存の FlexStudy 系列（ルートの `requirements.txt`）を壊さないよう、仮想環境の利用を推奨します。

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r gait/v01/requirements-lock.txt

cd gait/v01
python generate_models.py
python verify_p0.py
python plot_static_views.py
```

## 生成先一覧

- `models/M0.xml` 〜 `models/M5.xml` — 素体 `B0` 全身歩行用の浮遊基部 MuJoCo XML（案C 3層分離、主比較の追加形状衝突 OFF）
- `results/p0_baseline/` — P0 初版（半径 `78 mm` 単一球時点、コミット `66cf5b3`）の凍結基準データ一式
- `results/base_humanoid_meta.json` — 素体 `B0` XML ハッシュ、ボディ・関節・アクチュエータ一覧、足首 0 自由度の解釈制約、肩外転・股関節外旋・足先前方軸の定義
- `results/p0_summary.csv` — P0 回帰＋P0.1 案C 検査区分ごとの合否集計と最大誤差（`575 / 575 PASS`）
- `results/p0_checks.csv` — 全 575 個別検査レコード
- `results/p01_option_c_candidates.csv` — 案C 臀部衝突楕円体 6 候補の形状変更量・直立隙間・股伸展接触角・慣性無影響の比較表
- `results/p01_glute_clearance_curve.csv` — 股関節矢状面角度（`-45°`〜`+20°`）に対する臀部―大腿表面間クリアランス曲線
- `results/p0_static_properties.csv` — `M0`〜`M5` の総質量・全身重心・剛体化全身慣性テンソル比較（P0 基準値と完全一致）
- `results/p0_geometry_clearance.csv` — 直立基準姿勢 `qpos0` における衝突形状と素体形状の表面間クリアランス
- `results/p0_zero_input.csv` — ゼロ入力落下試験の接地・`1 ms` 積算鉛直力積・自然転倒判定・健全性記録
- `figures/static_orthographic.png`, `view_front.png`, `view_side.png`, `view_top.png` — 三面静止配置図（破線：P0 参照球、実線：案C 衝突形状）
- `figures/p0_dynamics_verification.png` — 自由減衰および無重力浮遊反作用の時系列回帰検証図
- `figures/p01_option_c_clearance.png` — 案C 臀部同心扁平楕円体による初期貫通解消と股関節角度別クリアランス比較図

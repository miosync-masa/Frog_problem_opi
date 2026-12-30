# Gait Study v0.1 ｜ 胸部・臀部の可動性と二足歩行（P0 力学検証）

[研究趣旨](../README.md) および [実験仕様 v0.1](SPEC.md) に基づく、全身二足モデル（Gymnasium `Humanoid-v5` / MuJoCo CPU）の条件生成（`M0`〜`M5`）および **P0 力学検査** の再現パッケージです。P0 では歩行学習や見栄えの評価は行わず、質量・重心・全身慣性の一致、予圧平衡、自由減衰応答、時間刻み感度、無重力浮遊基部での親ボディ反作用と運動量保存、衝突ビット選択性、およびゼロ入力時の数値健全性を検証します。

## ファイル構成

| パス | 内容 |
|---|---|
| `SPEC.md` | 実験仕様 v0.1（条件 `M0`〜`M5`、物理定数、観測定義、P0 合格条件） |
| `ANTIGRAVITY.md` | P0 作業指示書 |
| `requirements-lock.txt` | Python 3.12 固定依存関係（MuJoCo CPU / Gymnasium ほか） |
| `config.yaml` | 系列 `gait-v01` の単一設定ファイル（条件表・質量・周波数・減衰・接触マスク・検査閾値） |
| `generate_models.py` | 素体 `Humanoid-v5` XML 検証・メタデータ抽出・`models/M0.xml`〜`M5.xml` 生成 |
| `observables.py` | 素体関節名で統一した条件不変の観測・駆動インターフェースおよび運動学計測関数 |
| `verify_p0.py` | `SPEC.md` §5 全項目の自動検査（刻み幅 `1 ms` / `0.5 ms`）および結果 CSV 出力 |
| `plot_static_views.py` | 直立基準姿勢の正面・側面・上面図および自由減衰・反作用応答波形の作図 |
| `P0_REPORT.md` | P0 力学検証報告書（集計、最大誤差、関節軸報告、初期貫通診断、次工程の判断事項） |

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

上記コマンドにより、`gait/v01/` 配下の以下のファイルが生成（再実行時は上書き更新）されます。

- `models/M0.xml` 〜 `models/M5.xml` — 全身歩行用の浮遊基部 MuJoCo XML（親固定なし、主比較の追加形状衝突 OFF）
- `results/base_humanoid_meta.json` — 素体 XML の SHA-256、ボディ・関節・アクチュエータ一覧、肩外転・股関節外旋・足先局所前方軸の定義
- `results/p0_summary.csv` — `SPEC.md` §5 の検査区分ごとの合否集計と最大誤差（短い結果表）
- `results/p0_checks.csv` — 全個別検査レコード（条件・左右・軸・刻み・期待値・観測値・誤差・単位・閾値・判定）
- `results/p0_static_properties.csv` — `M0`〜`M5` の総質量・全身重心・剛体化全身慣性テンソル比較
- `results/p0_geometry_clearance.csv` — 直立基準姿勢 `qpos0` における追加球と素体形状の表面間クリアランス（初期貫通検査）
- `results/p0_zero_input.csv` — ゼロ入力落下試験の接地・自然転倒判定・健全性記録（歩行結果には含めない）
- `results/p0_sample_traces.csv` — 作図用の自由減衰・浮遊反作用の代表時系列データ
- `results/p0_run_info.json` — シード、実行時間、総判定サマリー
- `figures/static_orthographic.png` — 親座標（胸郭・骨盤）と各質点中心・全身重心を示す三面図（正面・側面・上面）
- `figures/view_front.png`, `figures/view_side.png`, `figures/view_top.png` — 個別の正面図・側面図・上面図
- `figures/p0_dynamics_verification.png` — MuJoCo 時系列による自由減衰（`1 ms` / `0.5 ms`、`M4` / `M5`）および浮遊反作用プロット

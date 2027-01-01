# P0.5 股関節パラメータ独立生成器（接触非依存幾何検査・P1統合仕様）

## 1. 来歴（Git分岐来歴とP0.1 Option Cモデル仕様の分離）

### 1.1 Git分岐・コミット来歴
- **P0.1 Option C 確立コミット**：`541336216233e4478b4ff0ffbf56eba39cd1f725`（`gait/pilot-01`）
- **P1完了基準コミット**：`92ecea3a8d66d67e471f8b4e66e18c107639f88e`（当時 `gait/p0-implementation` 先端；上記 P0.1 Option C を継承し P1 本学習・M0〜M5 評価を完了した状態）
- **P0.5 初回実装（独立監査元）**：`gait/body-variants-carbon` @ `827b506cc13ac48f059d9bf51ab7f0b1c825c8f7`（`92ecea3` から分岐）
- **P0.5 修正・再監査ブランチ**：`gait/p05-carbon-fixes`（監査元 `827b506cc13ac48f059d9bf51ab7f0b1c825c8f7` から分岐。監査元ブランチ・既存 `models/M0.xml`〜`M5.xml`・既存 P0/P1 学習および評価成果物は上書きせず完全保持）

### 1.2 基準XMLの物理・形状仕様（B0素体 ＋ P0.1 Option C 3層分離）
`models/M0.xml`〜`M5.xml`（および `generate_models.py` の `build_condition_xml()` 出力）は以下の仕様を持つ。
- **B0素体**：Gymnasium `Humanoid-v5`（足首関節なし・半径 `0.075 m` 球形足）。上流 `Humanoid-v5` 由来の既存左右差2箇所（`left_hip_y` vs `right_hip_y` の `dof_armature = 0.010 vs 0.008`、`left_knee` vs `right_knee` の `jnt_stiffness = 1.0 vs 0.0`）は変更せずそのまま保持する。
- **P0.1 Option C 3層分離（`M1`〜`M5`）**：
  1. **慣性層（`<inertial>`）**：片側質量 `0.50 kg`、取付原点（臀部 `[-0.10, ±0.095, 0.0] m`、胸部 `[0.09, ±0.09, 0.03] m`）、主慣性モーメント `0.0012168 kg·m²` を厳密固定。
  2. **可視専用層（`*_vis`, `group=1`, `contype=0, conaffinity=0`）**：半径 `0.078 m` の参照球（物理・幾何貫通検査から除外）。
  3. **衝突・クリアランス評価形状層（`*_geom`, `group=2`）**：胸部は半径 `0.078 m` 球、臀部は同心扁平楕円体 `0.039 × 0.078 × 0.095 m`（立位臀部–大腿クリアランス `+3.8318 mm`）。

---

## 2. 変換パラメータ仕様

- `hip_width_m`：左右股関節中心間距離 `[m]`（基準 `0.20 m`）。`left_thigh` / `right_thigh` 原点の `Y` 座標（`±hip_width_m / 2`）のみを左右対称に変更する。骨盤カプセル（`butt`）外形および臀部取付位置は固定。結果として足初期位置と全身拘束慣性（$I_{xx}, I_{zz}$）が平行軸の定理に従って変化する。現行形状における非干渉推奨目安は **`0.17〜0.32 m`**（範囲外は警告を出し、実貫通が生じた場合のみ拒否）。
- `hip_x`, `hip_y`, `hip_z`：左右股関節の各軸に対して `range_deg` `[min, max]`（0°を含む度単位）、`stiffness` `[Nm/rad]`、`damping` `[Nm·s/rad]`、`gear`（モーター伝達倍率 `> 0`）を他のパラメータへ一切波及させずに独立指定できる。生理学的な筋可動域・筋力を直接表すものではない。

---

## 3. 接触非依存幾何検査（A）およびP1素体伝播（B）

### 3.1 `body_variants.check()` の検査項目
- **`mj_geomDistance` による接触設定非依存クリアランス検査**：`contype=0, conaffinity=0` の臀部–大腿・胸部–上腕・左右負荷間・左右下肢間を含め、可視専用形状（`*_vis`）と床（`floor`、別枠判定）および明示的に名前と構造理由を登録した **設計上の取付・関節重複15対（`DESIGN_OVERLAP_EXCLUSIONS`）** を除く全ペアを検査する。親子関係や同一ボディによる一括除外は行わない。
- **2系統初期姿勢検査**：
  1. 空中基準姿勢 `aerial_qpos0`（`z_root = 1.40 m`）＋無入力15物理ステップ
  2. P1接地開始姿勢 `p1_grounded_touchdown`（`z_root = UPRIGHT_TOUCHDOWN_ROOT_Z_M = 1.293 m`、膝 `0°`）および `p1_grounded_reset`（`z_root = 1.293 m`、膝 `-2.5°`）＋無入力15物理ステップ（実際の両足床接触・正の床反力発生を確認）
- **明示許容誤差**：非除外ボディ間 `GEOM_PENETRATION_TOL_M = -1.0e-6 m`（`-0.001 mm`）、接地足–床 `FLOOR_PENETRATION_TOL_M = -1.0e-4 m`（`-0.100 mm`）、非足部–床最小クリアランス `+0.020 m`（空中姿勢では全形状 `+0.050 m`）。非有限値または MuJoCo 警告は即失敗とする。

### 3.2 P1環境・学習・評価への統合と取り違え防止
- `SingleGaitEnv` は `build_condition_xml()` の直後・`MjModel.from_xml_string()` の直前に一度だけ `variant()` を適用する。未指定（`None`）および空辞書（`{}`）では従来の `B0` XML・固定入力軌道とビット完全一致する。非標準素体はコンパイル前に上記 `check()` を通過し、直接姿勢初期化（`reset_direct_joint_pose` / `reset(perturbation=...)`）でも貫通姿勢を拒否する。
- チェックポイント保存時に `body_variant_id`、正規化 `body_spec`、`train_condition`、`train_xml_sha256` を記録する。これらを持たない旧チェックポイントは従来 `B0`（`baseline`, `{}`）として扱い、`train_body_provenance = "legacy_unrecorded_assumed_B0"` と明記する。
- **Strict（既定）**：保存素体を自動復元し、明示指定との不一致を拒否する。`train_xml_sha256` は学習時のM条件と生成設定で照合するため、同一素体での `M0`〜`M5` 条件間評価を妨げない。
- **Transfer（`--allow-body-transfer` 明示時のみ）**：別素体での評価を許可し、学習元と評価先の `ID / spec / M条件 / XML SHA-256` を分離記録する（学習元ファイルは変更しない）。

---

## 4. 実行・再現コマンド（`gait/v01` ディレクトリ）

```sh
# 単体・反例・P1統合テスト（10件）
python3 -B test_body_variants.py -v

# 4素体（baseline / wide / rom / both）× M0〜M5 の静的出力とmanifest生成
python3 -B body_variants.py /tmp/p05_baseline
python3 -B body_variants.py /tmp/p05_wide --spec '{"hip_width_m":0.22}'
python3 -B body_variants.py /tmp/p05_rom  --spec '{"hip_x":{"range_deg":[-25,10]}}'
python3 -B body_variants.py /tmp/p05_both --spec '{"hip_width_m":0.22,"hip_x":{"range_deg":[-25,10]}}'

# P0回帰（575項目）・P1評価回帰（6項目）・P0.5再監査スイート一式
python3 -B verify_p0.py
python3 -B verify_p1_eval.py
python3 -B verify_p05.py
```

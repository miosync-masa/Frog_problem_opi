# SPEC.md — GluteStudy v0.1 研究仕様書
**臀部多層有限要素モデルによる能動変形・受動振動の分離**  
*(Separation of Active Deformation and Passive Vibration via a Multi-Layer Gluteal Finite Element Model)*

---

## 1. 研究背景と問題設定

先行する二足移動実験（`gait/v01` P1）では、B0素体（MuJoCo `Humanoid-v5` 準拠）の胸部および臀部に同一の粘弾性パラメータを持つ対照付加質量（片側 $0.50\ \mathrm{kg}$、両側計 $1.00\ \mathrm{kg}$）を配置し、凍結制御器下で全身運動との動的連成を評価した。胸部・臀部同時可動条件（`M4`）におけるP1実測値は以下の通りであった：

| 評価指標（P1 `M4`, 本評価50エピソード平均） | 胸部（Chest） | 臀部（Glute, 人工対照） |
| :--- | :---: | :---: |
| 変位RMS | $38.48\ \mathrm{mm}$ | $31.97\ \mathrm{mm}$ |
| 最大変位 | $80.17\ \mathrm{mm}$ | $66.64\ \mathrm{mm}$ |
| 上下変位幅（中央95%区間） | $65.94\ \mathrm{mm}$ | $70.84\ \mathrm{mm}$ |

しかし、P1の臀部モデルは「同一物性・同一質量を与えた際に配置位置と骨格運動入力の違いだけでどれだけ応答が変わるか」を検査するための**人工対照**であり、人体臀部組織の解剖構造・物性を同定したものではない。

実際の人体臀部における体表運動 $\mathbf{x}_s(t)$ には、力学的に起源の異なる以下の6機構が重畳している：
1. **骨盤の剛体並進・回旋**（$\mathbf{x}_p(t),\ R_p(t)$）
2. **股関節角度変化に伴う筋組織の幾何学的変形**（大腿骨回旋に伴う大臀筋の伸長・短縮と厚み変化）
3. **筋収縮に伴う能動的隆起と内部剛性上昇**（大臀筋活動度 $a(t)$ による繊維短縮・横膨張・せん断剛性急増）
4. **深筋膜（臀筋膜・大腿筋膜）による拘束と張力伝達**
5. **皮下脂肪層の慣性による受動的追従・遅延振動**
6. **皮膚の面内伸縮による外表面形状拘束**

これらを単一の受動ばね・マス系へ無批判に押し込めると、股関節運動や筋収縮による系統的な形状変化（Soft Tissue Artifact の幾何学的・能動的成分）まで「受動的な揺れ」と誤認する危険がある。本研究では、次期MuJoCo人体近似モデルの設計に先立ち、独立した三次元多層有限要素（FEM）実験系を構築して上記機構を定量的に分離する。

---

## 2. 検証仮説（H1〜H5）と科学的中立性規約

本研究は以下の5仮説を**反証可能な形式**で検証する。**仮説と逆の数値結果が得られた場合も、同等に有効な研究成果としてそのまま報告し、期待する方向に物性値や境界条件を調整することを厳禁とする。**

- **H1（筋形状変化の寄与）**: 臀部の見かけ上の表面変位（骨盤座標系内での全変位 $\mathbf{u}_s$）には、受動慣性振動だけでなく、股関節運動および筋収縮に伴う筋組織・支持面の形状変化成分 $\mathbf{u}_m$ が有意に含まれる。
- **H2（筋膜基準の脂肪相対変位）**: 筋膜表面（深層筋外表面）に対する皮下脂肪層の相対変位 $\mathbf{u}_f$ のRMSは、層間剛性比や拘束条件によって臀部全体の表面変位 $\mathbf{u}_s$ のRMSより小さくなり得る（逆に、表層脂肪が深層筋より大幅に柔軟な物性系では増幅し得るかも併せて検証する）。
- **H3（筋活動剛性による固有振動数・伝達特性変化）**: 大臀筋の能動活動に伴うせん断剛性上昇は、臀部受動振動の固有振動数および骨盤加振から体表への周波数応答関数（FRF）を変化させる。
- **H4（内部組織構成と骨格伝達反力）**: 同じ総質量・同じ外形輪郭であっても、内部組織の層構成（均質単層 vs 筋・脂肪二層 vs 筋膜拘束・活動筋）によって骨盤および大腿骨への伝達反力・反力モーメントが変化する。
- **H5（有効振動質量の依存性）**: 臀部の動的有効振動質量 $M_{\mathrm{eff}}$ は定数ではなく、加振方向（前後・左右・上下）、周波数 $\omega$、および筋活動状態 $a$ に依存し得る。

### 2.1 厳守すべき禁止事項（§11）
1. 臀部の揺れが胸部の半分等になるような恣意的パラメータ調整の禁止。
2. 期待する骨格反力低減を得るための物性値調整の禁止。
3. 表面変位をすべて受動振動として扱う解釈の禁止。
4. 能動収縮が系に投入する機械的仕事 $W_{\mathrm{act}}$ の無視の禁止。
5. 人体実測と未照合の簡略モデルを「人体実証済み」として扱う表現の禁止。
6. 既存の `FlexStudy`（`v05`〜`v010`）および `gait/v01`（P0/P1結果・重み・依存関係）の変更・上書き禁止。
7. 独断での大規模GPU計算および `P2` 強化学習の開始禁止（第一段階完了後に停止し確認を待つ）。

---

## 3. 既存胸部FEM（`FlexStudy`）調査とソルバー選定

### 3.1 既存胸部FEM（`v05`〜`v010`）の調査結果と再利用方針

リポジトリ内の既存胸部FEM実装（`v061`、`v08/fem.py`、`v081/tangent.py`、`v09/study.py`、`v010/model.py`、`v010/time.cpp`）を精査し、以下の手法・指標の再利用性と3次元拡張上の課題を特定した。

| 項目 | 既存 `FlexStudy`（`v08`〜`v010`）の実装 | `GluteStudy v0.1` での再利用・拡張方針 |
| :--- | :--- | :--- |
| 運動学的定式化 | 2次元平面応力・3節点定ひずみ三角形（CST）、Total-Lagrangian 有限ひずみ | **3次元 Total-Lagrangian 8節点六面体（`Hex8-Fbar`）** へ拡張 |
| 静的平衡ソルバー | 解析的勾配＋疎接線剛性行列 $\mathbf{K}_T$、Levenberg-Marquardt対角シフト＋Armijo直線探索＋再帰的荷重二分法（`v08/fem.py`） | **完全継承**（1G重力平衡 `G0` で機械精度レベルの力平衡を達成） |
| 膜要素（皮膚・Cooper靱帯） | 引張のみ負担する1次元線要素 $\frac{1}{2} S A_0 \max(\lambda-1,0)^2$（`v08`〜`v010`） | **`L2`・`L3` にて3次元表面膜要素（引張負担異方性膜）として継承** |
| 固有値・有効質量解析 | 1G平衡点周りの一般化固有値問題 $\mathbf{K}_T \boldsymbol{\phi}_k = \omega_k^2 \mathbf{M}\boldsymbol{\phi}_k$（`eigsh`）、方向別モーダル有効質量 $M_{\mathrm{eff},k,\alpha} = (\boldsymbol{\phi}_k^\top \mathbf{M}\mathbf{d}_\alpha)^2$、MAC行列（`v081/tangent.py`, `v09/study.py`） | **3次元3並進・3回転方向へ拡張して完全再利用**（`G1`・`G4`・`G6`） |
| エネルギー分解・高速積分 | 運動エネルギーの並進・回転・内部変形分離（`v09/study.py`）、`g++ -O3 -shared -fPIC` C++カーネル＋`ctypes`（`v010/time.cpp`） | **完全継承＋拡張**：組織別エネルギー、粘弾性散逸 $W_{\mathrm{diss}}$、能動仕事 $W_{\mathrm{act}}$、陰的Newmark-$\beta$ 積分を追加 |
| 2D版で未検証だった課題 | `v061/README.md` に明記の通り、2D平面応力では3次元準非圧縮（$\nu \to 0.495$）の**体積ロッキング（volumetric locking）**が顕在化しない | 3D一次四面体（`Tet4`）や完全積分六面体（`Hex8-Full`）では深刻なロッキングが生じるため、**$\bar{\mathbf{F}}$（F-bar）選択的低減六面体要素**を導入し、§9単体試験で非ロッキング性を定量実証する |

### 3.2 FEMソルバー候補の比較と選定（§12.3）

| 候補ソルバー | 長所 | 短所・環境適合性 | 判定 |
| :--- | :--- | :--- | :---: |
| 1. `FEniCSx` (`dolfinx`) | UFL自動微分により任意構成則の記述が容易 | MPI / PETSc / Basix 等の大規模システム依存が未導入；接触滑走・MuJoCo連成時の細粒度制御が重い | 不採用 |
| 2. `FEBio` | 生体軟部組織・能動筋・接触の標準C++ソルバー | 実行バイナリ未導入；Pythonからの解析的接線剛性抽出・固有値モーダル有効質量算出の自動化が煩雑 | 不採用 |
| 3. `scikit-fem` | 純Python/SciPyで軽量 | 環境に未導入（既存依存不変更原則に抵触）；3D有限ひずみ $\bar{\mathbf{F}}$ 粘弾性陰的積分のC++高速化が別途必要 | 不採用 |
| 4. **`FlexStudy-3D` 自作エンジン**（`Python/SciPy` + `g++ -O3` C++ `Hex8-Fbar`） | 既存環境（`numpy 2.6`, `scipy 1.18`, `g++`）のみで**外部追加依存ゼロ**；既存 `FlexStudy` と評価指標・コード構造が1対1対応；解析的対称接線剛性 $\mathbf{K}_T$ による厳密な `eigsh` 固有値解析と高速陰的時間積分を両立 | 要素定式化と接線剛性の自前検証が必須（§9の10項目数値健全性検査および解析解・有限差分勾配照合で完全担保） | **採用** |

---

## 4. 三次元簡略解剖モデル設計と段階的複雑化（L0〜L3）

### 4.1 座標系と片側臀部基準ジオメトリ（`geometry/`）

MuJoCo `B0` 素体の骨盤ローカル右手座標系 $\mathcal{F}_p$ と一致させる（初期モデルは**右側片側臀部**）：
- 原点 $\mathbf{x}_p = (0,0,0)$: 骨盤基準原点
- $+X$: 前方（Anterior） ／ **$-X$: 後方（Posterior、臀部隆起方向）**
- $+Y$: 内側・左方（Medial） ／ **$-Y$: 外側・右方（Lateral、右臀部は $y \in [-0.152, -0.012]\ \mathrm{m}$）**
- $+Z$: 上方・頭側（Superior/Cranial） ／ **$-Z$: 下方・尾側（Inferior/Caudal、$z \in [-0.090, +0.085]\ \mathrm{m}$）**
- 立位重力加速度: $\mathbf{g} = (0, 0, -9.81)\ \mathrm{m/s^2}$
- 右股関節回転中心: $\mathbf{x}_{\mathrm{hip}} = (0.000, -0.085, -0.045)\ \mathrm{m}$

媒介変数 $(u, v, w) \in [-1, 1] \times [-1, 1] \times [0, 1]$ による構造化曲線六面体メッシュ（`meshes/`）を採用する：
- $w = 0$（深部骨格支持面 $\Gamma_{\mathrm{bone}}$）: 後腸骨翼・仙骨外縁から大転子後方へ湾曲する剛体支持面。解剖学的に以下の2領域へ分割する：
  - **骨盤付着領域（`pelvis_attachment`, 約69%）**: 後腸骨・仙骨・仙結節部（骨盤剛体に固定）。
  - **大腿骨近位・外側遠位付着領域（`femur_attachment`, 約31%）**: 大腿骨殿筋粗面〜大転子後方基部（`G0`・`G1` 立位では股関節角 $q_{\mathrm{hip}}=0^\circ$ で静止、`G2` 以降で $\mathbf{x}_{\mathrm{hip}}$ 周りの回転変位を付与。両領域の伝達反力 $\mathbf{F}_p, \mathbf{F}_{\mathrm{fem}}$ とモーメント $\mathbf{M}_p, \mathbf{M}_{\mathrm{fem}}$ を常時独立に積分記録）。
- $w \in [0, \eta_m(u,v)]$（深層：大臀筋層 $\Omega_m$）: 中央ピーク厚 $38\ \mathrm{mm}$、辺縁テーパ厚 $11\ \mathrm{mm}$（`medium` メッシュ積分片側体積 $558.6\ \mathrm{cm}^3$、質量 $0.592\ \mathrm{kg}$；Ward et al. 2009 / Linder-Ganz et al. 2007 整合）。
- $w = \eta_m(u,v)$（層境界節点面：深筋膜・臀筋膜面 $\Gamma_{\mathrm{fascia}}$）: 要素を跨がない適合節点界面。
- $w \in [\eta_m(u,v), 1]$（表層：皮下脂肪層 $\Omega_f$）: 中央厚 $24\ \mathrm{mm}$、下部殿溝付近ピーク約 $27\text{--}29\ \mathrm{mm}$、辺縁 $9\ \mathrm{mm}$（片側体積 $481.0\ \mathrm{cm}^3$、質量 $0.447\ \mathrm{kg}$；合計片側軟部組織質量 $1.039\ \mathrm{kg}$、皮膚外表面積 $297.5\ \mathrm{cm}^2$）。
- $w = 1$（外表面：皮膚表面 $\Gamma_{\mathrm{skin}}$）。

### 4.2 臀部5領域分割規約（§7 局所運動差の評価）

外表面 $\Gamma_{\mathrm{skin}}$（および1対1対応する筋膜面 $\Gamma_{\mathrm{fascia}}$）を $(u, v)$ 平面上で互いに排他的かつ網羅的な5領域へ分割する：
1. **中央（`central`）**: $(u/0.48)^2 + (v/0.48)^2 \le 1$（大臀筋筋腹中央の最大隆起部）
2. **上部（`superior`）**: 中央楕円外かつ $v > |u|$（腸骨稜側・上部線維領域）
3. **下部（`inferior`）**: 中央楕円外かつ $v < -|u|$（殿溝・坐骨結節側・下部脂肪厚領域）
4. **内側（`medial`）**: 中央楕円外かつ $u \le -|v|$（仙骨・殿裂側起始領域）
5. **外側（`lateral`）**: 中央楕円外かつ $u \ge |v|$（大転子・腸脛靱帯移行側領域）

### 4.3 段階的モデル階層（L0〜L3）

| モデル | 層・構造構成 | 主目的・検証対象 | 実装段階 |
| :---: | :--- | :--- | :---: |
| **L0** | 同一外形・同一総質量・体積平均剛性を持つ**均質単層モデル**（同一メッシュ使用） | 多層化効果を切り分けるための厳密対照基準（メッシュ差ゼロ） | **第一段階（完了対象）** |
| **L1** | **大臀筋＋皮下脂肪の二層超弾性・粘弾性モデル**（界面完全接着、`SetA` / `SetB` / `IsoMass-0.50kg`） | 層間剛性比・密度差による $\mathbf{u}_m, \mathbf{u}_f$ 分離と骨格反力・固有振動変化（**H2, H4, H5** の受動基礎検証） | **第一段階（完了対象）** |
| **L2** | $\Gamma_{\mathrm{fascia}}$ に**深筋膜薄膜要素**、$\Gamma_{\mathrm{skin}}$ に**皮膚超弾性膜要素**を追加し、筋膜—脂肪間の接着／接線滑走を比較 | 筋膜張力拘束・皮膚拘束・ヒアルロン酸滑走層の効果検証（**H2, H4**） | 第二段階以降（`G2`〜） |
| **L3** | 大臀筋に外下方 $38^\circ$ **筋線維方向異方性と能動収縮応力** $\sigma_{\mathrm{act}}(a, \lambda_f)$・活動依存剛性を導入 | 股関節受動屈伸（`G2`）と能動筋収縮（`G3`）による能動隆起・固有振動数シフト（**H1, H3, H5**） | 第二段階以降（`G2`・`G3`〜） |

---

## 5. 構成則と材料パラメータ体系

### 5.1 3次元準非圧縮 $\bar{\mathbf{F}}$ 超弾性・粘弾性構成則（L0・L1）

変形勾配 $\mathbf{F} = \mathbf{I} + \frac{\partial \mathbf{u}}{\partial \mathbf{X}}$、ヤコビアン $J = \det\mathbf{F} > 0$ に対し、要素平均体積変化率 $\bar{J} = V_{\mathrm{cur}}/V_{\mathrm{ref}} = \frac{1}{V_e}\int_{\Omega_{e,0}} J\,\mathrm{d}V$ を用いた $\bar{\mathbf{F}}$ 乗算分解（de Souza Neto et al., 1996）を導入する：
\[
\bar{\mathbf{F}} = \left(\frac{\bar{J}}{J}\right)^{1/3}\mathbf{F},\qquad
\bar{I}_1 = \operatorname{tr}(\bar{\mathbf{F}}^\top \bar{\mathbf{F}}) = J^{-2/3}\operatorname{tr}(\mathbf{F}^\top \mathbf{F})
\]
要素ひずみエネルギーを等容（偏差）成分（$2\times 2\times 2$ 完全ガウス積分）とSimo-Miehe対数二次体積成分（要素平均 $\bar{J}$ 評価、$\bar{J}\to 0^+$ バリア付き）の和として定義する：
\[
\Psi_e = \int_{\Omega_{e,0}} \frac{\mu}{2}\left(\bar{I}_1 - 3\right)\mathrm{d}V + V_{e,0}\,\frac{\kappa}{2}\left(\frac{1}{2}(\bar{J}^2 - 1) - \ln \bar{J}\right)
\]
ここで $\kappa = \frac{2\mu(1+\nu)}{3(1-2\nu)}$（$\nu = 0.495 \Rightarrow \kappa/\mu \approx 99.67$）。要素内全ガウス点の等容モードが完全積分されるためアワーグラス零エネルギーモードは一切発生せず、かつ1要素あたり体積拘束が1自由度に縮約されるため $\nu \to 0.499$ でも体積ロッキングを生じない。またスカラー超弾性ポテンシャルから解析的に2階微分を導出するため、有限変形下でも接線剛性行列 $\mathbf{K}_T = \frac{\partial^2 \Psi}{\partial \mathbf{x}^2}$ は厳密に対称となる。

動的時間積分（`G1` 自由減衰・`G4`・`G5`）では、生体軟部組織の粘性緩和が偏差せん断変形に支配される物理的事実（$\kappa_{\mathrm{vis}} = 0$）に基づき、有限変形1G沈下状態で寄生的な体積過減衰を起こさない純偏差（等容）Kelvin-Voigt粘弾性減衰行列 $\mathbf{C}_{\mathrm{vis}} = \sum_e \tau_{d,e}\mathbf{K}_{0,\mathrm{iso},e}$ を導入する。$\mathbf{K}_{0,\mathrm{iso},e}$ は各要素で半正定値かつ剛体並進を厳密に零化するため、骨盤座標系 $\mathcal{F}_p$ 内の任意の相対変形速度 $\dot{\mathbf{u}}$ に対して瞬時散逸率 $P_{\mathrm{diss}}(t) = \dot{\mathbf{u}}^\top \mathbf{C}_{\mathrm{vis}}\dot{\mathbf{u}} \ge 0$（受動材料の非負散逸：§9必須要件）が数学的に保証される。

### 5.2 L3 能動筋構成則（G3以降への拡張仕様）

単位初期筋線維ベクトル $\mathbf{a}_0(u,v)$（水平から外下方 $38^\circ$、Barker et al. 2014）、線維伸長比 $\lambda_f = \|\mathbf{F}\mathbf{a}_0\|$ に対し、`L3` ではひずみエネルギーおよび能動第2 Piola-Kirchhoff応力を次式で与える：
\[
\mathbf{S}^{(L3)} = \mathbf{S}_{\mathrm{iso-matrix}} + \mathbf{S}_{\mathrm{pas-fiber}}(\lambda_f) + a(t)\,\sigma_{\max}\,f_{\mathrm{FL}}(\lambda_f)\,\lambda_f^{-1}\,\mathbf{a}_0\otimes\mathbf{a}_0 + \mathbf{S}_{\mathrm{act-shear}}(a(t))
\]
ここで $a(t) \in [0, 1]$ は筋活動率、$f_{\mathrm{FL}}(\lambda_f)$ は正規化力—長さ関係、$\mathbf{S}_{\mathrm{act-shear}}(a)$ は活動時の架橋形成に伴うせん断剛性増加項（Gennisson et al., 2010）、能動収縮が系になす仕事率は $\dot{W}_{\mathrm{act}} = -\int_{\Omega_{m,0}} \mathbf{S}_{\mathrm{act}} : \dot{\mathbf{E}}\,\mathrm{d}V$ として厳密に追跡する。

---

## 6. 実験計画（G0〜G6）とP1運動スペクトルに基づく周波数帯域設計

### 6.1 フェーズ一覧

| Phase | 内容 | 対象モデル | 主要出力 | 着手時期 |
| :---: | :--- | :---: | :--- | :---: |
| **G0** | 静的重力平衡（1G立位） | L0, L1 (以後L2, L3) | 自重沈下量、$\mathbf{u}_m/\mathbf{u}_f$ 分布、ミーゼス応力、骨盤・大腿骨静的反力 | **第一段階** |
| **G1** | 1G平衡点固有値解析・非線形自由減衰 | L0, L1 (以後L2, L3) | 固有振動数 $f_1\dots f_{10}$、3次元モード形状、方向別モーダル有効質量、自由減衰波形・散逸収支 | **第一段階** |
| **G2** | 股関節の受動的屈曲・伸展（$-20^\circ \sim +45^\circ$） | L1, L2, L3 | 関節角度依存の幾何学的隆起 $\mathbf{u}_m(q_{\mathrm{hip}})$ と体表STA | 第二段階以降 |
| **G3** | 等尺性・動的筋収縮入力（$a = 0 \to 1$） | L3 (対照L2) | 能動隆起量、能動仕事 $W_{\mathrm{act}}$、活動度依存固有振動数シフト（**H1, H3**） | 第二段階以降 |
| **G4** | 骨盤6自由度周期加振スイープ | L0〜L3 | 方向別FRF、位相差、線形／大振幅非線形比較、動的有効質量 $M_{\mathrm{eff}}(\omega)$（**H2〜H5**） | 第二段階以降 |
| **G5** | P1実測移動軌道（1 ms骨盤・股関節波形）入力 | L1〜L3 | 二足移動条件下の $\mathbf{u}_m(t)$ vs $\mathbf{u}_f(t)$ 分離、骨格伝達反力・エネルギー収支 | 第二段階以降 |
| **G6** | MuJoCo用縮約モデル同定と未学習波形検証 | 縮約候補群 | $M_{\mathrm{eff}}, K_{\mathrm{eff}}, C_{\mathrm{eff}}, \mathbf{u}_{\mathrm{base}}(q,a)$ 同定値とホールドアウト予測誤差 | 最終段階 |

### 6.2 既存P1運動スペクトルの実測確認とG4周波数帯域の再検討（§6必須事項）

`gait/v01/results/p1_eval/` に保存された `1 ms`（$1000\ \mathrm{Hz}$）サンプリングの定常移動区間（$t \ge 2.010\ \mathrm{s}$、seed 0..4、`M1`・`M4`）のパワースペクトル密度（PSD）を実測解析した結果、以下の知見を得た：
1. **骨盤並進変位（トレンド除去後）**: 主ピークは **$0.5\text{--}2.0\ \mathrm{Hz}$** に集中し、全スペクトルエネルギーの **$100.0\%$** が $15\ \mathrm{Hz}$ 以下に含まれる。
2. **骨盤並進速度**: 主ピークは **$2.0\text{--}5.5\ \mathrm{Hz}$** およびステップ周期基本波 **$11.2\ \mathrm{Hz}$** にあり、全エネルギーの約 **$89\%$** が $15\ \mathrm{Hz}$ 以下に含まれる。
3. **骨盤・胸郭の並進加速度（受動軟部組織振動を駆動する慣性体積力 $-\rho \ddot{\mathbf{x}}_p$）**: B0素体の球形足接地衝撃に伴い、基本ステップ衝撃周波数 **$11.23\ \mathrm{Hz}$** に最大ピーク、さらに第2高調波 **$21.97\ \mathrm{Hz}$** に明瞭な副ピークが存在する。加速度PSDの累積エネルギー比は、$15\ \mathrm{Hz}$ 以下では **`M1` で $39.9\%$（`M4` で $42.3\%$）**にとどまり、**$25\ \mathrm{Hz}$ 以下で $59.0\%\text{--}61.9\%$**、**$30\ \mathrm{Hz}$ 以下で $66.5\%\text{--}68.0\%$**、**$40\ \mathrm{Hz}$ 以下で $78.2\%\text{--}78.6\%$** に達する。

**G4加振条件の確定仕様**:
- **主周波数帯域（ヒト歩行・走行生理帯域）**: **$0.5\text{--}15.0\ \mathrm{Hz}$**（通常刻み $0.5\ \mathrm{Hz}$、1次・2次共振周波数 $\pm 1.5\ \mathrm{Hz}$ 近傍は **$0.20\ \mathrm{Hz}$ 刻みで追加細分化**）。
- **P1衝撃高調波・活動筋高剛性化カバー拡張帯域**: **$15.0\text{--}30.0\ \mathrm{Hz}$**（$1.0\ \mathrm{Hz}$ 刻み、P1の第2高調波 $22.3\ \mathrm{Hz}$ および活動筋の固有振動数上昇域を完全に包含）＋ **$30.0\text{--}40.0\ \mathrm{Hz}$**（$2.5\ \mathrm{Hz}$ 刻みの診断スイープ）。
- **独立加振自由度（6自由度）**: 前後（AP, $X$）、左右（ML, $Y$）、上下（SI, $Z$）の独立並進加振、および骨盤ロール（$R_x$）・ピッチ（$R_y$）・ヨー（$R_z$）の独立角振動加振。
- **振幅分離**: 小振幅線形領域（並進加速度ピーク $0.5\ \mathrm{m/s^2}$ または変位 $0.5\ \mathrm{mm}$）と大振幅非線形領域（並進加速度ピーク $5.0\text{--}15.0\ \mathrm{m/s^2}$、P1接地衝撃相当）を分離計測する。

---

## 7. 最重要評価項目：有限変形下の表面変位分解規約と保存物理量

### 7.1 表面変位分解の有限変形対応点規約

世界座標系における皮膚表面物質点 $\mathcal{P}_s$ の現在位置 $\mathbf{x}_s(t)$ を次式で分解する：
\[
\mathbf{x}_s(t) = \mathbf{x}_p(t) + R_p(t)\left[\mathbf{X}_0 + \mathbf{u}_m(t) + \mathbf{u}_f(t)\right]
\]
有限変形・大回転下でこの分解が近似ではなく**任意の変形状態で厳密なベクトル恒等式**として成立するよう、以下の測定規約を定義する：

1. **骨盤共動座標への引き戻し（Pull-back to Pelvis Co-Moving Frame $\mathcal{F}_p$）**:  
   任意の物質点の現在世界座標 $\mathbf{x}(t)$ に対し、骨盤剛体運動 $(\mathbf{x}_p(t), R_p(t) \in SO(3))$ を除去した骨盤ローカル現在座標を
   \[
   \tilde{\mathbf{x}}(t) \equiv R_p(t)^\top\left(\mathbf{x}(t) - \mathbf{x}_p(t)\right)
   \]
   と定義する。無負荷・基準股関節角（$0\mathrm{G},\ q_{\mathrm{hip}}=0,\ a=0$）における皮膚点 $\mathcal{P}_s$ の基準ローカル座標を $\mathbf{X}_0 \equiv \mathbf{X}_{s,0} = \mathbf{X}(u, v, w=1)$ とすると、骨盤基準の全表面変位は $\mathbf{u}_s(\mathbf{X}_0, t) \equiv \tilde{\mathbf{x}}_s(\mathbf{X}_0, t) - \mathbf{X}_0$ である。

2. **接着界面（`L0`, `L1`, `L2-tied`）における物質対応点規約**:  
   各皮膚表面点 $\mathbf{X}_{s,0} = \mathbf{X}(u, v, 1)$ に対し、無負荷基準形状における同一貫壁物質ファイバー $(u, v)$ 上の筋膜界面点 $\mathbf{X}_{m,0} = \mathbf{X}(u, v, \eta_m(u,v)) \in \Gamma_{\mathrm{fascia},0}$ を一意の対応点として定義する。基準脂肪層厚みベクトルを $\mathbf{H}_{f,0}(u,v) \equiv \mathbf{X}_{s,0} - \mathbf{X}_{m,0}$ とおくと、
   \[
   \mathbf{u}_m(u,v,t) \equiv \tilde{\mathbf{x}}_m(\mathbf{X}_{m,0}, t) - \mathbf{X}_{m,0},
   \qquad
   \mathbf{u}_f(u,v,t) \equiv \left[\tilde{\mathbf{x}}_s(\mathbf{X}_{s,0}, t) - \tilde{\mathbf{x}}_m(\mathbf{X}_{m,0}, t)\right] - \mathbf{H}_{f,0}(u,v)
   \]
   と定義する。このとき、
   \[
   \mathbf{X}_0 + \mathbf{u}_m(t) + \mathbf{u}_f(t)
   = \mathbf{X}_{s,0} + \left(\tilde{\mathbf{x}}_m - \mathbf{X}_{m,0}\right) + \left(\tilde{\mathbf{x}}_s - \tilde{\mathbf{x}}_m - (\mathbf{X}_{s,0} - \mathbf{X}_{m,0})\right)
   = \tilde{\mathbf{x}}_s(t)
   \]
   となり、**有限ひずみ・有限回転のいかなる大変形下でも残差ゼロで恒等的に成立する**。物理的には $\mathbf{u}_m$ が「深層筋・筋膜支持面の変位（股関節幾何変形＋能動筋隆起＋筋自体の慣性変形）」、$\mathbf{u}_f$ が「筋膜支持面に対する皮下脂肪層の相対厚み変化およびせん断遅れ」を表す。

3. **滑走界面（`L2-slip`, `L3`）への拡張規約**:  
   筋膜—脂肪界面に接線滑りがある場合、時刻 $t$ の変形後筋膜曲面 $\tilde{\Gamma}_{\mathrm{fascia}}(t)$ への最近接射影点を $\tilde{\mathbf{x}}_m^*(t) = \Pi_{\tilde{\Gamma}_{\mathrm{fascia}}(t)}(\tilde{\mathbf{x}}_s(t))$（その物質座標を $(u^*(t), v^*(t))$）と定義することで、$\mathbf{u}_f(t)$ をさらに**界面滑走成分** $\mathbf{u}_{f,\mathrm{slip}}(t) = [\tilde{\mathbf{x}}_m^*(t) - \mathbf{X}_m(u^*,v^*)] - \mathbf{u}_m(u,v,t)$ と**脂肪実質変形成分** $\mathbf{u}_{f,\mathrm{bulk}}(t)$ に直和分解しつつ、全体恒等式 $\mathbf{u}_s \equiv \mathbf{u}_m + \mathbf{u}_f$ を厳密に維持する。

### 7.2 必須保存物理量（全12項目＋5領域別集計）

全体および5領域（上部・中央・下部・内側・外側）ごとに以下を算出・保存する：
1. **表面変位RMS**: $\mathrm{RMS}(\|\mathbf{u}_s\|)$ および成分別 $\mathrm{RMS}(u_{s,x}, u_{s,y}, u_{s,z})$
2. **筋膜表面変位RMS**: $\mathrm{RMS}(\|\mathbf{u}_m\|)$
3. **脂肪層相対変位RMS**: $\mathrm{RMS}(\|\mathbf{u}_f\|)$
4. **表面変位に対する相対変位比**: $\mathcal{R}_{f/s} = \mathrm{RMS}(\|\mathbf{u}_f\|) / \mathrm{RMS}(\|\mathbf{u}_s\|)$（静的 `G0` では面積重み付き二乗平均平方根比）
5. **位相遅れ**: $\Delta \phi_{s/p}(\omega),\ \Delta \phi_{f/m}(\omega)$（骨盤入力に対する体表遅れ、および筋膜に対する脂肪層遅れ）
6. **周波数応答関数（FRF）**: $H_{s,\alpha\beta}(\omega) = \hat{u}_{s,\alpha}(\omega)/\hat{x}_{p,\beta}(\omega)$ および加速度伝達率 $T_{\alpha\beta}(\omega)$
7. **骨盤および大腿骨への伝達反力・反力モーメント**: $\mathbf{F}_{\mathrm{pelvis}}(t), \mathbf{M}_{\mathrm{pelvis}}(t), \mathbf{F}_{\mathrm{femur}}(t), \mathbf{M}_{\mathrm{femur}}(t)$
8. **組織別運動エネルギー**: $E_{\mathrm{kin},m}(t),\ E_{\mathrm{kin},f}(t)$（さらに `FlexStudy` `v09` 準拠で剛体並進・回転・内部変形モードへ分解可能）
9. **組織別弾性ひずみエネルギー**: $E_{\mathrm{strain},m}(t),\ E_{\mathrm{strain},f}(t)$
10. **粘弾性散逸エネルギー**: $W_{\mathrm{diss}}(t) = \int_0^t P_{\mathrm{diss}}(\tau)\,\mathrm{d}\tau$（瞬時散逸率 $P_{\mathrm{diss}} \ge 0$）
11. **能動収縮による仕事**: $W_{\mathrm{act}}(t) = -\int_0^t \int_{\Omega_{m,0}} \mathbf{S}_{\mathrm{act}} : \dot{\mathbf{E}}\,\mathrm{d}V\,\mathrm{d}\tau$（受動フェーズ `G0`・`G1` では厳密に $0$）
12. **方向別動的有効質量**:
    - 固有値モーダル有効質量: $M_{\mathrm{eff},k,\alpha} = (\boldsymbol{\phi}_k^\top \mathbf{M}\mathbf{d}_\alpha)^2$（$\sum_{k=1}^{N_{\mathrm{dof}}} M_{\mathrm{eff},k,\alpha} = M_{\mathrm{free}}$）
    - 周波数依存動的有効質量テンソル: $\mathbf{M}_{\mathrm{dyn}}(\omega) = -\hat{\mathbf{F}}_{\mathrm{react}}(\omega) / \hat{\ddot{\mathbf{x}}}_p(\omega)$（剛体限界 $\omega \to 0$ で総質量 $M_{\mathrm{tot}}\mathbf{I}$ に一致し、共振周波数でピーク増幅、高周波遮断域で基底直結質量へ漸近）。

---

## 8. 感度解析設計（3つのスケーリング条件の厳格分離）

以下の10独立因子を対象とする：
(1) 皮下脂肪厚 $h_f$、(2) 筋肉厚 $h_m$、(3) 筋肉/脂肪体積比 $V_m/V_f$、(4) 筋肉受動剛性 $\mu_m$、(5) 筋活動率 $a$、(6) 筋膜拘束強度 $E_{\mathrm{fas}} h_{\mathrm{fas}}$、(7) 組織間滑り剛性 $k_{\mathrm{slip}}$、(8) 臀部突出量、(9) 股関節角度 $q_{\mathrm{hip}}$、(10) 加振周波数 $f$。

形状・質量に関わる因子（1, 2, 3, 8）を変化させる際は、以下の**3条件を混同せず明示的に区別**して実験を実施する：
- **条件S1（同一外形条件 / Iso-Contour）**: 外表面 $\Gamma_{\mathrm{skin}}$ と骨格面 $\Gamma_{\mathrm{bone}}$ を固定し、内部の筋膜境界位置 $\eta_m$ のみを移動させて筋・脂肪体積比を変える（密度差 $\rho_m - \rho_f = 130\ \mathrm{kg/m^3}$ により総質量はわずかに変化）。
- **条件S2（同一総質量条件 / Iso-Mass）**: 総質量 $M_{\mathrm{tot}}$（例：人体基準 $0.95\ \mathrm{kg}$ または P1比較基準 $0.50\ \mathrm{kg}$）を厳密に固定したまま内部構成または突出アスペクト比を変える（仮説 **H4** の純粋検証条件）。
- **条件S3（人体寸法連動条件 / Anthropometric Covarying）**: 皮下脂肪厚 $h_f$ や筋厚 $h_m$ の増減に応じて外形突出量と総質量の双方を自然変化させる（個体差・体型差の実測比較条件）。

---

## 9. 数値健全性検査（必須10項目）と誤差分離規約

### 9.1 必須10検査項目（`validation/sanity_suite.py`）

1. **メッシュ収束性**: `coarse` / `medium` / `fine` の3段階構造化3Dメッシュにおける `G0` 変位・`G1` 固有振動数 $f_1\text{--}f_3$・骨格反力の収束率評価。
2. **時間刻み幅収束性**: $\Delta t \in \{2.0, 1.0, 0.5, 0.25\}\ \mathrm{ms}$ における `G1` 非線形粘弾性自由減衰軌道およびエネルギー収支誤差の収束確認。
3. **体積保存性**: 準非圧縮（$\nu = 0.495$）下での全体積変化率 $|V/V_0 - 1|$ および全要素ヤコビアン範囲 $[J_{\min}, J_{\max}]$ の監視。
4. **要素反転検出**: 全ガウス点および要素平均での $\det\mathbf{F} > 0$ 検査と、意図的反転節点を与えた際の確実な異常検出単体試験。
5. **非圧縮性ロッキング確認**: $\nu \in \{0.30, 0.45, 0.49, 0.495, 0.499\}$ の3D片持梁曲げ試験において、一次四面体 `Tet4` および完全積分六面体 `Hex8-Full` が剛性過大化（ロッキング）を起こすのに対し、採用要素 `Hex8-Fbar` が理論たわみを維持することを実証。
6. **剛体運動に対する内部変形ゼロ性**: 有限並進および大角度3次元有限回転（例：$45^\circ,\ 90^\circ$ の任意軸 $SO(3)$ 回転）を与えた際、ひずみエネルギー $E_{\mathrm{strain}}$ と内力残差が機械精度（$< 10^{-12}$）でゼロとなることの確認。
7. **静的力・モーメント平衡**: `G0` 収束解において $\mathbf{F}_{\mathrm{pelvis}} + \mathbf{F}_{\mathrm{femur}} + M_{\mathrm{tot}}\mathbf{g} = \mathbf{0}$ および原点周り全モーメント釣合残差が $< 10^{-8}\ \mathrm{N}$（または $\mathrm{N\cdot m}$）であることの確認。
8. **動的エネルギー収支**: 非減衰系での全機械エネルギー保存、および粘弾性減衰系での $|E_{\mathrm{kin}}(t) + E_{\mathrm{strain}}(t) + E_{\mathrm{grav}}(t) + W_{\mathrm{diss}}(t) - E_{\mathrm{tot}}(0)| / \Delta E_{\mathrm{exc}} \ll 1$ の確認。
9. **受動材料の非負散逸**: 全タイムステップ $t_n$ において瞬時粘弾性散逸仕事率 $P_{\mathrm{diss}}(t_n) \ge 0$（累積散逸 $W_{\mathrm{diss}}$ の単調非減少）を確認。
10. **単純形状の解析解・既知解との比較**:
    - 3D直方体の有限ひずみ単純せん断（Simple Shear）における解析的Neo-Hookeanせん断応力 $\tau = \mu \gamma$・ひずみエネルギー $\Psi = \frac{1}{2}\mu \gamma^2 V_0$ との一致。
    - 3D片持梁のTimoshenko梁理論たわみおよび1次曲げ固有振動数解析解との一致。

### 9.2 数値誤差とモデル化誤差の分離報告規約
すべての結果報告において、メッシュ離散化・時間刻み・反復打切りに起因する**数値誤差（Numerical Error）**と、簡略形状・境界拘束・等方構成則近似・文献物性ばらつきに起因する**モデル化誤差（Modeling Error）**を別表・別節で分離して記述する。

---

## 10. MuJoCoへの還元方針（G6仕様）

最終フェーズ `G6` では、FEM実験（`G2`〜`G5`）から以下の縮約力学系を同定する：
\[
M_{\mathrm{eff}}\,\ddot{\boldsymbol{\xi}} + C_{\mathrm{eff}}(a)\,\dot{\boldsymbol{\xi}} + K_{\mathrm{eff}}(q_{\mathrm{hip}}, a)\,\boldsymbol{\xi}
= -M_{\mathrm{eff}}\,\mathbf{a}_{\mathrm{pelvis}}(t),
\qquad
\mathbf{u}_{s,\mathrm{red}}(t) = \mathbf{u}_{\mathrm{base}}(q_{\mathrm{hip}}(t), a(t)) + \boldsymbol{\xi}(t)
\]
- **段階的モデル比較**: (R1) 等方単一質点モデル、(R2) 3軸異方性剛性・減衰単一質点モデル、(R3) 方向別・多モード2質点モデル、(R4) 股関節角準静的ベース変形 $\mathbf{u}_{\mathrm{base}}(q,a)$ ＋筋活動依存剛性 $K_{\mathrm{eff}}(a)$ 連成モデルを同一基準で比較する。
- **ホールドアウト波形検証**: パラメータ同定に使用していない未学習の入力波形（別シードのP1軌道および複合周波数チャープ波形）を用い、**(a) 体表変位波形誤差**と**(b) 骨盤・大腿骨への伝達反力・反力モーメント誤差**の双方で汎化性能を評価する。
- **P1基準質量の扱い**: P1で使用した片側 $0.50\ \mathrm{kg}$ は人工的な比較基準としてのみ保持し、人体の有効振動質量として固定しない。

---

## 11. Stage 2 拡張仕様（L2・L3多層能動モデル、独立剛性比感度、G2〜G4実験仕様）

Stage 1（`061d49f`）の全成果物・結果・図版・報告書を凍結保存した上で、第二段階（`Stage 2`）として以下の拡張仕様を追加する。

### 11.1 層間剛性比の独立感度解析（分類D・統制系列）
- **対象剛性比**: $\chi_\mu \equiv \mu_{\mathrm{fat}} / \mu_{\mathrm{muscle}} \in \{0.1,\ 0.2,\ 0.5,\ 1.0,\ 2.0,\ 5.0,\ 10.0\}$（7水準）。
- **2系列の厳格分離**:
  1. **筋剛性固定系列（`fixed_muscle`, 分類D）**: $\mu_{\mathrm{muscle}} = 2000\ \mathrm{Pa}$ 固定、$\mu_{\mathrm{fat}} = \chi_\mu \mu_{\mathrm{muscle}} \in [200,\ 20000]\ \mathrm{Pa}$。
  2. **脂肪剛性固定系列（`fixed_fat`, 分類D）**: $\mu_{\mathrm{fat}} = 2000\ \mathrm{Pa}$ 固定、$\mu_{\mathrm{muscle}} = \mu_{\mathrm{fat}} / \chi_\mu \in [20000,\ 200]\ \mathrm{Pa}$。
- **統制条件**: 両層密度を $\rho_m = \rho_f = 1000.06\ \mathrm{kg/m^3}$ に統一し、総質量（$1.03947\ \mathrm{kg}$）・外形輪郭・メッシュ・ポアソン比（$\nu = 0.495$）・境界条件・粘弾性遅延時間（$\tau_d = 0.012\ \mathrm{s}$）を完全固定する。
- **均質対照と符号反転境界の探索**: 各 $(\mu_m, \mu_f)$ に対して体積平均剛性 $\mu_{\mathrm{hom}} = w_m \mu_m + w_f \mu_f$ を持つ厳密対照均質モデル `L0_matched` を構築し（$\chi_\mu = 1.0$ で `L1` と完全一致）、自由減衰および周期加振時の骨格伝達反力差 $\Delta F_{\mathrm{react}}(\chi_\mu) = F_{\mathrm{L1}} - F_{\mathrm{L0,matched}}$ の増減および符号反転境界 $\chi_\mu^*$ を同定する。

### 11.2 L2・L3構成則と皮膚剛性の二重計上防止規約
- **二重計上の禁止**: Stage 1 `SetA`（Then et al., 2012）の表層剛性（$\mu_{S/F} = 1850\ \mathrm{Pa}$）は皮膚と皮下脂肪を一体化した複合層同定値である。したがって `L2`・`L3` で独立した皮膚膜要素 $\Gamma_{\mathrm{skin}}$ を導入する際、`SetA` の表層複合剛性を脂肪実質に流用してはならない。
- **`L2`・`L3` の非重複層構成**:
  1. **大臀筋実質（$\Omega_m$）**: 生体ヒト大臀筋の弛緩横断マトリクス剛性 $\mu_{m,0} = 881\ \mathrm{Pa}$（Then et al., 2012; 分類A）、$\rho_m = 1060\ \mathrm{kg/m^3}$。
  2. **深筋膜薄膜（$\Gamma_{\mathrm{fascia},m}$）**: 3次元張力場（Pipkin緩和・圧縮座屈皺なし $C^2$ 引張のみ）超弾性＋引張繊維補強膜（厚さ $h_{\mathrm{fas}} = 1.0\ \mathrm{mm}$、面内せん断剛性 $\mu_{\mathrm{fas}} = 45\ \mathrm{kPa}$、外下方 $38^\circ$ 腸脛靱帯移行繊維引張剛性 $k_{\mathrm{fas,fib}} = 250\ \mathrm{kPa}$；Stecco et al., 2011, 2013; 分類B）。
  3. **筋膜—脂肪間ヒアルロン酸滑走界面（$\Gamma_{\mathrm{int}}$）**: 二重節点（Split-Node）界面要素 $(\mathcal{N}_{\mathrm{fas},m}, \mathcal{N}_{\mathrm{fas},f})$ を導入し、変形後局所筋膜法線 $\hat{\mathbf{n}}_m(t)$ 方向の非貫通・非剥離拘束（$k_n = 20\ \mathrm{MPa/m}$）と接線方向滑走剛性 $k_t$（完全接着対照 `L2_Tied`: $k_t = 50\ \mathrm{MPa/m}$；生理的滑走 `L2_Slip` / `L3`: $k_t = 35\ \mathrm{kPa/m}$；Stecco et al., 2011; 分類B/C）を与える。本定式化は任意の大角度剛体回転 $R \in SO(3)$ に対して厳密に客観的である。
  4. **皮下脂肪実質（$\Omega_f$）**: 皮膚拘束を含まない純粋なヒト白色皮下脂肪剛性 $\mu_{f,\mathrm{pure}} = 650\ \mathrm{Pa}$（Sommer et al., 2013 / Alkhouli et al., 2013; 分類B）、$\rho_f = 930\ \mathrm{kg/m^3}$。
  5. **皮膚超弾性膜（$\Gamma_{\mathrm{skin}}$）**: 3次元張力場（Pipkin緩和・圧縮座屈皺なし $C^2$）超弾性膜（厚さ $h_{\mathrm{skin}} = 1.8\ \mathrm{mm}$、微小ひずみ真皮せん断剛性 $\mu_{\mathrm{skin}} = 22\ \mathrm{kPa}$；Ní Annaidh et al., 2012; 分類B）。
- **`L3` における筋3機構の独立分離スイッチ $(\beta_{\mathrm{aniso}}, \beta_{\mathrm{act\_stress}}, \beta_{\mathrm{act\_stiff}}) \in \{0,1\}^3$**:
  - **受動異方性** ($\beta_{\mathrm{aniso}}$): 外下方 $38^\circ$ 筋束方向 $\mathbf{a}_0$ に沿う引張側受動異方性エネルギー $\frac{1}{2}k_{1,\mathrm{fib}}\max(I_4-1,0)^2 + \frac{1}{3}k_{2,\mathrm{fib}}\max(\lambda_f-1,0)^3$（$k_{1,\mathrm{fib}}=1.5\ \mathrm{kPa},\ k_{2,\mathrm{fib}}=12.0\ \mathrm{kPa}$；Knight et al., 2022; 分類B）。
  - **活動依存せん断剛性** ($\beta_{\mathrm{act\_stiff}}$): $\mu_{\mathrm{eff}}(a) = \mu_{m,0} + \beta_{\mathrm{act\_stiff}}\,\Delta\mu_{\mathrm{act}}\,a$（$\Delta\mu_{\mathrm{act}} = 24.0\ \mathrm{kPa}$；Gennisson et al., 2010 生体ヒト収縮筋SWE計測値に整合；分類B）。
  - **能動収縮繊維応力** ($\beta_{\mathrm{act\_stress}}$): 第1 Piola-Kirchhoff応力 $\mathbf{P}_{\mathrm{act}} = \beta_{\mathrm{act\_stress}}\,a\,\sigma_{\max}\,f_{\mathrm{FL}}(\lambda_f)\,\lambda_f^{-1}(\mathbf{F}\mathbf{a}_0)\otimes \mathbf{a}_0$（至適長応力 $\sigma_{\max} = 55.0\ \mathrm{kPa}$、立位 $q_{\mathrm{hip}}=0^\circ$ 付近で約 $34\ \mathrm{kPa}$；立位サルコメア長 $L_s \approx 2.22\ \mu\mathrm{m}$ 対至適長 $2.70\ \mu\mathrm{m}$ に基づく $\lambda_{\mathrm{opt}} = 1.22,\ w_{\mathrm{fl}} = 0.48$、$f_{\mathrm{FL}}(\lambda_f) = \max(0, 1 - ((\lambda_f - \lambda_{\mathrm{opt}})/w_{\mathrm{fl}})^2)^2$；Ward et al., 2009; Blemker et al., 2005; 分類B/C）。

### 11.3 G2・G3 要因分離実験計画
- 同一境界条件下で以下の $2\times 2$ 要因（`C00`: 股関節運動なし・筋活動なし、`C10`: 股関節運動あり・筋活動なし、`C01`: 股関節運動なし・筋活動あり、`C11`: 股関節運動あり・筋活動あり）を比較する。
- 股関節角度は $q_{\mathrm{hip}} \in [-20^\circ, +40^\circ]$（伸展 $q_{\mathrm{hip}} < 0$、屈曲 $q_{\mathrm{hip}} > 0$）、筋活動率は $a \in \{0.0, 0.1, 0.25, 0.5, 0.75, 1.0\}$ の6水準とし、`L2_Tied`, `L2_Slip`, `L3_PasAniso`, `L3_ActStiffOnly`, `L3_ActStressOnly`, `L3_Full` の比較により受動異方性・能動応力・活動依存剛性の寄与を分離する。
- 股関節回転時の深層骨格基底変位は、近位仙腸起始部と遠位大腿骨臀筋粗面・腸脛靱帯停止部の間における転子滑液包（trochanteric bursa）上の連続滑走分布を表す平滑重み（$\Delta v_{\mathrm{cap}} = 0.75$）で与え、Split-Node界面近傍の六面体要素にはロッキングを生じない $4\%$ ガウス点体積アワーグラス安定化付き `Hex8-Fbar`（`fbar_mode = 2`；Stage 1凍結モード `fbar_mode = 1` とは完全分離）を適用する。

### 11.4 表面運動の5成分・5領域・3方向＋法線分解規約
Split-Node 界面を持つ多層モデルにおいて、任意の皮膚表面点 $\mathbf{X}_0 = \mathbf{X}_{s,0}$ の世界座標 $\mathbf{x}_s(t)$ を次式で厳密に分解する：
\[
\mathbf{x}_s(t) = \underbrace{\mathbf{x}_p(t) + R_p(t)\mathbf{X}_0}_{\text{骨盤剛体運動}}
+ R_p(t)\left[
  \underbrace{\mathbf{u}_m(t)}_{\text{筋支持面変位}}
  + \underbrace{\mathbf{u}_{\mathrm{slip}}(t)}_{\text{界面滑走}}
  + \underbrace{\mathbf{u}_{f,\mathrm{bulk}}(t)}_{\text{脂肪実質相対変位}}
\right],
\qquad \mathbf{u}_f(t) \equiv \mathbf{u}_{\mathrm{slip}}(t) + \mathbf{u}_{f,\mathrm{bulk}}(t)
\]
- **界面滑走の2定義の厳格区別**:
  1. **物質点対の直接相対接線運動（真の界面滑走）**: $\mathbf{u}_{\mathrm{slip,mat}}(t) = (\mathbf{I} - \hat{\mathbf{n}}_m\hat{\mathbf{n}}_m^\top)(\tilde{\mathbf{x}}_{f,\mathrm{inner}}(t) - \tilde{\mathbf{x}}_m(t))$。完全接着条件では機械精度でゼロとなる。
  2. **最近接射影による見かけの移動**: 外表面点 $\tilde{\mathbf{x}}_s(t)$ から変形後筋膜曲面 $\tilde{\Gamma}_{\mathrm{fascia}}(t)$ への最近接射影点 $\tilde{\mathbf{x}}_m^{\mathrm{proj}}(t)$ と物質対応点 $\tilde{\mathbf{x}}_m(t)$ の差 $\mathbf{u}_{\mathrm{slip,proj}}(t) = \tilde{\mathbf{x}}_m^{\mathrm{proj}}(t) - \tilde{\mathbf{x}}_m(t)$。脂肪層の剪断傾斜により完全接着時でも非ゼロとなる幾何学的見かけ量であり、真の滑走と明確に区別して記録する。
- **局所表面法線隆起量・二乗平均・交差項・位相差**:
  - 5領域（上部・中央・下部・内側・外側）× 3軸（$X, Y, Z$）＋ 局所外向き表面法線方向（$N$: $u_{s,n} = \mathbf{u}_s \cdot \hat{\mathbf{n}}_s$）ごとに保存する。
  - 各成分の二乗平均 $\langle u_m^2\rangle, \langle u_f^2\rangle, \langle u_{\mathrm{slip}}^2\rangle, \langle u_s^2\rangle$、交差項 $2\langle u_m u_f\rangle$（$\langle u_s^2\rangle \equiv \langle u_m^2\rangle + \langle u_f^2\rangle + 2\langle u_m u_f\rangle$）、および骨盤—表面間・筋膜—脂肪間の位相差を記録する。

### 11.5 G4 周期加振と（筋活動率 × 周波数）二次元応答マップ
- $0.5\text{--}40.0\ \mathrm{Hz}$ 全帯域のうち、特に生理的移動・共振帯域である **$2.0\text{--}7.0\ \mathrm{Hz}$ を $0.20\ \mathrm{Hz}$ 刻みで重点解析**し、筋活動率 $a \in \{0, 0.1, 0.25, 0.5, 0.75, 1.0\} \times$ 加振周波数 $f$ の二次元応答マップ（相対変位振幅、共振周波数 $f_{\mathrm{res}}(a)$、位相差、動的有効質量 $|M_{\mathrm{dyn}}(f,a)|$、骨格伝達反力、1周期散逸エネルギー）を作成する。
- **人間移動条件とP1素体由来条件の分離保存**: 人間の歩行・走行帯域（`human_locomotion`: $1.0\text{--}7.0\ \mathrm{Hz}$）と、P1の球形足素体（B0）接地衝撃に由来する高調波条件（`p1_b0_spherical_foot_artifact`: $11.23\ \mathrm{Hz}$ および $21.97\ \mathrm{Hz}$）に明示的な区分ラベルを付与し別テーブル・別系列として区別保存する。

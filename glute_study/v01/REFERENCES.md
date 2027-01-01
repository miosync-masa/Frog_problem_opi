# REFERENCES.md — GluteStudy v0.1 文献調査および材料・形状パラメータ出典台帳

本研究（`GluteStudy v0.1`）で使用・参照する解剖学、軟部組織材料力学、体表運動計測（STA）、揺動質量（Wobbling Mass）、および三次元非圧縮性有限要素法の公開査読論文一覧と、各パラメータの出典分類（**A〜D**）を記録する。

---

## 1. 出典分類規約と無条件混合の禁止原則

### 1.1 出典分類（Provenance Category）

| 分類 | 定義 | 本研究での扱い |
| :---: | :--- | :--- |
| **A** | **対象組織（ヒト臀部：大臀筋・臀部皮下脂肪等）の直接実測値** | 基準パラメータセット（`L1_SetA_Then2012`）および基準形状の中核として使用 |
| **B** | **関連組織・関連条件（他部位ヒト骨格筋・摘出皮下脂肪・動物臀部等）からの引用値** | 対照パラメータセット（`L1_SetB_SWE_Adipose`）および `L2`・`L3` 拡張物性として使用 |
| **C** | **工学的近似値**（粘弾性減衰時定数、均質化対照 `L0` の体積平均値など） | 物理的整合条件（非負散逸・総質量一致）を課した上で明示的に記録 |
| **D** | **感度解析・比較実験用の人工設定値**（P1比較用片側 `0.50 kg` 基準など） | 人体実測値と厳格に区別し、仮説検証・P1対照目的に限定して使用 |

### 1.2 物性値の無条件混合禁止規約（Non-Mixing Rule）

Savonnet et al. (2018) の臀部・大腿FEMレビューが指摘するとおり、軟部組織の弾性率は**生体内（in vivo）インデンテーション逆解析**と**摘出組織（ex vivo）多軸試験・超音波せん断波エラストグラフィ（SWE）**の間で境界拘束・皮膚複合効果・前負荷状態が異なるため、数倍〜1桁の差異が生じる。

特に以下の逆転関係に注意が必要である：
- **生体内MRI押込逆解析（Then et al., 2012; 分類A）**: 皮膚と一体化した表層（皮膚＋皮下脂肪複合層: $G_\infty = 1.850\ \mathrm{kPa}$）の方が、弛緩した筋線維横断方向の大臀筋実質（$G_\infty = 0.881\ \mathrm{kPa}$）よりも見かけの初期せん断剛性が高い。
- **生体内SWE筋計測＋摘出純皮下脂肪試験（Gennisson et al., 2010 / Knight et al., 2022 + Sommer et al., 2013 / Alkhouli et al., 2013; 分類B）**: 皮膚拘束を除いた純粋なヒト白色皮下脂肪（$\mu_0 \approx 0.53\text{--}0.80\ \mathrm{kPa}$）は、筋線維長軸剛性を含む骨格筋有効せん断剛性（$\mu \approx 1.9\text{--}5.8\ \mathrm{kPa}$）よりも柔らかい。

これら異なる実験系の数値を単一モデル内で恣意的に混ぜると、層間剛性比（仮説 **H2**・**H4** を支配する無次元量 $\mu_{\mathrm{fat}}/\mu_{\mathrm{muscle}}$）が人工的に歪む。したがって本研究では、**`L1_SetA_Then2012`（分類A統一系）**と**`L1_SetB_SWE_Adipose`（分類B対照系）**を独立した自己整合セットとして分離保持し、両者の応答差そのものを層構成感度の科学的知見として比較評価する。

---

## 2. テーマ別公開論文一覧（11調査領域）

### 2.1 大臀筋の形状・体積・起始停止・筋線維方向
1. **Ward, S. R., Eng, C. M., Smallwood, L. H., & Lieber, R. L. (2009)**.  
   *Are current measurements of lower extremity muscle architecture accurate?*  
   Clinical Orthopaedics and Related Research, 467(4), 1074–1082.  
   DOI: `10.1007/s11999-008-0594-8`  
   - **内容**: ヒト遺体下肢21肢（大臀筋 $n=18$）の筋建築学計測。片側大臀筋質量 $547.2 \pm 162.2\ \mathrm{g}$、筋束長（fascicle length）$15.69 \pm 2.57\ \mathrm{cm}$、生理学的断面積（PCSA）$33.4 \pm 8.8\ \mathrm{cm}^2$、羽状角は小さく（約 $0^\circ\text{--}15^\circ$）長大な並列筋束構造を持つことを報告。
2. **Barker, P. J., Hapuarachchi, K. S., Ross, J. A., Sambaiew, E., Ranger, T. A., & Briggs, C. A. (2014)**.  
   *Anatomy and biomechanics of gluteus maximus and the thoracolumbar fascia at the sacroiliac joint.*  
   Clinical Anatomy, 27(2), 234–240.  
   DOI: `10.1002/ca.22233`  
   - **内容**: ヒト遺体11肢における大臀筋起始（後腸骨稜、胸腰筋膜、仙骨・尾骨、仙結節靱帯）および筋束走行角を計測。水平面から外下方へ平均 $32^\circ\text{--}45^\circ$、筋束長 $11\text{--}18\ \mathrm{cm}$、仙腸関節を跨ぐ繊維が全PCSA（平均 $26\ \mathrm{cm}^2$）の約 $70\%$ を占め、遠位の大部分が腸脛靱帯・大腿筋膜（fascia lata）へ移行することを定量化。
3. **Blemker, S. S., & Delp, S. L. (2005)**.  
   *Three-dimensional representation of complex muscle architectures and geometries.*  
   Annals of Biomedical Engineering, 33(5), 661–673.  
   DOI: `10.1007/s10439-005-1433-7`  
   - **内容**: MRI再構成に基づく大臀筋・中臀筋等の3次元有限要素筋モデル。扇状に広がる大臀筋線維テンプレートと股関節屈伸時のモーメントアーム・三次元形状変形を実証。

### 2.2 臀部の皮下脂肪厚・筋厚分布と既存臀部FEM
4. **Then, C., Vogl, T. J., & Silber, G. (2012)**.  
   *Method for characterizing viscoelasticity of human gluteal tissue.*  
   Journal of Biomechanics, 45(7), 1252–1258.  
   DOI: `10.1016/j.jbiomech.2012.01.037`  
   - **内容**: 生体ヒト臀部のMRI形状計測と非侵襲押込試験（最大 $40\ \mathrm{mm}$ 変形）および3D逆有限要素法を組み合わせ、生体内の弛緩大臀筋（横断方向）と皮膚・皮下脂肪複合層の超弾性・粘弾性定数を分離同定（$G_{\infty,M}=0.881\ \mathrm{kPa},\ G_{0,M}=1.032\ \mathrm{kPa}$；$G_{\infty,S/F}=1.850\ \mathrm{kPa},\ G_{0,S/F}=1.920\ \mathrm{kPa}$）。
5. **Linder-Ganz, E., Shabshin, N., Itzchak, Y., & Gefen, A. (2007)**.  
   *Assessment of mechanical conditions in sub-dermal tissues during sitting: a combined experimental-MRI and finite element approach.*  
   Journal of Biomechanics, 40(7), 1443–1454.  
   DOI: `10.1016/j.jbiomech.2006.06.020`  
   - **内容**: ヒト被験者6名の非荷重・座位コロナ断面MRIから大臀筋厚（非荷重時約 $20\text{--}45\ \mathrm{mm}$）および臀部皮下脂肪厚（約 $15\text{--}35\ \mathrm{mm}$）を計測し、骨格・筋・脂肪の多層臀部FEMを構築。
6. **Savonnet, L., Wang, X., & Duprey, S. (2018)**.  
   *Finite element models of the thigh-buttock complex for assessing static sitting discomfort and pressure sore risk: a literature review.*  
   Computer Methods in Biomechanics and Biomedical Engineering, 21(4), 379–388.  
   DOI: `10.1080/10255842.2018.1466117`  
   - **内容**: 既存の臀部・大腿FEM 27研究を体系的に比較し、生体内同定値と死後摘出試験値の乖離、境界条件、およびメッシュ収束性の課題を整理。

### 2.3 骨格筋の受動的材料特性・異方性・粘弾性
7. **Van Loocke, M., Lyons, C. G., & Simms, C. K. (2006)**.  
   *A validated model of passive muscle in compression.*  
   Journal of Biomechanics, 39(16), 2999–3009.  
   DOI: `10.1016/j.jbiomech.2005.10.016`  
   - **内容**: 受動骨格筋の線維方向・横断方向圧縮試験と横断等方性超弾性モデル。圧縮 $30\%$ 時の準静的弾性率は線維方向約 $2.04\ \mathrm{kPa}$、線維直交方向約 $4.56\ \mathrm{kPa}$。
8. **Van Loocke, M., Lyons, C. G., & Simms, C. K. (2008)**.  
   *Viscoelastic properties of passive skeletal muscle in compression: stress-relaxation behaviour and constitutive modelling.*  
   Journal of Biomechanics, 41(7), 1555–1566.  
   DOI: `10.1016/j.jbiomech.2008.02.007`  
   - **内容**: 受動骨格筋のProny級数応力緩和モデル。ひずみ速度 $0.5\%\ \mathrm{s}^{-1}$ 以上で粘弾性応力が全応力の約 $50\%$ に達することを報告。
9. **Morrow, D. A., Haut Donahue, T. L., Odegard, G. M., & Kaufman, K. R. (2010)**.  
   *Transversely isotropic tensile material properties of skeletal muscle tissue.*  
   Journal of the Mechanical Behavior of Biomedical Materials, 3(1), 124–129.  
   DOI: `10.1016/j.jmbbm.2009.03.004`  
   - **内容**: 骨格筋の引張・せん断における横断等方性物性（長軸せん断弾性率約 $3\text{--}6\ \mathrm{kPa}$、線維伸長時の非線形硬化）。
10. **Knight, A. E., Trutna, C. A., Rouze, N. C., Hobson-Webb, L. D., Caenen, A., Jin, F. Q., Palmeri, M. L., & Nightingale, K. R. (2022)**.  
    *Full characterization of in vivo muscle as an elastic, incompressible, transversely isotropic material using ultrasonic rotational 3D shear wave elasticity imaging.*  
    IEEE Transactions on Medical Imaging, 41(1), 1–12 (`PMID: 34415833`, `PMCID: PMC8754054`).  
    DOI: `10.1109/TMI.2021.3106278`  
    - **内容**: 生体ヒト骨格筋（弛緩時）の3D回転超音波SWE計測により、非圧縮横断等方性の独立3定数を直接同定：縦せん断弾性率 $\mu_L = 5.77 \pm 1.00\ \mathrm{kPa}$、横せん断弾性率 $\mu_T = 1.93 \pm 0.41\ \mathrm{kPa}$、引張異方性比 $\chi_E = 4.67 \pm 1.40$。

### 2.4 筋活動依存の材料特性と能動収縮力学
11. **Gennisson, J.-L., Deffieux, T., Macé, E., Montaldo, G., Fink, M., & Tanter, M. (2010)**.  
    *Viscoelastic and anisotropic mechanical properties of in vivo muscle tissue assessed by supersonic shear imaging.*  
    Ultrasound in Medicine & Biology, 36(5), 789–801.  
    DOI: `10.1016/j.ultrasmedbio.2010.02.013`  
    - **内容**: 超高速せん断波イメージングにより、生体ヒト骨格筋のせん断弾性率が弛緩時の数 $\mathrm{kPa}$（約 $1.5\text{--}6\ \mathrm{kPa}$）から等尺性能動収縮時に **$30\text{--}100\ \mathrm{kPa}$ 超（5〜20倍以上）**へ急増することを実証。
12. **Blemker, S. S., Pinsky, P. M., & Delp, S. L. (2005)**.  
    *A 3D model of muscle reveals the causes of nonuniform strains in the biceps brachii.*  
    Journal of Biomechanics, 38(4), 657–665.  
    DOI: `10.1016/j.jbiomech.2004.04.009`  
    - **内容**: 準非圧縮横断等方性超弾性＋能動線維応力（最大等尺性応力 $\sigma_{\max} \approx 300\ \mathrm{kPa}$、活動度 $a \in [0,1]$）の3次元有限要素定式化（`L3` で採用）。

### 2.5 皮下脂肪組織の超弾性・粘弾性特性
13. **Sommer, G., Eder, M., Kovacs, L., Pathak, H., Bonitz, L., Mueller, C., Regitnig, P., & Holzapfel, G. A. (2013)**.  
    *Multiaxial mechanical properties and constitutive modeling of human adipose tissue.*  
    Acta Biomaterialia, 9(11), 9036–9048.  
    DOI: `10.1016/j.actbio.2013.06.011`  
    - **内容**: ヒト皮下脂肪組織の二軸引張および三軸単純せん断試験。微小ひずみ域の初期せん断弾性率 $\mu \approx 0.5\text{--}1.5\ \mathrm{kPa}$、コラーゲン隔壁（septa）による有限ひずみ域の非線形硬化とヒステリシスを定量化。
14. **Alkhouli, N., Mansfield, J., Green, E., Bell, J., Knight, B., Liversedge, N., Tham, J. C., Welbourn, R., Shore, A. C., Kos, K., & Winlove, C. P. (2013)**.  
    *The mechanical properties of human adipose tissues and their relationships to the structure and composition of the extracellular matrix.*  
    American Journal of Physiology-Endocrinology and Metabolism, 305(12), E1427–E1435.  
    DOI: `10.1152/ajpendo.00111.2013`  
    - **内容**: ヒト皮下白色脂肪の単軸・粘弾性緩和試験。低ひずみ初期ヤング率 $E_0 = 1.6 \pm 0.8\ \mathrm{kPa}$（非圧縮換算 $\mu_0 \approx 0.53 \pm 0.27\ \mathrm{kPa}$）、高ひずみ接線弾性率 $11.7 \pm 6.4\ \mathrm{kPa}$、2項指数応力緩和を報告。
15. **Comley, K., & Fleck, N. A. (2010)**.  
    *A micromechanical model for the Young's modulus of adipose tissue.*  
    International Journal of Solids and Structures, 47(21), 2982–2990.  
    DOI: `10.1016/j.ijsolstr.2010.07.001`  
    - **内容**: 脂肪細胞とコラーゲン網目構造の微視力学モデルおよび準静的弾性率（約 $1\text{--}2\ \mathrm{kPa}$）のひずみ速度依存性。
16. **Gefen, A., & Haberman, E. (2007)**.  
    *Viscoelastic properties of ovine adipose tissue covering the gluteus muscles.*  
    Journal of Biomechanical Engineering, 129(6), 924–930.  
    DOI: `10.1115/1.2800830`  
    - **内容**: 大臀筋を覆う臀部脂肪組織の粘弾性押込試験。ポアソン比 $\nu \approx 0.495$、長期弾性率約 $10.3\ \mathrm{kPa}$、高速度域での短時間剛性上昇を報告。

### 2.6 筋膜・皮膚の材料特性および組織間滑走条件
17. **Stecco, A., Gilliar, W., Hill, R., Fullerton, B., & Stecco, C. (2013)**.  
    *The anatomical and functional relation between gluteus maximus and fascia lata.*  
    Journal of Bodywork and Movement Therapies, 17(4), 512–517.  
    DOI: `10.1016/j.jbmt.2013.04.004`  
    - **内容**: 大臀筋表層筋膜・大腿筋膜（fascia lata）・腸脛靱帯の解剖学的連続性と張力伝達機構。
18. **Stecco, C., Stern, R., Porzionato, A., Macchi, V., Masiero, S., Stecco, A., & De Caro, R. (2011)**.  
    *Hyaluronan within fascia in the etiology of myofascial pain.*  
    Surgical and Radiologic Anatomy, 33(10), 891–896 (`PMID: 21964857`).  
    DOI: `10.1007/s00276-011-0876-9`  
    - **内容**: 深筋膜（厚さ約 $0.9\text{--}1.7\ \mathrm{mm}$）の繊維サブレイヤー間および筋上膜との境界に存在する厚さ約 $43 \pm 12\ \mu\mathrm{m}$ のヒアルロン酸（HA）疎性結合組織滑走層を組織学・超音波で同定（`L2` における接着 vs 接線滑り境界条件の根拠）。
19. **Ní Annaidh, A., Bruyère, K., Destrade, M., Gilchrist, M. D., & Otténio, M. (2012)**.  
    *Characterization of the anisotropic mechanical properties of excised human skin.*  
    Journal of the Mechanical Behavior of Biomedical Materials, 5(1), 139–148.  
    DOI: `10.1016/j.jmbbm.2011.08.016`  
    - **内容**: ヒト背部・体幹皮膚のLanger線異方性引張試験。微小ひずみtoe領域の初期勾配 $1.18 \pm 0.88\ \mathrm{MPa}$（生体内微小変形真皮膜換算せん断剛性 $10\text{--}50\ \mathrm{kPa}$、厚さ $1.5\text{--}2.5\ \mathrm{mm}$）。

### 2.7 歩行時の骨盤・股関節周辺表面変位（Soft Tissue Artifact: STA）と揺動質量（Wobbling Mass）
20. **Fiorentino, N. M., Atkins, P. R., Kutschke, M. J., Goebel, J. M., Foreman, K. B., & Anderson, A. E. (2017)**.  
    *Soft tissue artifact causes significant errors in the calculation of joint angles and range of motion at the hip.*  
    Gait & Posture, 55, 184–190.  
    DOI: `10.1016/j.gaitpost.2017.03.033`  
    - **内容**: 二方向X線透視（dual fluoroscopy）と光学マーカーの同時計測により、歩行時の骨盤・近位大腿皮膚マーカーの骨格に対する実測STA（数 $\mathrm{mm}$ 〜 最大 $30\text{--}54\ \mathrm{mm}$ オーダー）を直接定量化。股関節角度変化に伴う幾何学的軟部組織シフトがSTAの主成分を含むことを示す。
21. **Leardini, A., Chiari, L., Della Croce, U., & Cappozzo, A. (2005)**.  
    *Human movement analysis using stereophotogrammetry: Part 3. Soft tissue artifact assessment and compensation.*  
    Gait & Posture, 21(2), 212–225.  
    DOI: `10.1016/j.gaitpost.2004.05.002`  
    - **内容**: 体表マーカー変位が「骨格運動に対する軟部組織の慣性揺動」だけでなく「関節運動・筋収縮に伴う系統的な形状変形（active/kinematic deformation）」を強く含むことを総括。
22. **Gruber, K., Ruder, H., Denoth, J., & Schneider, K. (1998)**.  
    *A comparative study of impact dynamics: wobbling mass model versus rigid body models.*  
    Journal of Biomechanics, 31(5), 439–444.  
    DOI: `10.1016/S0021-9290(98)00033-5`  
    - **内容**: 接地衝撃時に軟部組織を骨格から弾性・減衰結合された揺動質量（wobbling mass）として分離することで、完全剛体モデルと比べ骨格伝達ピーク反力・関節トルクが大幅に変化することを実証。
23. **Pain, M. T. G., & Challis, J. H. (2006)**.  
    *The influence of soft tissue movement on ground reaction forces, joint torques and joint reaction forces in drop landings.*  
    Journal of Biomechanics, 39(1), 119–125.  
    DOI: `10.1016/j.jbiomech.2004.10.036`  
    - **内容**: 下肢・骨盤帯の軟部組織運動が接地反力および股関節を含む関節反力・関節トルクを系統的に低減・位相変化させることを定量化（仮説 **H4**・**H5** の比較背景）。
24. **Christensen, K. B., Günther, M., Schmitt, S., & Siebert, T. (2023)**.  
    *Muscle wobbling mass dynamics: eigenfrequency dependencies on activity, impact strength, and ground material.*  
    Scientific Reports, 13, 19575.  
    DOI: `10.1038/s41598-023-45821-w`  
    - **内容**: 筋活動レベルの上昇に伴い下肢軟部組織（wobbling mass）の固有振動数が有意に上昇（約 $10\text{--}40\%$ シフト）することを実験的に実証（仮説 **H3** の直接的実験根拠）。

### 2.8 三次元準非圧縮超弾性有限要素法（体積ロッキング回避）
25. **de Souza Neto, E. A., Perić, D., Dutko, M., & Owen, D. R. J. (1996)**.  
    *Design of simple low order finite elements for large strain analysis of nearly incompressible solids.*  
    International Journal of Solids and Structures, 33(20–22), 3277–3296.  
    DOI: `10.1016/0020-7683(95)00259-6`  
    - **内容**: 有限変形準非圧縮超弾性体（$\nu \to 0.5$）における体積ロッキングを回避する $\bar{\mathbf{F}}$（F-bar）法。要素中心（または要素平均体積変化率 $\bar{J}$）と偏差変形勾配 $J^{-1/3}\mathbf{F}$ の乗算分離により、アワーグラス不安定を起こさず体積ロッキングを除去する8節点六面体定式化（本研究 `Hex8-Fbar` ソルバーの理論基盤）。

---

## 3. パラメータ別出典・測定条件・分類一覧表

| パラメータ | 記号 | 採用値 / 範囲 | 単位 | 分類 | 主要出典（DOI） | 測定方法・部位・周波数・ひずみ条件 |
| :--- | :---: | :---: | :---: | :---: | :--- | :--- |
| 大臀筋密度 | $\rho_m$ | $1060$ | $\mathrm{kg/m^3}$ | **A** | Ward et al. 2009 (`10.1007/s11999-008-0594-8`) | ヒト遺体大臀筋体積・質量換算（標準骨格筋密度） |
| 皮下脂肪密度 | $\rho_f$ | $930$ | $\mathrm{kg/m^3}$ | **B** | Sommer et al. 2013 (`10.1016/j.actbio.2013.06.011`) | ヒト皮下白色脂肪組織（$920\text{--}950\ \mathrm{kg/m^3}$ 中央値） |
| 大臀筋基準厚さ（中央ピーク〜辺縁） | $h_m$ | $38.0 \to 11.0$ | $\mathrm{mm}$ | **A** | Linder-Ganz et al. 2007 (`10.1016/j.jbiomech.2006.06.020`) | 非荷重ヒト臀部MRI断面（$20\text{--}45\ \mathrm{mm}$ 範囲内；片側筋体積 $558.6\ \mathrm{cm}^3 = 0.592\ \mathrm{kg}$） |
| 臀部皮下脂肪基準厚さ（中央〜下部〜辺縁） | $h_f$ | $24.0\text{ (下部 }29\text{)} \to 9.0$ | $\mathrm{mm}$ | **A** | Then et al. 2012 / Linder-Ganz et al. 2007 | 非荷重ヒト臀部MRI断面（$15\text{--}35\ \mathrm{mm}$ 範囲内；片側脂肪体積 $481.0\ \mathrm{cm}^3 = 0.447\ \mathrm{kg}$） |
| 大臀筋筋束走行角 | $\theta_{\mathrm{fib}}$ | $38^\circ$（$32^\circ\text{--}45^\circ$） | $\mathrm{deg}$ | **A** | Barker et al. 2014 (`10.1002/ca.22233`) | ヒト遺体大臀筋解剖（仙腸部から外下方・大腿骨殿筋粗面／腸脛靱帯方向） |
| `SetA` 大臀筋長期せん断弾性率 | $\mu_{m,\infty}^{(A)}$ | $881$ | $\mathrm{Pa}$ | **A** | Then et al. 2012 (`10.1016/j.jbiomech.2012.01.037`) | 生体ヒト臀部MRI＋押込逆FEM（弛緩時・筋線維横断圧縮、最大押込 $40\ \mathrm{mm}$、準静的平衡） |
| `SetA` 大臀筋瞬時せん断弾性率 | $\mu_{m,0}^{(A)}$ | $1032$ | $\mathrm{Pa}$ | **A** | Then et al. 2012 (`10.1016/j.jbiomech.2012.01.037`) | 同上（ステップ押込緩和初期値） |
| `SetA` 脂肪・皮膚複合長期せん断弾性率 | $\mu_{f,\infty}^{(A)}$ | $1850$ | $\mathrm{Pa}$ | **A** | Then et al. 2012 (`10.1016/j.jbiomech.2012.01.037`) | 生体ヒト臀部MRI＋押込逆FEM（表層皮膚・皮下脂肪一体層、準静的平衡） |
| `SetA` 脂肪・皮膚複合瞬時せん断弾性率 | $\mu_{f,0}^{(A)}$ | $1920$ | $\mathrm{Pa}$ | **A** | Then et al. 2012 (`10.1016/j.jbiomech.2012.01.037`) | 同上（ステップ押込緩和初期値） |
| `SetB` 弛緩骨格筋有効せん断弾性率 | $\mu_{m,\infty}^{(B)}$ | $3200$ | $\mathrm{Pa}$ | **B** | Knight et al. 2022 (`10.1109/TMI.2021.3106278`) / Gennisson 2010 | 生体ヒト骨格筋3D回転SWE（$\mu_T=1.93\ \mathrm{kPa},\ \mu_L=5.77\ \mathrm{kPa}$ の等方有効代表値、微小ひずみ波伝播 $100\text{--}600\ \mathrm{Hz}$） |
| `SetB` 純皮下脂肪初期せん断弾性率 | $\mu_{f,\infty}^{(B)}$ | $650$ | $\mathrm{Pa}$ | **B** | Alkhouli et al. 2013 (`10.1152/ajpendo.00111.2013`) / Sommer 2013 | 摘出ヒト皮下白色脂肪（$E_0=1.6\pm 0.8\ \mathrm{kPa} \Rightarrow \mu_0\approx 530\ \mathrm{Pa}$、三軸単純せん断 $0.5\text{--}1.0\ \mathrm{kPa}$、低ひずみ $\varepsilon < 10\%$） |
| 軟部組織有効ポアソン比 | $\nu$ | $0.495$ | $-$ | **B** | Gefen & Haberman 2007 (`10.1115/1.2800830`) | 臀部脂肪押込試験（準非圧縮 $\kappa = \frac{2\mu(1+\nu)}{3(1-2\nu)} \approx 99.7\,\mu$） |
| 粘弾性遅延時間（Kelvin-Voigt） | $\tau_d$ | $0.012\text{--}0.018$ | $\mathrm{s}$ | **C** | Van Loocke 2008 / Pain & Challis 2006 整合近似 | $5\text{--}15\ \mathrm{Hz}$ 歩行衝撃帯域で減衰比 $\zeta \approx 0.04\text{--}0.09$ を与える受動非負散逸粘弾性近似 |
| `L2` 深筋膜膜厚・面内引張剛性（予定） | $h_{\mathrm{fas}}, E_{\mathrm{fas}}$ | $1.0\ \mathrm{mm},\ 15\text{--}50\ \mathrm{MPa}$ | $\mathrm{mm, MPa}$ | **B** | Stecco et al. 2011, 2013 (`10.1016/j.jbmt.2013.04.004`) | 大腿筋膜・臀筋膜超音波厚計測および引張試験（引張のみ負担する薄膜拘束） |
| `L2` 皮膚膜厚・微小ひずみ剛性（予定） | $h_{\mathrm{skin}}, \mu_{\mathrm{skin}}$ | $1.8\ \mathrm{mm},\ 15\text{--}40\ \mathrm{kPa}$ | $\mathrm{mm, kPa}$ | **B** | Ní Annaidh et al. 2012 (`10.1016/j.jmbbm.2011.08.016`) | ヒト体幹皮膚引張toe領域の微小変形換算膜剛性 |
| `L3` 能動収縮最大等尺性応力（予定） | $\sigma_{\max}$ | $250\text{--}300$ | $\mathrm{kPa}$ | **B** | Blemker et al. 2005 (`10.1016/j.jbiomech.2004.04.009`) | 骨格筋3D有限要素能動収縮モデル（活動時せん断剛性 $5\text{--}15\times$ 増大を併用） |
| P1対照用片側総質量 | $M_{\mathrm{P1}}$ | $0.500$ | $\mathrm{kg}$ | **D** | 本リポジトリ `gait/v01` P0/P1 仕様 | P1二足移動実験の人工対照質量（人体有効振動質量として固定せず比較基準としてのみ保存） |

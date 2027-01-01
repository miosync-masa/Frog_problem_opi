# P0 股関節パラメータの独立変更

gait/p0-implementation の gait/v01 で generate_models.py が出力した models/M0.xml〜M5.xml を読み込む。既存の生成器やモデルは編集しない。ZIPに同梱した6体は同ブランチから取得した基準用コピー。リポジトリに導入する際は Python 2本と本文書のみを同じ階層に追加し、models は上書きしない。

このディレクトリから実行する。各出力先は新規ディレクトリを指定する。

```sh
python3 -B test_body_variants.py
python3 body_variants.py baseline
python3 body_variants.py wide --spec '{"hip_width_m":0.22}'
python3 body_variants.py rom --spec '{"hip_x":{"range_deg":[-25,10]}}'
python3 body_variants.py both --spec '{"hip_width_m":0.22,"hip_x":{"range_deg":[-25,10]}}'
```

通常実行は mujoco が必要。初期状態で有効な床以外の貫通接触と無入力15ステップの警告・非有限加速度を検査する。接触無効ペアの隙間、運動時の干渉、歩行安定性やP0全回帰は別途検証する。標準ライブラリだけでXMLを比較する場合は --xml-only を追加する。manifest.json に検査モード、変更指定、入出力ハッシュを記録する。

hip_width_m は左右股関節中心間距離[m]。大腿原点の左右位置のみを変更する。足の初期位置と全身慣性は結果として変わる。骨盤外形と臀部取付位置は固定。hip_x, hip_y, hip_z は左右のローカル軸規約に従う。各軸の range_deg [度]、stiffness [Nm/rad]、damping [Nm s/rad]、gear [モーターの伝達倍率] は独立指定できる。筋肉の生理学的な可動域や筋力を直接表すものではない。入力値の人体妥当性は保証しない。

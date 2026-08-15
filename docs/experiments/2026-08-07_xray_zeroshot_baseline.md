# X線ドメイン ゼロショット・ベースライン（ファインチューニング前）

2026-08-07計測。ファインチューニングの効果を後で測るための「前」の記録。
生の実測値は同ディレクトリの`2026-08-07_xray_zeroshot_baseline.json`
（`outputs/benchmark_results_xray_samples.json`のスナップショット）。

## 位置づけ

商用利用を前提にしない実験ブランチとして、学術ライセンス限定のCLCXrayデータセットを
使用することを許可された（2026-08-07判断）。これに伴い、モデル選定でも
Ultralytics YOLO（AGPL-3.0）を制約なく使えるようになった
（docs/model_selection.mdの3段階フィルタのうち、条件2「商用利用可・ソース開示不要」は
本実験には非適用）。

## データセット

- **CLCXray** val2017分割より10枚を使用（全体は956枚・2317アノテーション、12クラス）
- クラス体系: `blade, scissors, knife, dagger, SwissArmyKnife, PlasticBottle, Cans,
  VacuumCup, GlassBottle, CartonDrinks, Tin, SprayCans`（COCOの80クラスとは無関係）
- アノテーションファイル: `xray_samples/instances_val2017.json`
- **重要**: この10枚はCLCXrayの`val2017`（検証）分割由来。今後ファインチューニングに
  使う学習データは`train2017`側からのみ取得し、この10枚を学習データに混入させないこと
  （リーク防止）

## 使用モデル（いずれもファインチューニングなし、COCO事前学習のまま）

- YOLO26s（Ultralytics、19.5MB）
- RF-DETR Nano（Roboflow、349.3MB）

## 結果

| 画像 | 正解(CLCXray) | YOLO26s | RF-DETR Nano |
|---|---|---|---|
| 05_43_54_156.png | PlasticBottle | 検出なし | bottle(0.39) △ |
| 07_03_17_890.png | VacuumCup×2 | handbag(0.32) ✗ | bottle(0.59) ✗ |
| 07_05_39_468.png | SprayCans+PlasticBottle | cake(0.71) ✗ | mouse(0.25) ✗ |
| 07_05_39_937.png | SprayCans | truck(0.59) ✗ | suitcase(0.48) ✗ |
| 07_08_09_500.png | PlasticBottle | toothbrush(0.40) ✗ | vase(0.47) ✗ |
| 08_55_09_862.png | blade | 検出なし | suitcase+handbag ✗ |
| 09_06_59_000.png | scissors | person(0.49) ✗ | kite+person ✗ |
| 09_14_38_863.png | dagger+scissors | suitcase(0.60) ✗ | clock(0.45) ✗ |
| 09_17_22_439.png | dagger+scissors | suitcase(0.90) ✗ | airplane(0.59) ✗ |
| 09_23_50_126.png | SwissArmyKnife+scissors | suitcase(0.68) ✗ | scissors(0.66) ✓ |

**正解数**: YOLO26s = 0/10、RF-DETR Nano = 1/10（部分正解の△は不正解扱い）

## 所見

- COCO事前学習のまま（ファインチューニングなし）では、X線ドメインに対してほぼ無力
  （一般的な写真とX線透過画像はモダリティが根本的に異なるため、事前の予想通り）
- 刃物系5枚（blade/scissors/dagger/SwissArmyKnife）のうち、正しく検出できたのは
  RF-DETRの1件のみ。stop_list該当判定は現状ほぼ機能しない
- この結果が「ファインチューニング前」の基準値。ファインチューニング後に
  同じ10枚・同じ手法で再計測し、改善幅を比較する

## 既知の限界

- n=10と極小、統計的な精度評価ではない
- CPU実行、単発計測（繰り返し平均なし）
- 「△」（惜しい）を不正解扱いにするなど、正解判定はこの文書時点での目視判断であり
  IoU等の厳密な評価指標は使っていない

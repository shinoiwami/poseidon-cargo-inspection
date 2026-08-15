# 実験設計（2026-08-08作成、2026-08-10更新）

**更新履歴**: 当初の設計から以下が追加された。
- ②④のアンサンブルは、当初OR方式（`EnsembleDetector`、取りこぼさない）のみを想定していたが、
  現場の運用面（検査員の負荷）を踏まえてAND方式（`AndEnsembleDetector`、全員一致のみ採用、
  比較専用実装）も追加で計測することにした
- 検証データをn=10からn=30へ拡張した。その結果、単体最強モデルの順位がn=10とn=30で
  入れ替わるという発見があり、n=10の結果が統計的に信頼できなかったことが判明した
  （詳細はdocs/experiments/2026-08-08_measurement_1_2_3_4_summary.md）
- 計測方法にRecall(AR)を追加（下記参照。実装上は元々COCO標準指標として計算済みだった
  ものを、報告に明示的に含めるようにした）
- 学習用データを当初の104枚目標(実績80枚)から、200枚へ拡張し、4モデル全てを再学習・
  再計測した。単体最強RF-DETR NanoのAP50が0.4998→0.6695まで向上し、先行研究PRISM-X
  （AP50=64.7%）を上回った（詳細はdocs/experiments/2026-08-10_measurement_3_4_200img_summary.md）。
  さらなる拡張に備えた予備100枚も別途確保済み（未合流、docs/data_sources.md参照）

## 目的

Cargo Inspection AIとして、X線写真による検査において検査員をサポートし、検査業務を
効率化することで検知率を上昇させて犯罪を抑止する。

## 対象モデル

YOLO26n、YOLO26s、RF-DETR Nano、Faster R-CNN(ResNet50-FPN)

（YOLOX・RTMDetは資本主義国発祥・管理下の基準で対象外。docs/model_selection.md参照。
YOLO26n/sを除く他モデルとの3系統アンサンブルの考え方も同文書参照）

## 計測対象

- **①** 学習前のそれぞれ単体の精度を測定する
- **②** 学習前の {YOLO26s, RF-DETR Nano} {YOLO26s, Faster R-CNN}
  {RF-DETR Nano, Faster R-CNN} {YOLO26s, RF-DETR Nano, Faster R-CNN}
  の4組み合わせで、アンサンブルした精度を測定する（OR方式・AND方式の両方）
- **③** 学習後のそれぞれ単体の精度を測定する
- **④** 学習後の同上4組み合わせで、アンサンブルした精度を測定する（OR方式・AND方式の両方）

## 計測方法

- **mAP**（IoUマッチング、`pycocotools`のCOCOeval標準指標）
- **Recall(AR)**（AR1/AR10/AR100。先行研究との比較のため、mAPと併記する。
  `scripts/coco_eval.compute_map()`で元々計算済みだった値を報告に明示する）
- **推論レイテンシ**(ms/枚)（外れ値を除外した平均、`scripts/measure_utils.trimmed_mean`）
- **ピークメモリ使用量**（外れ値を除外した平均、`scripts/measure_utils.PeakMemoryTracker`）
- **モデルサイズ**(MB)

## 設計上の注意点

- 学習前(①②)のモデルはCOCOの80クラス語彙で出力するが、評価に使うCLCXrayの正解ラベルは
  12クラスの別語彙（`blade, scissors, knife, dagger, SwissArmyKnife, PlasticBottle,
  Cans, VacuumCup, GlassBottle, CartonDrinks, Tin, SprayCans`）。クラス名の文字列が
  一致しないため、①②のmAPは機械的にはほぼ0に近い値になる見込み。これは不具合ではなく
  「ドメインギャップの実証」そのものとして、そのまま報告する
- 学習・評価データの分割はCLCXray公式のtrain2017/val2017分割を使用
  （docs/data_sources.md、docs/experiments/参照）。リークは無い
- 評価用データ(val2017サブセット)はn=10で開始したが、統計的信頼性が低いことが判明し
  n=30へ拡張した（詳細はdocs/experiments/2026-08-08_measurement_1_2_3_4_summary.md）。
  80枚版では学習済みチェックポイントのエポックピーク選定もn=10で行っていたため
  n=30で選定し直す作業が必要だったが、200枚版（docs/experiments/2026-08-10_measurement_3_4_200img_summary.md）
  では最初からn=30で逐次評価しているため選定し直しは不要だった
  （RF-DETRのみ「最良のみ保存」方式のため、両バージョンともbest_regularチェックポイントを継続使用）

## 優先度の定義

**優先度 = 物体個別に設定された危険度 × 検知の確信度**
（`config/stop_list.yaml`のdanger_level × 検出confidence。実装は
`cargo_inspection/pipeline.py`のInspectionPipeline.inspect()）

1画像で複数の危険物が判定された場合、個々の優先度は保持しつつ、**画像全体に対しては
最も優先度の高いものを適用する**（検査目的のため、平均で薄めない。
`InspectionResult.priority` = flagged対象のうち最大値）。

## その後の計画

学習データを200枚へ拡張して再計測した時点（YOLO26s使用アンサンブル、n=30）では、**単体最強の
RF-DETR Nano（AP50=0.6695、80枚時点の0.4998からさらに向上）を上回るアンサンブル構成は
無かった**（詳細はdocs/experiments/2026-08-10_measurement_3_4_200img_summary.md）。

その後、アンサンブルのYOLOをYOLO26s→YOLO26nに揃えて再計測した際、一時的に
「YOLO26n+RF-DETR(OR)が単体最強RF-DETR Nanoを上回った」という結果を得たが、これは
**比較対象のn（検証画像枚数）が揃っていなかったことによる誤りだった**（アンサンブル側は
既にn=40、比較先の単体側はn=30のままだった）。単体側もn=40で揃えて再計算した結果、

**単体RF-DETR Nano(AP50=0.8377, n=40)が再びすべてのアンサンブル構成（最良はYOLO26s+RF-DETR(OR)=0.7710）を
上回り、「アンサンブルは単体を超えられない」という従来の結論が確認された**
（詳細はdocs/experiments/2026-08-10_measurement_ensemble_yolo26n_200img_summary.md、
訂正履歴を含む）。

なお同一モデル・同一チェックポイントでもn=30→n=40でAP50が0.6695→0.8377まで動いており、
n=40でもまだ検証データとして完全に安定しているとは言い切れない。今回の数値も
「現時点で最も信頼できる暫定値」として扱う。

現時点の方針:

- **主判定モデルはRF-DETR Nano単体を継続採用**
- 他モデル単体・アンサンブル全パターン(OR/AND、YOLO26n版に統一)の判定結果も、参考情報として
  画面に一覧表示する（トグルではなく一度に全部見せる方式）
- 画像はサーバに保持せず、判定後に削除する
- 次のステップはGradioデモの実装（`config/annotations_xray.yaml`・`config/stop_list_xray.yaml`の
  作成、`AndEnsembleDetector`の`cargo_inspection/detector.py`への正式組み込みを含む）

## 実機デプロイの制約（精度とは別軸の検討）

上記は精度中心の計測結果だが、実際の検査装置に載せる場合はメモリ・レイテンシという
別軸の制約がある（想定される現場PCのスペック、SaaS不可の理由、8GB/16GB機での
モデル上限、許容レイテンシの仮基準など）。詳細は`docs/deployment_constraints.md`を参照。
論文化する際、この観点も精度の議論と併記する価値がある。

# 検出モデル選定の経緯

物体検出バックエンドをどう選んだか、その手順と理由の記録。実測比較の詳細は
[model_comparison.md](model_comparison.md) を参照。

## 選定手順（3段階のフィルタ）

以下の順で候補を絞り込んだ。1・2は足切り条件、3は残った候補の中での選択基準。

### 1. 資本主義国発祥・管理下であること

POSEIDON構想が掲げる「経済安全保障インフラの独占的プロバイダー」という立ち位置と、
中国系ベンダー排除の政策的動きがある市場（インド等）を将来のターゲットとして
検討していることを踏まえ、検出モデルの土台となるツール自体の出自を確認した。

| 候補 | 開発元 | 国 | 判定 |
|---|---|---|---|
| YOLO（Ultralytics） | Ultralytics Inc. | 米国 | 通過 |
| RF-DETR | Roboflow Inc. | 米国 | 通過 |
| torchvision(Faster R-CNN等) | Meta | 米国 | 通過 |
| YOLOX | Megvii(旷视科技) | 中国 | **除外** |
| RTMDet | Shanghai AI Laboratory | 中国 | **除外** |

YOLOXはライセンス単体（Apache 2.0）は問題ないが、開発元が中国企業のため、この段階で除外した。
RTMDetも当初「MITライセンスで問題なし」と見えたが、開発元を辿るとShanghai AI Laboratory
（上海AI研究所、中国）であることが判明し、同様に除外した。

**留意点**: ここでの確認は「本社所在地・開発主体がどこか」の一次調査に留まる。出資構成や
実質的な支配関係まで踏み込んだ精査はしていない。「管理下」まで厳密に問うなら、本来はより
深い企業調査が必要。

この「他国への依存を避ける」という発想は、デプロイ形態の検討（SaaS不可・オンプレ前提）とも
一貫している。`docs/deployment_constraints.md`参照。

### 2. 商用利用可能で、ソース開示不要のライセンスであること

| 候補 | ライセンス | 商用利用 | ソース開示義務 |
|---|---|---|---|
| YOLO（Ultralytics） | AGPL-3.0 / Enterprise | 可 | **デフォルトはAGPL-3.0で開示義務あり**（ネットワーク越しの提供も対象）。開示不要にするには有償のEnterprise Licenseが必要 |
| RF-DETR | Apache 2.0 | 可 | 不要（無償） |
| torchvision(Faster R-CNN等) | BSD-3-Clause | 可 | 不要（無償） |

YOLOは1で除外されなかったが、2の条件を無償では満たさない。「ソース開示不要」を無条件で
満たすのはRF-DETRとtorchvisionのみ。YOLOは条件付き（Enterprise Licenseを購入すれば満たす）
として、参考比較対象に残した。

### 3. 残った候補の中で、精度が良く、処理速度が速いもの

1・2を無償で満たす候補はRF-DETRとtorchvisionの2つ。実測（`scripts/benchmark_detectors.py`、
詳細は[model_comparison.md](model_comparison.md)）で比較した結果:

| 指標 | RF-DETR Nano | torchvision Faster R-CNN |
|---|---|---|
| 最上位候補の正解率(3枚中) | 3/3 | 2/3 |
| 平均レイテンシ | 292 ms | 1,779 ms（約6倍遅い） |
| 誤検出・ノイズ | 少ない | 多い(1画像最大7件) |

torchvisionは精度・速度ともにRF-DETRに明確に劣ったため、この段階で除外。
**RF-DETR Nanoを実装の土台として採用。**

## YOLOを併走させる理由

YOLO（Ultralytics）は2の条件を無償では満たさないため、実装の土台としては採用していない。
ただし以下の理由で、比較対象として併走させる方針とした。

- 最も普及している検出モデルであり、精度・速度の基準点として有用
- 実測（YOLO26s）では、RF-DETR Nanoと同等の精度（3/3）を約18分の1のモデルサイズ・
  約1.8倍の速度で達成しており、無視できない差
- 将来、Enterprise Licenseの費用対効果が見合うと判断した場合の代替候補になりうる

したがって現状の結論は「RF-DETR Nanoを本実装のデフォルトとしつつ、YOLO26sを
`--backend yolo`で並走比較できる状態を保つ」。CLIの実装は
[cargo_inspection/detector.py](../cargo_inspection/detector.py)を参照。

## 除外した候補の扱い

YOLOX・RTMDetは1の時点で除外したため、精度・速度の実測比較は行っていない。もし将来
「資本主義国発祥・管理下」の条件を緩める判断があれば、再検討の余地はある
（RTMDetは文献値では速度面でかなり有力）。

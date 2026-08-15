# 物体検出モデル比較（実測）

2026-08-06、ローカルCPU環境（GPUなし）で実測比較した記録。n=3→n=10→n=13と、
Cargo文脈・旅客文脈・境界事例（木刀）を意識してサンプルを段階的に拡張した。

## 対象モデル

| モデル | ライセンス | 開発元 | 重みファイルサイズ（実測） |
|---|---|---|---|
| YOLO26n | AGPL-3.0 / Enterprise | Ultralytics（米国） | 5.3 MB |
| YOLO26s | AGPL-3.0 / Enterprise | Ultralytics（米国） | 19.5 MB |
| RF-DETR Nano | Apache 2.0 | Roboflow（米国） | 349.3 MB |
| Faster R-CNN(ResNet50-FPN, torchvision) | BSD-3-Clause | Meta/PyTorch（米国） | 159.7 MB |

YOLO26n・Faster R-CNNはn=3時点のみ計測（[docs/model_selection.md](model_selection.md)の
判断でtorchvisionは除外、YOLO26nはYOLO26sで代替したため未追試）。**以降の比較は
実装で併走するYOLO26s / RF-DETR Nanoの2つに絞って記載する。**

## 実行条件

- CPU実行（GPUなし）。文献値の多くはGPU/TensorRT前提のため、絶対値は直接比較できない
- 信頼度しきい値: 0.25
- 各モデル、1回ウォームアップ実行後に各画像1回ずつ計測（繰り返し平均は取っていない）
- RF-DETRは未最適化状態（`optimize_for_inference()`未実行）
- 画像は解像度・ファイルサイズが不揃い（Wikimedia Commonsから収集した実写真のため）。
  レイテンシは画像サイズの影響も受けるため、モデル差と画像サイズ差が混ざっている点に注意
- 期待ラベルはファイル名・Wikimedia Commonsのカテゴリ情報から推測したもので、
  画像そのものを目視確認したわけではない

## サンプル一覧（n=13）

| ファイル | 想定文脈 | 期待される検出 |
|---|---|---|
| knife.jpg | 旅客（単体ナイフ、製品写真） | knife |
| knife2_tool.jpg | Cargo寄り（工具としてのナイフ） | knife |
| scissors.jpg | 旅客 | scissors |
| baseball_bat.jpg | 旅客/Cargo共通（単体、イラスト調） | baseball bat |
| baseball_bat2.jpg | 旅客/Cargo共通（複数、実写真） | baseball bat |
| bokken.jpg | **境界事例**（木刀＝形状は刃物だが材質は木） | COCO80クラスに該当なし |
| bottle.jpg | 旅客/Cargo共通（液体） | bottle |
| suitcase.jpg | 旅客 | suitcase |
| suitcase2_airport.jpg | 旅客（空港シーン） | suitcase, person |
| handbag_person.jpg | 旅客（人物に付随する鞄） | handbag, person |
| handbag2.jpg | 旅客（鞄単体、製品写真） | handbag |
| person_street.jpg | 中立（人物ベースライン） | person（街中シーンのため car 等も存在しうる） |
| cargo_port.jpg | Cargo（コンテナ港湾、ネガティブコントロール） | 該当なし（COCO80クラスに「コンテナ」は無い） |

## 実測結果サマリー（n=13）

| 指標 | YOLO26s | RF-DETR Nano |
|---|---|---|
| 平均レイテンシ | **164 ms** | 336 ms |
| モデルサイズ | **19.5 MB** | 349.3 MB |
| baseball_bat.jpg（イラスト調） | ❌ 検出漏れ | ❌ 検出漏れ |
| baseball_bat2.jpg（実写真、複数） | ✅ 正解（4件、conf 0.25〜0.89） | ✅ 正解（4件、conf 0.81〜0.85） |
| handbag_person.jpg（人物に付随） | person検出、**handbag漏れ** | person検出、**handbag漏れ**、**baseball bat(0.665)を誤検知** |
| handbag2.jpg（鞄単体） | ✅ 正解（conf 0.33、やや低信頼度） | ✅ 正解（conf 0.92） |
| bokken.jpg（境界事例） | 検出なし（空） | **「bed」(0.86)「tie」(0.85)を誤検知** |
| cargo_port.jpgでの誤検出 | bench(0.32)×1件 | bench(0.25〜0.26)×3件 |
| bottle.jpg / knife2_tool.jpg / suitcase2_airport.jpg | 全て正解 | 全て正解 |

## 新たに分かったこと（n=13で訂正・追加）

1. **baseball bat・handbagは「クラスの弱さ」ではなく「画像の種類」に依存していた**:
   n=10時点で「両モデルとも検出できない弱いクラス」と報告したが、これは誤りだった。
   実写真・複数個・製品写真といった条件が揃えば両モデルとも高信頼度で正しく検出する
   （baseball_bat2.jpg, handbag2.jpg）。逆に検出漏れが起きたのは、イラスト調の画像
   （baseball_bat.jpg）や、人物に付随する小さめ・部分的に隠れた物体（handbag_person.jpg）
   というケースで、これはモデル選定以前の「画像の性質」の問題だった
2. **bokken.jpgで、2モデルの失敗の質が明確に異なった**: 学習していない物体
   （木刀はCOCO80クラスに存在しない）に対して、YOLO26sは「検出なし」（沈黙）を返したのに対し、
   RF-DETR Nanoは「bed」「tie」を信頼度0.85超という高い自信度で誤検知した。
   今回はいずれもstop_listのカテゴリに該当しないため実害はなかったが、
   「知らないものに対して黙る」YOLO26sと「知らないものにも自信満々に答える」RF-DETR Nanoは、
   保安検査という用途では信頼性の質として無視できない違い
3. **RF-DETR Nanoの誤アラート事例が2件に増えた**: handbag_person.jpgの
   baseball bat(0.665)に続き、bokken.jpgでも高信頼度の誤検知が発生。いずれも今回の
   stop_list設定では実害はなかったが、「自信度の高い誤検知を起こしやすい」傾向は
   サンプル数が増えるほど再現している
4. **cargo_port.jpg（コンテナ港湾）では両モデルとも低信頼度のノイズを出すのみ**: 想定通り
   COCO80クラスに「コンテナ」相当が無いため意味のある検出はできない。誤検知件数は
   RF-DETR Nanoの方が多い（3件 vs 1件）
5. **速度・サイズの差はn=13でも変わらず**: YOLO26sが平均164ms、RF-DETR Nanoが平均336ms
   （約2.05倍）。モデルサイズは19.5MB vs 349.3MB（約18倍）

## 所見

- 精度そのものはほぼ互角という所見は維持されるが、**「知らないものへの反応」という軸で
  YOLO26sの方が保守的（沈黙）、RF-DETR Nanoの方が積極的（自信を持って誤答しがち）**
  という傾向がn=13で見えてきた。これは今回のstop_list設定ではたまたま実害が出ていないが、
  stop_categoriesを増やした場合にRF-DETR Nano側の誤アラート率が上がるリスクを示唆する
- baseball bat・handbagの検出漏れは「クラスの弱さ」ではなく「画像の質・物体の写り方」に
  起因していたため、今後さらに画像を増やす際は同じクラスを多様な構図（単体/複数、
  製品写真/生活シーン、隠れあり/なし）で揃えることが精度検証の質を上げる

## アンサンブル(多重防御)の設計変更履歴

上記の誤検知（bokken.jpgのbed/tie、handbag_person.jpgのbaseball bat）を受けて、
RF-DETR Nano + Faster R-CNNの2検出器アンサンブルを実装した
（`cargo_inspection/detector.py`の`EnsembleDetector`、YOLOはAGPL-3.0でソース開示が
絡むため相方には使わない。docs/model_selection.md参照）。

**最初にAND方式（両方一致した時だけ採用）を試したが、これは事故だった。**
knife.jpgで、Faster R-CNNがナイフを「chair」と誤認識し「knife」というクラス名を
一度も出さなかったため、RF-DETRが正しく検出していた本物のナイフごと
アンサンブルから消えてしまった（`flagged: false`）。保安検査では見逃し
(False Negative)は誤アラート(False Positive)より遥かにコストが高いため、
この設計は採用できないと判断した。

現在の設計は**UNION方式**（どちらか一方の検出でも取りこぼさない）に変更し、
代わりに「何個の検出器が同じクラスを検出したか」を`agreement`として記録する。
`priority = danger_level × confidence`（`config/stop_list.yaml`で設定、現状は
一律1）と合わせて出力し、`agreement`が少ない（＝片方のモデルしか言っていない）
検出は人間のレビュー時に区別できるようにした。knife.jpg（本物のナイフ、
agreement=1で正しく要確認に残る）とhandbag_person.jpg（baseball batの誤検知、
agreement=1で「片方のみ」と分かる）の両方で、この設計が意図通り動くことを確認済み。

## 今後の検証事項

- RF-DETR Nanoの「自信を持った誤検知」が偶然か傾向かを、さらに未知クラスの画像
  （bokken以外の境界事例）で確認する
- 引き続きn=13は動作確認レベル。本格的な精度評価にはCOCO val2017 + pycocotoolsでの
  mAP計算等、正解データ付きの評価が必要
- RF-DETRの`optimize_for_inference()`実行後の再計測
- 画像解像度を揃えた上でのレイテンシ再計測（現状は画像サイズ差がレイテンシ差に混入している）

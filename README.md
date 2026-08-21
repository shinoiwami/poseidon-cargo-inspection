# poseidon-cargo-inspection

*[English](README.en.md)*

POSEIDON 構想 1Q 実行（案 A: Cargo Inspection AI）のプロトタイプ実装。

コンテナ X 線画像 + CCTV 画像 + センサデータをマルチモーダル AI で統合解析し、
危険物・密貿易候補・改竄を検知する。詳細は POSEIDON 構想ドラフトを参照。

## ライセンス

本リポジトリのコードは **AGPL-3.0**（[LICENSE](LICENSE)）。また、ファイン
チューニング済みモデルは学術目的限定ライセンスの CLCXray データセットで
学習しており、**研究・学術目的以外での使用・再配布はできない**。依存
モデル・データセットごとのライセンス詳細は [NOTICE.md](NOTICE.md) を参照。

## 含まれていないもの・自分で再現するには

CLCXray（学術目的限定ライセンス）に由来する以下は、本リポジトリに含めていない
（現在・過去いずれのコミットにも含まれていない）。

- CLCXray の画像・アノテーション本体（`xray_train/`, `xray_samples/`）
- CLCXray でファインチューニング済みのモデル重み（`xray_train_runs/**/*.pt`,
  `*.pth`。学習過程の統計グラフ・設定・ログのみ含めている）

これらなしでも上記セットアップの通り動かせるが、その場合は事前学習済みの汎用
モデル（YOLO26s 等、初回実行時に自動ダウンロード）がそのまま使われ、X 線画像に
特化した検出精度（[docs/model_comparison.md](docs/model_comparison.md) 参照）は
再現できない。

CLCXray でのファインチューニングまで再現する場合:

1. [CLCXray 公式](https://github.com/GreysonPhoenix/CLCXray)から画像・アノテー
   ションを取得する（学術目的限定ライセンスへの同意が必要）。実際に使った取得元・
   取得記録は [docs/data_sources.md](docs/data_sources.md) を参照
2. `scripts/finetune_yolo.py` / `scripts/finetune_rfdetr.py` /
   `scripts/finetune_faster_rcnn.py` でバックエンドごとに学習する
3. 生成された重みは CLCXray のライセンスを引き継ぎ、研究・学術目的限定となる
   （[NOTICE.md](NOTICE.md) 参照）。再配布はできない

## 現状（最低限の機能）

ローカルに置いたサンプル画像を検査し、画像内の物体を識別して、検査結果を
JSON ファイルに書き出す最小構成。物体検出は複数バックエンドを差し替え可能な
構成になっており、既定は [RF-DETR](https://github.com/roboflow/rf-detr) Nano、
比較用に [Ultralytics YOLO](https://github.com/ultralytics/ultralytics)（YOLO26系）
も `--backend yolo` で選べる。選定理由は
[docs/model_selection.md](docs/model_selection.md)、実測比較は
[docs/model_comparison.md](docs/model_comparison.md) を参照。CLCXray データで
ファインチューニング済みだが、その重み自体は本リポジトリに含めていない
（詳細は下記「含まれていないもの・自分で再現するには」）。

構成上のポイントは以下 2 つで、いずれもコード変更ではなく `config/` 配下の
YAML ファイル編集だけで更新できる。

- `config/annotations.yaml`: 検出モデルの生クラス名 → 表示ラベル/カテゴリの
  対応表。現場での呼び方や分類を変えたいときはここを編集する。定義のない
  クラスは生クラス名がそのままラベルになる（`category: unclassified`）。
- `config/stop_list.yaml`: 「要確認」として止めるべきラベル/カテゴリの一覧。
  `stop_labels` は `annotations.yaml` の `label` 値、`stop_categories` は
  `category` 値と一致させる。`annotations.yaml` に無い生クラス名も、ここに
  直接書けばそのままラベルとして照合される。

### セットアップ

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

初回実行時、使用するモデルの学習済み重み（既定の RF-DETR Nano は約350MB、
YOLO26s は約20MB）がインターネットから自動ダウンロードされる。

### 実行

検査したい画像を `samples/` に置いて実行する。

```
python -m cargo_inspection samples/test1.jpg
```

結果は既定で `outputs/test1.json` に書き出される（`--output` で変更可）。
コンソールには `[要確認]` または `[問題なし]` の判定が出力される。

```
python -m cargo_inspection samples/test1.jpg --output outputs/result.json

# バックエンドを切り替える（既定は rfdetr / nano）
python -m cargo_inspection samples/test1.jpg --backend yolo --model yolo26s.pt
python -m cargo_inspection samples/test1.jpg --backend rfdetr --model small
```

### テスト

検出モデル（ultralytics/torch）を使わず、アノテーション付けと止めるべき
ものリストの照合ロジックだけを検証する単体テストを用意している。

```
pip install -r requirements-dev.txt
pytest
```
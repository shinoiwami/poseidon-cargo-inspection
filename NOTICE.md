# NOTICE — ライセンスに関する注記

## 本リポジトリのコードのライセンス

本リポジトリ自身のコード（`cargo_inspection/`, `app.py`, `scripts/` 等）は
**AGPL-3.0**（GNU Affero General Public License v3.0、[LICENSE](LICENSE)参照）
の下で提供する。

これは著者の意図というより、依存関係の帰結である。検出バックエンドの一つとして
[Ultralytics YOLO](https://github.com/ultralytics/ultralytics)（デフォルトで
AGPL-3.0）を利用しており、AGPL-3.0はネットワーク越しの提供（SaaS等）も対象に
含む強いコピーレフト条項を持つ。これを組み込んだ本リポジトリ全体をAGPL-3.0の下で
提供するのが、最も安全かつ正確な扱いとなる。

## 依存モデル・ライブラリのライセンス

| コンポーネント | ライセンス | 開示義務 | 用途 |
|---|---|---|---|
| [Ultralytics YOLO](https://github.com/ultralytics/ultralytics)（YOLO26系） | AGPL-3.0 / Enterprise | デフォルトはAGPL-3.0でソース開示義務あり（ネットワーク越しの提供も対象。有償Enterprise Licenseで開示不要化も可） | 比較用検出バックエンド |
| [RF-DETR](https://github.com/roboflow/rf-detr) | Apache 2.0 | 不要 | 主要検出バックエンド |
| [torchvision](https://github.com/pytorch/vision)（Faster R-CNN） | BSD-3-Clause | 不要 | 比較用検出バックエンド |

選定理由の詳細は [docs/model_selection.md](docs/model_selection.md) を参照。

## 学習データ（CLCXray）のライセンス

本リポジトリのファインチューニング済みモデルは
[CLCXray](https://github.com/GreysonPhoenix/CLCXray)
（Cutters and Liquid Containers X-ray Dataset）で学習している。CLCXrayは
**学術・研究目的限定のライセンスであり、商用利用は許可されていない**。

- CLCXrayのデータセット自体は本リポジトリに含めていない（`.gitignore`で除外）
- CLCXrayで学習したファインチューニング済み重み（`.pt` / `.pth`）は、上記コードの
  AGPL-3.0ライセンスとは**別の制約として**、CLCXrayのライセンス条項を引き継ぐ。
  研究・学術目的以外での使用・再配布はできない
- 商用展開する場合は、CLCXrayに代わる別途ライセンス取得済みデータへの
  差し替えが必須（詳細は [docs/data_sources.md](docs/data_sources.md) 参照）

## デモ（Gradio, `app.py`）について

デモは上記いずれの制約の対象でもある。研究目的限定であることを画面上にも
明示している（英語 "(Research Purpose Only)" / 日本語「（研究目的限定）」）。

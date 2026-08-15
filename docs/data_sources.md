# 外部データセットの入手元記録

## CLCXray

- **データセット**: CLCXray（Cutters and Liquid Containers X-ray Dataset）
- **公式配布元**: https://github.com/GreysonPhoenix/CLCXray
- **ライセンス**: 学術目的限定、**商用利用不可**（リポジトリのREADME・関連論文に明記）
- **本リポジトリでの利用根拠**: 2026-08-07、POSEIDON本体（商用販売前提）とは切り離した
  研究専用ブランチとして、モデル選定・データ調達の制約を一時的に緩めることを決定
  （docs/model_selection.md参照）。この決定に基づき、学術ライセンス限定のCLCXrayを
  評価・ファインチューニング用途で使用している。**商用展開時にはCLCXrayは使えないため、
  別途ライセンス取得済みデータへの差し替えが必要**なことに注意。

### 実際に使ったダウンロード元

READMEには2つの配布元が記載されている。

- Baidu Cloud（本家）: https://pan.baidu.com/s/1fYwxiyGG8cJndebMO4Bn9A （パスワード: `clcx`）
  — 未使用（帯域制限等を懸念し、下記Google Driveミラーを使用）
- **Google Drive（実際に使用したミラー）**:
  https://drive.google.com/drive/folders/1lzRp_prNwQU8w-rRYZrf4YpAFm4pGCUQ
  — `gdown`（Pythonパッケージ）でフォルダ内ファイル一覧を取得し、個別ファイルをダウンロード

### 取得日・取得内容

| 取得日 | 内容 | ローカル格納先 |
|---|---|---|
| 2026-08-07 | val2017 アノテーション全体（956枚分）+ 画像10枚（動作確認用サンプル） | `xray_samples/` |
| 2026-08-07 | train2017 アノテーション全体（7,652枚分、実ファイルはDrive上5,500枚） | `xray_train/annotations/instances_train2017.json` |
| 2026-08-07 | train2017 画像の一部（クラス層化サンプリングで104枚選定、Google Drive側の
  ダウンロード制限により実際に取得できたのは**80枚**。残り24枚は未取得のまま
  （後日80枚→200枚への拡張で別途カバー、下記2026-08-09の行参照）。
  選定リストは`xray_train_subset_filelist.json`） | `xray_train/train2017/` |
| 2026-08-08 | val2017 画像を追加取得し、検証セットをn=10からn=30に拡張
  （選定リストは`xray_val_extra_filelist.json`、20枚選定・全件取得成功） | `xray_samples/`（`xray_train/val2017/`にも同期済み） |
| 2026-08-09 | train2017 画像を80枚→200枚へ拡張（選定リストは`xray_train_extra_filelist.json`、
  輻輳制御的な適応バックオフ [失敗のたびに待機+10秒、以降その秒数を継続] で取得、
  最終的に30秒間隔に収束、119/120成功・残り1枚は個別リトライで成功し200/200達成） | `xray_train/train2017/` |
| 2026-08-09 | **[予備・本番未合流]** 200枚化の結果が思わしくない場合に備え、追加100枚を
  別フォルダに先行取得（選定リストは`xray_train_staging_2026-08-09_filelist.json`、
  120秒間隔で取得、失敗ゼロ・全件成功）。学術ライセンス限定データのため、
  `xray_train/`同様に`.gitignore`で除外済み。合流させる場合は`xray_train/train2017/`へ
  コピー後、`instances_train2017.json`の再フィルタが必要 | `xray_train_staging_2026-08-09/`
  （取得記録は同フォルダ内`provenance.json`） |

n=10時点の評価結果は統計的なブレが大きく、実際にn=30に拡張したところ最良モデルの順位が
入れ替わった（YOLO26s→RF-DETR Nano、詳細は`docs/experiments/`のサマリー参照）。
学習用データも200枚へ拡張済み（従来80枚）。200枚での再学習・再計測は完了し、単体最強の
RF-DETR NanoがAP50=0.6695まで向上、先行研究PRISM-X(AP50=64.7%)を上回った
（詳細はdocs/experiments/2026-08-10_measurement_3_4_200img_summary.md）。改善が十分だった
ため、上記の予備100枚は当面合流させない予定（記録は保持済み、将来必要になれば合流可能）。

### データセット全体の規模（参考）

- train2017: 5,500枚（Google Drive上の実ファイル数）、アノテーション参照は7,652枚分
- val2017: 956枚
- test2017: 956枚
- 12クラス: blade, scissors, knife, dagger, SwissArmyKnife, PlasticBottle, Cans,
  VacuumCup, GlassBottle, CartonDrinks, Tin, SprayCans

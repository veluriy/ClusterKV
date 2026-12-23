# YUI-KV の比較のための変更

元のリポジトリ：https://github.com/sjtu-zhao-lab/ClusterKV の c7380819（v0.1.0）。このブランチ（`yui-kv/longbench-ablation`）は、YUI-KV の論文で ClusterKV と「ClusterKV ＋ X」を**元の実装の上で**比べるための変更だけを入れたものです。元の挙動はすべて既定のまま残しています（新しい選択肢を指定しない限り、元のコードと同じ計算をします）。

## 共通

- `kernel/CMakeLists.txt`：sm80・sm86・sm89 向けにビルドし、gcc-11 の固定をやめる（A6000・3090・A100 で動かすため）。
- `clusterkv/variants.py`：下の 3 つの選択肢が共有する数式（クラスタごとの大きさ・平均・次元ごとの分散、分散項、統合スロットのバイアス、置き換えの質量、REM の上限 $R$）。
- `tests/`：テスト（`PYTHONPATH=. python -m pytest tests`。GPU が要るものは GPU がなければ飛ばす）。

## 精度の経路（`accuracy/`）

（記入中）

## 速度・メモリの経路（`clusterkv/`、`efficiency/`）

（記入中）

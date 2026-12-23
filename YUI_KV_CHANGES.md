# YUI-KV の比較のための変更

元のリポジトリ：https://github.com/sjtu-zhao-lab/ClusterKV の c7380819（v0.1.0）。このブランチ（`yui-kv/longbench-ablation`）は、YUI-KV の論文で ClusterKV と「ClusterKV ＋ X」を**元の実装の上で**比べるための変更だけを入れたものです。元の挙動はすべて既定のまま残しています（新しい選択肢を指定しない限り、元のコードと同じ計算をします）。

## 共通

- `kernel/CMakeLists.txt`：sm80・sm86・sm89 向けにビルドし、gcc-11 の固定をやめる（A6000・3090・A100 で動かすため）。
- `clusterkv/variants.py`：下の 3 つの選択肢が共有する数式（クラスタごとの大きさ・平均・次元ごとの分散、分散項、統合スロットのバイアス、置き換えの質量、REM の上限 $R$）。
- `tests/`：テスト（`PYTHONPATH=. python -m pytest tests`。GPU が要るものは GPU がなければ飛ばす）。

## 精度の経路（`accuracy/`）

### Llama-3.1-8B-Instruct

精度の経路は Hugging Face の `LlamaForCausalLM`（transformers 4.45.2）の注意だけを差し替えるもので、ClusterKV のデコードの経路は `LlamaAttention.rotary_emb` を呼びます。4.45.2 ではこれが `rope_type: llama3` の周波数の補正を含むので、コードを変えずに Llama-3.1 を読めます。`tests/test_accuracy_gpu.py` で次を確かめます（revision 0e9e39f、bf16）。

- full（`--cluster` なしと同じ）の logits が Hugging Face と完全に一致する。
- ClusterKV で予算をプロンプト長にする（全キーが選ばれる）と、Hugging Face と top-1 が一致し、logits の差が小さい（注意が FlashAttention-2 から bf16 の行列積に変わる分だけ）。

### 選択肢（`accuracy/cluster_attention.py`）

注意のモジュールの属性で選びます。属性がなければ（または既定値なら）元のコードと同じ計算です。

| 属性 | 値 | 中身 |
|---|---|---|
| `cluster_score` | `'centroid'`（既定）/ `'variance'` | 分散項：クラスタのスコアを $q\cdot c/\sqrt d+\frac{1}{2d}\sum_j q_j^2\sigma_{cj}^2$ にする。$c$ は元の重心（pylibraft の k-means）、$\sigma_c^2$ はクラスタのメンバーのキーの次元ごとの母分散。並べたあとの選び方（予算まで詰め、最後のクラスタを切る）は元のまま |
| `replacement` | `None`（既定）/ `'mp'` / `'mpvar'` | Multipole Attention の置き換え：クエリヘッドごとに、選ばれなかったキーをクラスタごとに 1 項（質量 $\lvert c_{\rm rest}\rvert e^{q\cdot\mu_{\rm rest}/\sqrt d}$、バリューは落ちたキーの平均）にして同じ softmax に足す。切られた境界のクラスタは落ちた分だけ。`'mpvar'` は質量の対数に $v/2$（$v=\frac1d\sum_j q_j^2\sigma_{{\rm rest},j}^2$）も足す |
| `compress` | `None`（既定）/ `'merge'` | 圧縮：各クラスタを 1 スロット（平均キー・平均バリュー）に置き換え、注意は `[sink | 統合スロット | 直近の窓 | 生成トークン]` だけで計算する。スロットのロジットに $\log\lvert c\rvert+R(\lambda v_c(q),\log\lvert c\rvert)$（$R$ は REM の上限）。予算は使わない |
| `merge_weight` | $\lambda$（0 または 1） | 統合スロットの分散項の重み |
| `merge_window` | 既定 64 | 統合しない直近のプロンプトのキーの数（YUI-KV の recent と同じ）。窓のキーは統合スロットの統計量から除く |

- クラスタは元のコードが作るもの（sink の後の全プロンプトキーの k-means）をそのまま使い、統計量（メンバーの数・キーの和・二乗和・バリューの和）はそのラベルから求めます（`ClusterStats`）。
- `apply_cluster_config` は `args.kmeans_seed` があれば pylibraft の `KMeansParams(seed=...)` に渡します（なければ元のまま）。
- `cluster_reset` は上の統計量も消します。

### LongBench のハーネス（`accuracy/LongBench/pred_conv.py`、新規）

元の `pred.py` は変えていません。新しいハーネスは YUI-KV と同じ入力・同じ手順で生成します。

- 入力：チャットテンプレート適用済み・LongBench の切り詰め済みのプロンプト（`lb_<task>/validation.jsonl`）。特殊トークンを足さずにトークン化。
- 手順：最後のトークンを除いて dense に prefill（8192 トークンずつ）し、各行は最後のプロンプトトークンからデコードする（最初の出力トークンから行の注意を通る）。1 つのサンプルの全行で prefill を共有し、行ごとにキャッシュを prefill の長さに戻す。クラスタは最初の疎なデコードで作られ、同じサンプルの行で共有（k-means の種は 0 に固定）。
- 生成長：narrativeqa・qasper 128、multifieldqa_en 64、gov_report 512、他 32。EOS は tokenizer と generation_config の全部。貪欲デコード。bf16。
- 出力：(task, 問題, 行, 予算) ごとに 1 行の JSON（予測、トークン数、時間、merge では KV のバイト数）。採点はしない（YUI-KV の `yui_kv.eval.metrics.task_score` で外で採点）。途中から再開できる。

### 元の `pred.py` との違い（ハーネスの外側）

| | 元の `pred.py` | `pred_conv.py` |
|---|---|---|
| 入力 | THUDM/LongBench を読み、テンプレートと中央の切り詰めを自分でかける | 変換済みのプロンプトをそのまま読む（YUI-KV と同じ） |
| 質問 | 最後の約 100 文字（または `Question:` 以降）を 1 トークンずつデコード経路に流す | 最後の 1 トークンだけをデコード経路に流す（YUI-KV と同じ） |
| 型 | fp16 | bf16（`--dtype float16` も可） |
| EOS | tokenizer の EOS だけ | generation_config の EOS も（YUI-KV と同じ） |
| RMM のプール | 1 GiB | 2 GiB（`--rmm_pool_gib`。結果は変わらない） |

### 予算の数え方（元の実装の性質。変えていない）

- `token_budget` は sink（16）を含みます。選ばれるのは `token_budget − 16` 個のプロンプトキーで、ほかに sink 16 個と生成トークン（と最後のプロンプトトークン）を常に読みます。直近の窓はありません。
- 選択はクエリヘッドごと（重心を KV ヘッドからクエリヘッドに複製）。
- 先頭 2 層はいつも full。プロンプトが予算より短いと全層 full。
- クラスタ数は長さによらず 400、k-means は余弦距離・20 反復。

YUI-KV の中の再実装（sink 4・recent 64・中間だけの予算・全層を疎に・KV ヘッド単位の選択）とは予算の意味が違うので、同じ「予算 256」でも読むキーの数は同じではありません。

## 速度・メモリの経路（`clusterkv/`、`efficiency/`）

（記入中）

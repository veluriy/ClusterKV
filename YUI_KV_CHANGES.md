# YUI-KV の比較のための変更

元のリポジトリ：https://github.com/sjtu-zhao-lab/ClusterKV の c7380819（v0.1.0）。このブランチ（`yui-kv/longbench-ablation`）は、YUI-KV の論文で ClusterKV と「ClusterKV ＋ X」を**元の実装の上で**比べるための変更だけを入れたものです。元の挙動はすべて既定のまま残しています（新しい選択肢を指定しない限り、元のコードと同じ計算をします）。

## 共通

- `kernel/CMakeLists.txt`：sm80・sm86・sm89 向けにビルドし、gcc-11 の固定をやめる（A6000・3090・A100 で動かすため）。
- `clusterkv/variants.py`：下の 3 つの選択肢が共有する数式（クラスタごとの大きさ・平均・次元ごとの分散、分散項、統合スロットのバイアス、置き換えの質量、REM の上限 $R$）。
- `tests/`：テスト（`PYTHONPATH=. python -m pytest tests`。GPU が要るものは GPU がなければ飛ばす）。

## 精度の経路（`accuracy/`）

（記入中）

## 速度・メモリの経路（`clusterkv/`、`efficiency/`）

元の実装の速度・メモリの経路（`clusterkv/clusterkv_models/llama.py` の独自の Llama、FlashInfer 由来のカーネル）で、Llama-3.1-8B-Instruct・128K・バッチ 8 を測れるようにし、精度の経路と同じ 3 つの選択肢を足しました。選択肢を指定しなければ、元と同じ計算をします。

### 測れなかったものを測れるようにした変更

| 変更 | 元の実装で起きること | 場所 |
|---|---|---|
| Llama-3.1 の RoPE | `_init_rope` が `rope_scaling["type"]` を読み、`rope_type: llama3` の設定で止まる（RoPE のカーネルも線形の補正しか知らない） | `ClusterKVAttention._init_rope`、`yui_ext.hf_rope_` |
| 128K の prefill | `LlamaModel` が P×P の因果マスク（128K で 32 GB）を作る（注意は読まない）。MLP の中間（3×P×14336）も載らない | `LlamaModel.forward`（マスクを作らない）、`LlamaMLP.forward`（16K 位置ずつ） |
| バッチ B > 1 | `ClusterKVAttention` が `bsz == 1` を要求し、controller もカーネルも 1 系列 | 系列ごとに controller を持つ（`clusterkv_init(batch_size=B)`）。射影と MLP はバッチで、注意・選択・構築は系列ごと。同じ要求 B 個は、バッチ 1 の prefill を `clusterkv_tile()` で複製する（YUI-KV の計測と同じ作り方） |
| 構築の実時間 | 構築は副ストリームで prefill と重なり、CUDA イベントの区間は待ち時間を含む | `overlap_build=False` で既定のストリームで構築（元はこの設定でデコードが止まっていた：`build_cluster_finish` が None） |
| k-means の種 | 初期値が種なしの `torch.randint` | `kmeans_seed` |
| 副ストリームの構築の順序 | 構築の副ストリームが、キーを計算した既定のストリームを待たず、キーのメモリの再利用も止めていない | `wait_stream` と `record_stream`（構築の中身は同じ） |
| B=8 のオフロード | PyTorch のピン留めの確保が 2 のべき乗に切り上げる（1 層 540 MB が 1 GB）ため、128K×8 で約 256 GB のホストメモリが要る | `pin_exact=True` で `cudaHostRegister` により実寸でピン留め（既定は元のまま） |

- Llama-3.1 の RoPE は、Hugging Face の `LlamaRotaryEmbedding(config=...)`（transformers 4.45.2）の cos/sin を q・k にその場でかけます（prefill は 16K 位置ずつ、デコードは層の間で cos/sin を使い回す）。`rope_scaling` がない（Llama-3）か線形のときは元のカーネルのままです。
- カーネルは sm86 向けだけにビルドしています（`TORCH_CUDA_ARCH_LIST=8.6`。A6000・3090 用。A100 で動かすには 8.0 を足して再ビルド）。

### 選択肢（`ClusterKVController` の引数。`clusterkv_init(**options)` で渡す）

| 引数 | 値 | 中身 |
|---|---|---|
| `score` | `'centroid'`（既定）/ `'variance'` | 分散項：選択の順位を $q\cdot c/\sqrt d+\frac{1}{2d}\sum_j q_j^2\sigma_{cj}^2$ で付ける（$c$ は元の重心、$\sigma_c^2$ は最後の割り当てのメンバーの次元ごとの母分散）。並べるのは torch（元のカーネル `get_neigh_c` の代わり）、予算まで詰めて切る `get_sel_indices` は元のまま |
| `replace` | `None`（既定）/ `'mp'` / `'mpvar'` | Multipole Attention の置き換え：厳密な部分（元のカーネル）の出力と log-sum-exp に、クエリヘッドごとに選ばれなかったキーをクラスタごとに 1 項（質量 $\lvert c_{\rm rest}\rvert e^{q\cdot\mu_{\rm rest}/\sqrt d}$、バリューは落ちたキーの平均）として足す。予算で切られた境界のクラスタは落ちた分だけ（選ばれたメンバーの和を引いて求める）。`'mpvar'` は質量の対数に $v/2$ も足す。GPU 常駐のときだけ |
| `merge_weight` | `None`（既定）/ $\lambda$ | 圧縮：先頭 2 層を除く各層で、prefill の注意（FlashInfer の単一系列 prefill）を計算した直後に、`[sink | 統合スロット（nlist 個）| 直近の窓]` の小さなキャッシュに作り直し、全長の KV は持たない。統合スロットは平均キー・平均バリューで、ロジットに $\log\lvert c\rvert+R(\lambda v_c(q),\log\lvert c\rvert)$。デコードはこのスロットと生成トークンへの注意（torch の GQA の行列積） |
| `merge_window` | 既定 64 | 圧縮で厳密に残す直近のプロンプトのキー。クラスタは `[sink, P − 窓)` のキーで作る |

- 厳密な部分の log-sum-exp のため、デコードのカーネルに `forward_with_lse` を足しました（カーネルは渡されれば書く作りで、元は `nullptr` を渡していた）。値は FlashInfer と同じ 2 を底とする単位で、$\ln 2$ をかけて使います。
- クラスタの統計量（メンバーの数・キーの平均と次元ごとの分散・バリューの平均）は `build_cluster` の最後の割り当てから `yui_ext.cluster_stats`（16K キーずつ）で求めます。

### 計測（`efficiency/bench_yui.py`）

1 つのプロンプトを prefill し、4 ステップのウォームアップの後、64 ステップ × 4 回（次のトークンは GPU 上、前後で同期）の中央値を 1 トークンの時間とします（YUI-KV と元の実装の再現の計測と同じ）。320 トークン未満しか生成しないので、生成トークンのクラスタリングは起きません。B > 1 はバッチ 1 の prefill を複製した同じ要求 B 個です。記録は ms/token と tok/s、prefill の壁時計と GPU ピーク、構築の時間（重ねた区間の和と、`--sync_build` での同期の構築の和）、prefill 後に controller が持つテンソルの種類別・デバイス別の大きさ（GPU の KV、CPU の KV、索引、統合スロット、ピン留めとその確保の見積もり）、デコードの GPU ピーク、RSS です。載らないバッチは `oom` を記録します。

### 元の実装の性質（変えていない）

- token_budget は sink を含み、選ぶのは `token_budget − 1` 個のプロンプトキー（＋sink 16、直近の窓 320 の生成トークン、現在のトークン）。選択はクエリヘッドごと。先頭 2 層は常に full。
- 生成トークンは 320 個ごとに 8 クラスタに分けて索引に足す（計測では起きない）。

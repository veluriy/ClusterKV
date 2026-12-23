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
| Llama-3.1 の RoPE | `_init_rope` が `rope_scaling["type"]` を読み、`rope_type: llama3` の設定で止まる（RoPE のカーネルも線形の補正しか知らない） | `ClusterKVAttention._init_rope`、`yui_ext.llama3_rope_` |
| 128K の prefill | `LlamaModel` が P×P の因果マスク（128K で 32 GB）を作る（注意は読まない）。MLP の中間（3×P×14336）も載らない | `LlamaModel.forward`（マスクを作らない）、`LlamaMLP.forward`（16K 位置ずつ） |
| バッチの RMSNorm | RMSNorm のカーネルが `[batch, seq, hidden]` の `size(1)` 行しか正規化せず、2 系列目以降の出力が未初期化のまま（バッチでは途中の層から NaN） | `clusterkv.utils.rms_norm_forward`（バッチを 1 系列の `batch × seq` 行として渡す） |
| バッチ B > 1 | `ClusterKVAttention` が `bsz == 1` を要求し、controller もカーネルも 1 系列 | 系列ごとに controller を持つ（`clusterkv_init(batch_size=B)`）。射影と MLP はバッチで、注意・選択・構築は系列ごと（元のカーネルが 1 系列用のため）。圧縮の層だけは全系列の統合スロットを 1 つのテンソルに持ち、1 回の SDPA で全系列の注意を計算する。同じ要求 B 個は、バッチ 1 の prefill を `clusterkv_tile()` で複製する（YUI-KV の計測と同じ作り方。オフロードのホストへのコピーを待ってから複製） |
| 構築の実時間 | 構築は副ストリームで prefill と重なり、CUDA イベントの区間は待ち時間を含む | `overlap_build=False` で既定のストリームで構築（元はこの設定でデコードが止まっていた：`build_cluster_finish` が None） |
| k-means の種 | 初期値が種なしの `torch.randint` | `kmeans_seed` |
| 副ストリームの構築の順序 | 構築の副ストリームが、キーを計算した既定のストリームを待たず、キーのメモリの再利用も止めていない | `wait_stream` と `record_stream`（構築の中身は同じ） |
| 256 を超えるクラスタ数 | `get_neigh_c` は 1 ヘッドのクラスタを 256 スレッドの 1 ブロックで採点・整列するので、257 個目以降は採点されず、`neigh_c` のその部分は前の値のまま（精度の経路の既定 400 で測れない） | 層のクラスタが 256 を超えるときは $q\cdot c$ を torch で厳密に並べる（分散項の行と同じ経路から分散を除いたもの）。256 以下は元のカーネルのまま |
| B=8 のオフロード | PyTorch のピン留めの確保が 2 のべき乗に切り上げる（1 層 540 MB が 1 GB）ため、128K×8 で約 256 GB のホストメモリが要る | `pin_exact=True` で `cudaHostRegister` により実寸でピン留め（既定は元のまま） |

- Llama-3.1 の RoPE は FlashInfer の融合カーネル（`flashinfer.apply_llama31_rope_pos_ids_inplace`、設定の factor・low/high_freq_factor・original_max_position_embeddings を渡す）で q・k にその場でかけます。Hugging Face の `LlamaRotaryEmbedding` で同じ回転をかける `yui_ext.hf_rope_` はテストの参照です（torch の要素ごとの演算では層ごとに十数個のカーネルが起動し、デコード 1 ステップが 3〜4 ms 遅くなったため置き換えた）。`rope_scaling` がない（Llama-3）か線形のときは元のカーネルのままです。
- カーネルは sm86 向けだけにビルドしています（`TORCH_CUDA_ARCH_LIST=8.6`。A6000・3090 用。A100 で動かすには 8.0 を足して再ビルド）。

### 選択肢（`ClusterKVController` の引数。`clusterkv_init(**options)` で渡す）

| 引数 | 値 | 中身 |
|---|---|---|
| `score` | `'centroid'`（既定）/ `'variance'` | 分散項：選択の順位を $q\cdot c/\sqrt d+\frac{1}{2d}\sum_j q_j^2\sigma_{cj}^2$ で付ける（$c$ は元の重心、$\sigma_c^2$ は最後の割り当てのメンバーの次元ごとの母分散）。並べるのは torch（元のカーネル `get_neigh_c` の代わり）、予算まで詰めて切る `get_sel_indices` は元のまま |
| `replace` | `None`（既定）/ `'mp'` / `'mpvar'` | Multipole Attention の置き換え：厳密な部分（元のカーネル）の出力と log-sum-exp に、クエリヘッドごとに選ばれなかったキーをクラスタごとに 1 項（質量 $\lvert c_{\rm rest}\rvert e^{q\cdot\mu_{\rm rest}/\sqrt d}$、バリューは落ちたキーの平均）として足す。予算で切られた境界のクラスタは落ちた分だけ（選ばれたメンバーの和を引いて求める）。`'mpvar'` は質量の対数に $v/2$ も足す。GPU 常駐のときだけ |
| `merge_weight` | `None`（既定）/ $\lambda$ | 圧縮：先頭 2 層を除く各層で、prefill の注意（FlashInfer の単一系列 prefill）を計算した直後に、`[sink | 統合スロット（nlist 個）| 直近の窓]` の小さなキャッシュに作り直し、全長の KV は持たない。統合スロットは平均キー・平均バリューで、ロジットに $\log\lvert c\rvert+R(\lambda v_c(q),\log\lvert c\rvert)$。デコードはこのスロットと生成トークンへの注意（PyTorch の SDPA にスロットごとのバイアスを渡す。$\lambda>0$ ではクエリごとの REM の項を足す） |
| `merge_window` | 既定 64 | 圧縮で厳密に残す直近のプロンプトのキー。クラスタは `[sink, P − 窓)` のキーで作る |

- 厳密な部分の log-sum-exp のため、デコードのカーネルに `forward_with_lse` を足しました（カーネルは渡されれば書く作りで、元は `nullptr` を渡していた）。値は FlashInfer と同じ 2 を底とする単位で、$\ln 2$ をかけて使います。
- 置き換えの項は、クラスタ全体の項を KV ヘッドごとに 1 回の行列積で求め、予算で切られた境界のクラスタだけをヘッドごとに別の項にします（境界の選ばれたメンバーは選択の末尾にあるので、選んだ行のキー・バリューを集めて引く）。融合カーネルではなく torch の演算で、`torch.compile` で 1 つのグラフにしています（層・ステップごとに約 25 個の小さな演算を起動すると 30 層で 1 ステップ約 19 ms かかったため。`YUI_KV_COMPILE=0` で eager）。
- クラスタの統計量（メンバーの数・キーの平均と次元ごとの分散・バリューの平均）は `build_cluster` の最後の割り当てから `yui_ext.cluster_stats`（16K キーずつ）で求めます。

### 元のデコードの行の数え方（既定は元のまま。`exact_rows=True` で 1 回ずつ）

テスト（`tests/test_efficiency_gpu.py`）と調べた結果、元のデコードには次の性質があります。速度・メモリには影響しませんが、効率の経路の出力は Hugging Face の注意と一致しません（精度は `accuracy/` の経路で測る）。

- カーネルは `indptr[1]` 個のページ（full）または索引の要素（疎な層）を読み、そのあと現在のトークンを「最後のページ」として**もう 1 回**読みます。元は `indptr[1] = kv_seqlen`（full）・`sink + token_budget + 窓`（疎）を渡すので、full でも現在のトークンを 2 回数え、疎な層では窓に入っている現在のトークンを 2 回数えるうえ、各ヘッドの行の 1 つ先の要素（次の行の先頭）も読みます。
- `exact_rows=True` は full で 1 つ、疎な層で 2 つ少ない `indptr` を渡し、窓から現在のトークンを除きます。Llama-3.1 の短いプロンプトでは、full と「全キーが選ばれる予算の ClusterKV」の 8 ステップの logits が Hugging Face と最大 0.046 の差で一致しました（元の数え方では最大 2.3〜8.8、top-1 はどちらも一致）。
- GQA のモデル（Llama-3/3.1 は KV ヘッド 8・クエリヘッド 32）で GPU 常駐のとき、選択はクエリヘッドごと（`sel_token_indices` は 32 行）なのに、デコードのカーネルは**索引の行を KV ヘッドの番号で引きます**。KV ヘッド $g$ を共有する 4 つのクエリヘッドは、どれもクエリヘッド $g$ の行（KV ヘッド $\lfloor g/4\rfloor$ のクラスタから選んだ位置）を KV ヘッド $g$ のキーに使い、行 8〜31 は使われません（`test_sparse_decode_reads_rows_by_kv_head` で、この引き方の参照と出力が一致する）。オフロードは KV をクエリヘッドごとに複製して持つので正しく引かれます。`exact_rows` はこれを直しません（直すには選択を KV ヘッド単位にするか KV を複製する必要があり、手法が変わる）。
- 置き換え（`replace`）の厳密な部分はカーネルの出力をそのまま使うので、GPU 常駐では上の行の引き方のずれをそのまま含み、置き換えの項（クエリヘッド自身の選択から落ちたキー）とは厳密には対応しません。効率の経路の置き換えは速度・メモリを測るためのもので、精度は `accuracy/` の経路で測ります。
- 上流の `get_neigh_c`（共有メモリのバイトニックソート）の順序は厳密な降順ではありません（16 クラスタのテストで、どのヘッドも完全には一致しない）。分散項の行は torch の `argsort` で厳密に並べます。

### 計測（`efficiency/bench_yui.py`）

1 つのプロンプトを prefill し、4 ステップのウォームアップの後、64 ステップ × 4 回（次のトークンは GPU 上、前後で同期）の中央値を 1 トークンの時間とします（YUI-KV と元の実装の再現の計測と同じ）。320 トークン未満しか生成しないので、生成トークンのクラスタリングは起きません。B > 1 はバッチ 1 の prefill を複製した同じ要求 B 個です。記録は ms/token と tok/s、prefill の壁時計と GPU ピーク、構築の時間（重ねた区間の和と、`--sync_build` での同期の構築の和）、prefill 後に controller が持つテンソルの種類別・デバイス別の大きさ（GPU の KV、CPU の KV、索引、統合スロット、ピン留めとその確保の見積もり）、デコードの GPU ピーク、RSS です。載らないバッチは `oom` を記録します。

### 元の実装の性質（変えていない）

- token_budget は sink を含み、選ぶのは `token_budget − 1` 個のプロンプトキー（＋sink 16、直近の窓 320 の生成トークン、現在のトークン）。選択はクエリヘッドごと。先頭 2 層は常に full。
- 生成トークンは 320 個ごとに 8 クラスタに分けて索引に足す（計測では起きない）。

# YUI-KV の比較のための変更

元のリポジトリ：https://github.com/sjtu-zhao-lab/ClusterKV の c7380819（v0.1.0）。このブランチ（`yui-kv/longbench-ablation`）は、YUI-KV の論文で ClusterKV と「ClusterKV ＋ X」を**元の実装の上で**比べるための変更だけを入れたものです。元の挙動はすべて既定のまま残しています（新しい選択肢を指定しない限り、元のコードと同じ計算をします）。

## 共通

- `kernel/CMakeLists.txt`：sm80・sm86・sm89 向けにビルドし、gcc-11 の固定をやめる（A6000・3090・A100 で動かすため）。
- `clusterkv/variants.py`：下の 3 つの選択肢が共有する数式（クラスタごとの大きさ・平均・次元ごとの分散、分散項、統合スロットのバイアス、置き換えの質量、REM の上限 $R$）。
- `tests/`：テスト（`PYTHONPATH=. python -m pytest tests`。GPU が要るものは GPU がなければ飛ばす）。

## 精度の経路（`accuracy/`）

### Llama-3.1-8B-Instruct

精度の経路は Hugging Face の `LlamaForCausalLM`（transformers 4.45.2）の注意だけを差し替えるもので、ClusterKV のデコードの経路は `LlamaAttention.rotary_emb` を呼びます。4.45.2 ではこれが `rope_type: llama3` の周波数の補正を含むので、コードを変えずに Llama-3.1 を読めます。`tests/test_accuracy_gpu.py` で次を確かめます（revision 0e9e39f、float32・SDPA）。

- full（`--cluster` なしと同じ）の logits が Hugging Face と完全に一致する。
- ClusterKV で予算をプロンプト長にする（全キーが選ばれる）と、Hugging Face と top-1 が一致し、logits の差が float32 の丸めの範囲に収まる。分散項・置き換えを付けても同じ。

float32 で確かめるのは、ClusterKV のデコードの経路がキーをクラスタの順に並べて普通の行列積で注意を計算するためです。bf16 では FlashAttention-2 との差が丸めだけでも、このプロンプトで logits の差の平均 0.056・最大 0.76（top-1 は全ステップ一致）になり、バグと丸めを見分けられませんでした。実際の実行（bf16・FlashAttention-2）は `tests/test_pred_conv_gpu.py` で端から端まで通します。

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
- `cluster_reset` の RMM のプール（pylibraft の k-means が使う）は、`MAX_POOL_SIZE`（1 GiB）から始めて必要なだけ伸びるようにしました（`MAX_POOL_LIMIT`、既定は上限なし）。元は初期値と上限が同じ 1 GiB で、31K トークン近いプロンプト（narrativeqa）では pylibraft の k-means（k-means|| の初期化）が 2 GiB でも `Maximum pool size exceeded` で落ちました。プールの大きさは結果を変えません。`tests/test_accuracy_gpu.py::test_kmeans_runs_at_the_longest_prompts` で、31,500 キー × 8 ヘッド・400 クラスタの k-means が通ることを確かめます。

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
| RMM のプール | 1 GiB で固定 | 1 GiB から必要なだけ伸びる（`--rmm_pool_gib`・`--rmm_pool_limit_gib`。結果は変わらない） |

### 予算の数え方（元の実装の性質。変えていない）

- `token_budget` は sink（16）を含みます。選ばれるのは `token_budget − 16` 個のプロンプトキーで、ほかに sink 16 個と生成トークン（と最後のプロンプトトークン）を常に読みます。直近の窓はありません。
- 選択はクエリヘッドごと（重心を KV ヘッドからクエリヘッドに複製）。
- 先頭 2 層はいつも full。プロンプトが予算より短いと全層 full。
- クラスタ数は長さによらず 400、k-means は余弦距離・20 反復。

YUI-KV の中の再実装（sink 4・recent 64・中間だけの予算・全層を疎に・KV ヘッド単位の選択）とは予算の意味が違うので、同じ「予算 256」でも読むキーの数は同じではありません。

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

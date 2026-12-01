# Speech Script: Sliding-Window Attention in RAPID-LLM (ECE 201C Project 2)

Deck: `SWA_RAPID-LLM_Project2.pptx` · title + 10 content slides + 1 backup (references) · **12 min talk + 3 min Q&A**.
About 1,200 English words: roughly 10 min spoken at 125 wpm, leaving time to point at the charts.
Each English paragraph is followed by its Traditional Chinese version (for understanding; present in English).
The English paragraphs are also in each slide's speaker notes. Numbers in square brackets refer to the reference list at the end.

Structure required by the course: 2–3 concept slides, 3–4 slides on modeling changes and assumptions, 3–4 results slides with ablations or comparisons, at most 10 content slides.

| Slide | Part | Topic | Time | Ends at |
|---:|---|---|---:|---:|
| 1 | – | Title | 0:20 | 0:20 |
| 2 | Concept | Decode is limited by reading memory | 1:10 | 1:30 |
| 3 | Concept | Local layers look back only w tokens | 1:05 | 2:35 |
| 4 | Modeling | Modeling changes and assumptions | 1:30 | 4:05 |
| 5 | Modeling | Validation | 1:10 | 5:15 |
| 6 | Modeling | Memory model: prefill logits | 1:05 | 6:20 |
| 7 | Results | Required run | 1:00 | 7:20 |
| 8 | Results | Case Studies #1–#2: prompt length, window size | 1:15 | 8:35 |
| 9 | Results | Case Study #3: local : global ratio | 1:15 | 9:50 |
| 10 | Results | Case Study #4: last-token logits | 1:20 | 11:10 |
| 11 | – | Takeaways | 0:50 | 12:00 |
| 12 | Backup | References (not presented) | – | – |

---

## Slide 1 · Title (0:20)

**EN:** Hi everyone. We're presenting Project 2: sliding-window attention in RAPID-LLM, the analytical simulator that predicts how fast an LLM runs and how much memory it needs. We taught it Gemma 3's mix of local and global attention layers, and asked what that buys on one A100 80 GB.

**中文：** 大家好，我們要報告的是 Project 2：在 RAPID-LLM 中加入滑動視窗注意力。RAPID-LLM 是一個解析式模擬器，能預測 LLM 跑多快、需要多少記憶體。我們讓它支援 Gemma 3 的局部層與全域層混合架構，並探討在一張 A100 80 GB 上能換來什麼。

---

## Slide 2 · Decode is limited by reading memory (1:10)

**EN:** In decode, the model produces one token per step, and each step does very little math per byte it reads, so it sits on the memory-bandwidth part of the roofline [1]. The weights are read once and shared by the whole batch. But each sequence also has its own KV cache, the keys and values every earlier token left in every layer. So the bytes per step are the weights plus B times S times the KV size per token.

**中文：** Decode 時，模型每一步只產生一個 token，每讀一個 byte 只做很少的運算，所以它落在 roofline 模型中受記憶體頻寬限制的區域 [1]。權重只讀一次、整個 batch 共用；但每個序列還有自己的 KV cache，也就是之前每個 token 在每一層留下的 key 和 value。所以每一步要讀的資料量是：權重，加上 B 乘 S 乘每個 token 的 KV 大小。

**EN:** Gemma 3 4B uses grouped-query attention with four KV heads [2], so that's 4 KiB per token per layer. At our required setting, batch 16 and about 8,300 tokens, the dense KV cache is 17.3 GiB, 2.4 times the weights. So the KV cache is the lever: it sets decode speed, and it decides how big a batch fits.

**中文：** Gemma 3 4B 使用 grouped-query attention，有四個 KV head [2]，所以每個 token 每層是 4 KiB。在作業指定的設定下（batch 16、約 8,300 個 token），dense 的 KV cache 有 17.3 GiB，是權重的 2.4 倍。所以 KV cache 是關鍵槓桿：它決定 decode 速度，也決定能放多大的 batch。

---

## Slide 3 · Local layers look back only w tokens (1:05)

**EN:** Sliding-window attention, from Longformer [3] and used in Mistral 7B [4], attacks exactly that term. On the left, a global layer: every new token attends to every earlier token, so work grows as S squared. On the right, a local layer: each token looks back only w tokens, so the work is a band that grows as S times w.

**中文：** 滑動視窗注意力最早出自 Longformer [3]，Mistral 7B [4] 也採用了它，正是針對這一項。左邊是全域層：每個新 token 都要看所有之前的 token，運算量隨 S 平方成長。右邊是局部層：每個 token 只往回看 w 個 token，運算量是一條帶狀區域，隨 S 乘 w 成長。

**EN:** Gemma 3 [5] uses w = 1,024 and five local layers for every global one, so its 34 layers are 29 local and 5 global. For a local layer, decode reads at most w tokens of KV, prefill computes only the band, and memory keeps only the last w tokens.

**中文：** Gemma 3 [5] 用 w = 1,024，每五層局部層配一層全域層，所以 34 層中有 29 層局部、5 層全域。局部層的 decode 最多只讀 w 個 token 的 KV，prefill 只計算帶狀區域，記憶體只保留最後 w 個 token。

---

## Slide 4 · Modeling changes and assumptions (1:30)

**EN:** We changed RAPID-LLM [6] in four places, and each comes with an assumption, shown in orange. Config labels each layer local or global; we assume Gemma 3's pattern, with both the first and last layers local, and we support only dense GQA on one GPU. Decode prices a local layer at a context of min(S, w), assuming a rolling KV buffer of the last w tokens, as in Mistral [4]. We also add decode samples where the context crosses w, so interpolation doesn't smooth over that kink.

**中文：** 我們在 RAPID-LLM [6] 中改了四個地方，每一項都附帶一個假設（橘色字）。設定部分把每一層標成局部或全域；我們假設採用 Gemma 3 的排列，第一層和最後一層都是局部層，而且只支援單張 GPU 上的 dense GQA。Decode 部分以 min(S, w) 的上下文為局部層計價，假設 KV 以「只保留最後 w 個 token」的環狀緩衝區儲存，和 Mistral [4] 相同。我們也在上下文跨過 w 的地方多加取樣點，避免內插抹平那個轉折。

**EN:** Prefill is priced as FlashAttention tiles [7]; a local layer skips tiles entirely outside the band, and edge tiles are charged in full, which is slightly conservative. Memory gives each layer its own KV size. And the bar at the bottom lists the global assumptions: roofline-style analytical pricing, BF16, one A100 with about 2 terabytes per second of bandwidth, and no accuracy modeling.

**中文：** Prefill 以 FlashAttention 的 tile [7] 計價；局部層會跳過完全落在帶狀區域外的 tile，邊界上的 tile 以完整成本計算，是稍微保守的估計。記憶體部分讓每一層有自己的 KV 大小。下方的橫條列出整體假設：roofline 式的解析計價、BF16、一張頻寬約每秒 2 TB 的 A100，以及不模擬準確度。

---

## Slide 5 · How we know the model is right (1:10)

**EN:** First, internal checks. When the window covers the whole sequence, sliding must equal dense exactly, and it does, both for a 16K window and for a sequence shorter than the window. We also predicted 12.9 GiB less KV by hand, and the simulated decode peak drops by exactly 12.9 GiB.

**中文：** 首先是內部檢查。當視窗涵蓋整段序列時，sliding 必須和 dense 完全一樣，結果也確實如此，不論是 16K 的視窗，或是比視窗短的序列。我們也手算預測 KV 會少 12.9 GiB，模擬出的 decode 峰值也剛好少 12.9 GiB。

**EN:** Second, we compared with published data. The Gemma 3 report says that at a 32K context, global-only attention costs about 60 percent memory overhead for the KV cache, and sliding windows of 1,024 bring that under 15 percent [5]. Our KV model gives 57 percent and 10 percent for Gemma 3 4B. Theirs is a 2B model, and their sliding case uses a 1-to-3 ratio, so ours being a bit lower is what we'd expect.

**中文：** 其次，我們和公開資料比較。Gemma 3 技術報告指出，在 32K 的上下文下，全部使用全域注意力時，KV cache 的記憶體額外負擔約 60%，而使用 1,024 的滑動視窗可以降到 15% 以下 [5]。我們的 KV 模型對 Gemma 3 4B 算出 57% 和 10%。報告用的是 2B 模型，滑動視窗的比例是 1 比 3，所以我們的數字稍低是合理的。

---

## Slide 6 · Memory model: prefill logits set the peak (1:05)

**EN:** One assumption in the simulator turned out to matter a lot. In decode, on the right, sliding cuts memory by 53 percent. But the overall peak is in prefill, on the left, and the purple block is 64 GiB of logits. Gemma has a 262K-token vocabulary, and RAPID-LLM keeps the output-head logits for every prompt token: 16 times 8,192 times 262K times 2 bytes. That's 80 percent of the GPU, and attention can't touch it. Serving engines such as vLLM [8] only need the last token's logits, so we test that in Case Study #4.

**中文：** 模擬器中有一個假設影響很大。右邊的 decode 部分，sliding 讓記憶體減少 53%。但整體峰值出現在左邊的 prefill，紫色那塊是 64 GiB 的 logits。Gemma 的詞彙表有 262K 個 token，而 RAPID-LLM 為每個 prompt token 都保存輸出層的 logits：16 × 8,192 × 262K × 2 bytes，佔了 GPU 的 80%，注意力機制完全影響不到它。像 vLLM [8] 這類推論引擎只需要最後一個 token 的 logits，所以我們在案例研究 #4 測試這個情況。

---

## Slide 7 · Required run: 1.56× faster decode, batch 14 → 17 (1:00)

**EN:** Now the results. In the required run, batch 16 with an 8,192-token prompt, sliding window makes decode 1.56 times faster per token, 18.2 to 11.6 milliseconds, and prefill 1.27 times faster. Output 256 gives almost the same numbers. Dense needs 88 GiB, so it doesn't even fit; sliding fits at 75.6. But the largest batch only goes from 14 to 17, because of the logits peak we just saw.

**中文：** 接下來是結果。在指定評估中（batch 16、prompt 8,192 個 token），滑動視窗讓每 token 的 decode 快了 1.56 倍（18.2 降到 11.6 毫秒），prefill 快 1.27 倍。輸出 256 的結果幾乎一樣。Dense 需要 88 GiB，根本放不下；sliding 只需 75.6 GiB。但最大 batch 只從 14 增加到 17，原因就是剛才看到的 logits 峰值。

---

## Slide 8 · Case Studies #1–#2: prompt length and window size (1:15)

**EN:** Case Study #1, on the left, varies the prompt length at batch 4. When the sequence fits inside the window, the two curves are identical. As the prompt grows, dense climbs while sliding stays almost flat: at 16K, it's 1.35 times faster per token and 1.58 times faster in prefill. It never goes fully flat, because the five global layers still read the whole context.

**中文：** 左邊的案例研究 #1 在 batch 4 下改變 prompt 長度。當序列在視窗內時，兩條曲線完全重疊。隨著 prompt 變長，dense 一路上升，sliding 幾乎持平：在 16K 時，每 token 快 1.35 倍，prefill 快 1.58 倍。但它不會完全持平，因為五層全域層仍要讀完整的上下文。

**EN:** Case Study #2, on the right, varies the window. At 16K it meets the dense line, as it should. Shrinking the window has diminishing returns: 4K to 1K saves 0.7 milliseconds, but 1K to 256 saves only 0.17 more, because the weights and global layers set a floor. And the Gemma 3 report finds the window can shrink a lot with little perplexity cost [5].

**中文：** 右邊的案例研究 #2 改變視窗大小。在 16K 時和 dense 基準線重合，符合預期。縮小視窗的效益遞減：從 4K 到 1K 省 0.7 毫秒，從 1K 到 256 只多省 0.17 毫秒，因為權重和全域層形成了下限。Gemma 3 技術報告也發現，視窗可以大幅縮小而幾乎不影響 perplexity [5]。

---

## Slide 9 · Case Study #3: local : global ratio (1:15)

**EN:** Case Study #3 sweeps the local-to-global ratio at the required setting. Time per token is almost exactly linear in the number of global layers: about 10.5 milliseconds plus 0.23 for each global layer. That 0.23 is simply hardware: a global layer reads about 456 MiB more KV per step than a local one, and at about 2 terabytes per second, that's 0.23 milliseconds.

**中文：** 案例研究 #3 在指定設定下掃描局部與全域層的比例。每 token 時間幾乎和全域層數成正比：大約 10.5 毫秒，每多一層全域層加 0.23 毫秒。這 0.23 毫秒純粹來自硬體：一層全域層每一步比局部層多讀約 456 MiB 的 KV，以每秒約 2 TB 的頻寬計算，就是 0.23 毫秒。

**EN:** Gemma's 5-to-1 already captures 85 percent of the possible saving, and the Gemma 3 report sees minimal perplexity change even at 7-to-1 [5]. Once the logits are fixed, the ratio drives batch too: 51 for dense, 117 at 5-to-1, and 150 all-local.

**中文：** Gemma 的 5 比 1 已經拿到 85% 可能的節省，而 Gemma 3 技術報告顯示，即使到 7 比 1，perplexity 的變化也很小 [5]。修正 logits 之後，比例也會影響 batch：dense 是 51，5 比 1 是 117，全部局部是 150。

---

## Slide 10 · Case Study #4: last-token logits (1:20)

**EN:** Case Study #4 adds one opt-in switch: prefill keeps only the last token's logits, as vLLM does [8]. It's off by default, so every earlier result is unchanged. With it on, the table shows the largest batch: at 8K, dense goes from 14 to 51, and sliding from 17 to 117, so sliding now fits 2.3 times as many. At 32K it's 12 versus 33.

**中文：** 案例研究 #4 加了一個可選開關：prefill 只保留最後一個 token 的 logits，就像 vLLM 那樣 [8]。預設關閉，所以前面的結果都不變。開啟後，表格顯示最大 batch：在 8K 時，dense 從 14 增加到 51，sliding 從 17 增加到 117，現在 sliding 能放 2.3 倍。在 32K 時是 12 對 33。

**EN:** The chart shows decode throughput as batch grows. Weights are read once per step, so a bigger batch spreads that cost, and sliding adds less KV per sequence, so it climbs faster. At batch 32 it's already 1.9 times faster, and at each one's largest batch, sliding delivers about 4,100 tokens per second versus 1,300: 3.1 times. Neither curve has flattened, so memory capacity directly limits throughput.

**中文：** 圖中是 decode 吞吐量隨 batch 的變化。權重每一步只讀一次，batch 越大越能分攤這個成本；而 sliding 每個序列增加的 KV 比較少，所以上升得更快。在 batch 32 時已經快 1.9 倍；各自用到最大 batch 時，sliding 每秒約 4,100 個 token，dense 約 1,300，是 3.1 倍。兩條曲線都還沒變平，所以記憶體容量直接限制了吞吐量。

---

## Slide 11 · Takeaways (0:50)

**EN:** Three takeaways. One: sliding-window attention cuts the part of decode that grows, KV reads and KV memory, giving 1.56 times faster decode in the required run. Two: the gain scales with batch times context and with the local share, 0.23 milliseconds per global layer, exactly its extra KV traffic. Three: capacity was set by prefill logits, not attention; fix that, and sliding fits 117 sequences versus 51 and decodes 3.1 times more tokens per second. Next, we'd make last-token logits the default, model chunked prefill [9], and extend to longer contexts, other GPUs and other sparse attention designs. Thank you, happy to take questions.

**中文：** 三個重點。第一：滑動視窗注意力砍掉的是 decode 中會成長的部分，也就是 KV 的讀取和記憶體，在指定評估中讓 decode 快了 1.56 倍。第二：效益隨 batch 乘上下文長度、以及局部層比例成長，每層全域層 0.23 毫秒，剛好就是它多出的 KV 讀取量。第三：記憶體容量原本由 prefill 的 logits 決定，而不是注意力；修正後，sliding 能放 117 個序列（dense 是 51），每秒 decode 的 token 數是 3.1 倍。接下來，我們會把只算最後一個 token 的 logits 設為預設、建模分段 prefill [9]，並延伸到更長的上下文、其他 GPU 和其他稀疏注意力設計。謝謝大家，歡迎提問。

---

## Slide 12 · References (backup, not presented)

**EN:** Backup slide with the full reference list. Not presented; show it if someone asks about sources.

**中文：** 備用投影片，列出所有參考文獻。報告時不講；如果有人問到資料來源再切過來。

---

## Q&A prep (3 min)

**Q1. If 29 of 34 layers are local, why is prefill only 1.27× faster?**
**EN:** Attention is only part of prefill. The QKV and output projections, the FFNs and the vocabulary head run over all 16 × 8,192 tokens and don't change, and the 5 global layers still compute the full triangle.
**中文：** 注意力只是 prefill 的一部分。QKV 與輸出投影、FFN 和詞彙輸出層都要處理全部 16 × 8,192 個 token，這些不會變；而且 5 層全域層仍要算完整的三角形。

**Q2. Isn't charging boundary tiles in full inaccurate?**
**EN:** It's slightly conservative. With 128-token tiles and w = 1,024, a row of queries touches about 9 key tiles instead of exactly 8, so local attention is overcounted by at most about one tile per row. Dense attention is priced the same way on its diagonal, so the comparison stays fair.
**中文：** 這是稍微保守的估計。Tile 大小 128、w = 1,024 時，每一列 query 大約碰到 9 個 key tile，而不是剛好 8 個，所以局部注意力最多每列多算約一個 tile。Dense 在對角線上也是同樣的計價方式，所以比較仍然公平。

**Q3. How exactly did you compare with the Gemma 3 report?**
**EN:** We took KV bytes as layers × tokens × 4 KiB at a 32K context and batch 1, and divided by the 8.0 GB of BF16 weights the report lists for the 4B model in its Table 3. That gives 57% for global-only and 10% for 5:1 with w = 1,024. The report's Figure 5 gives about 60% and under 15% for a 2B model, whose sliding case uses a 1:3 ratio. It's a consistency check, not an exact match, since the models differ.
**中文：** 我們以 32K 上下文、batch 1 計算 KV 大小（層數 × token 數 × 4 KiB），再除以報告 Table 3 中 4B 模型的 BF16 權重 8.0 GB。全部全域得到 57%，5:1、w = 1,024 得到 10%。報告的 Figure 5 對 2B 模型給出約 60% 和 15% 以下，而且它的滑動視窗案例用的是 1:3 的比例。由於模型不同，這是一致性檢查，而不是精確對照。

**Q4. Did the last-token switch change your required results?**
**EN:** No. It's opt-in through `project_param.prefill_logits: last_token` and off by default. With it off, the extra script reproduces the required numbers exactly. With it on, decode time is unchanged too, since decode already computes logits for one token.
**中文：** 沒有。這個開關要透過 `project_param.prefill_logits: last_token` 主動開啟，預設關閉。關閉時，額外的腳本完全重現指定結果。開啟時 decode 時間也不變，因為 decode 本來就只算一個 token 的 logits。

**Q5. With last-token logits, what limits the batch now?**
**EN:** The prefill peak is still the limit, but now it's KV plus prefill activations: dense at batch 51 peaks at 79.3 GiB in prefill but only 62.3 GiB in decode. Chunked prefill, as in Sarathi-Serve [9], would lower that peak.
**中文：** 限制仍在 prefill 峰值，但現在是 KV 加上 prefill 的中間值：dense 在 batch 51 時，prefill 峰值 79.3 GiB，decode 只有 62.3 GiB。像 Sarathi-Serve [9] 那樣的分段 prefill 能降低這個峰值。

**Q6. Does sliding-window attention hurt model quality? Why not go all-local?**
**EN:** Our simulator models only time and memory. For quality we rely on the Gemma 3 report, which trained models with different ratios and windows and saw minimal perplexity change, even at 7:1 [5]. The global layers still carry long-range information, which is why Gemma keeps some. Our ratio study shows 5:1 already gets 85% of the speed benefit.
**中文：** 我們的模擬器只模擬時間和記憶體。品質方面我們引用 Gemma 3 技術報告：他們用不同比例和視窗訓練模型，發現即使到 7:1，perplexity 的變化也很小 [5]。全域層仍負責傳遞長距離資訊，所以 Gemma 保留了一些全域層。我們的比例研究顯示，5:1 已經拿到 85% 的速度效益。

**Q7. Why add extra decode samples around the window?**
**EN:** RAPID-LLM prices a few decode steps and interpolates between them. A local layer's cost grows until the context reaches w and is flat after that, so there's a kink. Sampling on both sides of the kink avoids interpolating across it.
**中文：** RAPID-LLM 只對少數 decode 步驟計價，中間用內插。局部層的成本在上下文達到 w 之前會成長、之後就持平，所以有一個轉折點。在轉折點兩側取樣，就不會跨過轉折點做內插而產生誤差。

**Q8. Would this look different on an H100?**
**EN:** We haven't run it. Decode here is limited by memory reads, so on a GPU with more bandwidth all the times should drop, but the cost of a global layer should still follow its extra KV traffic divided by bandwidth.
**中文：** 我們還沒跑。這裡的 decode 受限於記憶體讀取，所以在頻寬更高的 GPU 上，所有時間都應該下降，但每層全域層的成本應該仍然等於它多讀的 KV 除以頻寬。

### Questions about the Gemma 3 report [5]

**Q9. Why does Gemma 3 use a 5:1 pattern and a 1,024-token window?**
**EN:** To keep the KV cache small at long context. The report says the goal is to reduce KV-cache memory that "tends to explode with long context," so it uses more local layers per global layer and a short local span. Gemma 2 used 1:1 with a 4,096 window.
**中文：** 為了在長上下文時讓 KV cache 保持小。報告指出，目的是減少「在長上下文下會爆增」的 KV cache 記憶體，所以每層全域層搭配更多局部層，並讓局部層的視窗很短。Gemma 2 用的是 1:1、視窗 4,096。

**Q10. Doesn't that hurt model quality?**
**EN:** Very little, according to the report's ablations. Figure 3 shows minimal perplexity change when changing the local:global ratio, even at 7:1. Figure 4 shows the sliding window can be reduced significantly without hurting perplexity. These come from models trained with each setting, so the comparison is fair.
**中文：** 根據報告的消融實驗，影響很小。Figure 3 顯示改變局部:全域比例時 perplexity 幾乎不變，即使到 7:1 也一樣。Figure 4 顯示視窗可以大幅縮小而不影響 perplexity。這些結果來自每種設定分別訓練的模型，所以比較是公平的。

**Q11. How much memory does it save?**
**EN:** The report's Figure 5, for a 2B model with a 32K context, shows the KV cache adds about 60% memory overhead with global-only attention, and under 15% with sliding windows of 1,024. Our KV model gives 57% and 10% for Gemma 3 4B with 5:1, which is consistent.
**中文：** 報告的 Figure 5 以 2B 模型、32K 上下文為例：全部全域時 KV cache 約帶來 60% 的記憶體額外負擔，使用 1,024 的滑動視窗則低於 15%。我們的 KV 模型對 Gemma 3 4B（5:1）算出 57% 和 10%，結果一致。

**Q12. Why keep any global layers at all?**
**EN:** Global layers carry long-range information. A local layer can only see the last 1,024 tokens, so something has to connect distant parts of a 128K context. Gemma 3 even raises the RoPE base frequency from 10k to 1M on the global layers only, so they handle long distances, while local layers keep 10k.
**中文：** 全域層負責傳遞長距離資訊。局部層只看得到最近 1,024 個 token，所以需要有層能連接 128K 上下文中相距很遠的部分。Gemma 3 甚至只把全域層的 RoPE base 從 10k 調到 1M，讓它們專門處理長距離，局部層則維持 10k。

**Q13. Why do the logits take so much memory for Gemma?**
**EN:** Because the vocabulary is very large: about 262K tokens, the same tokenizer as Gemini 2.0 (Section 2.2). Each position produces one score per vocabulary entry, so 16 × 8,192 positions × 262K × 2 bytes is 64 GiB. A model with a 32K vocabulary would need about 8 times less.
**中文：** 因為詞彙表非常大：約 262K 個 token，和 Gemini 2.0 使用相同的 tokenizer（Section 2.2）。每個位置都會對詞彙表中每個詞產生一個分數，所以 16 × 8,192 個位置 × 262K × 2 bytes 就是 64 GiB。如果詞彙表只有 32K，大約只需要八分之一。

**Q14. The report's Table 3 lists about 4.7 GB of KV for the 4B model at 32K. Doesn't that contradict your 0.79 GB?**
**EN:** Table 3 gives 8.0 GB of BF16 weights and 12.7 GB with KV, so about 4.7 GB of KV. That is close to what global-only attention would need (34 layers × 32,768 tokens × 4 KiB ≈ 4.56 GB), so the table appears not to subtract the savings from the local layers; the report doesn't explain it. For our comparison we use Figure 5, which reports the KV overhead of the sliding-window configuration directly.
**中文：** Table 3 列出 BF16 權重 8.0 GB、加上 KV 後 12.7 GB，所以 KV 約 4.7 GB。這接近全部使用全域注意力時的需求（34 層 × 32,768 個 token × 4 KiB ≈ 4.56 GB），所以這張表看起來沒有扣除局部層的節省；報告本身沒有說明。我們的比較使用 Figure 5，因為它直接回報了滑動視窗設定的 KV 額外負擔。

**Q15. Does Gemma 3 really handle 128K tokens?**
**EN:** Yes, up to 128K. The models are pre-trained on 32K sequences and then extended to 128K with RoPE rescaling (factor 8) at the end of pre-training. The report notes they generalize to 128K but degrade quickly beyond that (Section 5.3).
**中文：** 可以，最多到 128K。模型先用 32K 的序列預訓練，在預訓練最後階段用 RoPE 縮放（倍數 8）延伸到 128K。報告指出模型能延伸到 128K，但超過之後會快速變差（Section 5.3）。

---

## References

1. S. Williams, A. Waterman, D. Patterson. "Roofline: An Insightful Visual Performance Model for Multicore Architectures." *Communications of the ACM* 52(4), 2009. https://doi.org/10.1145/1498765.1498785
2. J. Ainslie et al. "GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints." EMNLP 2023. https://arxiv.org/abs/2305.13245
3. I. Beltagy, M. E. Peters, A. Cohan. "Longformer: The Long-Document Transformer." arXiv:2004.05150, 2020. https://arxiv.org/abs/2004.05150
4. A. Q. Jiang et al. "Mistral 7B." arXiv:2310.06825, 2023. https://arxiv.org/abs/2310.06825
5. Gemma Team, Google DeepMind. "Gemma 3 Technical Report." arXiv:2503.19786, 2025. https://arxiv.org/abs/2503.19786
6. G. Karfakis et al. "RAPID-LLM: Resilience-Aware Performance Analysis of Infrastructure for Distributed LLM Training and Inference." arXiv:2512.19606, 2025. https://arxiv.org/abs/2512.19606
7. T. Dao. "FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning." ICLR 2024. https://arxiv.org/abs/2307.08691
8. W. Kwon et al. "Efficient Memory Management for Large Language Model Serving with PagedAttention" (vLLM). SOSP 2023. https://arxiv.org/abs/2309.06180
9. A. Agrawal et al. "Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve." OSDI 2024. https://arxiv.org/abs/2403.02310

What each reference supports:

| Ref | Used on slide | Supports |
|---|---|---|
| [1] | 2, 4 | Decode is memory-bandwidth bound; RAPID-LLM's roofline-style pricing |
| [2] | 2 | Gemma 3 4B's 4 KV heads (grouped-query attention) → 4 KiB per token per layer |
| [3] | 3 | Origin of sliding-window (local) attention, cost linear in sequence length |
| [4] | 3, 4 | Sliding window in a decoder LLM; rolling KV buffer of size w |
| [5] | 3, 4, 5, 8, 9 | Gemma 3's 5:1 pattern and w = 1,024; KV-overhead figures (Fig. 5, Table 3); ratio and window ablations show minimal perplexity impact (Figs. 3–4) |
| [6] | 4 | The RAPID-LLM simulator we modified |
| [7] | 4 | FlashAttention tiling used for prefill attention pricing |
| [8] | 6, 10, 11 | vLLM: serving engines compute logits only for sampled positions |
| [9] | 11 | Chunked prefill as the next memory-limit fix |

## Source of every number

- `Rapid-LLM/results/project2/required.csv`: slides 2, 5, 6, 7 (prefill, time per token, peaks, max batch)
- `Rapid-LLM/results/project2/prompt_sweep.csv`, `window_sweep.csv`: slides 5, 8 (partner's runs)
- `Rapid-LLM/results/project2/validation.json`: slide 5
- `Rapid-LLM/results/project2/extra/ratio.csv`: slide 9 (from `run_extra_case_studies.py`)
- `Rapid-LLM/results/project2/extra/capacity.csv`, `batch_sweep.csv`: slide 10
- Slide 5 comparison: dense KV = 34 × 32,768 × 4,096 B = 4.56 GB; sliding KV = (5 × 32,768 + 29 × 1,024) × 4,096 B = 0.79 GB; ÷ 8.0 GB BF16 weights (Gemma 3 report Table 3) = 57% and 10%. Report values (~60%, < 15%) from its Fig. 5 text (2B model; sliding case 1:3, sw = 1,024).
- Slide 9 fit: (18.216 − 10.511) / 34 = 0.227 ms per global layer; 5:1 share = (18.216 − 11.644) / (18.216 − 10.511) = 85%
- Extra KV per global layer at batch 16: 16 × (8,320 − 1,024) × 4 KiB = 456 MiB per decode step; ÷ 1,986 GB/s (DRAM bandwidth in `a100_80GB_1gpu.yaml`) ≈ 0.23 ms
- KV by hand: dense = 16 × 8,320 × 34 × 4 KiB = 17.27 GiB; sliding = 16 × (5 × 8,320 + 29 × 1,024) × 4 KiB = 4.35 GiB
- Logits: 16 × 8,192 × 262,208 × 2 B = 64.02 GiB (`softmax_out_bytes` in `memory_estimation.py`); 88.24 − 64.02 − 17.00 = 7.22 GiB of weights and other memory

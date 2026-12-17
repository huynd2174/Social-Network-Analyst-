# Hướng dẫn hiểu dự án và chuẩn bị phỏng vấn

Dự án: **Social Network Analytics, Community Detection and Knowledge Graph-based Retrieval**
(Mạng tri thức K-pop từ Wikipedia tiếng Việt).

Mọi con số trong tài liệu này lấy từ `reports/metrics/` và notebook
`notebooks/00_complete_analysis.ipynb`. Trước khi phỏng vấn, hãy tự chạy lại
notebook (`python scripts/build_notebook.py --execute`) và kiểm tra lại các số.

---

## 1. Giải thích dự án cho người mới

**Đồ thị tri thức (knowledge graph)** là cách lưu dữ liệu dưới dạng *đỉnh*
(thực thể: nghệ sĩ, nhóm nhạc, công ty, bài hát, album) và *cạnh* (quan hệ:
"là thành viên của", "trực thuộc công ty", "trình bày bài hát"…).

Dự án gồm hai giai đoạn:

1. **Năm 2025 (dự án môn học):** crawl Wikipedia tiếng Việt theo BFS, nhận
   dạng thực thể (NER) bằng luật và mô hình, trích xuất quan hệ, gộp thành
   `merged_kpop_data.json` (4.735 đỉnh, 6.107 cạnh), nạp vào Neo4j và làm
   chatbot GraphRAG.
2. **Tháng 12/2026 (bản nâng cấp):**
   - kiểm tra chất lượng dữ liệu và làm sạch;
   - phân tích mạng xã hội: độ trung tâm, "thế giới nhỏ", phát hiện cộng đồng;
   - đánh giá xem đồ thị có thật sự giúp *tìm đúng thông tin* (retrieval) tốt
     hơn tìm kiếm văn bản thông thường hay không;
   - sửa lỗi chatbot, viết test, notebook chạy được trên Kaggle.

### Bản nâng cấp dựa trên code gốc như thế nào

Code gốc **không bị thay thế**. Notebook mới chạy lại nguyên vẹn code năm 2025
(mục 6b) rồi cải tiến từng kết quả:

| Code gốc | Kết quả gốc | Bản nâng cấp |
|---|---|---|
| `network_analysis_algorithms.analyze_pagerank` | Top 1 là "Diễn viên" (node nghề nghiệp) | Bỏ node thuộc tính → JYP Entertainment, BTS… |
| `analyze_small_world` | σ ≈ 42,6 tính bằng công thức đồ thị ngẫu nhiên | σ = 8,4 so với đồ thị ngẫu nhiên giữ bậc được lấy mẫu thật |
| `analyze_communities` | 1.829 "cộng đồng" vì đếm cả đỉnh cô lập, Q = 0,621 | 28 cộng đồng trên thành phần liên thông, Q = 0,788, kiểm tra 10 seed |
| `chatbot/graph_rag.py` `retrieve_context` | NDCG@10 0,782, đủ bằng chứng 53,1% | Giữ ý tưởng "tìm thực thể rồi đi theo cạnh", thay mở rộng cố định 5 hàng xóm bằng Personalized PageRank → 0,895 và 84,5% |
| `chatbot` (khớp tên, định tuyến) | 72,1% | Sửa lỗi + fact checker → 97,7% |

Ngoài ra đã sửa lỗi trong code gốc: script merge không compile được, regex
`(G)I-dle` làm crash bước trích xuất thực thể, mật khẩu Neo4j viết cứng.

## 2. Bài toán

Một chatbot GraphRAG trả lời câu hỏi bằng cách *lấy thông tin từ đồ thị* rồi
mới trả lời. Nó chỉ tốt khi (1) đồ thị đúng và (2) bước lấy thông tin tìm
đúng thực thể. Ba câu hỏi chính:

1. Dữ liệu trích xuất tự động sai ở đâu, sai bao nhiêu?
2. Ai là trung tâm của mạng lưới K-pop? Có những "cộng đồng" nào?
3. Truy xuất dựa trên đồ thị có tốt hơn BM25 / vector không, tốt hơn bao nhiêu?

## 3. Kiến trúc và luồng dữ liệu

```
Wikipedia → crawler BFS → NER + trích xuất quan hệ → merged_kpop_data.json
   → graph_analytics.data   (kiểm tra schema, gộp thực thể trùng, bỏ cạnh lỗi)
   → graph_analytics.analysis (độ trung tâm, small world, cộng đồng)
   → graph_analytics.retrieval (BM25, TF-IDF, LSA, Graph PPR, RRF + đánh giá)
   → notebook + reports/figures + reports/metrics
```

Ba "góc nhìn" của cùng dữ liệu:
- **Full KG:** mọi loại đỉnh.
- **Entity graph:** bỏ Genre/Occupation/Instrument, vì "R&B" hay "diễn viên"
  nối hàng trăm người không liên quan, làm sai PageRank.
- **Artist network:** hai nghệ sĩ nối nhau nếu chung nhóm, chung bài hát hoặc
  album; dùng để kiểm tra "thế giới nhỏ".

## 4. Giải thích từng thuật toán

| Thuật toán | Ý tưởng | Dùng để |
|---|---|---|
| Degree centrality | đếm số quan hệ trực tiếp | ai có nhiều kết nối nhất |
| Betweenness | tỉ lệ đường đi ngắn nhất đi qua đỉnh | "cầu nối", môi giới |
| Closeness | trung bình bao nhiêu bước để tới mọi đỉnh | ai ở gần trung tâm |
| PageRank | quan trọng nếu được nối với đỉnh quan trọng; mô phỏng người đi ngẫu nhiên, 15% nhảy lại | xếp hạng tổng quát |
| Eigenvector | giống PageRank nhưng không có bước nhảy; dồn vào cụm dày nhất | so sánh |
| Erdős–Rényi G(n,m) | đồ thị ngẫu nhiên cùng số đỉnh, số cạnh | mô hình đối chứng |
| Degree-preserving rewiring | hoán đổi cạnh nhưng giữ bậc từng đỉnh | đối chứng chặt hơn (giữ hub) |
| Louvain | gộp đỉnh dần để tối đa *modularity* (mật độ cạnh trong cộng đồng so với kỳ vọng ngẫu nhiên) | phát hiện cộng đồng |
| Label propagation | mỗi đỉnh lấy nhãn phổ biến của hàng xóm | so sánh, nhanh |
| Greedy modularity (CNM) | gộp từ dưới lên theo modularity | so sánh |
| Participation coefficient | cạnh của đỉnh trải đều bao nhiêu cộng đồng | tìm "cầu nối" giữa cộng đồng |
| BM25 | điểm từ khóa có tính độ hiếm của từ (IDF) và chuẩn hóa độ dài tài liệu | baseline tìm kiếm văn bản |
| TF-IDF ký tự 3–5 | so khớp theo cụm ký tự, chịu được sai chính tả | baseline |
| LSA | TF-IDF rồi SVD xuống 256 chiều → vector dày | baseline "dense" chạy offline |
| Entity linking + Personalized PageRank | tìm tên thực thể trong câu hỏi, rồi lan "xác suất" từ các thực thể đó dọc theo cạnh | truy xuất dựa trên đồ thị, đa bước |
| RRF | cộng 1/(60 + thứ hạng) từ nhiều bộ truy xuất | kết hợp (hybrid) |

## 5. Vì sao chọn công nghệ này

- **NetworkX + SciPy + scikit-learn:** có sẵn trên Kaggle, đủ nhanh cho ~5 nghìn
  đỉnh, không cần máy chủ. Neo4j chỉ cần cho phần chatbot cũ, không cần cho phân tích.
- **Không dùng LLM/API:** kết quả tái lập được, không tốn phí, không có khóa API.
- **Tự viết BM25 trên ma trận thưa:** tránh thêm thư viện (rank_bm25 không có
  sẵn trên Kaggle), dễ kiểm thử.
- **LSA làm baseline offline, MiniLM chạy trên Kaggle:** máy local không tải
  được mô hình, nên mặc định dùng LSA. Trên Kaggle (bật `RUN_NEURAL_DENSE=1`)
  em đã chạy đúng mô hình chatbot gốc dùng (paraphrase-multilingual-MiniLM-L12-v2):
  NDCG@10 chỉ 0,403, đủ bằng chứng 14,3%, kém cả BM25 (0,749). Lý do: câu hỏi
  xoay quanh tên riêng, embedding câu không phân biệt tốt "IU" với "IVE". Ghép
  nó với đồ thị bằng RRF còn làm giảm (0,733).

## 6. Cách đọc các metrics

| Metric | Ý nghĩa | Ví dụ trong dự án |
|---|---|---|
| Modularity Q | > 0.3 thường được coi là có cấu trúc cộng đồng rõ | Louvain 0,788 |
| ARI | 0 = như ngẫu nhiên, 1 = trùng hoàn toàn | cộng đồng vs công ty: 0,54 (ngẫu nhiên: 0,01) |
| NMI | thông tin chung giữa hai cách chia; thiên vị cách chia nhiều cụm nhỏ | vì vậy dùng ARI làm số chính |
| σ (small-world) | > 1: phân cụm cao hơn đối chứng mà đường đi vẫn ngắn | 26,0 (ER), 8,4 (giữ bậc) |
| Recall@K | tỉ lệ thực thể đúng nằm trong top K | Graph 0,950 @10 |
| Precision@K | tỉ lệ top K là đúng | bị giới hạn vì mỗi câu chỉ có 2–4 thực thể đúng |
| MRR | 1 / vị trí của kết quả đúng đầu tiên | Graph 0,926 |
| NDCG@K | thưởng kết quả đúng ở vị trí cao hơn | Graph 0,895, BM25 0,749 |
| AllEvidence@K | **mọi** thực thể cần để trả lời đều nằm trong top K | Graph 84,5%, BM25 59,4% |
| Hidden recall@10 | recall trên thực thể *không có tên trong câu hỏi* | Graph 0,717, BM25 0,330 |
| Bootstrap CI | lấy mẫu lại câu hỏi 2.000 lần để có khoảng tin cậy 95% | Graph − BM25: +0,146 NDCG@10 (0,136–0,157) |

## 7. Những lỗi thường gặp (và dự án đã tránh thế nào)

1. **Tuyên bố "small world" không có đối chứng.** Notebook cũ kết luận với
   clustering 0,056. Bản mới so với hai mô hình đối chứng.
2. **Để node thuộc tính làm sai độ trung tâm.** PageRank cũ có "Diễn viên",
   "R&B" đứng đầu.
3. **Tinh chỉnh tham số trên tập test.** α của PageRank chỉ chọn trên nửa
   *dev*; mọi kết quả báo cáo trên nửa *held-out*.
4. **Khớp tên bằng chuỗi con.** "Jin" khớp "Ahn Yu-jin" → nhãn sai. Đã sửa bằng
   khớp trọn từ.
5. **Đọc NMI/purity mà không có baseline.** Label propagation có purity 0,88
   chỉ vì chia quá nhiều cụm nhỏ.
6. **Suy diễn nhân quả từ tương quan.** Cộng đồng trùng với công ty không có
   nghĩa là công ty *gây ra* cộng đồng; dữ liệu Wikipedia cũng nối theo công ty.

## 8. Hạn chế

- Bộ câu hỏi sinh tự động từ chính đồ thị → truy xuất đồ thị có lợi thế; một
  số nhãn sai (61 câu đã liệt kê).
- Dữ liệu chỉ phủ những gì Wikipedia tiếng Việt có; NER theo luật có lỗi.
- Gộp thực thể theo luật, cần người kiểm tra danh sách gộp.
- Mạng nghệ sĩ tạo clique theo nhóm nên hệ số phân cụm cao một phần do cách dựng.
- Embedding nơ-ron mới chạy một mô hình, trên CPU Kaggle; chưa đánh giá câu trả lời cuối cùng của LLM.
- Đã chạy thật trên Kaggle hai lần (CPU, clone repo; lần hai ở commit 7c9525f, 32 test pass, 1.102 giây khi bật MiniLM, kết quả khớp); cách tải dataset lên Kaggle mới chỉ mô phỏng trên máy.

## 9. Có thể cải tiến gì

- PageRank có trọng số theo loại cạnh (MANAGED_BY, MEMBER_OF), tinh chỉnh trên dev.
- Embedding đa ngôn ngữ + kết hợp có trọng số trên GPU Kaggle.
- Bộ câu hỏi viết tay, câu hỏi tự do.
- Phân tích theo thời gian (năm debut) để xem mạng các công ty phát triển thế nào.
- Lọc thực thể NER: chỉ nhận khi có trang Wikipedia hoặc confidence > 0,8.

## 10. Câu hỏi phỏng vấn và gợi ý trả lời

**1. Dự án giải quyết vấn đề gì?**
Kiểm tra một đồ thị tri thức trích xuất tự động có đáng tin không, cấu trúc
mạng ra sao, và đồ thị có giúp truy xuất cho chatbot tốt hơn tìm kiếm văn bản
không. Kết quả: có, NDCG@10 0,895 so với 0,749 của BM25 trên 1.121 câu giữ lại.

**2. Dữ liệu lớn cỡ nào?**
4.735 đỉnh, 6.107 cạnh, 8 loại đỉnh, 12 loại quan hệ; 2.199 câu hỏi đánh giá.
Sau làm sạch còn 4.622 đỉnh, 5.954 cạnh.

**3. Bạn phát hiện lỗi dữ liệu gì?**
1.920 đỉnh không có cạnh (61% bài hát), 68 cạnh sai schema (ví dụ nghệ sĩ là
"thành viên" của nghệ sĩ khác vì Seventeen bị gán nhãn Artist), 113 thực thể
trùng, và NER tạo "nghệ sĩ" giả như SBS, Soompi.

**4. Gộp thực thể thế nào, sao không gộp mạnh hơn?**
Chỉ gộp khi cùng loại và cùng tên sau khi bỏ phần ngoặc chỉ nhắc lại loại;
giữ "(album 2006)" vì nó phân biệt hai album. Gộp sai làm hỏng dữ liệu khó
phát hiện hơn bỏ sót, nên tôi chọn bảo thủ và xuất danh sách để kiểm tra tay.

**5. Vì sao bỏ Genre/Occupation khi tính độ trung tâm?**
Chúng là thuộc tính, không phải tác nhân. Trên đồ thị đầy đủ, "Diễn viên" và
"R&B" đứng đầu PageRank, không nói lên điều gì. Sau khi bỏ: BTS, JYP, Girls'
Generation, T-ara, EXO.

**6. Các độ đo trung tâm có đồng thuận không?**
Degree, betweenness, PageRank tương quan Spearman 0,87–0,93. Eigenvector chỉ
0,30–0,54 vì nó dồn vào cụm BTS dày đặc.

**7. Mạng này có phải "thế giới nhỏ"?**
Mạng nghệ sĩ: transitivity 0,517 so với 0,017 (ngẫu nhiên) và 0,051 (giữ bậc),
đường đi trung bình 3,34 so với ~2,8. σ = 8,4 ngay cả với đối chứng chặt. Nhưng
một phần do cách dựng clique theo nhóm, tôi nói rõ điều này.

**8. Vì sao chọn Louvain? Kết quả có ổn định không?**
Modularity cao nhất (0,788) trong ba phương pháp, nhanh. Qua 10 seed:
0,788 ± 0,001, ARI trung bình 0,77 so với seed 0, nghĩa là cấu trúc lớn ổn
định nhưng biên giữa các cộng đồng có thay đổi.

**9. Cộng đồng có ý nghĩa gì?**
Chúng là "hệ sinh thái công ty": SM (EXO, NCT U, Red Velvet), JYP (TWICE,
Wonder Girls), YG (BLACKPINK, 2NE1), HYBE (BTS, TXT). ARI với công ty 0,54 so
với 0,01 khi xáo trộn nhãn.

**10. Mô tả bài toán truy xuất.**
Đầu vào là câu hỏi, cần xếp hạng 4.622 thực thể sao cho các thực thể làm bằng
chứng lên đầu. Khoảng 20% thực thể bằng chứng không xuất hiện trong câu hỏi,
ví dụ công ty thật của nhóm trong câu "đúng hay sai" — chỉ tìm được nhờ đi theo cạnh.

**11. Graph retrieval hoạt động thế nào?**
Tìm tên thực thể trong câu (khớp chuỗi dài nhất, tên ≤ 3 ký tự phải đúng hoa
thường), dùng chúng làm "hạt giống" cho Personalized PageRank, chặn lan qua
Genre/Occupation, xếp hạng theo điểm PPR. Trung vị 1,2 ms/câu trên CPU.

**12. Làm sao tránh overfitting khi chọn tham số?**
Chia theo hash id (giống benchmark chatbot): dev 1.078, held-out 1.121. Chỉ
chỉnh α trên dev (chọn 0,9 theo NDCG@10), RRF dùng k = 60 mặc định, báo cáo trên held-out.

**13. Vì sao hybrid lại kém hơn graph?**
RRF cho các bộ truy xuất trọng số bằng nhau. BM25 và LSA đẩy các thực thể
"ẩn" mà chỉ đồ thị tìm được xuống dưới. Kết hợp ba: 0,763 so với 0,895. Bài
học: kết hợp không tự động tốt hơn; nên dùng đồ thị làm bước đầu, văn bản làm
dự phòng. Em đã thử đúng cách đó (cascade: đồ thị trước, BM25 lấp chỗ trống) và
kết quả **y hệt** đồ thị riêng, vì câu nào trong benchmark cũng nhận ra được ít
nhất một thực thể nên BM25 không bao giờ được dùng. Em vẫn giữ nó như lưới an
toàn cho câu hỏi ngoài đồ thị, nhưng không tính là cải thiện.

**14. Kết quả có ý nghĩa thống kê không?**
Bootstrap ghép cặp trên 1.121 câu: Graph − BM25 = +0,146 NDCG@10, khoảng tin
cậy 95% 0,136–0,157, không chứa 0.

**15. Đồ thị sai ở đâu khiến graph retrieval trượt?**
174 câu thiếu bằng chứng trong top 10: 68 câu "nhóm nào cùng công ty" có
nhiều đáp án hợp lệ, 106 câu thực thể tới được nhưng xếp dưới 10, thường là
công ty cách 2 bước sau một nhóm có rất nhiều bài hát (PageRank bị loãng).
Từ phân tích lỗi này em cho cạnh MEMBER_OF/SUBUNIT_OF và MANAGED_BY trọng số
×4 (chọn trên dev từ lưới 48 cấu hình): đủ bằng chứng 84,5% → 88,0% (+3,6 điểm,
CI 2,3–4,9), câu 3 bước 74,6% → 85,8%, số câu trượt 174 → 134. NDCG@10 gần như
không đổi (0,898) và MRR giảm nhẹ (0,926 → 0,916), vì thực thể đứng đầu hiếm khi
thay đổi; cái lợi là kéo được thực thể ẩn vào top 10.

**16. Chatbot cải thiện từ 72% lên 98% bằng cách nào?**
Sửa khớp tên thành viên theo chuỗi con, sửa định tuyến câu "cùng công ty",
thêm bộ kiểm tra sự thật trả lời câu hỏi đóng bằng phép giao tập hợp trên đồ
thị. Held-out: 71,2% → 97,9%. Lưu ý: câu hỏi sinh từ chính đồ thị.

**17. Nếu có thêm thời gian bạn làm gì?**
Fine-tune embedding trên mô tả thực thể, học trọng số cạnh theo loại câu hỏi, bộ câu hỏi viết tay, lọc NER theo độ tin cậy.

**18. Làm sao đảm bảo tái lập?**
Seed cố định, notebook sinh từ script, 33 test pytest, CI chạy test và notebook
ở chế độ nhanh, metrics lưu vào file CSV/JSON trong repo.

**20. Bản nâng cấp khác gì code gốc của bạn?**
Em chạy lại nguyên code gốc làm baseline rồi sửa từng điểm yếu: PageRank bị
node thuộc tính chi phối, small world chỉ so với công thức, Louvain đếm cả đỉnh
cô lập, và bộ truy xuất GraphRAG gốc chỉ mở rộng 5 hàng xóm cố định. Bộ truy
xuất mới giữ cùng ý tưởng nhưng dùng Personalized PageRank: NDCG@10 từ 0,782
lên 0,895, khoảng tin cậy 95% của mức tăng là 0,101–0,125.

**21. Lỗi đáng kể nhất bạn tìm thấy trong code gốc là gì?**
Bước nhận thực thể của GraphRAG gốc lấy mọi từ ≥ 3 chữ trong câu hỏi rồi tìm
trong tên thực thể, kể cả phần đuôi "(nhóm nhạc)". Vì vậy chữ "nhóm" kéo
"10cm (nhóm nhạc)" vào 462/1.078 câu dev. Em sửa thành khớp nguyên cụm tên
(bỏ phần đuôi), giữ cách cũ làm tùy chọn để so sánh: NDCG@10 0,782 → 0,836
(CI +0,046 đến +0,061), đủ bằng chứng 53,1% → 65,7%, nhanh gấp 3. Em cũng thử
thêm PPR vào bên trong pipeline gốc nhưng trên dev lại kém hơn (0,842 → 0,833)
vì thực thể thêm vào đẩy các đầu mút quan hệ ra khỏi top 10, nên em bỏ.

**19. Bạn có claim nhân quả nào không?**
Không. Ví dụ cộng đồng trùng công ty là tương quan; Wikipedia vốn liệt kê công ty trong infobox.

## 11. Giới thiệu trong 60 giây

"Em xây đồ thị tri thức K-pop từ Wikipedia tiếng Việt, khoảng 4.700 thực thể và
6.100 quan hệ, rồi nâng cấp thành một dự án phân tích mạng và đánh giá truy
xuất. Em kiểm tra chất lượng dữ liệu và thấy 41% đỉnh không có quan hệ, 113
thực thể trùng. Trên đồ thị đã làm sạch, Louvain tìm được 28 cộng đồng, khớp
với các công ty quản lý với ARI 0,54. Phần chính là đánh giá truy xuất trên
1.121 câu hỏi giữ lại: kết hợp nhận dạng thực thể với Personalized PageRank
đạt NDCG@10 0,895 so với 0,749 của BM25, và lấy đủ chuỗi bằng chứng cho 84,5%
câu hỏi. Mọi thứ chạy trên CPU, có test và notebook tái lập."

## 12. Giới thiệu trong 3 phút

1. **Bối cảnh (30 s).** Dự án môn học năm 2025: crawler, NER, Neo4j, chatbot GraphRAG.
   Câu hỏi khi nâng cấp: đồ thị có đáng tin và có thực sự giúp chatbot không?
2. **Dữ liệu (30 s).** Số liệu và lỗi: isolated nodes, schema violations,
   thực thể NER giả. Cách làm sạch bảo thủ.
3. **Phân tích mạng (45 s).** PageRank bị node thuộc tính làm sai; sau khi bỏ
   thì BTS, JYP… đứng đầu. Small world kiểm định với hai mô hình đối chứng.
   Louvain ổn định, cộng đồng là hệ sinh thái công ty.
4. **Truy xuất (60 s).** Định nghĩa bài toán, chia dev/held-out, 5 bộ truy
   xuất + RRF. Graph thắng rõ, nhất là với thực thể ẩn và câu 3 bước
   (AllEvidence@10 0,746 vs 0,313). Hybrid cân bằng lại kém hơn — một phát
   hiện phản trực giác.
5. **Hạn chế và bước tiếp (15 s).** Bộ câu hỏi sinh tự động; embedding
   MiniLM kém BM25 ở bài toán này; bước tiếp là học trọng số cạnh theo loại câu hỏi.

## 13. Trình bày đóng góp cá nhân một cách trung thực

- Nói rõ phần nào làm trong dự án môn học năm 2025 và phần nào thêm trong bản
  nâng cấp tháng 12/2026 (xem `CHANGELOG.md`). Nếu dự án môn học làm theo
  nhóm, hãy nêu phần mình phụ trách.
- Bản nâng cấp được phát triển với sự hỗ trợ của công cụ AI (Claude). Hãy nói
  điều này nếu được hỏi, và chỉ trình bày những phần bạn đã đọc, chạy lại và
  có thể tự giải thích. Cách tốt nhất: tự chạy notebook, đổi α hoặc seed và
  xem kết quả thay đổi thế nào.
- Notebook đã chạy thành công trên Kaggle ở chế độ riêng tư (private) trong tài khoản của bạn; hãy tự mở lại bản đó và xem log trước khi phỏng vấn.
- Không gọi 97,7% là "độ chính xác thực tế"; đó là độ chính xác trên bộ câu
  hỏi sinh từ chính đồ thị.

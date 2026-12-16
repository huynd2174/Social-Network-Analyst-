# 🎵 Social Network Analyst - K-pop Network Analysis

**Kaggle Run All.** With internet enabled and no input attached, the notebook downloads the public source data at commit `8fa6ccf855` into temporary storage and verifies SHA-256. For an offline run, attach the original files under their original names.

## Offline analysis • Do large rosters dominate PageRank?

[Open the notebook](notebooks/00_complete_analysis.ipynb) · [Vietnamese interview guide](docs/interview_guide_vi.md)

### How this extends the original notebook

The [original network analysis](notebooks/network_analysis.ipynb) stays intact. The [companion](notebooks/00_complete_analysis.ipynb) keeps its section order and source JSON.

| Original sections | Companion behavior | Output |
| --- | --- | --- |
| 1–3 · Imports, data, graph | Audit raw facts, build the same undirected graph, retain original record indices | `audit.json` |
| 4 · Small World | Sample distances from 128 sources per largest component and measure clustering against three seeded random graphs | `small_world.csv` |
| 5 · PageRank | Compare 30 top nodes and summarize scores by entity type | `top30.csv` |
| 6 · Communities | Keep Louvain on the full graph, show representative nodes | `full_graph.csv`, `full_graph.png` |
| 7 · Summary | Summarize the three analyses and answer a connection query with evidence pointers | `path_answer.json` |
| New sections 8–11 | Check how roster weights affect performer rankings and community stability | `performers.csv`, `isolates.csv`, `communities.csv`, `ranking_and_communities.png` |

The complete graph has 3,894 unique links. In the local run its largest component had 1,521 nodes with an estimated mean distance of 3.92 hops. Louvain returned 177 communities including singletons. An occupation was the leading node by PageRank, which motivated the performer-only comparison below. The three random references match the observed component's size and edge count before selecting their largest components. They do not preserve the graph's degree sequence.

Try `ask('Jimin', 'Jungkook')` after section 7. It uses one bounded shortest path and returns both original `MEMBER_OF` facts, with zero-based pointers `#/edges/28` and `#/edges/29` in the input JSON. The retrieval step can supply evidence to a GraphRAG application. The offline response uses a template and requires exact entity IDs. It cannot infer missing links or verify Wikipedia claims independently.

### Performer-only comparison

**Only five of the ten highest-ranked performers stayed in the top ten** when we reduced the influence of large company rosters. For example, X1 moved from 61st to 9th. The underlying links stayed the same. For a graph search demo, review both rankings and check unusually large shifts against the original Wikipedia records.

The snapshot dated 2025-11-01 contains 1,692 nodes and 3,932 relationships. The notebook checks endpoints, discards four duplicate triples, and builds an undirected performer graph from group membership and shared company records. Of 665 artists and groups, 550 have at least one projected link. The remaining 115 stay in the coverage report. The resulting graph has 6,886 distinct ties. These are inferred connections, not evidence of direct collaboration or current contracts.

| Experiment | Communities | Modularity | Adjusted Rand index vs first run |
| --- | ---: | ---: | ---: |
| Louvain, seed 42 | 21 | 0.734 | 1.000 |
| Louvain, seed 43 | 22 | 0.733 | 0.741 |
| Label propagation, seed 42 | 100 | 0.585 | 0.306 |

The two Louvain runs achieved similar modularity but differed on group membership. Review co-membership across seeds before interpreting a community. The results above come from a local CPU run using NetworkX 3.7 and the [repository snapshot](data/korean_artists_graph_bfs.json) with SHA-256 `283bb570c302a068ce3aa2cadc131d54c823c34547f12948f4fd0d17649571b6`. Versions, seeds and source edits can affect results.

### Run on Kaggle or locally

1. Import `notebooks/00_complete_analysis.ipynb` into Kaggle. Attach `data/korean_artists_graph_bfs.json` as an input with its original filename. If there are several copies, set `INPUT` in the first code cell.
2. Select **Run All** on CPU. This notebook needs no internet connection, API key, Neo4j instance or helper module. It has been tested locally with the complete snapshot. Kaggle V1 completed on CPU in 31.5 seconds on 16 December 2026, yielding 177 full-graph communities and a mean distance estimate of 3.92 hops.
3. Inspect `/kaggle/working/outputs/affiliations/` for the audit JSON, performer rankings, isolated titles, community comparison CSVs and a PNG. Locally, the output directory is relative to the notebook's working directory.

To run locally, use Python 3.10+ in an isolated environment from the repository root.

```bash
python -m pip install 'networkx>=3.2,<4' pandas scipy scikit-learn 'matplotlib>=3.6' jupyterlab
python -m unittest discover -s tests -p test_affiliations.py -v
jupyter lab notebooks/00_complete_analysis.ipynb
```

Dự án phân tích mạng lưới nghệ sĩ/nhóm nhạc K-pop từ Wikipedia tiếng Việt, bao gồm:
- Thu thập dữ liệu từ Wikipedia
- Nhận dạng thực thể (NER) - Rule-based và ML-based
- Trích xuất quan hệ giữa các thực thể
- Phân tích mạng xã hội (Small World, PageRank, Community Detection)
- Lưu trữ vào Neo4j

## 📁 Cấu trúc thư mục

```
Social-network-analyst/
├── data/                    # Dữ liệu JSON
│   ├── korean_artists_graph_bfs.json      # Graph từ BFS crawl
│   ├── kpop_ner_result.json               # Entities (rule-based)
│   ├── kpop_ner_ml_result.json            # Entities (ML-based)
│   ├── kpop_relationships_result.json     # Relationships
│   ├── merged_kpop_data.json              # Dữ liệu đã merge
│   └── ...
│
├── src/                     # Source code Python
│   ├── korean_music_bfs.py               # Crawler Wikipedia BFS
│   ├── run_ner.py                         # NER chính
│   ├── run_relationship_extraction.py   # Trích xuất quan hệ
│   ├── ml_ner.py                          # ML-based NER
│   ├── merge_and_import_neo4j.py         # Merge & import Neo4j
│   ├── network_analysis_algorithms.py     # Phân tích mạng
│   └── ...
│
├── notebooks/               # Jupyter Notebooks
│   └── network_analysis.ipynb             # Phân tích mạng (Small World, PageRank, Community)
│
├── docs/                   # Tài liệu hướng dẫn
│   ├── README.md                          # Hướng dẫn chính (gốc)
│   ├── BAO_CAO_MANG_LUOI_NGHE_SI_HAN_QUOC.md
│   ├── HUONG_DAN_HYBRID_NER.md
│   ├── HUONG_DAN_MERGE_IMPORT.md
│   └── ...
│
├── outputs/                # Kết quả phân tích
│   ├── community_analysis.png
│   ├── pagerank_analysis.png
│   └── small_world_analysis.png
│
└── requirements/           # Dependencies
    ├── requirements_graph_libs.txt
    └── requirements_ml_ner.txt
```

## 🚀 Hướng dẫn sử dụng

### 1. Cài đặt môi trường

```bash
# Cài đặt dependencies cơ bản
pip install requests beautifulsoup4 pandas matplotlib networkx neo4j

# Hoặc cài từ file requirements
pip install -r requirements/requirements_graph_libs.txt
pip install -r requirements/requirements_ml_ner.txt  # Nếu dùng ML-based NER
```

### 2. Thu thập dữ liệu

```bash
# Crawl Wikipedia và tạo graph
python src/korean_music_bfs.py \
  --max-nodes 3000 --top-k 40 --delay 0.2 \
  --output data/korean_artists_graph_bfs.json
```

### 3. Nhận dạng thực thể (NER)

```bash
# Rule-based NER
python src/run_ner.py

# Kết quả: data/kpop_ner_result.json (rule-based)
#          data/kpop_ner_ml_result.json (ML-based nếu có)
```

### 4. Trích xuất quan hệ

```bash
python src/run_relationship_extraction.py

# Kết quả: data/kpop_relationships_result.json
```

### 5. Merge và import vào Neo4j

```bash
python src/merge_and_import_neo4j.py \
  --neo4j-password YOUR_PASSWORD \
  --bfs-file data/korean_artists_graph_bfs.json \
  --ner-file data/kpop_ner_result.json \
  --relationships-file data/kpop_relationships_result.json \
  --output-file data/merged_kpop_data.json
```

### 6. Phân tích mạng xã hội

**Cách 1: Chạy script Python**
```bash
python src/network_analysis_algorithms.py
```

**Cách 2: Chạy Jupyter Notebook (Khuyến nghị)**
```bash
jupyter notebook notebooks/network_analysis.ipynb
```

Notebook bao gồm 3 phân tích chính:
- ✅ **Small World**: Chứng minh khái niệm thế giới nhỏ (APL, Clustering Coefficient)
- ✅ **PageRank**: Xếp hạng các node quan trọng nhất
- ✅ **Community Detection**: Phát hiện cộng đồng trong mạng

## 📊 Kết quả

- **Dữ liệu**: Lưu trong `data/`
- **Hình ảnh**: Lưu trong `outputs/`
- **Báo cáo**: Xem trong `docs/`

## 📚 Tài liệu chi tiết

- [Hướng dẫn Hybrid NER](docs/HUONG_DAN_HYBRID_NER.md)
- [Hướng dẫn Merge & Import Neo4j](docs/HUONG_DAN_MERGE_IMPORT.md)
- [Hướng dẫn Shortest Path](docs/HUONG_DAN_SHORTEST_PATH.md)
- [Thư viện đồ thị](docs/THU_VIEN_DO_THI.md)

## 🔧 Yêu cầu hệ thống

- Python 3.9+
- Neo4j (tùy chọn, để lưu trữ graph)
- Jupyter Notebook (để chạy notebook phân tích)

## 📝 Ghi chú

- Tất cả các script đã được cập nhật để sử dụng đường dẫn tương đối từ thư mục gốc
- File dữ liệu được lưu trong `data/`
- Kết quả phân tích được lưu trong `outputs/`












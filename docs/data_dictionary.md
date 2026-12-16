# Data dictionary

## `data/merged_kpop_data.json`

```json
{"metadata": {...}, "nodes": {"<id>": {...}}, "edges": [{...}]}
```

### Node

| Field | Type | Description |
|---|---|---|
| key (`<id>`) | str | Unique id. Wikipedia title for crawled nodes; `Company_`, `Genre_`, `Occupation_`, `Instrument_` prefixes for attribute-like nodes |
| `label` | str | One of Artist, Group, Company, Song, Album, Genre, Occupation, Instrument |
| `title` | str | Display title |
| `infobox` | dict | Raw Wikipedia infobox key → value (Vietnamese keys), crawled nodes only |
| `url`, `depth` | str, int | Wikipedia URL and BFS depth, crawled nodes only |
| `properties.method` | str | `rule-based` (NER) or `infobox_members` for extracted nodes |
| `properties.confidence` | float | Extraction confidence (0.7–0.95) |
| `properties.url` | str | Wikipedia link for company nodes |

Derived in code (`graph_analytics.data.node_source`): `wikipedia_page`,
`wikipedia_link`, `infobox_member`, `ner`.

### Edge

| Field | Description |
|---|---|
| `source`, `target` | node ids |
| `type` | relation (below) |
| `text` | Vietnamese sentence describing the relation (some edges) |

| Relation | Allowed source → target |
|---|---|
| MEMBER_OF | Artist → Group |
| SUBUNIT_OF | Artist/Group → Group |
| MANAGED_BY | Artist/Group → Company |
| SINGS | Artist/Group → Song/Album |
| RELEASED | Artist/Group → Album (Artist → Song) |
| CONTAINS | Album → Song |
| WROTE, PRODUCED_SONG | Artist → Song |
| PRODUCED_ALBUM | Artist → Album |
| IS_GENRE | Artist/Group → Genre |
| HAS_OCCUPATION | Artist → Occupation |
| PLAYS | Artist → Instrument |

Anything else is a schema violation (68 raw edges).

### Counts

| | Raw | After cleaning |
|---|---|---|
| Nodes | 4,735 | 4,622 (113 merged) |
| Edges | 6,107 | 5,954 |

Raw node types: Song 1,667, Artist 1,392, Album 821, Company 324, Group 264,
Genre 175, Occupation 60, Instrument 32.

## `data/kpop_eval_2000_multihop_max3hop.json`

`{"metadata": {...}, "questions": [...]}` with 2,199 questions.

| Field | Description |
|---|---|
| `id` | `Q00001`… ; dev/held-out split = md5(id) mod 2 |
| `question` | Vietnamese question text |
| `question_type` | true_false (852), yes_no (742), multiple_choice (605) |
| `answer`, `choices` | gold answer; choices for multiple choice |
| `hops` | 1 (342), 2 (1,307), 3 (550) |
| `entities` | gold evidence entities (node ids), 2–4 per question |
| `relationships` | relation types on the reasoning path |
| `category` | artist_company (1,127), same_company (495), labelmates (330), same_group (247) |

## Generated outputs (`reports/`)

| File | Content |
|---|---|
| `metrics/data_quality.csv` | quality checks |
| `metrics/entity_resolution_merges.csv` | every merged node (review list) |
| `metrics/graph_statistics.csv` | statistics of each graph view |
| `metrics/centrality_entity_lcc.csv` | 5 centralities + participation per node |
| `metrics/small_world_test.csv` | observed vs null models |
| `metrics/community_methods.csv`, `louvain_*.csv` | community comparison, stability, resolution sweep |
| `metrics/community_company_alignment.csv` | NMI / ARI / purity vs companies |
| `metrics/retrieval_*.csv` | alpha tuning (dev), held-out summary, bootstrap, failures |
| `metrics/retrieval_per_question.csv.gz` | per-question metrics for every retriever |
| `metrics/summary.json` | headline numbers |

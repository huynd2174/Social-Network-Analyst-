# Executive summary

**Project.** K-pop knowledge graph from Vietnamese Wikipedia (4,735 nodes,
6,107 edges), analysed as a social network and used for GraphRAG retrieval.

**Data quality.** 41% of nodes have no relation; 68 edges violate the schema;
113 duplicate entities were merged. Rule-based NER created false entities (a TV
network, a news site) that appear among the top brokers of the network.

**Network.** After removing genre/occupation hubs, the most central nodes are
BTS, JYP Entertainment, Girls' Generation, T-ara and EXO. Louvain finds 28
communities (modularity 0.788, stable over 10 seeds) that correspond to agency
ecosystems; they match management companies far above chance (ARI 0.54 vs
0.01). The artist network is a small world against a degree-preserving null (σ = 8.4).

**Retrieval.** On 1,121 held-out questions, graph retrieval (entity linking +
personalized PageRank) improves on the original chatbot retriever (NDCG@10
0.782, full evidence 53.1%): it reaches NDCG@10 0.895 and retrieves the full evidence
chain for 84.5% of questions, vs 0.749 and 59.4% for BM25. The advantage comes
from entities that the question does not name (recall 0.717 vs 0.330).
Weighting membership and management edges 4× (tuned on dev) raises full
evidence to 88.0% (+3.6 points, 95% CI 2.3–4.9) and 3-hop evidence from 74.6%
to 85.8%; NDCG@10 barely moves (0.898).
Equal-weight hybrid fusion lowers quality.

**Chatbot.** Fixing name matching and adding a graph fact checker raised
benchmark accuracy from 72.1% to 97.8% (held-out 97.9%). Fixing the original
retriever's entity matching alone (words matched inside titles) lifted its
held-out NDCG@10 from 0.782 to 0.836 and cut latency from 10 to 3 ms.

**Recommendations.** Gate NER entities, link or drop isolated nodes, use graph
retrieval as the first stage with text search as a fallback, and index
relation sentences for text search.

**Caveat.** The benchmark is generated from the same graph; scores show how
well methods read this graph, not accuracy on real user questions.

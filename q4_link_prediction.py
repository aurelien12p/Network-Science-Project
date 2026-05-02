import random
import math
import networkx as nx
from abc import ABC, abstractmethod
from utils import load_fb100_graph

class LinkPrediction(ABC):
    def __init__(self, graph):
        self.graph = graph
        self.N = len(graph)

    def neighbors(self, v):
        return set(self.graph.neighbors(v))

    @abstractmethod
    def fit(self, node_pairs):
        raise NotImplementedError("Fit must be implemented")

class CommonNeighbors(LinkPrediction):
    def fit(self, node_pairs):
        scores = []
        for u, v in node_pairs:
            common = len(self.neighbors(u).intersection(self.neighbors(v)))
            scores.append((u, v, common))
        return sorted(scores, key=lambda x: x[2], reverse=True)

class Jaccard(LinkPrediction):
    def fit(self, node_pairs):
        scores = []
        for u, v in node_pairs:
            nu, nv = self.neighbors(u), self.neighbors(v)
            union_len = len(nu.union(nv))
            score = len(nu.intersection(nv)) / union_len if union_len > 0 else 0
            scores.append((u, v, score))
        return sorted(scores, key=lambda x: x[2], reverse=True)

class AdamicAdar(LinkPrediction):
    def fit(self, node_pairs):
        scores = []
        for u, v in node_pairs:
            common = self.neighbors(u).intersection(self.neighbors(v))
            score = sum(1.0 / math.log(self.graph.degree(w)) for w in common if self.graph.degree(w) > 1)
            scores.append((u, v, score))
        return sorted(scores, key=lambda x: x[2], reverse=True)

def evaluate(G, fraction_to_remove=0.1, k=100):
    print(f"\nEvaluation en retirant {fraction_to_remove*100}% des arêtes (k={k})")
    G_train = G.copy()

    edges = list(G_train.edges())
    num_to_remove = int(len(edges) * fraction_to_remove)
    removed_edges = set(random.sample(edges, num_to_remove))
    G_train.remove_edges_from(removed_edges)
    
    non_edges = list(nx.non_edges(G_train))
    sample_non_edges = random.sample(non_edges, len(removed_edges) * 2)
    node_pairs = list(removed_edges) + sample_non_edges
    
    models = {
        "Common Neighbors": CommonNeighbors(G_train),
        "Jaccard": Jaccard(G_train),
        "Adamic/Adar": AdamicAdar(G_train)
    }
    
    for name, model in models.items():
        predictions = model.fit(node_pairs)
        top_k = set([(u, v) for u, v, score in predictions[:k]] + [(v, u) for u, v, score in predictions[:k]])
        
        removed_sym = set([(u, v) for u, v in removed_edges] + [(v, u) for u, v in removed_edges])
        intersection = top_k.intersection(removed_sym)
        
        true_positives = len(intersection) / 2 
        
        precision = true_positives / k
        print(f"Modèle {name:>16} | Precision@{k}: {precision:.4f}")

if __name__ == "__main__":
    try:
        G = load_fb100_graph("data/Caltech36.gml")
        for f in [0.05, 0.1, 0.15, 0.2]:
            evaluate(G, fraction_to_remove=f, k=100)
    except FileNotFoundError:
        print("Fichier non trouvé.")
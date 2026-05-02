import networkx.algorithms.community as nx_comm
from sklearn.metrics import adjusted_rand_score
from utils import load_fb100_graph

def analyze_communities(G, attribute_to_compare):
    print(f"\nRecherche de communautés et comparaison avec l'attribut '{attribute_to_compare}'...")
    
    communities = nx_comm.louvain_communities(G)
    print(f"Nombre de communautés détectées : {len(communities)}")
    
    predicted_labels = {}
    for i, comm in enumerate(communities):
        for node in comm:
            predicted_labels[node] = i
            
    true_labels = []
    pred_labels_list = []
    
    for node in G.nodes():
        val = G.nodes[node].get(attribute_to_compare, 0)
        if val != 0: 
            true_labels.append(val)
            pred_labels_list.append(predicted_labels[node])
            
    ari = adjusted_rand_score(true_labels, pred_labels_list)
    print(f"Score ARI (Similarité topologie vs {attribute_to_compare}) : {ari:.4f}")
    return ari

if __name__ == "__main__":
    try:
        G = load_fb100_graph("data/MIT8.gml")
        analyze_communities(G, 'year')
        analyze_communities(G, 'dorm')
    except FileNotFoundError:
        print("Fichier non trouvé.")
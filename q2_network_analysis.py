import networkx as nx
import matplotlib.pyplot as plt
from utils import load_fb100_graph

def analyze_and_plot(G, name):
    print(f"\n--- Analyse de {name} ---")
    
    lcc_nodes = max(nx.connected_components(G), key=len)
    LCC = G.subgraph(lcc_nodes).copy()
    print(f"Noeuds dans la LCC : {LCC.number_of_nodes()} (Total: {G.number_of_nodes()})")
    
    global_clustering = nx.transitivity(LCC)
    mean_local_clustering = nx.average_clustering(LCC)
    density = nx.density(LCC)
    
    print(f"Coefficient de clustering global : {global_clustering:.4f}")
    print(f"Coefficient de clustering local moyen : {mean_local_clustering:.4f}")
    print(f"Densité des arêtes : {density:.5f}")
    
    degrees = dict(LCC.degree())
    local_clusterings = nx.clustering(LCC)
    
    deg_values = list(degrees.values())
    clust_values = [local_clusterings[n] for n in LCC.nodes()]
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    ax1.hist(deg_values, bins=50, color='skyblue', edgecolor='black')
    ax1.set_title(f'Distribution des degrés ({name})')
    ax1.set_xlabel('Degré')
    ax1.set_ylabel('Fréquence')
    ax1.set_yscale('log') 
    
    ax2.scatter(deg_values, clust_values, alpha=0.3, s=15, color='coral')
    ax2.set_title(f'Degré vs Clustering Local ({name})')
    ax2.set_xlabel('Degré')
    ax2.set_ylabel('Clustering local')
    
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":

    files = {
        "Caltech": "data/Caltech36.gml",
        "MIT": "data/MIT8.gml",
        "Johns Hopkins": "data/JohnsHopkins55.gml"
    }
    
    for name, filepath in files.items():
        try:
            G = load_fb100_graph(filepath)
            analyze_and_plot(G, name)
        except FileNotFoundError:
            print(f"Fichier {filepath} non trouvé, vérifier le chemin")
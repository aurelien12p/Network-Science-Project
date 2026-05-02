import os
import networkx as nx
import matplotlib.pyplot as plt
import numpy as np
from utils import load_fb100_graph

def run_assortativity_analysis(data_dir):
    attributes = ['status', 'major', 'degree', 'dorm', 'gender']
    results = {attr: {'sizes': [], 'assortativities': []} for attr in attributes}
    
    files = [f for f in os.listdir(data_dir) if f.endswith('.gml')]
    print(f"{len(files)} fichiers trouvés pour l'analyse d'assortativité.")

    for file in files:
        print(f"Traitement du réseau : {file}...")
        filepath = os.path.join(data_dir, file)
        G = load_fb100_graph(filepath)
        n_nodes = G.number_of_nodes()
        
        for attr in attributes:
            try:
                if attr == 'degree':
                    assort = nx.degree_assortativity_coefficient(G)
                else:
                    mapping = {n: (d[attr] if d[attr] != 0 else None) for n, d in G.nodes(data=True)}
                    nx.set_node_attributes(G, mapping, attr)
                    assort = nx.attribute_assortativity_coefficient(G, attr)
                
                if not np.isnan(assort):
                    results[attr]['sizes'].append(n_nodes)
                    results[attr]['assortativities'].append(assort)
            except Exception:
                pass

    for attr in attributes:
        sizes = results[attr]['sizes']
        assorts = results[attr]['assortativities']
        
        if not sizes: continue
            
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
        
        ax1.scatter(sizes, assorts, alpha=0.7)
        ax1.axhline(0, color='red', linestyle='--')
        ax1.set_xscale('log')
        ax1.set_title(f'Assortativité ({attr}) vs Taille du réseau')
        ax1.set_xlabel('Taille du réseau (n)')
        ax1.set_ylabel('Assortativité')
        
        ax2.hist(assorts, bins=15, edgecolor='black', alpha=0.7)
        ax2.axvline(0, color='red', linestyle='--')
        ax2.set_title(f'Distribution de l\'assortativité ({attr})')
        ax2.set_xlabel('Assortativité')
        ax2.set_ylabel('Fréquence')
        
        plt.tight_layout()
        plt.show()

if __name__ == "__main__":
    run_assortativity_analysis("data/")
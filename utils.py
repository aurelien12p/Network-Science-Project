import networkx as nx
import os

def load_fb100_graph(filepath):

    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Le fichier {filepath} est introuvable.")

    G = nx.read_gml(filepath, label='id')
    
    attributes_to_update = {}
    for n, data in G.nodes(data=True):

        attr = {
            'status': int(data.get('student_fac', data.get('status', 0))),
            'gender': int(data.get('gender', 0)),
            'major': int(data.get('major_index', data.get('major', 0))),
            'dorm': int(data.get('dorm', 0)),
            'year': int(data.get('year', 0)),
            'degree': G.degree(n) 
        }
        attributes_to_update[n] = attr
        
    nx.set_node_attributes(G, attributes_to_update)
    
    return G
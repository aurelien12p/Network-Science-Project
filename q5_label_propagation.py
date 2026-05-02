import torch
import torch.nn.functional as F
from torch_geometric.nn import GCNConv
from torch_geometric.data import Data
from sklearn.metrics import accuracy_score
import numpy as np
import networkx as nx
from utils import load_fb100_graph

class GCN(torch.nn.Module):
    def __init__(self, num_node_features, num_classes):
        super(GCN, self).__init__()
        self.conv1 = GCNConv(num_node_features, 16)
        self.conv2 = GCNConv(16, num_classes)

    def forward(self, data):
        x, edge_index = data.x, data.edge_index
        x = self.conv1(x, edge_index)
        x = F.relu(x)
        x = F.dropout(x, p=0.5, training=self.training)
        x = self.conv2(x, edge_index)
        return F.log_softmax(x, dim=1)

def prepare_data(G, target_attr):
    mapping = {n: i for i, n in enumerate(G.nodes())}
    G = nx.relabel_nodes(G, mapping)
    
    edges = list(G.edges())
    edge_index = torch.tensor([[u, v] for u, v in edges] + [[v, u] for u, v in edges], dtype=torch.long).t().contiguous()
    
    x = torch.eye(G.number_of_nodes(), dtype=torch.float)
    
    labels = []
    for i in range(G.number_of_nodes()):
        val = G.nodes[i].get(target_attr, 0)
        labels.append(val)

    unique_labels = sorted(list(set(labels)))
    label_map = {val: idx for idx, val in enumerate(unique_labels)}
    y = torch.tensor([label_map[l] for l in labels], dtype=torch.long)
    
    return Data(x=x, edge_index=edge_index, y=y), len(unique_labels)

def train_and_evaluate(G, target_attr, missing_ratio):
    data, num_classes = prepare_data(G, target_attr)
    
    num_nodes = data.num_nodes
    indices = np.random.permutation(num_nodes)
    test_size = int(num_nodes * missing_ratio)
    test_idx = indices[:test_size]
    train_idx = indices[test_size:]
    
    train_mask = torch.zeros(num_nodes, dtype=torch.bool)
    train_mask[train_idx] = True
    test_mask = torch.zeros(num_nodes, dtype=torch.bool)
    test_mask[test_idx] = True
    
    model = GCN(num_node_features=data.num_node_features, num_classes=num_classes)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-4)
    
    model.train()
    for epoch in range(100): # 100 epochs
        optimizer.zero_grad()
        out = model(data)
        loss = F.nll_loss(out[train_mask], data.y[train_mask])
        loss.backward()
        optimizer.step()
        
    model.eval()
    pred = model(data).argmax(dim=1)
    correct = (pred[test_mask] == data.y[test_mask]).sum()
    acc = int(correct) / int(test_mask.sum())
    
    return acc

if __name__ == "__main__":
    try:
        G = load_fb100_graph("data/Caltech36.gml")
        for attr in ['dorm', 'major', 'gender']:
            for ratio in [0.1, 0.2, 0.3]:
                acc = train_and_evaluate(G, attr, ratio)
                print(f"Attribut: {attr:>6} | Manquant: {ratio*100}% | Accuracy: {acc:.3f}")
    except FileNotFoundError:
        print("Fichier non trouvé.")
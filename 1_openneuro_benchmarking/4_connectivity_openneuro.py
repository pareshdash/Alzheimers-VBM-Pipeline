"""
Step 4: Structural Covariance Connectivity (The Twist)
======================================================
Reads the real brain volumes extracted in Step 3 and computes the 
Structural Covariance Matrix across subjects.
"""

import os
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import networkx as nx

def build_covariance_network():
    print("--- Structural Covariance Mapping (Real Data) ---")
    # Load the features extracted from ds006148
    features_path = "ds006148_brain_features.csv"
    if not os.path.exists(features_path):
        # Fallback to original path if new one doesn't exist
        dataset_dir = os.path.join(os.getcwd(), "data", "ds007561")
        features_path = os.path.join(dataset_dir, "extracted_features.csv")
    
    if not os.path.exists(features_path):
        print(f"Error: {features_path} not found. Please run Step 3 or vbm_ds006148.py first.")
        return
        
    df = pd.read_csv(features_path)
    
    if len(df) < 3:
        print("Warning: Structural covariance is a population-level metric. Running it on fewer than 3 subjects will produce mathematically trivial results (e.g. perfect correlations).")
        
    # We drop the participant_id and Age to only look at brain structures
    brain_df = df[['Hippocampus_GMD', 'Prefrontal_Cortex_GMD']]
    
    # Calculate the Structural Covariance Matrix (Correlation Matrix) and P-values
    from scipy.stats import pearsonr
    
    # We only have two regions, so we can calculate it directly
    corr, p_value = pearsonr(brain_df['Hippocampus_GMD'], brain_df['Prefrontal_Cortex_GMD'])
    
    cov_matrix = brain_df.corr()
    print("Structural Covariance Matrix:")
    print(cov_matrix)
    print(f"\nPearson Correlation: {corr:.4f}")
    print(f"P-value: {p_value:.4e}")
    
    # Visualization: Heatmap
    plt.figure(figsize=(7, 5))
    # Create a custom annotation matrix
    annot_matrix = cov_matrix.copy().astype(str)
    annot_matrix.iloc[0, 1] = f"{corr:.2f}\np={p_value:.2e}"
    annot_matrix.iloc[1, 0] = f"{corr:.2f}\np={p_value:.2e}"
    
    sns.heatmap(cov_matrix, annot=annot_matrix, fmt="", cmap="coolwarm", vmin=-1, vmax=1)
    plt.title(f"Structural Covariance Matrix\n(r={corr:.2f}, p={p_value:.2e})")
    plt.tight_layout()
    plt.savefig("connectivity_heatmap.png")
    print("\nSaved 'connectivity_heatmap.png'")
    
    # Visualization: Network Graph
    plt.figure(figsize=(6, 6))
    G = nx.Graph()
    
    nodes = cov_matrix.columns
    G.add_nodes_from(nodes)
    
    # Add edges if there's any correlation (for a 2-node graph, we just add the one edge)
    if len(nodes) >= 2:
        corr = cov_matrix.iloc[0, 1]
        # In a real study with 100+ nodes, you'd threshold this. Here we just plot it.
        if pd.notna(corr):
            G.add_edge(nodes[0], nodes[1], weight=abs(corr))
                
    pos = nx.spring_layout(G, seed=42)
    
    nx.draw_networkx_nodes(G, pos, node_size=2000, node_color='skyblue')
    
    edges = G.edges()
    if edges:
        weights = [G[u][v]['weight'] * 5 for u,v in edges]
        nx.draw_networkx_edges(G, pos, edgelist=edges, width=weights, edge_color='gray')
        
    nx.draw_networkx_labels(G, pos, font_size=10, font_weight="bold")
    
    plt.title("Neural Connectivity Map (Structural Covariance)")
    plt.axis('off')
    plt.tight_layout()
    plt.savefig("connectivity_network.png")
    print("Saved 'connectivity_network.png'")

if __name__ == "__main__":
    build_covariance_network()

import networkx as nx
import pandas as pd
from collections import defaultdict
import matplotlib.pyplot as plt
import os

# Absolute path of the current file
file_path = os.path.abspath(__file__)
# Directory of the current file
dir_path = os.path.dirname(file_path)


def build_graph():
    """
    Build a graph of relationships between knowledge concepts
    """
    # file_path = os.path.join(dir_path, "../KC_Relationships_mapped.csv")
    file_path = os.path.join(dir_path, "../KC_Relationships_mapped_kss.csv")
    # file_path = os.path.join(dir_path, "../KC_Relationships_mapped_kss_v2.csv")
    # file_path = os.path.join(dir_path, "../knowledge_structure_edges.csv")
    df = pd.read_csv(file_path)
    concept_graph = nx.DiGraph()
    # 1. Add all nodes first (including those without edges)
    # Find the range of all node IDs
    max_id = max(df['from_knowledgecomponent_id'].max(), df['to_knowledgecomponent_id'].max())
    all_nodes = range(1, max_id + 1)  # From 1 to max ID
    concept_graph.add_nodes_from(all_nodes)

    # Then add all directed edges
    for _, row in df.iterrows():
        concept_graph.add_edge(row['from_knowledgecomponent_id'], row['to_knowledgecomponent_id'])

    print(f"✅ Total nodes: {concept_graph.number_of_nodes()}, Directed edges: {concept_graph.number_of_edges()}")
    return concept_graph


def hierarchy_pos(G, root=None, width=1., vert_gap=0.2, vert_loc=0, xcenter=0.5):
    # Suitable for DAG, constructing a hierarchical layout
    from networkx.drawing.nx_agraph import graphviz_layout
    return graphviz_layout(G, prog='dot')  # Requires graphviz installation


def is_subchain(shorter, longer):
    n, m = len(shorter), len(longer)
    if n > m:
        return False
    for i in range(m - n + 1):
        if longer[i:i + n] == shorter:
            return True
    return False


def filter_subchains(paths):
    filtered = []
    for path in paths:
        if not any(is_subchain(path, other) for other in paths if other != path):
            filtered.append(path)
    return filtered


def all_simple_paths_inclusive(G, source, target):
    if source == target:
        return [[source]]  # Treat itself as a "single-node path"
    else:
        return list(nx.all_simple_paths(G, source, target))


def build_learning_chains_best_cover(concept_graph, target_concepts):
    roots = [n for n in concept_graph.nodes if concept_graph.in_degree(n) == 0]
    all_paths = []

    # Step 1: Get all paths to targets
    for tgt in target_concepts:
        for root in roots:
            try:
                paths = all_simple_paths_inclusive(concept_graph, root, tgt)
                all_paths.extend(paths)
            except nx.NetworkXNoPath:
                continue

    # Step 2: Tag each path: which target points are on the path
    path_infos = []
    for path in all_paths:
        targets_in_path = [node for node in path if node in target_concepts]
        if targets_in_path:
            path_infos.append({
                "path": path,
                "targets": set(targets_in_path),
                "length": len(path)
            })

    # Step 3: Greedy path selection, prioritizing paths covering more target points and shorter length
    selected = []
    covered = set()
    while covered < set(target_concepts):
        # Exclude completely useless paths
        candidates = [p for p in path_infos if len(p["targets"] - covered) > 0]
        if not candidates:
            break

        # Sorting rule: Prioritize more targets, then shorter path length
        candidates.sort(key=lambda x: (-len(x["targets"] - covered), x["length"]))
        best = candidates[0]
        selected.append(best["path"])
        covered |= best["targets"]

    # Step 4: Filter sub-chains
    return filter_subchains(selected)



def get_all_successors(kc_set, graph):
    successors = set()
    # Step 1: Find all allowed intermediate nodes
    allowed = set(kc_set)
    know_list = list(kc_set)
    for i in range(len(know_list)):
        for j in range(len(know_list)):
            if i == j:
                continue
            src, dst = know_list[i], know_list[j]
            if nx.has_path(graph, src, dst):
                path = nx.shortest_path(graph, src, dst)
                allowed.update(path)  # Add points on the path
    for kc in kc_set:
        successors |= nx.descendants(graph, kc)  # All successor nodes
    result = successors - allowed - set(kc_set)
    return result  # Remove original set itself


def filter_last_nodes_fast(G, target_nodes):
    target_nodes = set(target_nodes)
    result = set()
    for node in target_nodes:
        found = False
        stack = [node]
        visited = {node}
        while stack and not found:
            u = stack.pop()
            for v in G.successors(u):
                if v in visited:
                    continue
                if v in target_nodes and v != node:
                    found = True
                    break
                visited.add(v)
                stack.append(v)
        if not found:
            result.add(node)
    return result


def get_root_nodes(G):
    """Return all root nodes with in-degree 0"""
    return [n for n, deg in G.in_degree() if deg == 0]


def get_all_paths_to_targets(G, target_nodes):
    """
    Given a directed graph and a set of terminal nodes, output all paths from roots to these terminal nodes
    """
    roots = get_root_nodes(G)
    # --- Unify types ---
    G = nx.relabel_nodes(G, lambda x: int(x))
    roots = [int(r) for r in roots]
    target_nodes = [int(n) for n in target_nodes]

    all_paths = []
    last_nodes = filter_last_nodes_fast(G, target_nodes)

    for target in last_nodes:
        for root in roots:
            if root == target:
                all_paths.append([root])
            else:
                # networkx built-in function: find all simple paths root -> target
                paths = nx.all_simple_paths(G, source=root, target=target)
                for path in paths:
                    all_paths.append(path)
    return all_paths


def cognitive_navigation(C, G, T, k=2):
    """
    Cognitive Navigation Algorithm
    Input:
    - C: central focus node
    - G: prerequisite graph (networkx graph object)
    - T: target node
    - k: number of hops

    Output:
    - D: List of nodes that can reach target T and are within k hops from central node C
    """
    # Initialize candidates and queue
    D = set()  # Set for unique candidates
    Q = [C]  # Queue with initial central node C

    # Step 2: Add the central focus C to D
    D.add(C)

    # Step 3: Add successors within k-1 hop of C to D
    for neighbor in G.neighbors(C):
        if k - 1 > 0:
            D.add(neighbor)

    # Step 4: Add predecessors within k-1 hop of C to Q
    for predecessor in G.predecessors(C):
        if k - 1 > 0:
            Q.append(predecessor)

    # Step 5: Traverse the graph to expand neighbors
    while Q:
        q = Q.pop(0)  # Pop from the front of the queue

        # Step 7: Add q to D
        D.add(q)

        # Step 8: Add neighbors of q to D
        for neighbor in G.neighbors(q):
            if neighbor not in D:
                D.add(neighbor)
                Q.append(neighbor)

    # Step 10: Check if nodes in D can reach T
    nodes_to_remove = set()
    for d in D:
        if not nx.has_path(G, d, T):  # If no path exists to target T
            nodes_to_remove.add(d)

    # Step 11: Remove nodes from D that cannot reach T
    D -= nodes_to_remove

    # Step 15: Return the resulting set of nodes
    return list(D)

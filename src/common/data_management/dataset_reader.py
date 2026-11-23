import os
import time
import numpy as np
import networkx as nx
import csv
import torch

from src.common.config.paths import get_mode_dir, BUCKET_SIZE

class DotDict(dict):
    """Wrapper around in-built dict class to access members through the dot operation.
    d = DotDict(name="Alice", age=25)
    print(d.name)  # "Alice" と表示される
    print(d.age)   # 25 と表示される

    # 通常の辞書としても機能
    print(d['name'])  # "Alice"
    print(d['age'])   # 25
    """

    def __init__(self, **kwds):
        self.update(kwds)
        self.__dict__ = self


class DatasetReader(object):
    """Iterator that reads UELB dataset files and yields mini-batches.
    """

    def __init__(self, num_data, batch_size, mode, config, shuffle=True):
        """
        Args:
            num_data: Number of data samples
            batch_size: Batch size
            mode: 'train' / 'val' / 'test'
            config: 設定オブジェクト (dataset_name / data_root 参照に使用)
            shuffle: エポック毎にサンプル順をシャッフルするか
        """
        self.num_data = num_data
        self.batch_size = batch_size
        self.mode = mode
        self.shuffle = shuffle
        self.max_iter = (self.num_data // self.batch_size)
        self.data_dir = get_mode_dir(mode, config)
        self._load_factors = self._load_exact_solutions()

    def _load_exact_solutions(self):
        """exact_solution.csv を全行読み込んでリストで返す。ファイルが存在しない場合は None を返す。"""
        exact_solution_file = self.data_dir / 'exact_solution.csv'
        if not exact_solution_file.exists():
            return None
        load_factors = []
        with open(str(exact_solution_file), 'r') as f:
            reader = csv.reader(f)
            for row in reader:
                load_factors.append(float(row[0]))
        return load_factors

    def __iter__(self):
        indices = np.arange(self.num_data)
        if self.shuffle:
            np.random.shuffle(indices)
        for batch in range(self.max_iter):
            start = batch * self.batch_size
            end = (batch + 1) * self.batch_size
            batch_indices = indices[start:end]
            yield self.process_batch(batch_indices)

    def process_batch(self, batch_indices):
        """Helper function to convert raw lines into a mini-batch as a DotDict.

        Args:
            batch_indices: サンプルインデックスの配列
        """
        batch_edges = []            # Adjacency matrix
        batch_edges_capacity = []   # Capacity of edges
        batch_edges_target = []     # Binary classification targets (0/1)
        batch_nodes = []            # Node feature (Source or target of comodities?)
        batch_nodes_target = []     # Multi-class classification targets (`num_nodes` classes)
        batch_commodities = []
        batch_load_factor = []
        batch_flow_valid = []      # node_flow を教師ラベルとして使えるか (#110)

        for i in batch_indices:
            bucket = i - (i % BUCKET_SIZE)
            # define file path
            graph_file = str(self.data_dir / 'graph_file' / str(bucket) / f'graph_{i}.gml')
            commodity_file = str(self.data_dir / 'commodity_file' / str(bucket) / f'commodity_data_{i}.csv')
            node_flow_file = str(self.data_dir / 'node_flow_file' / str(bucket) / f'node_flow_{i}.csv')
            edge_file = str(self.data_dir / 'edge_file' / str(bucket) / f'edge_numbering_{i}.csv')
            edge_flow_file = str(self.data_dir / 'edge_flow_file' / str(bucket) / f'edge_flow_{i}.csv')
            
            """ Make a graph """
            G = nx.read_gml(graph_file,destringizer=int)
            num_nodes = len(G.nodes)
            
            """ Make commodities """
            commodity_list = []
            with open(commodity_file, 'r') as commodity_data:
                reader = csv.reader(commodity_data)
                for row in reader:
                    source = int(row[0])
                    target = int(row[1])
                    demand = int(row[2])
                    commodity_list.append([source, target, demand])
            num_commodities = len(commodity_list)

            """ Get adjacency matrix """
            adj_matrix = nx.adjacency_matrix(G)
            adj_matrix_np = adj_matrix.toarray()
            
            """ Get capacity matrix """
            capacity_matrix = np.zeros((num_nodes, num_nodes))
            for edge in G.edges(data=True):
                source = edge[0]
                target = edge[1]
                capacity = edge[2].get('capacity', 0)  # エッジにcapacityがない場合は0を使う
                capacity_matrix[source, target] = capacity
            
            """ Make node features """
            nodes = np.zeros((num_nodes, num_commodities), dtype=int)
            # commodity_listを参照してsourceとtargetに基づきnodesを更新
            for commodity_index, (source, target, demand) in enumerate(commodity_list):
                nodes[source, commodity_index] = 1  # sourceの場合は1
                nodes[target, commodity_index] = 2  # targetの場合は1
            
            """ Read node target

            #110: ILP 解から s→t 経路を復元できなかったインスタンスは
            node_flow_{i}.csv が空で書き出される。その場合は nodes_target /
            edges_target をゼロ埋めし、flow_valid=False を立てる
            （教師ラベルとして使うのは GCN の教師あり学習だけなので、
             そこで損失・クラス重みの計算から除外する）。

            #123: ``generate_data.py --skip-exact`` で作った train / val は ILP を
            解かないので node_flow_{i}.csv 自体が存在しない。ファイルが無い場合も
            空ファイルと同じ扱い（flow_valid=False）にして、node_flow を使わない
            手法（GNN-ILS / RL）がそのまま読めるようにする。
            """
            nodes_target = []
            if os.path.exists(node_flow_file):
                with open(node_flow_file, newline='') as csvfile:
                    csvreader = csv.reader(csvfile, delimiter=',')
                    for row in csvreader:
                        if not row:
                            continue
                        nodes_target.append([int(element) for element in row])

            flow_valid = len(nodes_target) >= num_commodities
            if not flow_valid:
                nodes_target = np.zeros((num_commodities, num_nodes), dtype=int).tolist()

            """ Read edge target """
            edges_target = np.zeros((num_nodes, num_nodes, num_commodities), dtype=int)

            if flow_valid:
                for flow_idx in range(num_commodities):
                    # node_orderをテンソルに変換
                    node_order = torch.tensor(nodes_target[flow_idx], dtype=torch.int)
                    valid_nodes = (node_order > 0).nonzero(as_tuple=True)[0]
                    sorted_nodes = valid_nodes[node_order[valid_nodes].argsort()]
                    for i in range(len(sorted_nodes) - 1):
                        src = sorted_nodes[i].item()  # 出発ノード
                        tgt = sorted_nodes[i + 1].item()  # 到着ノード
                        edges_target[src, tgt, flow_idx] = 1  # エッジを通過しているとマーク


            # Concatenate the data
            batch_edges.append(adj_matrix_np)
            batch_edges_capacity.append(capacity_matrix)
            batch_edges_target.append(edges_target)
            batch_nodes.append(nodes)
            batch_nodes_target.append(nodes_target)
            batch_commodities.append(commodity_list)
            batch_flow_valid.append(flow_valid)
        
        # From list to tensors as a DotDict
        if self._load_factors is not None:
            batch_load_factor = [self._load_factors[i] for i in batch_indices]
        else:
            batch_load_factor = [float('nan')] * len(batch_indices)

        batch = DotDict()
        batch.edges = np.stack(batch_edges, axis=0)                 # 隣接行列 (batch_size, num_nodes, num_nodes)
        batch.edges_capacity = np.stack(batch_edges_capacity, axis=0) # 容量の行列 (batch_size, num_nodes, num_nodes)　
        batch.edges_target = np.stack(batch_edges_target, axis=0)   # 各品種が何番目にエッジを通るか(batch_size, num_nodes, num_nodes, num_commodities)
        batch.nodes = np.stack(batch_nodes, axis=0)                 # ノード情報(各品種のs,t, demandが含まれている) (batch_size, num_nodes, num_commodities)
        batch.nodes_target = np.stack(batch_nodes_target, axis=0)   # 各品種が何番目にノードを通るか(batch_size, num_commodities, num_nodes)
        batch.commodities = np.stack(batch_commodities, axis=0)    # 各品種のdemand (batch_size, num_commodities, 3)
        batch.load_factor = np.stack(batch_load_factor, axis=0)    # 最大負荷率 (batch_size)
        batch.flow_valid = np.array(batch_flow_valid, dtype=bool)  # node_flow が教師ラベルとして使えるか (batch_size)
        # 厳密解の最大負荷率と計算時間を保存
        return batch

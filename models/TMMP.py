import numpy as np
import torch
import torch.nn as nn
import os
import torch.nn.functional as F

from models.modules import TimeEncoder
from utils.utils import NeighborSampler
from models.DyGFormer import TransformerEncoder, NeighborCooccurrenceEncoder
from collections import defaultdict


class TMMP(nn.Module):
    def __init__(self, node_raw_features: np.ndarray, edge_raw_features: np.ndarray, neighbor_sampler: NeighborSampler,
                 time_feat_dim: int, channel_embedding_dim: int, transformer_layers: int = 2, tmmp_layers: int = 1, num_heads: int = 2, hidden_num = 5, dropout: float = 0.1, max_input_sequence_length: int = 32, save_permit=True, device: str = 'cpu'):
        """
        TMMP model.
        :param node_raw_features: ndarray, shape (num_nodes + 1, node_feat_dim)
        :param edge_raw_features: ndarray, shape (num_edges + 1, edge_feat_dim)
        :param neighbor_sampler: neighbor sampler
        :param time_feat_dim: int, dimension of time features (encodings)
        :param channel_embedding_dim: int, dimension of each channel embedding
        :param transformer_layers: int, number of transformer layers
        :param tmmp_layers: int, number of tmmp layers
        :param num_heads: int, number of attention heads
        :param hidden_num: int, number of implicit hyperedges
        :param dropout: float, dropout rate
        :param max_input_sequence_length: int, maximal length of the input sequence for each node
        :param save_permit: bool, whether to save the countings or not
        :param device: str, device
        """
        super(TMMP, self).__init__()

        self.node_raw_features = torch.from_numpy(node_raw_features.astype(np.float32)).to(device)
        self.edge_raw_features = torch.from_numpy(edge_raw_features.astype(np.float32)).to(device)

        self.neighbor_sampler = neighbor_sampler
        self.node_feat_dim = self.node_raw_features.shape[1]
        self.edge_feat_dim = self.edge_raw_features.shape[1]
        self.time_feat_dim = time_feat_dim
        self.channel_embedding_dim = channel_embedding_dim
        self.transformer_layers = transformer_layers
        self.tmmp_layers = tmmp_layers
        self.num_heads = num_heads
        self.dropout = dropout
        self.max_input_sequence_length = max_input_sequence_length
        self.device = device

        self.time_encoder = TimeEncoder(time_dim=time_feat_dim)

        self.neighbor_co_occurrence_feat_dim = self.channel_embedding_dim
        self.neighbor_co_occurrence_encoder = NeighborCooccurrenceEncoder(neighbor_co_occurrence_feat_dim=self.neighbor_co_occurrence_feat_dim, device=self.device)
        self.motif_counter = MotifCounters(neighbor_sampler=neighbor_sampler, save_permit=save_permit, device=self.device)

        self.projection_layer = nn.ModuleDict({
            'node': nn.Linear(in_features=self.node_feat_dim, out_features=self.channel_embedding_dim, bias=True),
            'edge': nn.Linear(in_features=self.edge_feat_dim, out_features=self.channel_embedding_dim, bias=True),
            'time': nn.Linear(in_features=self.time_feat_dim, out_features=self.channel_embedding_dim, bias=True),
            'neighbor_co_occurrence': nn.Linear(in_features=self.neighbor_co_occurrence_feat_dim, out_features=self.channel_embedding_dim, bias=True)
        })

        self.num_channels = 4

        self.transformers = nn.ModuleList([
            TransformerEncoder(attention_dim=self.num_channels * self.channel_embedding_dim, num_heads=self.num_heads, dropout=self.dropout)
            for _ in range(self.transformer_layers)
        ])

        self.motif_num = 5
        self.hidden_num = hidden_num
        self.tmmp_mps = nn.ModuleList([
            TMMP_Message_Passing(motif_num=self.motif_num, motif_len=3, hidden_num=self.hidden_num, embedding_dim=self.num_channels * self.channel_embedding_dim, num_heads=self.num_heads, dropout=self.dropout)
            for _ in range(self.tmmp_layers)
        ])

        self.output_layer = nn.Linear(in_features=self.num_channels * self.channel_embedding_dim, out_features=self.node_feat_dim, bias=True)

    def compute_src_dst_node_temporal_embeddings(self, src_node_ids: np.ndarray, dst_node_ids: np.ndarray, node_interact_times: np.ndarray):
        """
        compute source and destination node temporal embeddings
        :param src_node_ids: ndarray, shape (batch_size, )
        :param dst_node_ids: ndarray, shape (batch_size, )
        :param node_interact_times: ndarray, shape (batch_size, )
        :return:
        """
        # get the first-hop neighbors of source and destination nodes
        # three lists to store source nodes' first-hop neighbor ids, edge ids and interaction timestamp information, with batch_size as the list length
        src_nodes_neighbor_ids_list, src_nodes_edge_ids_list, src_nodes_neighbor_times_list = \
            self.neighbor_sampler.get_all_first_hop_neighbors(node_ids=src_node_ids, node_interact_times=node_interact_times)

        # three lists to store destination nodes' first-hop neighbor ids, edge ids and interaction timestamp information, with batch_size as the list length
        dst_nodes_neighbor_ids_list, dst_nodes_edge_ids_list, dst_nodes_neighbor_times_list = \
            self.neighbor_sampler.get_all_first_hop_neighbors(node_ids=dst_node_ids, node_interact_times=node_interact_times)

        # pad the sequences of first-hop neighbors for source and destination nodes
        # src_padded_nodes_neighbor_ids, ndarray, shape (batch_size, src_max_seq_length)
        # src_padded_nodes_edge_ids, ndarray, shape (batch_size, src_max_seq_length)
        # src_padded_nodes_neighbor_times, ndarray, shape (batch_size, src_max_seq_length)
        src_padded_nodes_neighbor_ids, src_padded_nodes_edge_ids, src_padded_nodes_neighbor_times = \
            self.pad_sequences(node_ids=src_node_ids, node_interact_times=node_interact_times, nodes_neighbor_ids_list=src_nodes_neighbor_ids_list,
                               nodes_edge_ids_list=src_nodes_edge_ids_list, nodes_neighbor_times_list=src_nodes_neighbor_times_list,
                               max_input_sequence_length=self.max_input_sequence_length)

        # dst_padded_nodes_neighbor_ids, ndarray, shape (batch_size, dst_max_seq_length)
        # dst_padded_nodes_edge_ids, ndarray, shape (batch_size, dst_max_seq_length)
        # dst_padded_nodes_neighbor_times, ndarray, shape (batch_size, dst_max_seq_length)
        dst_padded_nodes_neighbor_ids, dst_padded_nodes_edge_ids, dst_padded_nodes_neighbor_times = \
            self.pad_sequences(node_ids=dst_node_ids, node_interact_times=node_interact_times, nodes_neighbor_ids_list=dst_nodes_neighbor_ids_list,
                               nodes_edge_ids_list=dst_nodes_edge_ids_list, nodes_neighbor_times_list=dst_nodes_neighbor_times_list,
                               max_input_sequence_length=self.max_input_sequence_length)

        # src_padded_nodes_neighbor_co_occurrence_features, Tensor, shape (batch_size, src_max_seq_length, neighbor_co_occurrence_feat_dim)
        # dst_padded_nodes_neighbor_co_occurrence_features, Tensor, shape (batch_size, dst_max_seq_length, neighbor_co_occurrence_feat_dim)
        src_padded_nodes_neighbor_co_occurrence_features, dst_padded_nodes_neighbor_co_occurrence_features = \
            self.neighbor_co_occurrence_encoder(src_padded_nodes_neighbor_ids=src_padded_nodes_neighbor_ids,
                                                dst_padded_nodes_neighbor_ids=dst_padded_nodes_neighbor_ids)
        
        # get the assign matrices for source and destination nodes
        src_assign_matrices, dst_assign_matrices = \
            self.motif_counter.count_node_motif_frequency(src_padded_nodes_neighbor_ids=src_padded_nodes_neighbor_ids,
                                                dst_padded_nodes_neighbor_ids=dst_padded_nodes_neighbor_ids, 
                                                src_padded_nodes_neighbor_times=src_padded_nodes_neighbor_times, 
                                                dst_padded_nodes_neighbor_times=dst_padded_nodes_neighbor_times)

        # get the features of the sequence of source and destination nodes
        # src_padded_nodes_neighbor_node_raw_features, Tensor, shape (batch_size, src_max_seq_length, node_feat_dim)
        # src_padded_nodes_edge_raw_features, Tensor, shape (batch_size, src_max_seq_length, edge_feat_dim)
        # src_padded_nodes_neighbor_time_features, Tensor, shape (batch_size, src_max_seq_length, time_feat_dim)
        src_padded_nodes_neighbor_node_raw_features, src_padded_nodes_edge_raw_features, src_padded_nodes_neighbor_time_features = \
            self.get_features(node_interact_times=node_interact_times, padded_nodes_neighbor_ids=src_padded_nodes_neighbor_ids,
                              padded_nodes_edge_ids=src_padded_nodes_edge_ids, padded_nodes_neighbor_times=src_padded_nodes_neighbor_times, time_encoder=self.time_encoder)

        # dst_padded_nodes_neighbor_node_raw_features, Tensor, shape (batch_size, dst_max_seq_length, node_feat_dim)
        # dst_padded_nodes_edge_raw_features, Tensor, shape (batch_size, dst_max_seq_length, edge_feat_dim)
        # dst_padded_nodes_neighbor_time_features, Tensor, shape (batch_size, dst_max_seq_length, time_feat_dim)
        dst_padded_nodes_neighbor_node_raw_features, dst_padded_nodes_edge_raw_features, dst_padded_nodes_neighbor_time_features = \
            self.get_features(node_interact_times=node_interact_times, padded_nodes_neighbor_ids=dst_padded_nodes_neighbor_ids,
                              padded_nodes_edge_ids=dst_padded_nodes_edge_ids, padded_nodes_neighbor_times=dst_padded_nodes_neighbor_times, time_encoder=self.time_encoder)

        # align the patch encoding dimension
        # Tensor, shape (batch_size, src_num_patches, channel_embedding_dim)
        src_nodes_neighbor_node_raw_features = self.projection_layer['node'](src_padded_nodes_neighbor_node_raw_features)
        src_nodes_edge_raw_features = self.projection_layer['edge'](src_padded_nodes_edge_raw_features)
        src_nodes_neighbor_time_features = self.projection_layer['time'](src_padded_nodes_neighbor_time_features)
        src_nodes_neighbor_co_occurrence_features = self.projection_layer['neighbor_co_occurrence'](src_padded_nodes_neighbor_co_occurrence_features)
        # src_patches_nodes_neighbor_motif_features = self.projection_layer['motif_encoding'](src_patches_nodes_neighbor_motif_features)

        # Tensor, shape (batch_size, dst_num_patches, channel_embedding_dim)
        dst_nodes_neighbor_node_raw_features = self.projection_layer['node'](dst_padded_nodes_neighbor_node_raw_features)
        dst_nodes_edge_raw_features = self.projection_layer['edge'](dst_padded_nodes_edge_raw_features)
        dst_nodes_neighbor_time_features = self.projection_layer['time'](dst_padded_nodes_neighbor_time_features)
        dst_nodes_neighbor_co_occurrence_features = self.projection_layer['neighbor_co_occurrence'](dst_padded_nodes_neighbor_co_occurrence_features)
        # dst_patches_nodes_neighbor_motif_features = self.projection_layer['motif_encoding'](dst_patches_nodes_neighbor_motif_features)

        batch_size = len(src_nodes_neighbor_node_raw_features)
        src_num_patches = src_nodes_neighbor_node_raw_features.shape[1]
        dst_num_patches = dst_nodes_neighbor_node_raw_features.shape[1]

        src_patches_data = [src_nodes_neighbor_node_raw_features, src_nodes_edge_raw_features,
                        src_nodes_neighbor_time_features, src_nodes_neighbor_co_occurrence_features]
        
        src_patches_data = torch.cat(src_patches_data, dim=2)
        
        dst_patches_data = [dst_nodes_neighbor_node_raw_features, dst_nodes_edge_raw_features,
                        dst_nodes_neighbor_time_features, dst_nodes_neighbor_co_occurrence_features]
        
        dst_patches_data = torch.cat(dst_patches_data, dim=2)

        # perform tmmp
        for tmmp_mp in self.tmmp_mps:
            src_patches_data, dst_patches_data = tmmp_mp(src_patches_data, dst_patches_data, src_assign_matrices, dst_assign_matrices)
        
        patches_data = torch.cat([src_patches_data, dst_patches_data], dim=1)

        # Tensor, shape (batch_size, src_num_patches + dst_num_patches, num_channels * channel_embedding_dim)
        for transformer in self.transformers:
            patches_data = transformer(patches_data)

        # src_patches_data, Tensor, shape (batch_size, src_num_patches, num_channels * channel_embedding_dim)
        src_patches_data = patches_data[:, : src_num_patches, :]
        # dst_patches_data, Tensor, shape (batch_size, dst_num_patches, num_channels * channel_embedding_dim)
        dst_patches_data = patches_data[:, src_num_patches: src_num_patches + dst_num_patches, :]
        # src_patches_data, Tensor, shape (batch_size, num_channels * channel_embedding_dim)
        src_patches_data = torch.mean(src_patches_data, dim=1)
        # dst_patches_data, Tensor, shape (batch_size, num_channels * channel_embedding_dim)
        dst_patches_data = torch.mean(dst_patches_data, dim=1)

        # Tensor, shape (batch_size, node_feat_dim)
        src_node_embeddings = self.output_layer(src_patches_data)
        # Tensor, shape (batch_size, node_feat_dim)
        dst_node_embeddings = self.output_layer(dst_patches_data)

        return src_node_embeddings, dst_node_embeddings

    def pad_sequences(self, node_ids: np.ndarray, node_interact_times: np.ndarray, nodes_neighbor_ids_list: list, nodes_edge_ids_list: list,
                      nodes_neighbor_times_list: list, max_input_sequence_length: int = 256):
        """
        pad the sequences for nodes in node_ids
        :param node_ids: ndarray, shape (batch_size, )
        :param node_interact_times: ndarray, shape (batch_size, )
        :param nodes_neighbor_ids_list: list of ndarrays, each ndarray contains neighbor ids for nodes in node_ids
        :param nodes_edge_ids_list: list of ndarrays, each ndarray contains edge ids for nodes in node_ids
        :param nodes_neighbor_times_list: list of ndarrays, each ndarray contains neighbor interaction timestamp for nodes in node_ids
        :param max_input_sequence_length: int, maximal number of neighbors for each node
        :return:
        """
        assert max_input_sequence_length - 1 > 0, 'Maximal number of neighbors for each node should be greater than 1!'
        max_seq_length = 0
        # first cut the sequence of nodes whose number of neighbors is more than max_input_sequence_length - 1 (we need to include the target node in the sequence)
        for idx in range(len(nodes_neighbor_ids_list)):
            assert len(nodes_neighbor_ids_list[idx]) == len(nodes_edge_ids_list[idx]) == len(nodes_neighbor_times_list[idx])
            if len(nodes_neighbor_ids_list[idx]) > max_input_sequence_length - 1:
                # cut the sequence by taking the most recent max_input_sequence_length interactions
                nodes_neighbor_ids_list[idx] = nodes_neighbor_ids_list[idx][-(max_input_sequence_length - 1):]
                nodes_edge_ids_list[idx] = nodes_edge_ids_list[idx][-(max_input_sequence_length - 1):]
                nodes_neighbor_times_list[idx] = nodes_neighbor_times_list[idx][-(max_input_sequence_length - 1):]
            if len(nodes_neighbor_ids_list[idx]) > max_seq_length:
                max_seq_length = len(nodes_neighbor_ids_list[idx])

        # include the target node itself
        max_seq_length += 1

        # pad the sequences
        # three ndarrays with shape (batch_size, max_seq_length)
        padded_nodes_neighbor_ids = np.zeros((len(node_ids), max_seq_length)).astype(np.longlong)
        padded_nodes_edge_ids = np.zeros((len(node_ids), max_seq_length)).astype(np.longlong)
        padded_nodes_neighbor_times = np.zeros((len(node_ids), max_seq_length)).astype(np.float32)

        for idx in range(len(node_ids)):
            padded_nodes_neighbor_ids[idx, 0] = node_ids[idx]
            padded_nodes_edge_ids[idx, 0] = 0
            padded_nodes_neighbor_times[idx, 0] = node_interact_times[idx]

            if len(nodes_neighbor_ids_list[idx]) > 0:
                padded_nodes_neighbor_ids[idx, 1: len(nodes_neighbor_ids_list[idx]) + 1] = nodes_neighbor_ids_list[idx]
                padded_nodes_edge_ids[idx, 1: len(nodes_edge_ids_list[idx]) + 1] = nodes_edge_ids_list[idx]
                padded_nodes_neighbor_times[idx, 1: len(nodes_neighbor_times_list[idx]) + 1] = nodes_neighbor_times_list[idx]

        # three ndarrays with shape (batch_size, max_seq_length)
        return padded_nodes_neighbor_ids, padded_nodes_edge_ids, padded_nodes_neighbor_times

    def get_features(self, node_interact_times: np.ndarray, padded_nodes_neighbor_ids: np.ndarray, padded_nodes_edge_ids: np.ndarray,
                     padded_nodes_neighbor_times: np.ndarray, time_encoder: TimeEncoder):
        """
        get node, edge and time features
        :param node_interact_times: ndarray, shape (batch_size, )
        :param padded_nodes_neighbor_ids: ndarray, shape (batch_size, max_seq_length)
        :param padded_nodes_edge_ids: ndarray, shape (batch_size, max_seq_length)
        :param padded_nodes_neighbor_times: ndarray, shape (batch_size, max_seq_length)
        :param time_encoder: TimeEncoder, time encoder
        :return:
        """
        # Tensor, shape (batch_size, max_seq_length, node_feat_dim)
        padded_nodes_neighbor_node_raw_features = self.node_raw_features[torch.from_numpy(padded_nodes_neighbor_ids)]
        # Tensor, shape (batch_size, max_seq_length, edge_feat_dim)
        padded_nodes_edge_raw_features = self.edge_raw_features[torch.from_numpy(padded_nodes_edge_ids)]
        # Tensor, shape (batch_size, max_seq_length, time_feat_dim)
        padded_nodes_neighbor_time_features = time_encoder(timestamps=torch.from_numpy(node_interact_times[:, np.newaxis] - padded_nodes_neighbor_times).float().to(self.device))

        # ndarray, set the time features to all zeros for the padded timestamp
        padded_nodes_neighbor_time_features[torch.from_numpy(padded_nodes_neighbor_ids == 0)] = 0.0

        return padded_nodes_neighbor_node_raw_features, padded_nodes_edge_raw_features, padded_nodes_neighbor_time_features

    def set_neighbor_sampler(self, neighbor_sampler: NeighborSampler):
        """
        set neighbor sampler to neighbor_sampler and reset the random state (for reproducing the results for uniform and time_interval_aware sampling)
        :param neighbor_sampler: NeighborSampler, neighbor sampler
        :return:
        """
        self.neighbor_sampler = neighbor_sampler
        self.motif_counter.set_neighbor_sampler(neighbor_sampler)
        if self.neighbor_sampler.sample_neighbor_strategy in ['uniform', 'time_interval_aware']:
            assert self.neighbor_sampler.seed is not None
            self.neighbor_sampler.reset_random_state()

# for motif 1 2 3 4
class MotifCounter():
    def __init__(self, is_positive=False, mark='src', save_permit=True, device='cpu'):
        """
        motif counter for motif 1, 2, 3, and 4
        :param is_positive: bool, count the positive or negative samples
        :param mark: str, src or dst nodes
        :param save_permit: bool, whether to save the countings or not
        :param device: str, device
        """
        super(MotifCounter, self).__init__()
        
        self.is_positive = is_positive
        self.device = device
        self.mark = mark
        self.save_permit = save_permit
    
    def init(self, data_set='uci', batch_size=200, n_neighbors=32, threshold=12, seed=0, ext_num=12):
        """
        initialize the motif counter
        :param data_set: str, name of data set
        :param batch_size: int, batch size
        :param n_neighbors: int, number of neighbors (historical edges) to be sampled
        :param threshold: int, threshold of temporal motifs (unit: day)
        :param seed: int, random seed
        :param ext_num: int, number of extended temporal motifs
        """
        self.data_set = data_set
        self.batch_size = batch_size
        self.seed = seed
        # control how many batches once to save the countings
        self.size = 100
        self.n_neighbors = n_neighbors
        # 86400s for one day, the time unit to search motifs
        self.unit = 60 * 60 * 24 
        self.ext_num = ext_num
        self.patch_num = threshold
        self.threshold = threshold * self.unit
        self.ext_step = self.patch_num // self.ext_num
        assert self.ext_step * self.ext_num == self.patch_num, 'Threshold is not divisible, check parameter threshold or ext_num'
    
    def set_state(self, split='train', negative_sample_strategy='random', epoch=0):
        """
        set necessary information to count and save the occurence of motifs
        :param split: str, train, val or test set
        :param negative_sample_strategy: str, we only use random strategy
        :param epoch: int, the training epoch for negative samples
        """
        self.split = split
        self.negative_sample_strategy = negative_sample_strategy
        # the positive samples do not change with negative_sample_strategy
        if self.is_positive:
            self.negative_sample_strategy = 'random'
        # set the epoch for negative samples
        self.epoch = epoch

        # once we save the countings, the index + 1
        # mark to differentiate the saved files
        self.idx = 0
        # mark the index of batches to load, when we use saved files
        self.current_bs_to_load = 0
        # make the directories for saving
        self.make_dirs()
        # the motif occurence countings
        self.motif_enc = []
    
    def count_nodes_appearances(self, nodes_neighbor_ids: np.ndarray, nodes_neighbor_times: np.ndarray, move_next=True):
        """
        count the appearances of nodes in the edges of temporal motifs
        :param src_padded_nodes_neighbor_ids: ndarray, shape (batch_size, src_max_seq_length)
        :param dst_padded_nodes_neighbor_ids: ndarray, shape (batch_size, dst_max_seq_length)
        :param move_next: bool, to the next batch or not
        """
        # try to load the saved files
        motif_counts = self.load_enc(move_next=move_next)
        
        if motif_counts is not None:
            return motif_counts

        motif_counts = []
        # node_neighbor_ids, ndarray, shape (seq_length, )
        for node_neighbor_ids, node_neighbor_times in zip(nodes_neighbor_ids, nodes_neighbor_times):

            mapping_dict = defaultdict(list)
            for idx, node_id in enumerate(node_neighbor_ids):
                mapping_dict[node_id].append(idx)

            # list[Tensor], length=4; Tensor, shape (seq_length, 3, patch_num + 1)
            motif_count = self.count_motifs(node_neighbor_ids, node_neighbor_times, mapping_dict)
            # Tensor, shape (seq_length, 4, 3, patch_num + 1)
            motif_count = torch.stack([torch.from_numpy(x).float() for x in motif_count], dim=1)

            motif_counts.append(motif_count)

        # Tensor, shape (batch_size, seq_length)
        padding_mask = torch.from_numpy(nodes_neighbor_ids == 0)
        # Tensor, shape (batch_size, seq_length, 4, 3) / (batch_size, seq_length, 4, 3, patch_num + 1)
        motif_counts = torch.stack(motif_counts, dim=0)
        # set the appearances of the padded node (with zero index) to zeros
        motif_counts[padding_mask] = 0.0
 
        # try to save and move to next batch
        self.save_enc(motif_counts, move_next=move_next)
            
        return motif_counts

    def count_motifs(self, node_neighbor_ids, node_neighbor_times, mapping_dict):
        """
        count the appearances of each node in the edges of temporal motifs
        :param node_neighbor_ids: ndarray, shape (seq_length,)
        :param node_neighbor_times: ndarray, shape (seq_length,)
        :param mapping_dict: dict, map node id to the list of its positions in neighbors (historical edges)
        """
        # threshold: one week
        # split: 7
        # motif_counts: [0, 1), [1, 2), [2, 3), [3, 4), [4, 5), [5, 6), [6, 7), [7, inf)
        patch = self.patch_num
        unit = self.unit
        src_pos = 0
        src = node_neighbor_ids[src_pos]
        seq_len = node_neighbor_ids.shape[0]
        motif_counts_1 = [np.zeros((seq_len, 3), dtype=np.int32) for _ in range(patch + 1)]
        motif_counts_2 = [np.zeros((seq_len, 3), dtype=np.int32) for _ in range(patch + 1)]
        motif_counts_3 = [np.zeros((seq_len, 3), dtype=np.int32) for _ in range(patch + 1)]
        motif_counts_4 = [np.zeros((seq_len, 3), dtype=np.int32) for _ in range(patch + 1)]
        node_neighbor_times = node_neighbor_times.astype(np.int32)

        for key in mapping_dict.keys():
            if key == 0 or key == src:
                continue
            pos_list = mapping_dict[key]
            num_node = len(pos_list)
            if num_node < 2:
                continue
            for first_idx, first_pos in enumerate(pos_list):
                first_time = node_neighbor_times[first_pos]
                for second_idx in range(first_idx + 1, num_node):
                    second_pos = pos_list[second_idx]
                    second_time = node_neighbor_times[second_pos]
                    # 2 (x, third_time) (key, first_time) (key, second_time)
                    for third_pos in range(first_pos - 1, 0, -1):
                        third_time = node_neighbor_times[third_pos]
                        if node_neighbor_ids[third_pos] == key:
                            continue
                        if third_time + self.threshold < second_time:
                            motif_counts_2[-1][src_pos] = motif_counts_2[-1][src_pos] + 1
                            motif_counts_2[-1][first_pos, 1] = motif_counts_2[-1][first_pos, 1] + 1
                            motif_counts_2[-1][second_pos, 2] = motif_counts_2[-1][second_pos, 2] + 1
                            motif_counts_2[-1][third_pos, 0] = motif_counts_2[-1][third_pos, 0] + 1
                        else:
                            offset = (second_time - third_time) // unit
                            motif_counts_2[offset][src_pos] = motif_counts_2[offset][src_pos] + 1
                            motif_counts_2[offset][first_pos, 1] = motif_counts_2[offset][first_pos, 1] + 1
                            motif_counts_2[offset][second_pos, 2] = motif_counts_2[offset][second_pos, 2] + 1
                            motif_counts_2[offset][third_pos, 0] = motif_counts_2[offset][third_pos, 0] + 1
                    # 3 (key, first_time) (x, third_time) (key, second_time)
                    if first_time + self.threshold >= second_time:
                        offset = (second_time - first_time) // unit
                        for third_pos in range(first_pos + 1, second_pos):
                            # third_time = node_neighbor_times[third_pos]
                            if node_neighbor_ids[third_pos] == key:
                                continue
                            motif_counts_3[offset][src_pos] = motif_counts_3[offset][src_pos] + 1
                            motif_counts_3[offset][first_pos, 0] = motif_counts_3[offset][first_pos, 0] + 1
                            motif_counts_3[offset][second_pos, 2] = motif_counts_3[offset][second_pos, 2] + 1
                            motif_counts_3[offset][third_pos, 1] = motif_counts_3[offset][third_pos, 1] + 1
                    else:
                        for third_pos in range(first_pos + 1, second_pos):
                            # third_time = node_neighbor_times[third_pos]
                            if node_neighbor_ids[third_pos] == key:
                                continue
                            motif_counts_3[-1][src_pos] = motif_counts_3[-1][src_pos] + 1
                            motif_counts_3[-1][first_pos, 0] = motif_counts_3[-1][first_pos, 0] + 1
                            motif_counts_3[-1][second_pos, 2] = motif_counts_3[-1][second_pos, 2] + 1
                            motif_counts_3[-1][third_pos, 1] = motif_counts_3[-1][third_pos, 1] + 1
                    # 1 (key, first_time) (key, second_time) (key, third_time)
                    # 4 (key, first_time) (key, second_time) (x, third_time)
                    for third_pos in range(second_pos + 1, seq_len):
                        if node_neighbor_ids[third_pos] == 0:
                            break
                        third_time = node_neighbor_times[third_pos]
                        if first_time + self.threshold < third_time:
                            if node_neighbor_ids[third_pos] == key:
                                motif_counts_1[-1][src_pos] = motif_counts_1[-1][src_pos] + 1
                                motif_counts_1[-1][first_pos, 0] = motif_counts_1[-1][first_pos, 0] + 1
                                motif_counts_1[-1][second_pos, 1] = motif_counts_1[-1][second_pos, 1] + 1
                                motif_counts_1[-1][third_pos, 2] = motif_counts_1[-1][third_pos, 2] + 1
                            else:
                                motif_counts_4[-1][src_pos] = motif_counts_4[-1][src_pos] + 1
                                motif_counts_4[-1][first_pos, 0] = motif_counts_4[-1][first_pos, 0] + 1
                                motif_counts_4[-1][second_pos, 1] = motif_counts_4[-1][second_pos, 1] + 1
                                motif_counts_4[-1][third_pos, 2] = motif_counts_4[-1][third_pos, 2] + 1
                        else:
                            offset = (third_time - first_time) // unit
                            if node_neighbor_ids[third_pos] == key:
                                motif_counts_1[offset][src_pos] = motif_counts_1[offset][src_pos] + 1
                                motif_counts_1[offset][first_pos, 0] = motif_counts_1[offset][first_pos, 0] + 1
                                motif_counts_1[offset][second_pos, 1] = motif_counts_1[offset][second_pos, 1] + 1
                                motif_counts_1[offset][third_pos, 2] = motif_counts_1[offset][third_pos, 2] + 1
                            else:
                                motif_counts_4[offset][src_pos] = motif_counts_4[offset][src_pos] + 1
                                motif_counts_4[offset][first_pos, 0] = motif_counts_4[offset][first_pos, 0] + 1
                                motif_counts_4[offset][second_pos, 1] = motif_counts_4[offset][second_pos, 1] + 1
                                motif_counts_4[offset][third_pos, 2] = motif_counts_4[offset][third_pos, 2] + 1
        
        motif_counts_1 = np.stack(motif_counts_1, axis=2)
        motif_counts_2 = np.stack(motif_counts_2, axis=2)
        motif_counts_3 = np.stack(motif_counts_3, axis=2)
        motif_counts_4 = np.stack(motif_counts_4, axis=2)
        return motif_counts_1, motif_counts_2, motif_counts_3, motif_counts_4
    
    def make_dirs(self):
        """
        make directories for saving
        """
        if self.is_positive:
            self.save_path = f'./motif_cnt_split/{self.data_set}/positive_{self.mark}_patch{self.patch_num}unit{self.unit}_size{self.size}_n{self.n_neighbors}_{self.threshold}/{self.split}_{self.negative_sample_strategy}_{self.batch_size}/'
        else:
            self.save_path = f'./motif_cnt_split//{self.data_set}/negative_{self.mark}_patch{self.patch_num}unit{self.unit}_seed{self.seed}_size{self.size}_n{self.n_neighbors}_{self.threshold}/{self.split}_{self.negative_sample_strategy}_{self.batch_size}/'
        os.makedirs(self.save_path, exist_ok=True)
    
    def save(self):
        """
        save the countings
        """
        if not self.save_permit:
            return
        file = self.save_path + f'{self.idx}_{self.is_positive}'
        if not self.is_positive:
            file += f'_epoch{self.epoch}'
        if self.current_bs_to_load != 0 and not os.path.exists(file):
            torch.save(self.motif_enc, file)
    
    def save_enc(self, motif_counts, move_next=True):
        """
        process the countings to save and move to the next batch
        :param motif_counts: Tensor, shape (seq_length, 4, 3, patch_num + 1)
        :param move_next: bool, to the next batch or not
        """
        if torch.any(motif_counts > 50000).item():
            self.motif_enc.append(motif_counts.cpu().to(torch.float32))
        else:
            self.motif_enc.append(motif_counts.cpu().to(torch.float16))
        if move_next:
            self.move_next()
    
    def move_next(self):
        """
        move to next batch and save the countings when the current_bs_to_load == size
        """
        self.current_bs_to_load += 1
        if self.current_bs_to_load == self.size:
            self.save()
            self.motif_enc = []
            self.current_bs_to_load = 0
            self.idx += 1

    def load_enc(self, move_next=True):
        """
        load the saved files
        """
        if self.current_bs_to_load == 0 and len(self.motif_enc) == 0:
            file = self.save_path + f'{self.idx}_{self.is_positive}'
            if not self.is_positive:
                file += f'_epoch{self.epoch}'
            if os.path.exists(file):
                self.motif_enc = torch.load(file)             
            else:
                return None
        if len(self.motif_enc) > self.current_bs_to_load:
            ret = self.motif_enc[self.current_bs_to_load]
            if move_next:
                self.move_next()
            return ret
        return None

# for motif 5
class MotifCounter_Additional(MotifCounter):
    def __init__(self, neighbor_sampler: NeighborSampler, is_positive=False, mark='src', save_permit=True, device='cpu'):
        super().__init__(is_positive, mark, save_permit, device)
        """
        motif counter for motif 5
        :param neighbor_sampler: NeighborSampler
        :param is_positive: bool, count the positive or negative samples
        :param mark: str, src or dst nodes
        :param save_permit: bool, whether to save the countings or not
        :param device: str, device
        """
        self.neighbor_sampler = neighbor_sampler
    
    def count_nodes_appearances(self, nodes_neighbor_ids: np.ndarray, nodes_neighbor_times: np.ndarray, move_next=True):
        """
        count the appearances of nodes in the edges of temporal motifs
        :param src_padded_nodes_neighbor_ids: ndarray, shape (batch_size, src_max_seq_length)
        :param dst_padded_nodes_neighbor_ids: ndarray, shape (batch_size, dst_max_seq_length)
        :param move_next: bool, to the next batch or not
        """
        motif_counts = self.load_enc(move_next=move_next)
        
        if motif_counts is not None:
            return motif_counts
        
        # batch_size, seq_len = nodes_neighbor_ids.shape
        motif_counts = []
        # node_neighbor_ids, ndarray, shape (seq_length, )
        for node_neighbor_ids, node_neighbor_times in zip(nodes_neighbor_ids, nodes_neighbor_times):

            mapping_dict = defaultdict(list)
            for idx, node_id in enumerate(node_neighbor_ids):
                mapping_dict[node_id].append(idx)

            # Tensor, shape (seq_length, 3, patch_num + 1)
            motif_count = self.count_motifs(node_neighbor_ids, node_neighbor_times, mapping_dict)
            # Tensor, shape (seq_length, 1, 3, patch_num + 1)
            # motif_count = torch.stack([torch.from_numpy(x).float() for x in motif_count], dim=1)
            motif_count = torch.from_numpy(motif_count).unsqueeze(dim=1).float()

            motif_counts.append(motif_count)

        # Tensor, shape (batch_size, seq_length)
        padding_mask = torch.from_numpy(nodes_neighbor_ids == 0)
        # Tensor, shape (batch_size, seq_length, 1, 3, patch_num + 1)
        motif_counts = torch.stack(motif_counts, dim=0)
        # set the appearances of the padded node (with zero index) to zeros
        motif_counts[padding_mask] = 0.0
 
        self.save_enc(motif_counts, move_next=move_next)

        # motif_counts = self.transform(motif_counts, batch_size, seq_len)
            
        return motif_counts
    
    def count_motifs(self, node_neighbor_ids: np.ndarray, node_neighbor_times: np.ndarray, mapping_dict: dict):
        """
        count the appearances of each node in the edges of temporal motifs
        :param node_neighbor_ids: ndarray, shape (seq_length,)
        :param node_neighbor_times: ndarray, shape (seq_length,)
        :param mapping_dict: dict, map node id to the list of its positions in neighbors (historical edges)
        """
        split = self.patch_num
        unit = self.unit
        src_pos = 0
        src = node_neighbor_ids[src_pos]
        src_time = node_neighbor_times[src_pos]
        seq_len = node_neighbor_ids.shape[0]
        motif_counts_additional = [np.zeros((seq_len, 3), dtype=np.int32) for _ in range(split + 1)]
        node_neighbor_times = node_neighbor_times.astype(np.int32)

        for key in mapping_dict.keys():
            if key == 0 or key == src:
                continue
            pos_list = mapping_dict[key]
            for first_pos in pos_list:
                first_time = node_neighbor_times[first_pos]
                tmp_node_neighbor_ids, _, tmp_node_neighbor_times = self.neighbor_sampler.find_neighbors_between(key, first_time, src_time)
                for tmp_node_neighbor_id, tmp_node_neighbor_time in zip(tmp_node_neighbor_ids, tmp_node_neighbor_times.astype(np.int32)):
                    if tmp_node_neighbor_id in mapping_dict:
                        for second_pos in mapping_dict[tmp_node_neighbor_id]:
                            second_time = node_neighbor_times[second_pos]
                            # (key1, key2, tmp_node_neighbor_time) is not in our subgraph, so we do not count
                            if first_time >= second_time:
                                # avoid counting the same instance more than once
                                break
                            else:
                                # first_time < second_time
                                if second_time < tmp_node_neighbor_time:
                                    # 1 (src, key1, first_time) (src, key2, second_time) (key1, key2, tmp_node_neighbor_time)
                                    if first_time + self.threshold < tmp_node_neighbor_time:
                                        motif_counts_additional[-1][src_pos, 0] += 1
                                        motif_counts_additional[-1][first_pos, 0] += 1

                                        motif_counts_additional[-1][src_pos, 1] += 1
                                        motif_counts_additional[-1][second_pos, 1] += 1
                                    else:
                                        offset = (tmp_node_neighbor_time - first_time) // unit
                                        motif_counts_additional[offset][src_pos, 0] += 1
                                        motif_counts_additional[offset][first_pos, 0] += 1

                                        motif_counts_additional[offset][src_pos, 1] += 1
                                        motif_counts_additional[offset][second_pos, 1] += 1
                                elif tmp_node_neighbor_time < second_time:
                                    # 2 (src, key1, first_time) (key1, key2, tmp_node_neighbor_time) (src, key2, second_time)
                                    if first_time + self.threshold < second_time:
                                        motif_counts_additional[-1][src_pos, 0] += 1
                                        motif_counts_additional[-1][first_pos, 0] += 1

                                        motif_counts_additional[-1][src_pos, 2] += 1
                                        motif_counts_additional[-1][second_pos, 2] += 1
                                    else:
                                        offset = (second_time - first_time) // unit
                                        motif_counts_additional[offset][src_pos, 0] += 1
                                        motif_counts_additional[offset][first_pos, 0] += 1

                                        motif_counts_additional[offset][src_pos, 2] += 1
                                        motif_counts_additional[offset][second_pos, 2] += 1
        
        motif_counts_additional = np.stack(motif_counts_additional, axis=2)
        return motif_counts_additional
    
    def make_dirs(self):
        """
        make directories for saving
        """
        if self.is_positive:
            self.save_path = f'./motif_cnt_split/{self.data_set}/positive_add_{self.mark}_patch{self.patch_num}unit{self.unit}_size{self.size}_n{self.n_neighbors}_{self.threshold}/{self.split}_{self.negative_sample_strategy}_{self.batch_size}/'
        else:
            self.save_path = f'./motif_cnt_split/{self.data_set}/negative_add_{self.mark}_patch{self.patch_num}unit{self.unit}_seed{self.seed}_size{self.size}_n{self.n_neighbors}_{self.threshold}/{self.split}_{self.negative_sample_strategy}_{self.batch_size}/'
        os.makedirs(self.save_path, exist_ok=True)

class MotifCounters():
    def __init__(self, neighbor_sampler, save_permit=True, device='cpu'):
        """
        motif counters
        :param neighbor_sampler: NeighborSampler, neighbor sampler
        :param save_permit: bool, whether save the countings or not
        :param device: str, device
        """
        self.positve_src_counter = MotifCounter(is_positive=True, mark='src', save_permit=save_permit, device=device)
        self.positve_dst_counter = MotifCounter(is_positive=True, mark='dst', save_permit=save_permit, device=device)
        # reuse the src counter
        self.negative_src_counter = self.positve_src_counter
        self.negative_dst_counter = MotifCounter(is_positive=False, mark='dst', save_permit=save_permit, device=device)
        self.positve_src_counter_add = MotifCounter_Additional(neighbor_sampler=neighbor_sampler, is_positive=True, mark='src', save_permit=save_permit, device=device)
        self.positve_dst_counter_add = MotifCounter_Additional(neighbor_sampler=neighbor_sampler, is_positive=True, mark='dst', save_permit=save_permit, device=device)
        # reuse the src counter
        self.negative_src_counter_add = self.positve_src_counter_add
        self.negative_dst_counter_add = MotifCounter_Additional(neighbor_sampler=neighbor_sampler, is_positive=False, mark='dst', save_permit=save_permit, device=device)

        self.device = device
    
    def set_neighbor_sampler(self, neighbor_sampler: NeighborSampler):
        """
        set neighbor sampler
        :param neighbor_sampler: NeighborSampler, neighbor sampler
        """
        self.positve_src_counter_add.neighbor_sampler = neighbor_sampler
        self.positve_dst_counter_add.neighbor_sampler = neighbor_sampler
        self.negative_dst_counter_add.neighbor_sampler = neighbor_sampler  
    
    def init(self, data_set='uci', batch_size=200, n_neighbors=32, threshold=12, seed=0, ext_num=12):
        """
        initialize the motif counter
        :param data_set: str, name of data set
        :param batch_size: int, batch size
        :param n_neighbors: int, number of neighbors (historical edges) to be sampled
        :param threshold: int, threshold of temporal motifs (unit: day)
        :param seed: int, random seed
        :param ext_num: int, number of extended temporal motifs
        """
        self.positve_src_counter.init(data_set, batch_size, n_neighbors, threshold, seed, ext_num)
        self.positve_dst_counter.init(data_set, batch_size, n_neighbors, threshold, seed, ext_num)
        self.negative_dst_counter.init(data_set, batch_size, n_neighbors, threshold, seed, ext_num)
        self.positve_src_counter_add.init(data_set, batch_size, n_neighbors, threshold, seed, ext_num)
        self.positve_dst_counter_add.init(data_set, batch_size, n_neighbors, threshold, seed, ext_num)
        self.negative_dst_counter_add.init(data_set, batch_size, n_neighbors, threshold, seed, ext_num)
        self.patch_num = self.positve_src_counter.patch_num
        self.ext_step = self.positve_src_counter.ext_step
    
    def set_state(self, split='train', negative_sample_strategy='random', epoch=0):
        """
        set necessary information to count and save the occurence of motifs
        :param split: str, train, val or test set
        :param negative_sample_strategy: str, we only use random strategy
        :param epoch: int, the training epoch for negative samples
        """
        self.positve_src_counter.set_state(split, negative_sample_strategy, epoch)
        self.positve_dst_counter.set_state(split, negative_sample_strategy, epoch)
        self.negative_dst_counter.set_state(split, negative_sample_strategy, epoch)
        self.positve_src_counter_add.set_state(split, negative_sample_strategy, epoch)
        self.positve_dst_counter_add.set_state(split, negative_sample_strategy, epoch)
        self.negative_dst_counter_add.set_state(split, negative_sample_strategy, epoch)

    def set_save_state(self, is_positive=True):
        """
        set the information of current samples, positive or negative
        :param is_positive: bool
        """
        self.is_positive = is_positive
    
    def save(self):
        """
        save the coutings
        """
        self.positve_src_counter.save()
        self.positve_dst_counter.save()
        self.negative_dst_counter.save()
        self.positve_src_counter_add.save()
        self.positve_dst_counter_add.save()
        self.negative_dst_counter_add.save()
    
    def count_node_motif_frequency(self, src_padded_nodes_neighbor_ids: np.ndarray, dst_padded_nodes_neighbor_ids: np.ndarray, src_padded_nodes_neighbor_times: np.ndarray, dst_padded_nodes_neighbor_times: np.ndarray):
        """
        count the appearances of nodes in the edges of temporal motifs
        :param src_padded_nodes_neighbor_ids: ndarray, shape (batch_size, src_max_seq_length)
        :param dst_padded_nodes_neighbor_ids: ndarray, shape (batch_size, dst_max_seq_length)
        :param src_padded_nodes_neighbor_times: ndarray, shape (batch_size, src_max_seq_length)
        :param dst_padded_nodes_neighbor_times: ndarray, shape (batch_size, dst_max_seq_length)
        """
        if self.is_positive:
            # motif_counts, Tensor, shape (batch_size, seq_length, motif_num, motif_len=3, patch_num = 12)
            src = self.positve_src_counter.count_nodes_appearances(nodes_neighbor_ids=src_padded_nodes_neighbor_ids, nodes_neighbor_times=src_padded_nodes_neighbor_times, move_next=False).to(self.device)
            dst = self.positve_dst_counter.count_nodes_appearances(nodes_neighbor_ids=dst_padded_nodes_neighbor_ids, nodes_neighbor_times=dst_padded_nodes_neighbor_times, move_next=True).to(self.device)
            src_add = self.positve_src_counter_add.count_nodes_appearances(nodes_neighbor_ids=src_padded_nodes_neighbor_ids, nodes_neighbor_times=src_padded_nodes_neighbor_times, move_next=False).to(self.device)
            dst_add = self.positve_dst_counter_add.count_nodes_appearances(nodes_neighbor_ids=dst_padded_nodes_neighbor_ids, nodes_neighbor_times=dst_padded_nodes_neighbor_times, move_next=True).to(self.device)
        else:
            src = self.negative_src_counter.count_nodes_appearances(nodes_neighbor_ids=src_padded_nodes_neighbor_ids, nodes_neighbor_times=src_padded_nodes_neighbor_times, move_next=True).to(self.device)
            dst = self.negative_dst_counter.count_nodes_appearances(nodes_neighbor_ids=dst_padded_nodes_neighbor_ids, nodes_neighbor_times=dst_padded_nodes_neighbor_times, move_next=True).to(self.device)
            src_add = self.negative_src_counter_add.count_nodes_appearances(nodes_neighbor_ids=src_padded_nodes_neighbor_ids, nodes_neighbor_times=src_padded_nodes_neighbor_times, move_next=True).to(self.device)
            dst_add = self.negative_dst_counter_add.count_nodes_appearances(nodes_neighbor_ids=dst_padded_nodes_neighbor_ids, nodes_neighbor_times=dst_padded_nodes_neighbor_times, move_next=True).to(self.device)
        
        src_assign_matrices = self.process(torch.cat((src, src_add), dim=2))
        dst_assign_matrices = self.process(torch.cat((dst, dst_add), dim=2))
        return src_assign_matrices, dst_assign_matrices
    
    def process(self, motif_counts: torch.Tensor) -> list[torch.Tensor]:
        """
        process the countings corresponding to the number of extended temporal motifs
        :param motif_counts: Tensor, shape (batch_size, seq_length, motif_num=5, motif_len=3, patch_num)
        """
        motif_list = []
        motif_counts = motif_counts.to(torch.float32)
        ext_step = self.ext_step
        patch_num = self.patch_num
        for i in range(ext_step, patch_num, ext_step):
            motif_list.append(motif_counts[:, :, :, :, :i].sum(dim=4))

        motif_counts = torch.stack(motif_list, dim=4)
        # normalize
        assign_matrices = motif_counts / (motif_counts.sum(dim=1, keepdim=True) + 1e-4)
        # assign_matrices = [torch.select(motif_counts, dim=2, index=i) for i in range(motif_counts.shape[2])]

        return assign_matrices

class MultiHeadAttention(nn.Module):

    def __init__(self, attention_dim: int, num_heads: int, dropout: float = 0.1):
        """
        Transformer encoder.
        :param attention_dim: int, dimension of the attention vector
        :param num_heads: int, number of attention heads
        :param dropout: float, dropout rate
        """
        super().__init__()
        # use the MultiheadAttention implemented by PyTorch
        self.multi_head_attention = nn.MultiheadAttention(embed_dim=attention_dim, num_heads=num_heads, dropout=dropout)

        self.dropout = nn.Dropout(dropout)

        self.linear_layers = nn.ModuleList([
            nn.Linear(in_features=attention_dim, out_features=4 * attention_dim),
            nn.Linear(in_features=4 * attention_dim, out_features=attention_dim)
        ])
        self.norm_layers = nn.ModuleList([
            nn.LayerNorm(attention_dim),
            nn.LayerNorm(attention_dim)
        ])

    def forward(self, queries: torch.Tensor, inputs: torch.Tensor):
        """
        encode the inputs by Transformer encoder
        :param inputs: Tensor, shape (batch_size, num_patches, self.attention_dim)
        :return:
        """
        # note that the MultiheadAttention module accept input data with shape (seq_length, batch_size, input_dim), so we need to transpose the input
        # Tensor, shape (num_patches, batch_size, self.attention_dim)
        transposed_inputs = inputs.transpose(0, 1)
        transposed_queries = queries.transpose(0, 1)
        # Tensor, shape (batch_size, num_patches, self.attention_dim)
        transposed_inputs = self.norm_layers[0](transposed_inputs)
        transposed_queries = self.norm_layers[0](transposed_queries)
        # Tensor, shape (batch_size, num_patches, self.attention_dim)
        hidden_states = self.multi_head_attention(query=transposed_queries, key=transposed_inputs, value=transposed_inputs)[0].transpose(0, 1)
        # Tensor, shape (batch_size, num_patches, self.attention_dim)
        outputs = queries + self.dropout(hidden_states)
        # Tensor, shape (batch_size, num_patches, self.attention_dim)
        hidden_states = self.linear_layers[1](self.dropout(F.gelu(self.linear_layers[0](self.norm_layers[1](outputs)))))
        # Tensor, shape (batch_size, num_patches, self.attention_dim)
        outputs = queries + self.dropout(hidden_states)
        return outputs

class Attentive_Motif_Encoder(nn.Module):
    def __init__(self, embedding_dim, motif_num, num_heads, dropout):
        super().__init__()
        """
        attentive temporal motif encoder
        :param embedding_dim: int, input and output dimension
        :param motif_num:: int, number of temporal motifs
        :param num_heads: int, number of attention heads
        :param dropout:: int, dropout rate
        :return:
        """

        self.preferences = nn.Parameter(torch.empty((motif_num, 1, embedding_dim)), requires_grad=True)
        nn.init.xavier_normal_(self.preferences)
        self.multi_head_attention = MultiHeadAttention(attention_dim=embedding_dim, num_heads=num_heads, dropout=dropout)

    def forward(self, src_ext_motif_edges_embeddings, dst_ext_motif_edges_embeddings):
        """
        encode and attentively aggregate the extended temporal motifs
        :param src_ext_motif_edges_embeddings: Tensor, shape (batch_size, motif_num*edge_num*ext_num, embedding_dim)
        :param dst_ext_motif_edges_embeddings: Tensor, shape (batch_size, motif_num*edge_num*ext_num, embedding_dim)
        """
        batch_size, motif_num, edge_num, ext_num, _ = src_ext_motif_edges_embeddings.shape
        # Tensor shape (batch_size*motif_num*edge_num, ext_num, embedding_dim)
        src_ext_motif_edges_embeddings = src_ext_motif_edges_embeddings.reshape(batch_size*motif_num*edge_num, ext_num, -1)
        dst_ext_motif_edges_embeddings = dst_ext_motif_edges_embeddings.reshape(batch_size*motif_num*edge_num, ext_num, -1)

        # example: [1, 2] -> [1, 1, 2, 2] -> [1, 1, 2, 2, 1, 1, 2, 2]
        preferences = self.preferences.repeat_interleave(edge_num, dim=0).repeat(batch_size, 1, 1)

        # Tensor shape (batch_size, motif_num, edge_num, embedding_dim)
        src_motif_edges_embeddings = self.multi_head_attention(preferences, src_ext_motif_edges_embeddings).reshape((batch_size, motif_num, edge_num, -1))
        dst_motif_edges_embeddings = self.multi_head_attention(preferences, dst_ext_motif_edges_embeddings).reshape((batch_size, motif_num, edge_num, -1))

        return src_motif_edges_embeddings, dst_motif_edges_embeddings
        
class TMMP_Message_Passing(nn.Module):
    def __init__(self, motif_num, motif_len, hidden_num, embedding_dim, num_heads, dropout):
        super().__init__()
        """
        message passing of TMMP, including temporal motif extention, attentively temporal motif encoder, and dual hypergraph temporal motif message passing
        :param motif_num:: int, number of temporal motifs
        :param motif_len:: int, number of edges in temporal motifs
        :param hidden_num: int, number of implicit hyperedges
        :param embedding_dim: int, input and output dimension
        :param num_heads: int, number of attention heads
        :param dropout: float, dropout rate
        """

        self.transfer_layer = nn.Linear(in_features=embedding_dim, out_features=embedding_dim)

        self.softmax = nn.Softmax(dim=2)
        self.relu = nn.ReLU()

        self.hidden_num = hidden_num

        self.hidden_hyperedges_states = torch.nn.Parameter(torch.empty((1, self.hidden_num, embedding_dim)), requires_grad=True)
        torch.nn.init.xavier_normal_(self.hidden_hyperedges_states)

        self.motif_encoder = Attentive_Motif_Encoder(embedding_dim=embedding_dim, motif_num=motif_num, num_heads=num_heads, dropout=dropout)

        self.motif_fuse = nn.Sequential(
            nn.Linear(in_features=embedding_dim * motif_len, out_features=embedding_dim * motif_len),
            nn.GELU(),
            nn.Linear(in_features=embedding_dim * motif_len, out_features=embedding_dim))

        self.align_layer = nn.Linear(in_features=embedding_dim * 3, out_features=embedding_dim)

        self.multi_head_attention = MultiHeadAttention(attention_dim=embedding_dim, num_heads=num_heads, dropout=dropout)

    def forward(self, src_nodes_neighbor_embeddings, dst_nodes_neighbor_embeddings, src_assign_matrices, dst_assign_matrices):
        """
        perform message passing in subgraphs
        :param src_nodes_neighbor_embeddings: Tensor, shape (batch_size, seq_length, embedding_dim)
        :param dst_nodes_neighbor_embeddings: Tensor, shape (batch_size, seq_length, embedding_dim)
        :param src_assign_matrices: Tensor, shape (batch_size, seq_length, motif_num, motif_len, ext_num)
        :param dst_assign_matrices: Tensor, shape (batch_size, seq_length, motif_num, motif_len, ext_num)
        """
        # edge_num is equal to motif_len
        batch_size, src_max_seq_length, motif_num, edge_num, ext_num = src_assign_matrices.shape
        _, dst_max_seq_length, _, _, _ = dst_assign_matrices.shape

        # Tensor, shape (batch_size, seq_length, motif_num*edge_num*ext_num)
        src_assign_matrices = src_assign_matrices.reshape((batch_size, src_max_seq_length, -1))
        dst_assign_matrices = dst_assign_matrices.reshape((batch_size, dst_max_seq_length, -1))

        # encode extended temporal motifs by their edges
        # Tensor shape (batch_size, motif_num*edge_num*ext_num, embedding_dim)
        src_ext_motif_edges_embeddings = torch.bmm(src_assign_matrices.transpose(1, 2), self.transfer_layer(src_nodes_neighbor_embeddings)).reshape((batch_size, motif_num, edge_num, ext_num, -1))
        dst_ext_motif_edges_embeddings = torch.bmm(dst_assign_matrices.transpose(1, 2), self.transfer_layer(dst_nodes_neighbor_embeddings)).reshape((batch_size, motif_num, edge_num, ext_num, -1))

        # attentively aggregate extended temporal motifs
        # Tensor. shape (batch_size, motif_num, edge_num, embedding_dim) 
        src_motif_edges_embeddings, dst_motif_edges_embeddings = self.motif_encoder(src_ext_motif_edges_embeddings, dst_ext_motif_edges_embeddings)

        # explicit hypergraph
        # Tensor, shape (batch_size, motif_num, embedding_dim)
        src_explicit_embeddings = self.motif_fuse(src_motif_edges_embeddings.reshape((batch_size, motif_num, -1)))
        dst_explicit_embeddings = self.motif_fuse(dst_motif_edges_embeddings.reshape((batch_size, motif_num, -1)))

        src_motif_edges_embeddings = src_motif_edges_embeddings.reshape((batch_size, motif_num*edge_num, -1))
        dst_motif_edges_embeddings = dst_motif_edges_embeddings.reshape((batch_size, motif_num*edge_num, -1))
        
        # implicit hypergraph
        implicit_hyperedges_states = torch.repeat_interleave(self.hidden_hyperedges_states, batch_size, dim=0)
        # Tensor, shape (batch_size, hidden_num, motif_num*edge_num)
        src_incidence = self.softmax(self.relu(torch.bmm(implicit_hyperedges_states, src_motif_edges_embeddings.transpose(1, 2))))
        dst_incidence = self.softmax(self.relu(torch.bmm(implicit_hyperedges_states, dst_motif_edges_embeddings.transpose(1, 2))))
        # Tensor, shape (batch_size, hidden_num, 200)
        src_implicit_embeddings = torch.bmm(src_incidence, src_motif_edges_embeddings)
        dst_implicit_embeddings = torch.bmm(dst_incidence, dst_motif_edges_embeddings)

        # Tensor, shape (batch_size, motif_num*edge_num, 200)
        src_explicit_messages = torch.repeat_interleave(src_explicit_embeddings, edge_num, dim=1)
        dst_explicit_messages = torch.repeat_interleave(dst_explicit_embeddings, edge_num, dim=1)
        src_implicit_message = torch.bmm(src_incidence.transpose(1, 2), src_implicit_embeddings)
        dst_implicit_message = torch.bmm(dst_incidence.transpose(1, 2), dst_implicit_embeddings)

        upd_src_motif_edges_embeddings = src_motif_edges_embeddings + self.align_layer(torch.cat((src_motif_edges_embeddings, src_explicit_messages, src_implicit_message), dim=-1))
        upd_dst_motif_edges_embeddings = dst_motif_edges_embeddings + self.align_layer(torch.cat((dst_motif_edges_embeddings, dst_explicit_messages, dst_implicit_message), dim=-1))

        src_nodes_neighbor_embeddings = self.multi_head_attention(src_nodes_neighbor_embeddings, upd_src_motif_edges_embeddings)
        dst_nodes_neighbor_embeddings = self.multi_head_attention(dst_nodes_neighbor_embeddings, upd_dst_motif_edges_embeddings)

        return src_nodes_neighbor_embeddings, dst_nodes_neighbor_embeddings

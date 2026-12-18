import os
import numpy as np
import pandas as pd
import pytorch_lightning as pl
import torch
from torch import Tensor
import torch.nn as nn
from torch.nn import Linear
import torch.nn.functional as F
from torch_geometric.nn import global_add_pool
from torch_geometric.nn.conv import MessagePassing

from torch_geometric.data import Batch
from torch_geometric.utils import scatter

from utils import my_batch_avg_pool_xa, _rbf
#from energyat import VectorEnergyHead
#from energy2at import VectorEnergyHead2

torch.set_printoptions(profile="full")
device = torch.device("cpu")
logk_max = 15.0

class Predictor(nn.Module):
    def __init__(self, config):
        super(Predictor, self).__init__()
        self.batch_size = config["batch_size"]
        self.node_dim = config["node_dim"]
        self.hidden_dim = config["hidden_dim"]
        self.fc_layers = config["fc_layers"]
        self.num_bins = config["num_bins"]
        self.dis_bins = config["dis_bins"]
        self.dis_threshold = config["dis_threshold"]
        self.drop_rate = config["drop_rate"]
        self.dropout = config["dropout"]
        self.lin_node = nn.Sequential(Linear(self.node_dim, self.hidden_dim), nn.SiLU())

        self.bn1 = nn.Sequential(nn.BatchNorm1d(self.hidden_dim), nn.SiLU())
        self.gconv1 = HIL(self.hidden_dim, self.hidden_dim, self.dis_bins, 22)
        self.conv_l1 = nn.Sequential(nn.Conv2d(2, 1, kernel_size=(1, 1)))
        self.bn2 = nn.Sequential(nn.BatchNorm1d(self.hidden_dim), nn.SiLU())
        self.gconv2 = HIL(self.hidden_dim, self.hidden_dim, self.dis_bins, 22)
        self.conv_l2 = nn.Sequential(nn.Conv2d(2, 1, kernel_size=(1, 1)))
        self.bn3 = nn.Sequential(nn.BatchNorm1d(self.hidden_dim), nn.SiLU())
        self.gconv3 = HIL(self.hidden_dim, self.hidden_dim, self.dis_bins, 22)
        self.conv_l3 = nn.Sequential(nn.Conv2d(2, 1, kernel_size=(1, 1)))

        self.lin_esm2 = nn.Sequential(Linear(1280, self.hidden_dim), nn.SiLU())
        self.res_lin_node = nn.Sequential(Linear(21 + self.hidden_dim * 2, self.hidden_dim), nn.SiLU())

        self.res_bn1 = nn.Sequential(nn.BatchNorm1d(self.hidden_dim), nn.SiLU())
        self.res_gconv1 = HIL_res(self.hidden_dim, self.hidden_dim, self.dis_bins, 6)
        self.convl_res1 = nn.Sequential(nn.Conv2d(2, 1, kernel_size=(1, 1)))
        self.res_bn2 = nn.Sequential(nn.BatchNorm1d(self.hidden_dim), nn.SiLU())
        self.res_gconv2 = HIL_res(self.hidden_dim, self.hidden_dim, self.dis_bins, 6)
        self.convl_res2 = nn.Sequential(nn.Conv2d(2, 1, kernel_size=(1, 1)))
        self.res_bn3 = nn.Sequential(nn.BatchNorm1d(self.hidden_dim), nn.SiLU())
        self.res_gconv3 = HIL_res(self.hidden_dim, self.hidden_dim, self.dis_bins, 6)
        self.convl_res3 = nn.Sequential(nn.Conv2d(2, 1, kernel_size=(1, 1)))

#        self.res_multihead_energy1 = VectorEnergyHead(self.hidden_dim, 8)
#        self.res_multihead_energy2 = VectorEnergyHead(self.hidden_dim, 8)
#        self.res_multihead_energy3 = VectorEnergyHead(self.hidden_dim, 8)
#
#        self.multihead_energy1 = VectorEnergyHead2(self.hidden_dim, 8)
#        self.multihead_energy2 = VectorEnergyHead2(self.hidden_dim, 8)
#        self.multihead_energy3 = VectorEnergyHead2(self.hidden_dim, 8)
#
#        self.multihead_energy_end = VectorEnergyHead(self.hidden_dim, 8)

        self.node_lin = nn.Sequential(Linear(self.hidden_dim * 2, self.hidden_dim), nn.SiLU())
        self.edge_lin = nn.Sequential(Linear(self.dis_bins + 2 * self.hidden_dim, self.hidden_dim), nn.SiLU())
        self.edge_lin2 = nn.Sequential(Linear(self.dis_bins + 4 * self.hidden_dim, self.hidden_dim), nn.SiLU())

        self.logk_fc = FC(self.hidden_dim + 2, self.hidden_dim, self.fc_layers, self.dropout, self.num_bins)
        self.logk_fc2 = FC(self.hidden_dim + 2, self.hidden_dim, self.fc_layers, self.dropout, self.num_bins)
        #self.logk_fc = FC(7, 16, self.fc_layers, self.dropout, self.num_bins)

    def forward(self, data):
        x, edge_index_intra, edge_index_inter, pos = \
        data.x, data.edge_index_intra, data.edge_index_inter, data.pos
        res_id, split = data.res_id, data.split

        x_type = x
        x = self.lin_node(x)
        residual = x
#        edge_weight = self.multihead_energy1(x, pos, edge_index_inter)
#        x = self.gconv1(x, x_type, edge_weight, edge_index_intra, edge_index_inter, self.dis_threshold, self.drop_rate, pos)
        x = self.gconv1(x, x_type, edge_index_intra, edge_index_inter, self.dis_threshold, self.drop_rate, pos)
        x = torch.stack([x, residual], dim=2)
        x = x.permute(2, 0, 1)
        x = self.conv_l1(x)
        x = x.squeeze(0)
        x = self.bn1(x)
        residual = x
#        edge_weight = self.multihead_energy2(x, pos, edge_index_inter)
#        x = self.gconv2(x, x_type, edge_weight, edge_index_intra, edge_index_inter, self.dis_threshold, self.drop_rate, pos)
        x = self.gconv2(x, x_type, edge_index_intra, edge_index_inter, self.dis_threshold, self.drop_rate, pos)
        x = torch.stack([x, residual], dim=2)
        x = x.permute(2, 0, 1)
        x = self.conv_l2(x)
        x = x.squeeze(0)
        x = self.bn2(x)
        residual = x
#        edge_weight = self.multihead_energy3(x, pos, edge_index_inter)
#        x = self.gconv3(x, x_type, edge_weight, edge_index_intra, edge_index_inter, self.dis_threshold, self.drop_rate, pos)
        x = self.gconv3(x, x_type, edge_index_intra, edge_index_inter, self.dis_threshold, self.drop_rate, pos)
        x = torch.stack([x, residual], dim=2)
        x = x.permute(2, 0, 1)
        x = self.conv_l3(x)
        x = x.squeeze(0)
        x = self.bn3(x)

        pep_res_id_max = torch.masked_select(res_id, (split == 0)).max().item()
        res_id = res_id + (split == 1) * pep_res_id_max
        x_out, batch_out = my_batch_avg_pool_xa(res_id, x, data.batch, device=device)

        # residue graph
        res_data = data.res_data
        res_data = Batch.from_data_list(res_data)

        res_x, res_edge_index_intra, res_edge_index_inter, res_pos, res_esm2, res_batch = \
        res_data.x, res_data.edge_index_intra, res_data.edge_index_inter, res_data.pos, res_data.esm2, res_data.batch
        res_deltax = torch.zeros_like(res_x).to(res_x.device)
        dsspl, dsspr = res_data.liganddssp.view(-1, 7), res_data.receptordssp.view(-1, 7)
        res_resid, res_split = res_data.res_id, res_data.split
        res_edge_index_int = torch.cat([res_edge_index_inter, res_edge_index_intra], dim=1)

        res_esm2 = self.lin_esm2(res_esm2)

        oldbatch = res_data.batch
        index_mappings = torch.zeros_like(oldbatch)
        for i in range(self.batch_size):
            batch_mask = (oldbatch == i)
            node_indices = torch.where(batch_mask)[0]
            for new_idx, old_idx in enumerate(node_indices):
                index_mappings[old_idx] = new_idx
        group_map = torch.tensor([
            2, 1, 0, 0, 0, 2, 0, 0, 0, 0, 0, 4, 1, 4, 4, 1, 3, 3, 4, 4, 5
        ], device=res_x.device)

        _, indices = res_x.max(dim=1)
        group_indices = group_map[indices]

        res_x_6d = torch.zeros((res_x.size(0), 6), device=res_x.device)
        res_x_6d.scatter_(1, group_indices.unsqueeze(1), 1)

        res_type = res_x_6d

        batch1 = res_data.batch.long()
        unique_batches, batch_counts = torch.unique(batch1, return_counts=True)
        count_number = torch.zeros_like(batch1, dtype=torch.float)
        for i, count in zip(unique_batches, batch_counts):
            count_number[batch1 == i] = torch.exp(count.float() / -400.0)

        res_x = torch.cat([res_x, res_esm2, x_out], dim=1)

        res_x = self.res_lin_node(res_x)
        residual = res_x
#        edge_weight, _ = self.res_multihead_energy1(res_x, res_pos, res_edge_index_inter, res_batch)
#        res_x = self.res_gconv1(res_x, res_type, edge_weight, res_edge_index_intra, res_edge_index_inter, self.dis_threshold, self.drop_rate, res_pos)
        res_x = self.res_gconv1(res_x, res_type, res_edge_index_intra, res_edge_index_inter, self.dis_threshold, self.drop_rate, res_pos)
        res_x = torch.stack([res_x, residual], dim=2)
        res_x = res_x.permute(2, 0, 1)
        res_x = self.convl_res1(res_x)
        res_x = res_x.squeeze(0)
        res_x = self.res_bn1(res_x)
        res_deltax = res_x - residual
        residual = res_x
#        edge_weight, _ = self.res_multihead_energy2(res_x, res_pos, res_edge_index_inter, res_batch)
#        res_x = self.res_gconv2(res_x, res_type, edge_weight, res_edge_index_intra, res_edge_index_inter, self.dis_threshold, self.drop_rate, res_pos)
        res_x = self.res_gconv2(res_x, res_type, res_edge_index_intra, res_edge_index_inter, self.dis_threshold, self.drop_rate, res_pos)
        res_x = torch.stack([res_x, residual], dim=2)
        res_x = res_x.permute(2, 0, 1)
        res_x = self.convl_res2(res_x)
        res_x = res_x.squeeze(0)
        res_x = self.res_bn2(res_x)
        dot_product = torch.sum((res_x - residual) * res_deltax, dim=1) / (torch.norm(res_x - residual, dim=1) * torch.norm(res_deltax, dim=1) + 1e-8)

        res_deltax = res_deltax + (res_x - residual) * dot_product.unsqueeze(1) * count_number.unsqueeze(1)
        residual = res_x
#        edge_weight, _ = self.res_multihead_energy3(res_x, res_pos, res_edge_index_inter, res_batch)
#        res_x = self.res_gconv3(res_x, res_type, edge_weight, res_edge_index_intra, res_edge_index_inter, self.dis_threshold, self.drop_rate, res_pos)
        res_x = self.res_gconv3(res_x, res_type, res_edge_index_intra, res_edge_index_inter, self.dis_threshold, self.drop_rate, res_pos)
        res_x = torch.stack([res_x, residual], dim=2)
        res_x = res_x.permute(2, 0, 1)
        res_x = self.convl_res3(res_x)
        res_x = res_x.squeeze(0)
        res_x = self.res_bn3(res_x)
        dot_product = torch.sum((res_x - residual) * res_deltax, dim=1) / (torch.norm(res_x - residual, dim=1) * torch.norm(res_deltax, dim=1) + 1e-8)

        res_deltax = res_deltax + (res_x - residual) * dot_product.unsqueeze(1) * count_number.unsqueeze(1)

###        # edge sum pool
        triangle_feat1, triangle_feat2 = triangle_features_dense(res_edge_index_inter, res_edge_index_intra, res_x)

        row, col = res_edge_index_inter
        batch_edge = res_data.batch[row]
        res_x_i = torch.index_select(res_x, 0, row)
        res_x_j = torch.index_select(res_x, 0, col)
        deltax_i = torch.index_select(res_deltax, 0, row)
        deltax_j = torch.index_select(res_deltax, 0, col)
        coord_diff = res_pos[row] - res_pos[col]
        radial = _rbf(torch.norm(coord_diff, dim=-1),
                        D_min=0., D_max=self.dis_threshold, D_count=self.dis_bins, device=res_x.device)
        res_x_i_combin = torch.cat([res_x_i, deltax_i], dim=1)
        res_x_i_new = self.node_lin(res_x_i_combin)
        res_x_j_combin = torch.cat([res_x_j, deltax_j], dim=1)
        res_x_j_new = self.node_lin(res_x_j_combin)

        edge_feat_inter = torch.cat([res_x_i_new, res_x_j_new, radial], dim=1)
        edge_feat_inter = self.edge_lin(edge_feat_inter)

        edge_feat_inter_tria = torch.cat([res_x_i, res_x_j, triangle_feat1, triangle_feat2, radial], dim=1)
        edge_feat_inter_tria = self.edge_lin2(edge_feat_inter_tria)

      #  edge_feat_inter = edge_feat_inter * 0.9 + edge_feat_inter_tria * 0.1
#        edge_feat_inter_e, graph_feat_inter = self.multihead_energy_end(res_x, res_pos, res_edge_index_inter, res_batch, res_deltax)

#        edge_feat_inter = torch.cat([edge_feat_inter, edge_feat_inter_e], dim=-1)

        #edge_importance = torch.norm(edge_feat_inter, p=2, dim=1)  # [num_edges]
        #topk_values, topk_indices = torch.topk(edge_importance, k=10)
        #edge_pairs = torch.stack([row[topk_indices], col[topk_indices]], dim=1)  # [10, 2]
        #
        #top_edges = [
        #    (int(pair[0]), int(pair[1]))
        #    for pair in edge_pairs
        #]
        #print(data.pdbid)
        #changeid = res_resid.squeeze(1)
        #print("Top 10 Important Edges (Residue Index Pairs):")
        #for i, (src, dst) in enumerate(top_edges):
        #    print(f"Rank {i+1}: {changeid[src]}-{src} -- {changeid[dst]}-{dst} (Importance: {topk_values[i].item():.4f})")

        #edge_importance = torch.norm(edge_feat_inter, p=2, dim=1)  # [num_edges]
        #edge_pairs = torch.stack([row, col], dim=1)  # [num_edges, 2]
        #all_edges = [
        #    (int(pair[0]), int(pair[1]))
        #    for pair in edge_pairs
        #]
        changeid = res_resid.squeeze(1)

        mask = torch.isin(res_edge_index_inter[0], torch.where(res_split == 0)[0])
        filtered_edges = res_edge_index_inter[:, mask]
        filtered_edge_feat = edge_feat_inter[mask]
        filtered_edge_importance = torch.norm(filtered_edge_feat, p=2, dim=1)

        row1, col1 = filtered_edges
        filtered_edge_pairs = torch.stack([row1, col1], dim=1)  # [num_edges, 2]

        edge_dict = {}
        for idx in range(res_edge_index_inter.size(1)):
            src = res_edge_index_inter[0, idx].item()
            dst = res_edge_index_inter[1, idx].item()
            edge_dict[(src, dst)] = idx
        
        averaged_importance = []
        for i in range(filtered_edges.size(1)):
            src = filtered_edges[0, i].item()
            dst = filtered_edges[1, i].item()
            reverse_key = (dst, src)  
            
            if reverse_key in edge_dict:
                reverse_idx = edge_dict[reverse_key]
                reverse_feat = edge_feat_inter[reverse_idx]
                reverse_norm = torch.norm(reverse_feat, p=2)
                original_norm = filtered_edge_importance[i]
                avg_norm = (original_norm + reverse_norm) / 2
                averaged_importance.append(avg_norm)
            else:
                averaged_importance.append(filtered_edge_importance[i])
        
        averaged_importance = torch.tensor(averaged_importance)


        edge_feat_inter = global_add_pool(edge_feat_inter, batch_edge)
        edge_feat_inter_tria = global_add_pool(edge_feat_inter_tria, batch_edge)


        dsspl = torch.tensor(dsspl, dtype=torch.float32).to(device)
        dsspr = torch.tensor(dsspr, dtype=torch.float32).to(device)
        coill = dsspl[:, 3].unsqueeze(1)
        coilr = dsspl[:, 3].unsqueeze(1)
        graph_feat = torch.cat([edge_feat_inter, coill, coilr], dim=-1)
        graph_feat2 = torch.cat([edge_feat_inter_tria, coill, coilr], dim=-1)

        logk = self.logk_fc(graph_feat)
        logk2 = self.logk_fc2(graph_feat2)

        logk = 0.9 * logk + 0.1 * logk2

        return logk, averaged_importance, changeid, filtered_edge_pairs


class FC(nn.Module):
    def __init__(self, d_graph_layer, d_FC_layer, n_FC_layer, dropout, n_tasks):
        super(FC, self).__init__()
        self.d_graph_layer = d_graph_layer
        self.d_FC_layer = d_FC_layer
        self.n_FC_layer = n_FC_layer
        self.dropout = dropout
        self.predict = nn.ModuleList()
        for j in range(self.n_FC_layer):
            if j == 0:
                self.predict.append(nn.Linear(self.d_graph_layer, self.d_FC_layer))
                self.predict.append(nn.Dropout(self.dropout))
                self.predict.append(nn.LeakyReLU())
                self.predict.append(nn.BatchNorm1d(d_FC_layer))
            if j == self.n_FC_layer - 1:
                self.predict.append(nn.Linear(self.d_FC_layer, n_tasks))
            else:
                self.predict.append(nn.Linear(self.d_FC_layer, self.d_FC_layer))
                self.predict.append(nn.Dropout(self.dropout))
                self.predict.append(nn.LeakyReLU())
                self.predict.append(nn.BatchNorm1d(d_FC_layer))

    def forward(self, h):
        for layer in self.predict:
            h = layer(h)

        return h

# heterogeneous interaction layer

class HIL(MessagePassing):
    def __init__(self, in_channels: int,
                 out_channels: int,
                 dis_bins: int,
                 x_bins: int,
                 **kwargs):
        kwargs.setdefault('aggr', 'add')
        super(HIL, self).__init__(**kwargs)

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.dis_bins = dis_bins
        self.x_bins = x_bins

        self.mlp_node_cov = nn.Sequential(
            nn.Linear(self.in_channels, self.out_channels),
            nn.LeakyReLU(),
            nn.BatchNorm1d(self.out_channels))
        self.mlp_node_ncov = nn.Sequential(
            nn.Linear(self.in_channels, self.out_channels),
            nn.LeakyReLU(),
            nn.BatchNorm1d(self.out_channels))

        self.mlp_coord_cov = nn.Sequential(nn.Linear(self.x_bins + self.dis_bins, self.in_channels), nn.SiLU())
        self.mlp_coord_ncov = nn.Sequential(nn.Linear(self.x_bins + self.dis_bins, self.in_channels), nn.SiLU())

    def forward(self, x, x_type, edge_index_intra, edge_index_inter, dis_threshold, drop_rate, pos=None,
                size=None):

        row_cov, col_cov = edge_index_intra
        coord_diff_cov = pos[row_cov] - pos[col_cov]
        radialdis_cov = _rbf(torch.norm(coord_diff_cov, dim=-1), D_min=0., D_max=dis_threshold, D_count=self.dis_bins, device=x.device)
        xx = x_type[row_cov] + x_type[col_cov]

        radial_flat = torch.cat([radialdis_cov, xx], dim=-1)
        radial_cov = self.mlp_coord_cov(radial_flat)
        out_node_intra = self.propagate(edge_index=edge_index_intra, x=x, radial=radial_cov, size=size, drop_rate=drop_rate)

        row_ncov, col_ncov = edge_index_inter
        coord_diff_ncov = pos[row_ncov] - pos[col_ncov]
        radialdis_ncov = _rbf(torch.norm(coord_diff_ncov, dim=-1), D_min=0., D_max=dis_threshold, D_count=self.dis_bins, device=x.device)
        xxn = x_type[row_ncov] + x_type[col_ncov]
        radial_nflat = torch.cat([radialdis_ncov, xxn], dim=-1)
    #    radial_nflat = torch.cat([radialdis_ncov, xxn], dim=-1)
        radial_ncov = self.mlp_coord_ncov(radial_nflat)
        out_node_inter = self.propagate(edge_index=edge_index_inter, x=x, radial=radial_ncov, size=size, drop_rate=drop_rate)

        out_node = self.mlp_node_cov(x + out_node_intra) + self.mlp_node_ncov(x + out_node_inter)

        return out_node

    def message(self, x_j: Tensor, x_i: Tensor, radial,
                index: Tensor, drop_rate: float):
        x_j = F.dropout(x_j, drop_rate, training=self.training)
        x = x_j * radial

        return x


class HIL_res(MessagePassing):
    def __init__(self, in_channels: int,
                 out_channels: int,
                 dis_bins: int,
                 x_bins: int,
                 **kwargs):
        kwargs.setdefault('aggr', 'add')
        super(HIL_res, self).__init__(**kwargs)

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.dis_bins = dis_bins
        self.x_bins = x_bins

        self.mlp_node_cov = nn.Sequential(
            nn.Linear(self.in_channels, self.out_channels),
            nn.LeakyReLU(),
            nn.BatchNorm1d(self.out_channels))
        self.mlp_node_ncov = nn.Sequential(
            nn.Linear(self.in_channels, self.out_channels),
            nn.LeakyReLU(),
            nn.BatchNorm1d(self.out_channels))

        self.mlp_coord_cov = nn.Sequential(nn.Linear(self.x_bins + self.dis_bins, self.in_channels), nn.SiLU())
        self.mlp_coord_ncov = nn.Sequential(nn.Linear(self.x_bins + self.dis_bins, self.in_channels), nn.SiLU())

    def forward(self, x, x_type, edge_index_intra, edge_index_inter, dis_threshold, drop_rate, pos=None,
                size=None):

        row_cov, col_cov = edge_index_intra
        coord_diff_cov = pos[row_cov] - pos[col_cov]
        radialdis_cov = _rbf(torch.norm(coord_diff_cov, dim=-1), D_min=0., D_max=dis_threshold, D_count=self.dis_bins, device=x.device)
        xx = x_type[row_cov] + x_type[col_cov]

        radial_flat = torch.cat([radialdis_cov, xx], dim=-1)
        radial_cov = self.mlp_coord_cov(radial_flat)
        out_node_intra = self.propagate(edge_index=edge_index_intra, x=x, radial=radial_cov, size=size, drop_rate=drop_rate)

        row_ncov, col_ncov = edge_index_inter
        coord_diff_ncov = pos[row_ncov] - pos[col_ncov]
        radialdis_ncov = _rbf(torch.norm(coord_diff_ncov, dim=-1), D_min=0., D_max=dis_threshold, D_count=self.dis_bins, device=x.device)
        xxn = x_type[row_ncov] + x_type[col_ncov]
        triangle_feat, triangle_feat2 = triangle_features_dense(edge_index_inter, edge_index_intra, x_type)
        radial_nflat = torch.cat([radialdis_ncov, xxn], dim=-1)
    #    radial_nflat = torch.cat([radialdis_ncov, xxn], dim=-1)
        radial_ncov = self.mlp_coord_ncov(radial_nflat)
        out_node_inter = self.propagate(edge_index=edge_index_inter, x=x, radial=radial_ncov, size=size, drop_rate=drop_rate)

        out_node = self.mlp_node_cov(x + out_node_intra) + self.mlp_node_ncov(x + out_node_inter)

        return out_node

    def message(self, x_j: Tensor, x_i: Tensor, radial,
                index: Tensor, drop_rate: float):
        x_j = F.dropout(x_j, drop_rate, training=self.training)
        x = x_j * radial

        return x

def topk_filter_messages(inputs: torch.Tensor, index: torch.Tensor, k: int):
    """
    inputs: [E, D] messages
    index:  [E] target node ids
    k: keep top-k messages per target
    Returns:
        mask: [E] bool tensor
    """
    E, D = inputs.shape
    device = inputs.device

    norms = torch.norm(inputs, dim=-1)  # [E]

    sort_key = index.to(torch.long) * (E + 1) - norms
    perm = torch.argsort(sort_key)
    sorted_index = index[perm]

    _, counts = torch.unique_consecutive(sorted_index, return_counts=True)
    rank = torch.arange(len(perm), device=device) - torch.repeat_interleave(counts.cumsum(0) - counts, counts)
    keep_sorted = rank < k

    mask = torch.zeros(E, dtype=torch.bool, device=device)
    mask[perm] = keep_sorted
    return mask

def triangle_features_dense(edge_index_inter, edge_index_intra, x, dtype=torch.float32):
    """
    Dense-adj vectorized implementation.
    edge_index_inter: LongTensor [2, E_inter]
    edge_index_intra: LongTensor [2, E_intra]  (treated as undirected)
    x: [N, F]
    returns: [E_inter, F]
    """
    device = x.device
    N, F = x.shape
    row_i, col_i = edge_index_inter  # a_list, b_list
    row_in, col_in = edge_index_intra

    E_inter = row_i.size(0)

    # Build dense boolean adjacencies (N x N)
    P = torch.zeros((N, N), dtype=torch.bool, device=device)
    P[row_i, col_i] = True         # inter directed a->c
    # If inter edges are effectively undirected or you also need reverse, set P[col_i, row_i] = True

    Q = torch.zeros((N, N), dtype=torch.bool, device=device)
    Q[row_in, col_in] = True
    Q[col_in, row_in] = True       # make intra undirected

    # gather rows for each edge
    A_rows = P[row_i]   # shape [E_inter, N]
    B_rows = Q[col_i]   # shape [E_inter, N]  (col_i are the b nodes)

    C_rows = P[col_i]   # shape [E_inter, N]
    D_rows = Q[row_i]

    R1 = A_rows & B_rows   # boolean mask [E_inter, N]
    R2 = C_rows & D_rows
    # Convert to float and multiply
    # triangle_features[e] = sum_c R[e,c] * x[c]
    triangle = (R1.to(dtype) @ x)   # [E_inter, F]
    triangle2 = (R2.to(dtype) @ x)
    return triangle, triangle2

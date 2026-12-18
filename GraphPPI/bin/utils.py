from typing import Optional
import MDAnalysis as mda
from MDAnalysis.topology import guessers
import torch
import numpy as np
from torch import Tensor
from torch_geometric.nn import pool


def _rbf(D, D_min=0., D_max=20., D_count=16, device='cpu'):
    '''
    From https://github.com/jingraham/neurips19-graph-protein-design

    Returns an RBF embedding of `torch.Tensor` `D` along a new axis=-1.
    That is, if `D` has shape [...dims], then the returned tensor will have
    shape [...dims, D_count].
    '''
    D_mu = torch.linspace(D_min, D_max, D_count).to(device)
    D_mu = D_mu.view([1, -1])
    D_sigma = (D_max - D_min) / D_count
    D_expand = torch.unsqueeze(D, -1)
    RBF = torch.exp(-((D_expand - D_mu) / D_sigma) ** 2)
    return RBF

def my_batch_avg_pool_xa(cluster: Tensor, x: Tensor, batch: Tensor, size: Optional[int] = None, device: Optional[str] = 'cpu'):
    '''
    Average pools node features according to the clustering defined in cluster and the sample defined in
    batch.
    Do not return node feature of the first cluster. (In this model, the first cluster contains all pocket
    nodes, which is useless to predict the plddt.

    input:
        cluster: [node_num], the cluster information of each node.
        x: [node_num, feature_dim], the feature of each node.
        batch: [node_num], the batch information of each node.
        size: not use here, the parameter of pool.avg_pool_x

    return:
        x_out:[cluster_num - 1, feature_dim]
        batch_out:[cluster_num - 1]

    '''
    index = torch.arange(x.shape[0]).to(device)
    for i in torch.unique(batch):
        index_select = torch.masked_select(index, (batch == i))
        cluster_each = torch.masked_select(cluster, (batch == i))
        x_each = torch.index_select(x, 0, index_select)
        batch_each = torch.masked_select(batch, (batch == i))
        x_each_af, batch_each_af = pool.avg_pool_x(cluster = cluster_each, x = x_each, batch = batch_each, size=size)
        if i == 0:
            x_out = x_each_af
            batch_out = batch_each_af
        else:
            x_out = torch.cat([x_out, x_each_af], dim=0)
            batch_out = torch.cat([batch_out, batch_each_af], dim=0)
    return x_out, batch_out

def extract_pocket(receptor_pdb, ligand_pdb, distance_cutoff=10.0):
    # Load receptor and ligand PDB files
    receptor = mda.Universe(receptor_pdb)
    ligand = mda.Universe(ligand_pdb)
    elements = [
        mda.topology.guessers.guess_atom_element(x)
        for x in receptor.atoms.names
    ]
    receptor.add_TopologyAttr("elements", elements)
    elements2 = [
        mda.topology.guessers.guess_atom_element(x)
        for x in ligand.atoms.names
    ]
    ligand.add_TopologyAttr("elements", elements2)

    nres1 = len(receptor.residues)
    nres2 = len(ligand.residues)
    # Select entire residues within distance_cutoff Å of the ligand
    pocket_res_ids = []
    pocket2_res_ids = []
    flags = np.zeros(nres1)
    flag2s = np.zeros(nres2)
    for i in range(nres1):
        if flags[i] == 0:
            res1 = receptor.residues[i]
            for j in range(nres2):
                res2 = ligand.residues[j]
                dis = np.min(mda.lib.distances.distance_array(res1.atoms.positions, res2.atoms.positions))
                if dis <= distance_cutoff:
                    pocket_res_ids.append(i)
                    flags[i] = 1
                    break
    for i in range(nres2):
        if flag2s[i] == 0:
            res2 = ligand.residues[i]
            for j in range(nres1):
                res1 = receptor.residues[j]
                dis = np.min(mda.lib.distances.distance_array(res1.atoms.positions, res2.atoms.positions))
                if dis <= distance_cutoff:
                    pocket2_res_ids.append(i)
                    flag2s[i] = 1
                    break

    pocket_atoms = []
    for i in pocket_res_ids:
        pocket_atoms.extend(receptor.residues[i].atoms)

    pocket2_atoms = []
    for i in pocket2_res_ids:
        pocket2_atoms.extend(ligand.residues[i].atoms)

    # Convert the list of pocket atoms to an AtomGroup object
    pocket = mda.AtomGroup(pocket_atoms)
    pocket2 = mda.AtomGroup(pocket2_atoms)

    return pocket, pocket2

def parse_dssp_file(dssp_file):
    dssp_data = {}
    with open(dssp_file, 'r') as file:
        for line in file:
            if line.startswith('ASG'):
                try:
                    res_id = int(line[15:20].strip())
                    sec_struct = line[24].strip()
                    dssp_data[res_id] = sec_struct
                except ValueError:
                    continue
    return dssp_data

def compute_dssp_stats(pos, split, sec_features, max_distance=8.0):

    dist_matrix = torch.cdist(pos, pos)
    split_mask = split.unsqueeze(1) != split.unsqueeze(0)
    neighbor_mask = (dist_matrix < max_distance) & split_mask
    interface_mask = neighbor_mask.any(dim=1)
    interface_indices = torch.where(interface_mask)[0]

    stats = {
        'total': get_stats(interface_indices, sec_features, split),
        'ligand': get_stats(interface_indices[split[interface_indices] == 0], sec_features),
        'receptor': get_stats(interface_indices[split[interface_indices] == 1], sec_features)
    }

    return stats

def get_stats(indices, sec_features, split=None):
    if len(indices) == 0:
        return torch.zeros(7)

    num_nodes = torch.tensor([len(indices)], dtype=torch.float)
    dssp_sum = sec_features[indices].sum(dim=0)
    proportions = dssp_sum / len(indices)

    return torch.cat([num_nodes, dssp_sum, proportions])

def one_of_k_encoding(k, possible_values):
    if k not in possible_values:
        raise ValueError(f"{k} is not a valid value in {possible_values}")
    return [k == e for e in possible_values]

def one_of_k_encoding_unk(x, allowable_set):
    if x not in allowable_set:
        x = allowable_set[-1]
    return list(map(lambda s: x == s, allowable_set))

def one_hot_residue(res):
    res_set = ['GLY','ALA','VAL','LEU','ILE','PRO','PHE','TYR','TRP','CYS','MET','SER','THR','LYS','ARG','HIS','ASP','GLU','ASN','GLN', 'Unknown']
    if res not in res_set:
        res = res_set[-1]
    return list(map(lambda s: res == s, res_set))


def get_ca_pos(mol):
    uni = mda.Universe(mol)
    ca_pos = []
    for res in uni.residues:
        try:
            pos = res.atoms.select_atoms("name CA").positions[0]
        except:
            pos = res.atoms.positions.mean(axis=0) # don't has CA atom, use mean positon
        ca_pos.append(pos)
    return torch.from_numpy(np.array(ca_pos))

def get_backbone_pos(mol):
    pos = torch.FloatTensor(mol.GetConformers()[0].GetPositions())
    backbone_atom = ['CA', 'C', 'N']
    select_flag = []
    for atom in mol.GetAtoms():
        atom_name = atom.GetMonomerInfo().GetName()
        if atom_name.strip() in backbone_atom:
            select_flag.append(atom.GetIdx())

    select_flag = torch.from_numpy(np.array(select_flag))
    backbone_pos = torch.FloatTensor(torch.index_select(pos, 0, select_flag))
    return backbone_pos

def get_edge_index(mol, graph):
    for bond in mol.GetBonds():
        i = bond.GetBeginAtomIdx()
        j = bond.GetEndAtomIdx()

        graph.add_edge(i, j)

def get_res_edge_index(mol, graph, res_node_dict):
    for bond in mol.GetBonds():
        i = bond.GetBeginAtom().GetPDBResidueInfo().GetResidueNumber()
        j = bond.GetEndAtom().GetPDBResidueInfo().GetResidueNumber()
        if i != j:
            i0 = res_node_dict[i]
            j0 = res_node_dict[j]
            graph.add_edge(i0,j0)


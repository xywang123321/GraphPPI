import os
import esm
import torch
import argparse
import numpy as np
import pandas as pd
import networkx as nx
from scipy.spatial import distance_matrix
from torch_geometric.data import Data
from torch_geometric.utils import to_networkx
from type import resatomtype, atomtype, atomelement
from utils import *
import warnings
warnings.filterwarnings('ignore')

natomtype = 22

# set cpu
cpu_num = 1
os.environ ['OMP_NUM_THREADS'] = str(cpu_num)
os.environ ['OPENBLAS_NUM_THREADS'] = str(cpu_num)
os.environ ['MKL_NUM_THREADS'] = str(cpu_num)
os.environ ['VECLIB_MAXIMUM_THREADS'] = str(cpu_num)
os.environ ['NUMEXPR_NUM_THREADS'] = str(cpu_num)
torch.set_num_threads(cpu_num)

dssp_to_one_hot = {
    'G': [1, 0, 0],  # Alpha helix
    'H': [1, 0, 0],  # Isolated beta bridge
    'B': [0, 1, 0],  # 3-10 helix
    'E': [0, 1, 0],  # Pi helix
    'T': [0, 0, 1],  # Turn
    'C': [0, 0, 1],  # Bend
    ' ': [0, 0, 1],  # Coil
}

def atom_features(mol, graph):
    atom_ids = np.arange(natomtype) + 1
    for atom in mol.GetAtoms():
        res = atom.GetPDBResidueInfo()
        resn = res.GetResidueName()
        atmn = atom.GetMonomerInfo().GetName()
        atmn = atmn.strip()
        elem = atom.GetSymbol()
        id = resatomtype.get(f'{resn}-{atmn}')
        if id == None:
            id = atomtype.get(atmn)
        if id == None:
            id = atomelement.get(elem)
        if id == None:
            id = 8
        results = one_of_k_encoding_unk(id, atom_ids)
        atom_feats = np.array(results).astype(np.float32)
        res_id = torch.Tensor([res.GetResidueNumber()])
        graph.add_node(atom.GetIdx(), feats=torch.from_numpy(atom_feats), res_id=res_id)

def res_features(mol, graph, res_node_dict):
    nodeIdx = 0
    res0 = ""
    for atom in mol.GetAtoms():
        res = atom.GetPDBResidueInfo()
        resnum = res.GetResidueNumber()
        if resnum != res0:
            results = one_hot_residue(res.GetResidueName())
            resname = res.GetResidueName()
            if results[-1]:
                resname = 'Unknown'
            residue_feats = np.array(results).astype(np.float32)
            res_id = torch.Tensor([res.GetResidueNumber()])
            graph.add_node(nodeIdx, feats=torch.from_numpy(residue_feats), res_id=res_id)
            res_node_dict[res.GetResidueNumber()] = nodeIdx
            nodeIdx = nodeIdx + 1
            res0 = resnum

def mol2graph(mol):
    graph = nx.Graph()
    atom_features(mol, graph)
    get_edge_index(mol, graph)

    graph = graph.to_directed()
    x = torch.stack([feats['feats'] for n, feats in graph.nodes(data=True)])
    res_id = torch.stack([feats['res_id'] for n, feats in graph.nodes(data=True)])

    try:
        edge_index = torch.stack([torch.LongTensor((u, v)) for u, v in graph.edges(data=False)]).T
    except: # no edge
        edge_index = torch.empty((2,0), dtype=torch.int32)

    return x, res_id, edge_index

def mol2graph_res(mol):
    graph = nx.Graph()
    res_node_dict = {}
    res_features(mol, graph, res_node_dict)
    get_res_edge_index(mol, graph, res_node_dict)
    graph = graph.to_directed()
    x = torch.stack([feats['feats'] for n, feats in graph.nodes(data=True)])
    res_id = torch.stack([feats['res_id'] for n, feats in graph.nodes(data=True)])
    try:
        edge_index = torch.stack([torch.LongTensor((u, v)) for u, v in graph.edges(data=False)]).T
    except:
        edge_index = torch.empty((2,0), dtype=torch.int32)
    return x, res_id, edge_index, res_node_dict

def inter_graph(ligand, pocket, distance = 10.):
    atom_num_l = ligand.GetNumAtoms()
    graph_inter = nx.Graph()
    pos_l = ligand.GetConformers()[0].GetPositions()
    pos_p = pocket.GetConformers()[0].GetPositions()
    dis_matrix = distance_matrix(pos_l, pos_p)
    node_idx = np.where(dis_matrix < distance)
    for i, j in zip(node_idx[0], node_idx[1]):
        graph_inter.add_edge(i, j+atom_num_l)

    graph_inter = graph_inter.to_directed()
    try:
        edge_index_inter = torch.stack([torch.LongTensor((u, v)) for u, v in graph_inter.edges(data=False)]).T
    except:
        edge_index_inter = torch.empty((2,0), dtype=torch.int32)

    return edge_index_inter

def inter_graph_res(ligand, pocket, res_node_dict_l, res_node_dict_p, distance = 10.):
    res_num_l = max(res_node_dict_l.values()) + 1 # +1 because from 0
    res_num_p = max(res_node_dict_p.values()) + 1 # +1 because from 0

    graph_inter = nx.Graph()
    pos_l = ligand.GetConformers()[0].GetPositions()
    pos_p = pocket.GetConformers()[0].GetPositions()
    dis_matrix = distance_matrix(pos_l, pos_p)
    node_idx = np.where(dis_matrix < distance)
    for i, j in zip(node_idx[0], node_idx[1]):
        ires = ligand.GetAtomWithIdx(int(i)).GetPDBResidueInfo().GetResidueNumber()
        jres = pocket.GetAtomWithIdx(int(j)).GetPDBResidueInfo().GetResidueNumber()
        i = res_node_dict_l[ires]
        j = res_node_dict_p[jres]
        graph_inter.add_edge(i, j+res_num_l)

    graph_inter = graph_inter.to_directed()
    try:
        edge_index_inter = torch.stack([torch.LongTensor((u, v)) for u, v in graph_inter.edges(data=False)]).T
    except:
        edge_index_inter = torch.empty((2,0), dtype=torch.int32)

    return edge_index_inter

def mols2graph(ligfile, recfile, ligdsspfile, recdsspfile, distance):

    receptorpocket ,ligandpocket = extract_pocket(recfile, ligfile, distance_cutoff=distance)
    pocketrec = receptorpocket.atoms.convert_to("RDKIT", force=True)
    pocketlig = ligandpocket.atoms.convert_to("RDKIT", force=True)
    
    if pocketrec == None:
        print(f"receptor=none") 
    if pocketlig == None:
        print(f"ligand=none")       
   
    if pocketrec == None or pocketlig == None:
        print(f'Generate {distance} complex graph for 1 failed1...')
    
    try: # some errors, such as pocketlig is far away from pocketrec.
        # atom graph

        dssp_data_0 = parse_dssp_file(ligdsspfile) if os.path.exists(ligdsspfile) else {}
        dssp_data_1 = parse_dssp_file(recdsspfile) if os.path.exists(recdsspfile) else {}

        atom_num_l = pocketlig.GetNumAtoms()
        atom_num_p = pocketrec.GetNumAtoms()
        pos_l = torch.FloatTensor(pocketlig.GetConformers()[0].GetPositions())
        pos_p = torch.FloatTensor(pocketrec.GetConformers()[0].GetPositions())
        x_l, res_id_l, edge_index_l = mol2graph(pocketlig)
        x_p, res_id_p, edge_index_p = mol2graph(pocketrec)
    
        res_id = torch.cat([res_id_l, res_id_p], dim=0) # res_id is renum for all chains, lig and rec may be the same, use split to seperate.
        res_id = torch.squeeze(res_id, 1).to(dtype=torch.int32)
        x = torch.cat([x_l, x_p], dim=0)
        edge_index_intra = torch.cat([edge_index_l, edge_index_p+atom_num_l], dim=-1)
        edge_index_inter = inter_graph(pocketlig, pocketrec, distance=distance)
        pos = torch.concat([pos_l, pos_p], dim=0)
        split = torch.cat([torch.zeros((atom_num_l, )), torch.ones((atom_num_p,))], dim=0)
        assert edge_index_intra.shape[-1] != 0
        assert edge_index_inter.shape[-1] != 0
        data = Data(x=x, edge_index_intra=edge_index_intra, edge_index_inter=edge_index_inter, pos=pos, split=split, res_id=res_id)
        # residue graph
        x_l_res, res_id_l_res, edge_index_l_res, res_node_dict_l = mol2graph_res(pocketlig)
        x_p_res, res_id_p_res, edge_index_p_res, res_node_dict_p = mol2graph_res(pocketrec)
        pos_l_ca = get_ca_pos(pocketlig)
        pos_p_ca = get_ca_pos(pocketrec)
        res_num_l = x_l_res.shape[0]
        res_num_p = x_p_res.shape[0]
        res_id = torch.cat([res_id_l_res, res_id_p_res], dim=0) # res_id is renum for all chains, lig and rec may be the same, use split to seperate.
        x = torch.cat([x_l_res, x_p_res], dim=0)
        edge_index_intra = torch.cat([edge_index_l_res, edge_index_p_res+res_num_l], dim=-1)
        edge_index_inter = inter_graph_res(pocketlig, pocketrec, res_node_dict_l, res_node_dict_p, distance=distance)
        pos_ca = torch.concat([pos_l_ca, pos_p_ca], dim=0)
        split = torch.cat([torch.zeros((res_num_l, )), torch.ones((res_num_p,))], dim=0)
        res_index_lig = (res_id_l_res.squeeze() - 1).int()
        res_index_rec = (res_id_p_res.squeeze() - 1).int()


        res_sec_features = []
        for res_id_val, split_val in zip(res_id.numpy().flatten(), split.numpy()):
            dssp_data = dssp_data_0 if split_val == 0 else dssp_data_1
            sec_struct = dssp_data.get(int(res_id_val), ' ')
            res_sec_features.append(dssp_to_one_hot.get(sec_struct, [0,0,1]))
        res_sec_features = torch.tensor(res_sec_features, dtype=torch.float)
        dssp_stats = compute_dssp_stats(pos=pos_ca, split=split, sec_features=res_sec_features)
        res_data = Data(x=x, edge_index_intra=edge_index_intra, edge_index_inter=edge_index_inter,
                        pos=pos_ca, split=split, res_id=res_id)
        res_data.res_index_lig = res_index_lig
        res_data.res_index_rec = res_index_rec
        res_data.dssp_stats = dssp_stats['total']
        res_data.liganddssp = dssp_stats['ligand']
        res_data.receptordssp = dssp_stats['receptor']
        res_data.sec_struct_features = res_sec_features
        data.res_data = res_data
        
    except:
            print(f'Generate {distance} complex graph for 1 failed2...')

    return data

def esm2features(ligfile, recfile, esm_path):
    ligfile_name = ligfile[0:ligfile.rfind('.')]
    recfile_name = recfile[0:recfile.rfind('.')]

    ligfasta = f'{ligfile_name}.fasta'
    recfasta = f'{recfile_name}.fasta'
    
    data = []
    for fasta in [ligfasta, recfasta]:
        file = open(fasta, 'r')
        lines = file.readlines()
        i=1 # row number
        seq = ''
        for line in lines:
            if i > 1: # not the first ">" line
                seq = seq + line.strip()
            i = i + 1
        data.append((fasta, seq))


#    model, alphabet = esm.pretrained.esm2_t33_650M_UR50D()
    model, alphabet = esm.pretrained.esm.pretrained.load_model_and_alphabet(esm_path)
    batch_converter = alphabet.get_batch_converter()
    model.eval()  # disables dropout for deterministic results
    batch_labels, batch_strs, batch_tokens = batch_converter(data)
    batch_lens = (batch_tokens != alphabet.padding_idx).sum(1)

    with torch.no_grad():
        results = model(batch_tokens, repr_layers=[33], return_contacts=True)
    token_representations = results["representations"][33]

    pepesm = token_representations[0, 1 : batch_lens[0] - 1]
    proesm = token_representations[1, 1 : batch_lens[1] - 1]

    return pepesm, proesm

def run(args: argparse.Namespace):
    pepfile = args.pepref_file
    profile = args.rec_file
    distance = args.dis_threshold
    fout = args.fout
    generate_pocket = args.generate_pocket
    pep_pocket_pdb = args.pep_pocket_pdb
    pro_pocket_pdb = args.pro_pocket_pdb

    assert os.path.exists(pepfile)
    assert os.path.exists(profile)

    pepfile_renum = pepfile[0:pepfile.rfind('.')] + '_renum.pdb'
    profile_renum = profile[0:profile.rfind('.')] + '_renum.pdb'
    pepfile_dssp = pepfile[0:pepfile.rfind('.')] + '.dssp'
    profile_dssp = profile[0:profile.rfind('.')] + '.dssp'
    sucflags = np.ones((1), dtype=np.int32)

    pepesm, proesm = esm2features(pepfile=pepfile_renum, profile=profile_renum, esm_path=args.esm2_path)
    data = mols2graph(ligfile=pepfile_renum, recfile=profile_renum, ligdsspfile=pepfile_dssp, recdsspfile=profile_dssp, distance=distance)

def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument('--rec_file', type=str, default='receptor.pdb', help='Receptor pdb file')
    parser.add_argument('--pepref_file', type=str, default='peptide_exp.pdb', help='Peptide reference pdb file')
    parser.add_argument('--dis_threshold', type=int, default=6, help='Inter graph distance threshold')
    parser.add_argument('--fout', type=str, default='list.csv', help='Output file name')
    parser.add_argument('--generate_pocket', action='store_true', help='Whether to generate pocket PDB files')
    parser.add_argument('--pep_pocket_pdb', type=str, help='Path to peptide pocket PDB file')
    parser.add_argument('--pro_pocket_pdb', type=str, help='Path to protein pocket PDB file')
    parser.add_argument('--esm2_path', type=str, default=None, help='Esm2 model path')

    return parser.parse_args()

if __name__ == '__main__':
    params = parse_args()
    print(params)
    run(params)


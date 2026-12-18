import os
import torch
import pandas as pd
import numpy as np

from torch.utils.data import Dataset
from torch_geometric.data import Batch

from pre import *

class GraphDataset_test(Dataset):
    def __init__(self, data_path, config):
        self.config = config
        self.data_path = data_path

        self.ligandfile = os.path.join(data_path, config["ligandfile"])
        self.liganddssp = os.path.splitext(self.ligandfile)[0] + ".dssp"
        self.receptorfile = os.path.join(data_path, config["receptorfile"])
        self.receptordssp = os.path.splitext(self.receptorfile)[0] + ".dssp"

        self.dis_threshold = config["dis_threshold"]

        if config["esm2"]:
            assert config["esm2_path"] != None
            self.ligesm, self.recesm = esm2features(ligfile=self.ligandfile, recfile=self.receptorfile, esm_path=config["esm2_path"])



    def __getitem__(self, idx):

        data = mols2graph(ligfile=self.ligandfile, recfile=self.receptorfile, ligdsspfile=self.liganddssp, recdsspfile=self.receptordssp, distance=self.dis_threshold)

        if self.config["esm2"]:
            lig_esm = torch.index_select(self.ligesm, 0, data.res_data.res_index_lig)            
            rec_esm = torch.index_select(self.recesm, 0, data.res_data.res_index_rec)
            esm2 = torch.cat([lig_esm, rec_esm], dim=0)
            data.res_data.esm2 = esm2

        return data

    def collate_fn(self, batch):
        return Batch.from_data_list(batch)

    def __len__(self):
        return 1


import os
import pandas as pd
import pytorch_lightning as pl
import torch
import torch.nn.functional as F

from model import Predictor

torch.set_printoptions(profile="full")
device = torch.device("cpu")
logk_max = 15.0

class GraphPPModel(pl.LightningModule):

    def __init__(self, config):
        super(GraphPPModel, self).__init__()
        self.save_hyperparameters()
        self.config = config

        self.num_bins = config["num_bins"]
        self.testresout_file =config["testresout_file"]

        self.predictor = Predictor(config)

    def forward(self, batch):
        return self.predictor(batch)

    def test_step(self, batch, batch_idx):

        logk_pred, edge_imp, changeid, edge_pairs = self(batch)

        logk_scores = F.softmax(logk_pred, dim=1)
        index = (torch.arange(self.num_bins) * (logk_max / self.num_bins) + (logk_max / self.num_bins / 2.)).to(device)
        logk_pred = torch.sum(index * logk_scores, dim=-1).item()

        print(f"binding affinity: {logk_pred:.5f}")       

        if self.config["outputres"]:
            self._save_edge_info(
                file_path=self.testresout_file,
                edge_importance=edge_imp,
                changeid=changeid,
                edge_pairs=edge_pairs
            )

    def _save_edge_info(self, file_path, edge_importance, changeid, edge_pairs):
        
        records = []
        for (src_idx, dst_idx), imp in zip(edge_pairs, edge_importance):
            src_res = int(changeid[src_idx].item())
            dst_res = int(changeid[dst_idx].item())
            records.append({
                'protein1_residue': src_res,
                'protein2_residue': dst_res,
                'importance': imp.item()
            })
        
        df = pd.DataFrame(records)
        df.to_csv(
            file_path,
            mode='a',
            header=not os.path.exists(file_path),
            index=False
        )

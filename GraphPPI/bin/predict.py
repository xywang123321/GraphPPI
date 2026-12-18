import os
import argparse
from config import model_config as config
import torch
import pytorch_lightning as pl
from torch.utils.data import DataLoader

from core import GraphPPModel
from data import GraphDataset_test

import warnings
warnings.filterwarnings("ignore")

torch.set_float32_matmul_precision('medium')

def predict(args: argparse.Namespace):
    config["batch_size"] = args.batch_size
    config["ligandfile"] = args.ligandfile
    config["receptorfile"] = args.receptorfile
#    config["test_file"] = args.test_file
    config["outputres"] = args.outputres
    config["testresout_file"] = args.testresout_file
    config["esm2_path"] = args.esm2_path

    model = GraphPPModel(config)

    checkpoint = torch.load(args.pt_path, map_location='cpu', weights_only=False)
    state_dict = checkpoint['state_dict'] if 'state_dict' in checkpoint else checkpoint
    model.load_state_dict(state_dict, strict=True)


    trainer = pl.Trainer(
        enable_progress_bar=False,
        logger=False,
    )
    test_set = GraphDataset_test(args.data_path, config)
    test_dataloader = DataLoader(
        test_set,
        batch_size=args.batch_size,
        collate_fn=test_set.collate_fn,
        shuffle=False,
        num_workers=0,
    )

    result = trainer.test(model, dataloaders=test_dataloader)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--batch_size', type=int, default=1, help='Batch Size for Test')
    parser.add_argument('--data_path', type=str, default='./', help='Data Path')
    parser.add_argument('--pt_path', type=str, default='', help='Model Parameter pt File')
    parser.add_argument('--ligandfile', type=str, default="ligand.pdb", help='ligand PDB File')
    parser.add_argument('--receptorfile', type=str, default="receptor.pdb", help='receptor PDB File')
#    parser.add_argument('--test_file', type=str, default=None, help='Test File')
    parser.add_argument('--outputres', action='store_true', help='Whether to Output Each Residue Contact Confidence')
    parser.add_argument('--testresout_file', type=str, default='score_each.csv', help='Each Residue Contact Test Output File Name')
    parser.add_argument('--esm2_path', type=str, default='./esm/esm2_t33_650M_UR50D.pt', help='Esm2 model path')
    args = parser.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    predict(args)

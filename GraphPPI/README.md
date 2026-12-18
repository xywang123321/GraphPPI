===============================================================================================================================
                                                GraphPPI developed by Huang lab
===============================================================================================================================

Copyright (C) 2025 Xiaoyu Wang, Sheng-You Huang and Huazhong University of Science and Technology Released under
GNU General Public License Version 3

GraphPPI is freely available for academic or non-commercial users.
If you have any questions regarding GraphPPI, please contact us at huangsy@hust.edu.cn

+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++


===============================================================================================================================
                                                About GraphPPI
===============================================================================================================================

The program is developed to predict the binding affinity of protein complexes with 3D structures.
The input structures are processed by a physics-informed graph scoring framework to predict both
the binding affinity and the confidence scores of intermolecular interactions.


===============================================================================================================================
                                                Required Environment
===============================================================================================================================
Phython 3.8 (https://www.python.org).
serveral third-party packages/programs are required as follows.

===============================================================================================================================
                                                Software Requirements
===============================================================================================================================
1. Python package requirements:
     pytorch-lightning (ver. 2.0.0)(https://lightning.ai/pytorch-lightning)
     pytorch (ver. 2.0.0)(https://pytorch.org).
     torch-geometric (ver. 2.3.1)(https://pyg.org/)
     mdanalysis (ver. 2.4.3)(https://www.mdanalysis.org/)
     scipy (ver. 1.10.1)(https://scipy.org/)
     networkx(ver. 3.0)(https://networkx.org/)
     rdkit (ver. 2022.9.5)(https://www.rdkit.org/)
     pandas (https://pandas.pydata.org/)
     numpy (https://www.numpy.org)

2. ESM package and ESM2 pre-trained model for producing ESM2 features.
     fair-esm (ver. 2.0.0)(https://github.com/facebookresearch/esm)
     You may need to download the pretrained model [esm2_t33_650M_UR50D.pt]
     (https://dl.fbaipublicfiles.com/fair-esm/models/esm2_t33_650M_UR50D.pt)
     (https://dl.fbaipublicfiles.com/fair-esm/regression/esm2_t33_650M_UR50D-contact-regression.pt) and set the 'esm2_path' 
     parameter in "GraphPPI.sh".

===============================================================================================================================
                                                How to Install GraphPPI
===============================================================================================================================

The installation of the GraphPPI package is very straightforward. Just download the GraphPPI package and unpacke it like this:

    tar -xzf GraphPPI_1.0.tar.gz
    cd GraphPPI

Then, you will see a shell file named "GraphPPI.sh" that can be used to predict the binding affinity
using a sinlge-line command.

However, in order to run "GraphPPI.sh", the 'GraphPPI_root' and 'activate' parameter should be set in "GraphPPI.sh".


===============================================================================================================================
                                                How to Use GraphPPI
===============================================================================================================================
1. For the environment of GraphPPI, the user can use conda with the environment.yml as follow command:

    conda env create -f environment.yml

the default name of this enviroment is 'Graphppi_env', the user can change the name in the environment.yml file.
In addition, the user should change the name of Graphppi_env in the "GraphPPI.sh".


2. Running GraphPPI is very straightforward and can be as simple as this

    GraphPPI.sh protein1.pdb protein2.pdb

Where 'protein1.pdb' and 'protein2.pdb' are the two input PDB files representing protein or peptide structures, the prediction 
results will be displayed directly.
For detailed information of GraphPPI, just type "GraphPPI.sh" to show the usage as follows.


USAGE: GraphPPI.sh protein1.pdb protein2.pdb [options]

Descriptions:
    protein1.pdb  : input, the file of protein or peptide(pdb file)
    protein2.pdb  : input, the file of protein or peptide(pdb file)
    -each         : flag to output each residue interaction confidence score, default --> False
    -outeach      : the output filename of predicted each confidence score, default --> score_each.csv

===============================================================================================================================
                                                Examples
===============================================================================================================================
Here is a demo to run GraphPPI in example/1aqc:

1. Just output the binding affinity of peotein and peptide.

    GraphPPI.sh example/1aqc/protein.pdb example/1aqc/peptide.pdb

The output looks like this

binding affinity: 5.77836

2. Need to output both binding affinity and interaction confidence score of the protein residue pairs.

    GraphPPI.sh example/1aqc/protein.pdb example/1aqc/peptide.pdb -each (-outeach score_each.csv)

The predicted residue pair interaction confidence scores are saved in score_each.csv, and the output file looks like this

protein1_residue,protein2_residue,importance
19:A,7:A,1.5129966735839844
20:A,7:A,1.5106534957885742
21:A,7:A,1.5197827816009521
21:A,3:A,2.006842613220215
22:A,3:A,2.0550034046173096
22:A,7:A,1.575498342514038
22:A,8:A,1.2819830179214478
23:A,3:A,2.2972824573516846
......

The "protein1_residue" and "protein2_residue" column represents the residue_id:chain_id based on the user-input pdb files.
The "importance" column represents the predicted interaction confidence score predicted by GraphPPI.




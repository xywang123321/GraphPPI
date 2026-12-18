#!/bin/bash


export GraphPPI_root="/home/xywang/data/GraphPPI/261017/GraphPPI"
export esm2_path="/home/xywang/data/GraphPPI/test/esm/esm2_t33_650M_UR50D.pt"
export activate="/home/xywang/data/miniconda3/bin/activate"
export GraphPPI_env="Graphppi_env"

. $activate $GraphPPI_env

# -----------------------------------------------------------------------------------------------------------------------------
# command args
if [ $# -lt 2 ];then
    echo ""
    echo "USAGE: `basename $0` protein1.pdb protein2.pdb [options]"
    echo ""
    echo "Descriptions:"
    echo "    protein1.pdb  : input, the file of protein or peptide(pdb file)"
    echo "    protein2.pdb  : input, the file of protein or peptide(pdb file)"
    echo "    -each         : flag to output each residue interaction confidence score, default --> False"
    echo "    -outeach      : the output filename of predicted each confidence score, default --> score_each.csv"
    echo ""
        exit 1
fi


lig=$1
rec=$2
outeach=False
fouteach=score_each.csv
pt=$GraphPPI_root/ckpt/model_param.pt

cdir=$(pwd)
tmpdir=$(mktemp -d)
cd $tmpdir

id=$$

ln -s $cdir/$1 lig${id}.pdb
ln -s $cdir/$2 rec${id}.pdb

while [ $# -gt 2 ];do
    case $3 in

    -pt)
        shift
        pt=$3;;
    -each)
        outeach=True;;
    -outeach)
        shift
        fouteach=$3;;
    *)
        echo " ERROR: wrong command argument \"$3\" !!"
        echo " Type \"$0\" for help !!"
        exit 2;;
    esac
    shift
done

start_time=$(date +%s)

id=$$
$GraphPPI_root/bin/renumm.awk lig${id}.pdb | $GraphPPI_root/bin/cleanpdb.awk > lig_renum${id}.pdb
$GraphPPI_root/bin/renumm.awk rec${id}.pdb | $GraphPPI_root/bin/cleanpdb.awk > rec_renum${id}.pdb
$GraphPPI_root/bin/getseq.awk lig_renum${id}.pdb > lig_renum${id}.fasta
$GraphPPI_root/bin/getseq.awk rec_renum${id}.pdb > rec_renum${id}.fasta
$GraphPPI_root/bin/stride lig_renum${id}.pdb > lig_renum${id}.dssp
$GraphPPI_root/bin/stride rec_renum${id}.pdb > rec_renum${id}.dssp

lig_ori=lig${id}.pdb
rec_ori=rec${id}.pdb

lig=lig_renum${id}.pdb
rec=rec_renum${id}.pdb

if [ $outeach == "True" ];then
    python $GraphPPI_root/bin/predict.py --data_path . --pt_path $pt --ligandfile $lig --receptorfile $rec --outputres --testresout_file tmp_each.csv --esm2_path $esm2_path

    awk 'BEGIN{OFS=","}FNR==1{n=0;}
    ARGIND==1{s=substr($0,18,10);
        if(substr($1,1,4)=="ATOM"||substr($1,1,6)=="HETATM"){
                if(s!=s0)n++;
                pnum[n]=substr($0,23,5)":"substr($0,22,1);
                gsub(" ","",pnum[n]);
                pres[n]=substr($0,18,3);
                s0=s;
        }
    }

    ARGIND==2{s=substr($0,18,10);
        if(substr($1,1,4)=="ATOM"||substr($1,1,6)=="HETATM"){
                if(s!=s0)n++;
                k=substr($0,23,5)
                gsub(" ","",k);
                prenum[k]=n;
                s0=s;
        }
    }

    ARGIND==3{s=substr($0,18,10);
        if(substr($1,1,4)=="ATOM"||substr($1,1,6)=="HETATM"){
                if(s!=s0)n++;
                num[n]=substr($0,23,5)":"substr($0,22,1);
                gsub(" ","",num[n]);
                res[n]=substr($0,18,3);
                s0=s;
        }
        if($1=="ENDMDL")nextfile;
    }

    ARGIND==4{s=substr($0,18,10);
        if(substr($1,1,4)=="ATOM"||substr($1,1,6)=="HETATM"){
                if(s!=s0)n++;
                k=substr($0,23,5)
                gsub(" ","",k);
                renum[k]=n;
                s0=s;
        }
        if($1=="ENDMDL")nextfile;
    }

    ARGIND==5{if(FNR>1){
            split($0,a,",");
#            print "ori", a[1],a[2],a[3];
            print pnum[prenum[a[1]]],num[renum[a[2]]],a[3];
        }
        else {print};
    }' $lig_ori $lig $rec_ori $rec tmp_each.csv > $fouteach

    mv -f $fouteach $cdir 2>/dev/null
else
    python $GraphPPI_root/bin/predict.py --data_path . --pt_path $pt --ligandfile $lig --receptorfile $rec --esm2_path $esm2_path
fi

cd - >/dev/null
rm -rf $tmpdir

end_time=$(date +%s)
echo predicting time $(($end_time - $start_time))

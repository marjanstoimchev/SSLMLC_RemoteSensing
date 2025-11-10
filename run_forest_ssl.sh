#!/bin/bash

echo "dir: $1"

datasets=("MLRSNet")
methods=("RForest")
model_types=("deit-base")
seeds=("0" "1" "42")
n_labeled=("1" "5" "10" "25")
learning_settings=("ssl")

for dataset in ${datasets[@]}
do
    for method in ${methods[@]}
    do
        for mt in ${model_types[@]}
        do
            for seed in ${seeds[@]}
            do
                for N in ${n_labeled[@]}    	
	            do
                    for ls in ${learning_settings[@]}
	                do
	                printf '\n\n\n\n\n\n\n'
                    echo "---------------------------------------------------------"
                    echo "----------------------Processing -------------------------"
                    echo "---------------------------------------------------------"
                    echo "DATASET: $dataset, METHOD: $method, MODEL TYPE: $mt, SEED: $seed , PERCENTAGE LABELED: $N, LEARNING SETTING: $ls"
	                echo "---------------------------------------------------------"
                    cd /home/ms3733/semi_supervised_learning/$1/$method/$dataset/$mt/fraction_$N/seed_$seed/$ls/
                    echo $PWD
	                java -jar -jar ../../../../../../../../Clus_plus/clus-2.12.8-deps.jar -ssl -forest features.s 2>> log_forest_$ls.txt &
                    done
	            done
            done
        done
    done
done




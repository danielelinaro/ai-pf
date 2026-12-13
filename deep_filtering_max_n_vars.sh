#!/bin/bash

python3 -c "import torch" 2> /dev/null
if [ $? -eq 1 ] ; then
    echo "Cannot import torch: activate the appropriate virtual environment."
    exit 1
fi

maxnvars=12
nreps=3
ncores=14
config="config/deep_filtering_config.json"
config="config/mlp_config.json"

for nvars in `seq $maxnvars` ; do
    outconfig="${config%.json}_tmp.json"
    outconfig=$( basename $outconfig )
    sed -r 's/"max_n_vars": [0-9]+/"max_n_vars": '$nvars'/' $config > $outconfig
    for rep in `seq $nreps` ; do
	logfile="training_mlp_${nvars}_${rep}.log"
	python3 train_deep_filtering_regressor_mlp.py --max-cores $ncores --mlp-only \
		-o experiments/mlp/uniform/multiple_taus_sigmas/max_n_vars \
		$outconfig >$logfile 2>&1 &
	sleep 3
    done
    wait
done

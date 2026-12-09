#!/bin/bash

export OPENBLAS_NUM_THREADS=1
N=50
#datadir="data/Sardinia/SM_configs_from_data"
#fname="V2020_Rete_Sardegna_2021_06_03cr_AC_TF_-6.0_2.0_${N}.npz"
#config="config/filter_OU_config.json"
datadir="data/Sardinia/SM_configs_from_data/stoch_loads_no_GFM"
fname="Sardegna_stoch_loads_no_GFM_TF_-6.0_2.0_${N}.npz"
config="config/filter_OU_inputs_config.json"

# First version of the paper that eventually was presented at
# ELECTRIMACS 2026: do not use!
datadirs=("004" "007" "017" "018" "041" "061" "062" "071" "092" "094"
	  "102" "103" "137" "140" "143" "156" "157" "164" "170" "174"
	  "184" "196" "198" "217" "224" "253" "256" "271" "273" "288"
	  "312" "314" "322" "327" "332" "333" "334")
# configurations that appear for more than 0.5% of the time
datadirs=("001" "003" "004" "010" "012" "013" "014" "016" "022" "024"
	  "029" "030" "032" "034" "042" "045" "058" "059" "061" "063"
	  "095" "130" "137" "143" "146" "225" "227" "236" "237" "238"
	  "240" "242" "246" "247" "248" "249" "250" "269")
# configurations that appear for more than 0.2% of the time
# but less than 0.5%
#datadirs=("084" "085" "090" "108" "136" "149" "160" "188" "206" "215"
#	  "216" "219" "233" "239" "243" "244" "256" "257" "262" "271"
#	  "277" "292" "293" "308" "340")

#datadirs=("001" "003" "004" "010" "012" "013" "014" "016" "022" "024"
#	  "029" "030" "032" "034" "042" "045" "058" "059" "061" "063"
#	  "095" "130" "137" "143" "146" "225" "227" "236" "237" "238"
#	  "240" "242" "246" "247" "248" "249" "250" "269"
#	  "084" "085" "090" "108" "136" "149" "160" "188" "206" "215"
#	  "216" "219" "233" "239" "243" "244" "256" "257" "262" "271"
#	  "277" "292" "293" "308" "340")

maxcores=21

### DATASET
tend=10800
ncores=0
# cut-off = 1 / (2 * pi * tau)
# TAU   CUT-OFF
#==============
# 0.005 31.8310
# 0.01  15.9155
# 0.015 10.6103
# 0.02  7.9577
# 0.03  5.3052
# 0.04  3.9789
# 0.05  3.1831
# 0.1   1.5915
# 0.2   0.7958
#taus=(0.01 0.015 0.02 0.03 0.04 0.05 0.1 0.2)
taus=(0.01 0.02 0.05)
std=2
train="yes"
for tau in ${taus[@]} ; do
    for dir in ${datadirs[@]} ; do
	datafile="${datadir}/${dir}/${fname}"
	echo "Using TF's from ${datafile}..."
	suffix="tau_${tau}_std_${std}"
	if [ "$train" = "no" ] ; then
	    suffix="${suffix}_test"
	fi
	python3 filter_OU_inputs.py --suffix $suffix --tend $tend --tau $tau \
		--data-file $datafile $config >${datadir}/${dir}/data.log 2>&1 &
	sleep 1
	let ncores=ncores+1
	if [ $ncores -ge $maxcores ] ; then
	    ncores=0
	    wait
	fi
    done
done
wait
exit 0

### TRAINING SET
trainingset=1
tend=43200
if [ $trainingset -eq 1 ] ; then
    echo "====================== TRAINING SET ======================"
    ncores=0
    for dir in ${datadirs[@]} ; do
	datafile="${datadir}/${dir}/${fname}"
	echo "Using TF's from ${datafile}..."
	python3 filter_OU_inputs.py --suffix training_set --tend $tend \
		--data-file $datafile $config >${datadir}/${dir}/training_set.log 2>&1 &
	sleep 1
	let ncores=ncores+1
	if [ $ncores -ge $maxcores ] ; then
	    ncores=0
	    wait
	fi
    done
    wait
fi

### TEST AND VALIDATION SETS
echo "====================== TEST AND VALIDATION SETS ======================"
ncores=0
tend=7200
for dir in ${datadirs[@]} ; do
    datafile="${datadir}/${dir}/${fname}"
    echo "Using TF's from $datafile..."
    python3 filter_OU_inputs.py --suffix test_set --tend $tend \
	    --data-file $datafile $config >${datadir}/${dir}/test_set.log 2>&1 &
    sleep 1
    let ncores=ncores+1
    python3 filter_OU_inputs.py --suffix validation_set --tend $tend \
	    --data-file $datafile $config >${datadir}/${dir}/validation_set.log 2>&1 &
    sleep 1
    let ncores=ncores+1
    if [ $ncores -ge $maxcores ] ; then
	ncores=0
	wait
    fi
done
wait

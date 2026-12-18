#!/bin/bash

basedir="data/Sardinia/SM_configs_from_data/stoch_loads_no_GFM"
outfile="MAX_EIG.txt"
thresh=1e-5

for d in $basedir/* ; do
    if [ -f $d/UNIQUE_SM_CONFIG ] ; then
	eig=$( python3 max_eig.py $d )
	if [ $? -eq 0 ] ; then
	    unstable=$( echo "$eig > $thresh" | bc -l )
	    base=$( basename $d )
	    echo -n "$base $eig"
	    if [ $unstable -eq 1 ] ; then
		echo " *"
	    else
		echo ""
	    fi
	    echo "$eig" > $d/$outfile
	fi
    fi
done

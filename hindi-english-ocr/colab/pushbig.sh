# groups in order of importance, each unpacked as soon as it lands
g(){ t=$1; shift; F=""; for n in "$@"; do [ -f data/shards/$n.json ] && F="$F data/shards/$n.bin data/shards/$n.npz data/shards/$n.json"; done; for k in 1 2 3; do o=$(bash colab/push2.sh big $t $F 2>&1); echo "$(date +%T) $t: $o" | tr '\n' ' ' | tail -c 300; echo; echo "$o" | grep -q data/shards && return; done; }
s(){ ls data/shards/$1*.json | xargs -n1 basename | sed 's/.json//'; }
g r1 mozhi str12 gnhk iam_tr hiw_00 hiw_01 hiw_02 hiw_03; g s1 syn_000 syn_001 syn_002 syn_003; g r2 $(s imgur) hiw_04 hiw_05; g s2 syn_004 syn_005 syn_006 syn_007; g r3 $(s hel) ; g r4 hiw_06 hiw_07 hiw_08 hiw_09 hiw_10 hiw_11; g s3 syn_008 syn_009 syn_010 syn_011 syn_012; g s4 syn_013 syn_014 syn_015 syn_016 syn_017 syn_018; echo ALLPUSHED
g w $(s wild) $(s notes); echo ALLPUSHED2

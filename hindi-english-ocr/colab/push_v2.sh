# push_v2.sh SESSION : new data first (about a minute, training starts then), the older sets follow while the GPU is already working
cd /home/user/ocr; S=$1
g(){ t=$1; d=$2; shift 2; rm -rf /tmp/claude-0/s/202613888399/scratchpad/st_$t; mkdir -p /tmp/claude-0/s/202613888399/scratchpad/st_$t/data/shards; for n in "$@"; do for e in bin npz json cut.json; do [ -f $d/$n.$e ] && ln -f $d/$n.$e /tmp/claude-0/s/202613888399/scratchpad/st_$t/data/shards/$n.$e; done; done
 for k in 1 2 3; do o=$(cd /tmp/claude-0/s/202613888399/scratchpad/st_$t && T0=/home/user/ocr && bash -c "cd $T0; bash colab/push3.sh $S $t /tmp/claude-0/s/202613888399/scratchpad/st_$t" 2>&1); echo "$(date +%T) $t: $o" | tr '\n' ' ' | tail -c 260; echo; echo "$o" | grep -q data/shards && break; done; rm -rf /tmp/claude-0/s/202613888399/scratchpad/st_$t; }
l(){ ls $1/$2*.npz | xargs -n1 basename | sed 's/.npz//'; }
[ -f private/shards/mybill_t.npz ] && g mine private/shards mybill_t            # the user's bills: only to the user's own Colab machine
g v2a data/hold6 $(l data/hold6 pagehi) $(l data/hold6 pageen) $(l data/hold6 pagemessy) $(l data/hold6 selfhi) $(l data/hold6 selfen) $(l data/hold6 nep_) $(l data/hold6 inwt); echo FIRSTDATA
g v2b data/hold6 $(l data/hold6 billt) $(l data/hold6 numt) forms_0
g o1 data/shards gnhk iam_tr mozhi str12 $(l data/shards wild_a); g o2 data/shards hiw_00 hiw_01 hiw_02 hiw_03 $(l data/shards notes); g h3 data/hold3 bent_t1 bent_t2 bent_t3 cvl_0 cvl_1 rcptt_0 rcptt_1 rcptt_2; g h4 data/hold4 short_0
g o3 data/shards $(l data/shards wild_b); g o4 data/shards syn_000 syn_001 syn_002 syn_003 syn_004 syn_005; g o5 data/shards $(l data/shards imgur); g o6 data/shards $(l data/shards hel_ata); g o7 data/shards hiw_04 hiw_05 hiw_06 hiw_07 hiw_08 hiw_09 hiw_10 hiw_11; g o8 data/shards syn_006 syn_007 syn_008 syn_009 syn_010 syn_011 syn_012 syn_013; echo ALLPUSHED

# waiteval.sh RUN K : wait until the run has K test results (or has ended), then show them
r=$1; while sleep 30; do n=$(grep -ac EVAL runs/$r/log.txt 2>/dev/null); [ "${n:-0}" -ge $2 ] && break; [ -f runs/$r/ended ] && break; [ $((++k)) -gt 230 ] && break; done; grep -a EVAL runs/$r/log.txt | cut -c1-900; grep -a loss runs/$r/log.txt | tail -n 1; tail -n 1 logs/guard_v2.log

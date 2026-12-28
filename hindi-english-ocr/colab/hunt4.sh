# hunt4.sh MIN : look for a faster machine (A100, else G4) while 'big' keeps working. Named 'fast', stops itself after MIN unless re-armed.
C="colab --auth adc"; end=$((SECONDS+${HUNT:-7000})); export COLAB_CLI_ASSIGN_RETRIES=0; k=0
while [ $SECONDS -lt $end ]; do g=$([ $((k%3)) = 2 ] && echo G4 || echo A100); k=$((k+1)); o=$(timeout 170 $C new -s fast --gpu $g 2>&1)
 if timeout 60 $C sessions 2>/dev/null | grep -q fast; then nohup setsid bash -c "sleep $(($1*60)); colab --auth adc stop -s fast" >/dev/null 2>&1 & echo "GOT $g $(date +%T)"; $C usage; exit 0; fi
 n=$(timeout 60 $C usage 2>/dev/null | grep -oP 'Active assignments: \K\d+'); [ "${n:-1}" -gt 1 ] && { echo "a second machine is on, started in the browser"; $C sessions; exit 0; }
 [ $((k%8)) = 1 ] && echo "$(date +%T) $g: $(echo "$o" | grep -oE 'HTTP [0-9]+|[0-9]{3} [A-Z][a-z]+ [A-Z][a-z]+|[Tt]oo many[^.]*|[Qq]uota[^.]*' | head -1)"; sleep 25; done; echo TIMEOUT

# snaps.sh RUN : keeps a copy of the averaged weights every 9 minutes, for averaging later
while sleep 540; do [ -f /content/$1/ema.pt ] && cp /content/$1/ema.pt /content/$1/snap_$(date +%H%M).pt; done

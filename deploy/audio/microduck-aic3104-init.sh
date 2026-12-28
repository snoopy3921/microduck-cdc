#!/bin/bash
# TLV320AIC3104 mixer levels, the same as the image's /usr/local/bin/aic3104-init.sh, faster:
# no fixed "sleep 2" (the loop below already waits for the card), and all levels in one amixer
# batch instead of 25 amixer processes (about 1.2 s). Installed by deploy/boot-speed.sh.
for i in $(seq 1 60); do
    if amixer -c aic3104 info >/dev/null 2>&1; then
        amixer -q -c aic3104 -s <<'LEVELS'
cset name='PCM Playback Volume' 127,127
cset name='Line DAC Playback Volume' 118,118
cset name='Line Playback Switch' on,on
cset name='Line Playback Volume' 9,9
sset 'Right PGA Mixer Mic3R' on
sset 'Left PGA Mixer Mic3R' off
sset 'Left PGA Mixer Mic3L' off
sset 'Right PGA Mixer Mic3L' off
sset 'Right PGA Mixer Line1R' off
sset 'Right PGA Mixer Line1L' off
sset 'Left PGA Mixer Line1R' off
sset 'Left PGA Mixer Line1L' off
sset 'Right PGA Mixer Line2R' off
cset name='PGA Capture Switch' on,on
cset name='PGA Capture Volume' 60,60
LEVELS
        echo "TLV320AIC3104 mixer levels set after $i tries"
        exit 0
    fi
    sleep 0.25
done
echo "TLV320AIC3104 card not found" >&2
exit 1

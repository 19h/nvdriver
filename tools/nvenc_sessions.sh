#!/bin/bash
# How many h264_nvenc encodes run at the same time: starts STREAMS identical 720p encodes in real time, so that all
# of them hold their session together, then decodes each output on the CPU and compares the frames.
#   bash tools/nvenc_sessions.sh STREAMS OUTDIR
# Prints one line, "nvenc: N of STREAMS simultaneous encodes complete, D distinct output(s)". Exit status: 0 when at
# least one stream completed and the outputs are identical, 124 or 137 on timeout, 1 otherwise.
set -u -o pipefail
streams=${1:?streams} out=${2:?output directory}
seconds=8 rate=30
mkdir -p "$out" || exit 1
pids=()
for i in $(seq "$streams"); do
    timeout --foreground -k 5 60 ffmpeg -nostdin -hide_banner -loglevel error -re -f lavfi -i "testsrc2=size=1280x720:rate=$rate" \
        -t "$seconds" -c:v h264_nvenc -f h264 -y "$out/$i.h264" 2> "$out/$i.err" &
    pids+=($!)
done
timed_out=0
collect() {
    local rc
    wait "$1" && return 0
    rc=$?
    case "$rc" in 124|137) timed_out=$rc ;; esac
    return 1
}
ok=()
for i in $(seq "$streams"); do
    collect "${pids[$((i - 1))]}" && ok+=("$i")
done
decode() { # decode STREAM: the MD5 of its decoded frames, when the decoder succeeded and all of them are there
    timeout --foreground -k 5 60 ffmpeg -nostdin -hide_banner -loglevel error -i "$out/$1.h264" -f framemd5 - 2>> "$out/$1.err" \
        | grep -v '^#' > "$out/$1.frames" || {
        local rc=${PIPESTATUS[0]}
        return "$((rc ? rc : 1))"
    }
    [ "$(wc -l < "$out/$1.frames")" -eq $((seconds * rate)) ] && md5sum < "$out/$1.frames"
}
pids=()
for i in "${ok[@]}"; do
    decode "$i" > "$out/$i.md5" &
    pids+=($!)
done
digests=()
for i in "${!ok[@]}"; do
    collect "${pids[i]}" && digests+=("$out/${ok[i]}.md5")
done
complete=${#digests[@]}
distinct=$(sort -u -- "${digests[@]}" </dev/null | grep -c .)
echo "nvenc: $complete of $streams simultaneous encodes complete, $distinct distinct output(s)"
[ "$timed_out" -eq 0 ] || exit "$timed_out"
[ "$complete" -gt 0 ] && [ "$distinct" -eq 1 ]

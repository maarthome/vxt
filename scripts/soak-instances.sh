#!/usr/bin/env bash
# Runs N copies of the cpu_soak example at once, as N plugin instances would run in one host, and
# prints one Markdown table row per instance count.
#
# Usage: scripts/soak-instances.sh <package.zip> <work-dir> "<counts>" [seconds-per-case] [warm-up-seconds]
#   counts: instance counts to run in turn, e.g. "1 10 20 50 100"
#
# Build the runner first (from crates/plugin):
#   cargo build --release --features profiling --example cpu_soak
# Set CPU_SOAK to use another binary, and SH4_JIT_BACKEND to pick the JIT's code generator.
#
# Each instance gets its own copy of one boot snapshot (an APFS clone on macOS, so it costs no
# disk), boots from it, warms up, then measures idle, playing and editor-open. A row gives, per case,
# the mean CPU of one instance (share of one core), the total in cores, and how many instances had
# underruns; the last column is the peak resident memory of all instances together, which reads low
# once the system compresses memory under pressure. The work directory holds boot snapshots of the
# OS: keep it out of the repository.

set -euo pipefail

if [ $# -lt 3 ]; then
  sed -n '2,6p' "$0" >&2
  exit 2
fi
zip=$1 work=$2 counts=$3 seconds=${4:-30} warm=${5:-10}
here=$(cd "$(dirname "$0")/.." && pwd)
soak=${CPU_SOAK:-$here/crates/plugin/target/release/examples/cpu_soak}
mkdir -p "$work"

clone() {
  rm -rf "$2"
  cp -cR "$1" "$2" 2>/dev/null || cp -R "$1" "$2"
}

# One boot from the package writes the snapshot every instance starts from.
if [ ! -d "$work/base" ]; then
  "$soak" "$zip" "$work/base" 1 0 > "$work/base.log"
fi

echo "| Instances | Idle, per instance | Playing, per instance | Playing, total | Editor open, per instance | Instances with underruns | Peak resident memory |"
echo "|---:|---:|---:|---:|---:|---:|---:|"
for n in $counts; do
  run="$work/n$n"
  mkdir -p "$run"
  pids=()
  for i in $(seq 1 "$n"); do
    clone "$work/base" "$run/cache$i"
  done
  for i in $(seq 1 "$n"); do
    "$soak" "$zip" "$run/cache$i" "$seconds" "$warm" > "$run/out$i.txt" 2>&1 &
    pids+=("$!")
  done
  peak=0
  while kill -0 "${pids[@]}" 2>/dev/null; do
    rss=$(ps -o rss= -p "$(IFS=,; echo "${pids[*]}")" 2>/dev/null | awk '{s += $1} END {print s + 0}')
    [ "$rss" -gt "$peak" ] && peak=$rss
    sleep 2
  done
  wait "${pids[@]}" || true
  # A case line reads: process cpu <cpu> %  worker busy <busy> %  underrun frames <frames>  produced <a> / <b>
  cat "$run"/out*.txt | awk -v n="$n" -v peak="$peak" '
    /^(idle|playing|editor open|host stopped)$/ { c = $0; next }
    /process cpu/ && c != "host stopped" {
      cpu[c] += $3; k[c]++
      if ($11 > 0) bad[c]++
    }
    END {
      under = bad["idle"] + 0
      if (bad["playing"] > under) under = bad["playing"]
      if (bad["editor open"] > under) under = bad["editor open"]
      printf "| %d | %.1f %% | %.1f %% | %.2f cores | %.1f %% | %d of %d | %.1f GB |\n",
        n, cpu["idle"] / k["idle"], cpu["playing"] / k["playing"], cpu["playing"] / 100,
        cpu["editor open"] / k["editor open"], under, n, peak / 1048576
    }'
  rm -rf "$run"/cache*
done

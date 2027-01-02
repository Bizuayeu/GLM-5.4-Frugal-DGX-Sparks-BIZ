#!/usr/bin/env bash
# The three machines, from any machine with SSH to them: cluster.sh SITE_ENV check | start | status | stop
# check   every machine has the same engine, settings, key and weights, is not in use, and has the memory free
# start   check, then the three ranks at once; waits until rank 0 answers and prints where
# status  each rank's engine, its memory, and whether rank 0 answers
# stop    rank 0 first (the others leave when it does), then any rank left
# Logs: CHECKOUT/state/logs/rank-R.log on each machine.
set -euo pipefail
[ $# = 2 ] || { echo "usage: cluster.sh SITE_ENV check | start | status | stop" >&2; exit 2; }
[ -f "$1" ] || { echo "cluster.sh: no site file $1: copy examples/site.env and edit it" >&2; exit 2; }
unset HOST   # some shells export one of their own
# shellcheck source=/dev/null
. "$1"
: "${HOSTS:?the site file must set HOSTS}" "${CHECKOUT:?the site file must set CHECKOUT}"
read -r -a H <<< "$HOSTS"
[ ${#H[@]} = 3 ] || { echo "cluster.sh: HOSTS names ${#H[@]} machines, not 3" >&2; exit 2; }
SSH=${SSH:-ssh -o BatchMode=yes -o ConnectTimeout=20}
NEED_GIB=${NEED_GIB:-$((116 - (1048576 - ${CONTEXT:-1048576}) / 104410))}   # available before a start: 116 with a million tokens of cache, 1 less for each 104,410 tokens (10,284 bytes each)
on() { $SSH "${H[$1]}" "cd $CHECKOUT && $2" < /dev/null; }
ranks() { on "$1" "pgrep -of '[s]cripts/serve.sh $1 state/site.env' | wc -l"; }   # 1 or 0: this recipe's own, no other engine, and not serve.sh's children
[ "${HOST:=127.0.0.1}" != 0.0.0.0 ] || HOST=127.0.0.1
url="http://$HOST:${PORT:-8080}"
answers() { on 0 "curl -sf -m 5 -o /dev/null $url/health" 2> /dev/null; }   # the one page that asks for no key

# What must be the same on all three: small files by content, the weights by name and size. It expands there, not here
# shellcheck disable=SC2016
print_same='sha256sum state/engine/tensorfold-native state/engine/libnccl.so.2 state/rank.key state/site.env config/tp3.env scripts/serve.sh; . state/site.env; for d in "$CHECKPOINT" ${DRAFTER:+"$DRAFTER"}; do find -L "$d" -maxdepth 1 -type f ! -name "*.md" -printf "%f %s\n" | sort; done'
check() {
  # shellcheck disable=SC1007
  local r bad=0 got first= free apps
  for r in 0 1 2; do
    got=$(on "$r" "$print_same" 2>&1) || { echo "rank $r ${H[$r]}: $(tail -n 1 <<< "$got")"; bad=1; continue; }
    [ -n "$first" ] || first=$got
    if [ "$got" != "$first" ]; then
      echo "rank $r ${H[$r]} differs from rank 0:"
      diff <(echo "$first") <(echo "$got") | sed 's/^/   /' | head -n 6 || true   # diff's 1 would end the check before the other machines
      bad=1
    fi
    free=$(on "$r" "awk '/^MemAvailable/ { print int(\$2 / 1048576) }' /proc/meminfo")
    apps=$(on "$r" "nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l")
    echo "rank $r ${H[$r]}: $free GiB available, $apps processes on the GPU"
    [ "$free" -ge "$NEED_GIB" ] || { echo "   a start needs $NEED_GIB GiB available: stop other programs first"; bad=1; }
    [ "$apps" = 0 ] || { echo "   the GPU is in use"; bad=1; }
  done
  return $bad
}
logs() { local r; for r in 0 1 2; do echo "== rank $r"; on "$r" "grep -v 'NCCL INFO' state/logs/rank-$r.log | tail -n 15" || true; done; }

case $2 in
check) check ;;
start)
  check || exit 1
  for r in 2 1 0; do
    on "$r" "mkdir -p state/logs && (setsid nohup bash scripts/serve.sh $r state/site.env > state/logs/rank-$r.log 2>&1 < /dev/null &)"
  done
  began=$(date +%s)
  while [ $(($(date +%s) - began)) -lt "${START_S:-1800}" ]; do
    sleep "${NAP:-10}"
    for r in 0 1 2; do
      if [ "$(ranks "$r")" = 0 ]; then
        echo "rank $r ${H[$r]} is gone"
        logs
        exit 1
      fi
    done
    if answers; then
      echo "ready after $(($(date +%s) - began)) s: $url/v1 on ${H[0]}"
      exit 0
    fi
  done
  echo "no answer from rank 0 in ${START_S:-1800} s"
  logs
  exit 1 ;;
status)
  for r in 0 1 2; do
    echo "rank $r ${H[$r]}: $(ranks "$r") rank(s) running, $(on "$r" "awk '/^MemAvailable/ { print int(\$2 / 1048576) }' /proc/meminfo") GiB available"
  done
  if answers; then echo "rank 0 answers"; else echo "rank 0 does not answer"; exit 1; fi ;;
stop)
  for r in 0 1 2; do
    # shellcheck disable=SC2034
    for try in 1 2; do
      for _ in $(seq 1 $((r == 0 ? 1 : 10))); do [ "$(ranks "$r")" != 0 ] || break; sleep "${TICK:-1}"; done   # ranks 1 and 2 leave when rank 0 does
      [ "$(ranks "$r")" != 0 ] || break
      on "$r" "pkill -TERM -f '[s]cripts/serve.sh $r state/site.env' || true"
      for _ in $(seq 1 30); do [ "$(ranks "$r")" != 0 ] || break; sleep "${TICK:-1}"; done
    done
    left=$(ranks "$r")
    [ "$left" = 0 ] || on "$r" "systemctl --user kill --signal=KILL glm54-frugal-r$r.scope || true"
    echo "rank $r ${H[$r]}: stopped$([ "$left" = 0 ] || echo ', by force')"
  done ;;
*) echo "cluster.sh: check, start, status or stop, not '$2'" >&2; exit 2 ;;
esac

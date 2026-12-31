#!/usr/bin/env bash
# One rank, on its own GB10: serve.sh RANK SITE_ENV [more `tensorfold-native serve` arguments]
# RANK is 0, 1 or 2; SITE_ENV is your copy of examples/site.env. cluster.sh starts all three.
# It refuses what would fail late or unseen: a missing file, a key others can read, a switch that is neither 1 nor 0.
# While the engine runs, its own memory guard stops it below FLOOR_GIB: a GB10 that runs out of memory hangs whole.
# Exit: 2 for a refusal here, 3 when the guard stopped the engine, else the engine's own status.
set -euo pipefail
here=$(cd "$(dirname "$0")/.." && pwd)
refuse() { echo "serve.sh: $1" >&2; exit 2; }
[ $# -ge 2 ] || refuse "usage: serve.sh RANK SITE_ENV [serve arguments...]"
rank=$1 site=$2
shift 2
case $rank in 0 | 1 | 2) ;; *) refuse "RANK is 0, 1 or 2, not '$rank'" ;; esac
[ -f "$site" ] || refuse "no site file $site: copy examples/site.env and edit it"
set -a
# shellcheck source=/dev/null
. "$here/config/tp3.env"
# shellcheck source=/dev/null
. "$site"
set +a

for v in DRAFTS TF_GLM_KV_RANKS TF_GLM_EMBED_FILE TF_GLM_DSA_COLUMNS TF_ROCE TF_GLM_COPIES TF_GLM_PRICED_WINDOWS TF_GLM_DRAFT_NOISE; do
  case ${!v-unset} in 0 | 1 | unset) ;; *) refuse "$v is 1 or 0, not '${!v}'" ;; esac
done
for v in MASTER CHECKPOINT CONTEXT PARALLEL MAX_TOKENS PROMPT_CACHE_GIB FLOOR_GIB NCCL_SOCKET_IFNAME NCCL_IB_HCA; do
  [ -n "${!v-}" ] || refuse "$v has no value in config/tp3.env or $site"
done
case " $*" in *" --parallel"*) refuse "set PARALLEL in $site, not --parallel" ;; esac
[ "${TF_GLM_KV_RANKS-}" != 1 ] || [ "$PARALLEL" = 1 ] ||
  refuse "PARALLEL is 1 while TF_GLM_KV_RANKS=1, not '$PARALLEL': the engine would mix the conversations and report no error"
[[ $FLOOR_GIB =~ ^[0-9]+$ ]] || refuse "FLOOR_GIB is a whole number, not '$FLOOR_GIB'"

engine=${ENGINE:-$here/state/engine/tensorfold-native}
nccl=${TF_NCCL_LIB:-$here/state/engine/libnccl.so.2}
key=${TF_RANK_SECRET_FILE:-$here/state/rank.key}
[ -x "$engine" ] || refuse "no engine at $engine: run scripts/build.sh, or copy it from the machine that did"
[ -f "$nccl" ] || refuse "no NCCL at $nccl: scripts/build.sh fetches it"
grep -q SUBNET_AWARE "$nccl" || refuse "$nccl is older than NCCL 2.30.7, which three machines in a ring need"
[ -f "$key" ] || refuse "no key at $key: SETUP.md, 'The key'"
[ -z "$(find -L "$key" -maxdepth 0 -perm /077)" ] || refuse "other users can read $key: chmod 600 it"
if [ "$rank" = 0 ] && [ -n "${API_KEY_FILE-}" ]; then   # the engine looks at it only after the load
  [ -f "$API_KEY_FILE" ] || refuse "no API key at $API_KEY_FILE"
  [ -z "$(find -L "$API_KEY_FILE" -maxdepth 0 -perm /077)" ] || refuse "other users can read $API_KEY_FILE: chmod 600 it"
fi
[ -f "$CHECKPOINT/config.json" ] || refuse "no checkpoint at $CHECKPOINT"
shards=("$CHECKPOINT"/moe_L*.tffp6)
[ ${#shards[@]} = 76 ] || refuse "$CHECKPOINT holds ${#shards[@]} expert files, not 76: finish the download"
[ -z "${DRAFTER-}" ] || [ -f "$DRAFTER/config.json" ] || refuse "no drafter at $DRAFTER"

export TF_NCCL_LIB=$nccl TF_RANK_SECRET_FILE=$key
export NCCL_NET_PLUGIN=none NCCL_NET=IB NCCL_IB_DISABLE=0 NCCL_IB_ROCE_VERSION_NUM=2 NCCL_IB_ADDR_FAMILY=AF_INET
export NCCL_IB_SUBNET_AWARE_ROUTING=1 NCCL_MIN_NCHANNELS=4 NCCL_MAX_NCHANNELS=4 NCCL_SOCKET_FAMILY=AF_INET
export NCCL_DEBUG=${NCCL_DEBUG:-INFO} NCCL_DEBUG_SUBSYS=${NCCL_DEBUG_SUBSYS:-INIT,NET}

args=(serve "$CHECKPOINT" --tp 3 --rank "$rank" --master "$MASTER" --master-port "${MASTER_PORT:-29583}" --rank-secret "$key")
args+=(--host "${HOST:-127.0.0.1}" --port "${PORT:-8080}" --context "$CONTEXT" --parallel "$PARALLEL" --max-tokens "$MAX_TOKENS" --prompt-cache-gib "$PROMPT_CACHE_GIB")
if [ "${DRAFTS-1}" = 0 ]; then args+=(--no-drafts); elif [ -n "${DRAFTER-}" ]; then args+=(--drafter "$DRAFTER" --drafter-bits "${DRAFTER_BITS:?}"); fi
[ -z "${REASONING_EFFORT-}" ] || args+=(--reasoning-effort "$REASONING_EFFORT")
[ -z "${API_KEY_FILE-}" ] || args+=(--api-key-file "$API_KEY_FILE")

# In a scope of its own, the pages that a load leaves in the page cache are given back early.
scope=()
[ -n "${NO_SCOPE-}" ] || scope=(systemd-run --user --scope --quiet --collect --unit="glm54-frugal-r$rank" -p MemoryHigh=16G -p MemoryMax=24G -p MemorySwapMax=0)
available() { awk '/^MemAvailable/ { print int($2 / 1048576) }' "${MEMINFO:-/proc/meminfo}"; }
echo "serve.sh: rank $rank of 3, master $MASTER, context $CONTEXT, drafts $([ "${DRAFTS-1}" = 0 ] && echo off || echo "${DRAFTER:-MTP}"), $(available) GiB available, floor $FLOOR_GIB"
"${scope[@]}" "$engine" "${args[@]}" "$@" &
pid=$!
trap 'kill -TERM "$pid" 2>/dev/null || true' TERM INT
least=$(available) low=
while kill -0 "$pid" 2>/dev/null; do
  now=$(available)
  [ "$now" -ge "$least" ] || least=$now
  if [ "$now" -lt "$FLOOR_GIB" ]; then
    low=1
    echo "serve.sh: $now GiB available, below $FLOOR_GIB: stopping the engine" >&2
    kill -KILL "$pid" 2>/dev/null || true
    [ -n "${NO_SCOPE-}" ] || systemctl --user kill --signal=KILL "glm54-frugal-r$rank.scope" 2>/dev/null || true
    break
  fi
  sleep "${TICK:-1}" &
  wait $! || true
done
status=0
wait "$pid" || status=$?
echo "serve.sh: rank $rank ended with status $status; the least available was $least GiB"
[ -z "$low" ] || exit 3
exit "$status"

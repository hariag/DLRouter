#!/usr/bin/env bash
# Operator must reserve three idle local GPUs first. No service stop or image download.
set -euo pipefail
umask 077
repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
source_tree=$(realpath -e "${1:?GPUStack experimental hack/deeplink/lmcache-owner-epoch}")
wheel=$(realpath -e "${2:?LMCache 0.5.8 tree with the published daemon epoch patch already applied}")
model=$(realpath -e "${3:?local Qwen3-0.6B directory}")
extras=$(realpath -e "${4:?local DLRouter Python extras directory}")
image="${5:?local pinned vLLM 0.33 Docker image digest}"
devices="${6:?three reserved unique GPU indices}"
[[ "$devices" =~ ^([0-9]+,){2}[0-9]+$ ]] || exit 64
IFS=, read -r a b c <<<"$devices"
[[ "$a" != "$b" && "$b" != "$c" && "$a" != "$c" ]] || exit 64
[[ "$(id -u)" != 0 ]] || exit 64
docker image inspect "$image" >/dev/null
test -f "$model/model.safetensors"
test -f "$wheel/lmcache-0.5.8.dist-info/METADATA"
grep -q DOT_DAEMON_RETRIEVE_EPOCH_REJECT \
  "$wheel/lmcache/v1/multiprocess/modules/lmcache_driven_transfer.py"
lab=$(mktemp -d "${TMPDIR:-/tmp}/deeplink-loopback.XXXXXXXX")
echo "Evidence directory: $lab"
mkdir "$lab/"{gate,receipts,router}
cp "$source_tree/"{dot_lease_probe.py,dot_receipt_connector.py,dot_retrieve_receipt.py,receipt_entry.py,run.sh} "$lab/"
cp -a "$repo/dlrouter" "$lab/router/"
mkdir "$lab/router/experiments"
cp "$repo/experiments/"{lease_probe_provider.py,loopback_lmcache_router.py,verify_loopback_cache_router.py} "$lab/router/experiments/"
sed -i \
  -e 's|PYTHONPATH=/out:/checked-wheel|PYTHONPATH=/out:/checked-wheel:/out/router:/router-extra DOT_RETRIEVE_RECEIPT_DIRECTORY=/out/receipts|' \
  -e 's|LeaseProbeConnector|LeaseReceiptConnector|g' -e 's|dot_lease_probe|dot_receipt_connector|g' -e 's|lease_entry.py|receipt_entry.py|g' \
  -e '/^python3 \/out\/check.py/d' "$lab/run.sh"
cat >> "$lab/run.sh" <<'RUNNER'
python3 -m experiments.loopback_lmcache_router >/out/router.log 2>&1 & pids+=($!)
for i in $(seq 1 35); do
 if python3 -c "import urllib.request;urllib.request.urlopen('http://127.0.0.1:16760/health',timeout=1)" 2>/dev/null; then break; fi
 if ((i==35));then tail -n 70 /out/router.log; exit 5; fi
 sleep 1
done
python3 /out/router/experiments/verify_loopback_cache_router.py
RUNNER
docker run --rm --pull=never --name "dot-deeplink-loopback-${lab##*.}" \
 --label dot.deeplink=real-loopback-2p1d --gpus "\"device=$devices\"" \
 --network none --read-only --cap-drop ALL --security-opt no-new-privileges \
 --memory 38g --cpus 12 --pids-limit 650 --user "$(id -u):$(id -g)" \
 --shm-size 5g --tmpfs /tmp:rw,exec,nosuid,nodev,size=2500m \
 --mount "type=bind,src=$wheel,dst=/checked-wheel,readonly" \
 --mount "type=bind,src=$extras,dst=/router-extra,readonly" \
 --mount "type=bind,src=$model,dst=/models/qwen,readonly" \
 --mount "type=bind,src=$lab,dst=/out" --entrypoint /usr/bin/timeout \
 "$image" -k 12 325 /bin/bash /out/run.sh 2>&1 | tee "$lab/smoke.log"

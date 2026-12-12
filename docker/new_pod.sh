#!/usr/bin/env bash
# Create a RunPod pod from the DiMMER image and print its SSH address:
#   bash docker/new_pod.sh [name] [gpu type, default "NVIDIA GeForce RTX 4090"]
# Needs the RunPod API key in ~/anthropic-key/runpod_apikey.txt and ~/.ssh/id_ed25519.pub.
set -euo pipefail
NAME=${1:-linh_dimmer}; GPU=${2:-NVIDIA GeForce RTX 4090}
K=$(tr -d '[:space:]' < ~/anthropic-key/runpod_apikey.txt); PUB=$(cat ~/.ssh/id_ed25519.pub)
api() { curl -s -H "Content-Type: application/json" -H "Authorization: Bearer $K" https://api.runpod.io/graphql -d "$1"; }
Q=$(python3 - "$NAME" "$GPU" "$PUB" <<'PY'
import json, sys
name, gpu, pub = sys.argv[1:]
m = ('mutation { podFindAndDeployOnDemand(input:{ cloudType: SECURE, gpuCount: 1, gpuTypeId: %s, name: %s, '
     'imageName: "linhltsafetyhub/dimmer-env:linh_dev", volumeInGb: 100, containerDiskInGb: 60, '
     'volumeMountPath: "/workspace", ports: "22/tcp", startSsh: true, env: [{key: "PUBLIC_KEY", value: %s}] })'
     '{ id costPerHr } }') % (json.dumps(gpu), json.dumps(name), json.dumps(pub))
print(json.dumps({"query": m}))
PY
)
R=$(api "$Q"); echo "$R"
ID=$(echo "$R" | python3 -c "import json,sys;print(json.load(sys.stdin)['data']['podFindAndDeployOnDemand']['id'])")
for i in $(seq 1 40); do
  P=$(api "{\"query\":\"{ pod(input:{podId:\\\"$ID\\\"}){ runtime{ ports{ ip publicPort privatePort } } } }\"}")
  echo "$P" | grep -q '"privatePort":22' && break; sleep 15
done
echo "$P" | python3 -c "import json,sys;p=[x for x in json.load(sys.stdin)['data']['pod']['runtime']['ports'] if x['privatePort']==22][0];print('pod $ID: ssh -i ~/.ssh/id_ed25519 -p',p['publicPort'],'root@'+p['ip']);print('then: bash docker/pod_sync.sh',p['ip'],p['publicPort'],'meld')"

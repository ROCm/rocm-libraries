#!/usr/bin/env bash
# Run locally or on the MI350X host; names are task slugs, e.g. remeasure.
set -euo pipefail
if [[ $# -lt 2 || $# -gt 3 ]]; then
  echo 'Usage: start_container.sh <name> <gpu-index> [<dev-gpu-index>]' >&2
  exit 2
fi
task_name=$1
[[ $task_name =~ ^[a-z][a-z0-9-]{0,39}$ ]] || { echo 'Invalid task name' >&2; exit 2; }
for gpu in "${@:2}"; do
  [[ $gpu =~ ^[2-7]$ ]] || { echo 'Only allocated GPUs 2 through 7 are permitted' >&2; exit 2; }
done
if [[ $# == 3 && $2 == "$3" ]]; then
  echo 'Primary and development GPU must differ' >&2; exit 2
fi
remote_host=cv350-tnndh2-b04-2.tnn.dcgpu
remote_root=/home/rkayaith/aiter-custom-hipblaslt-image/tmp/gap-prototype-20261201
if [[ $(hostname -s) != cv350-tnndh2-b04-2 ]]; then
  exec ssh -o StrictHostKeyChecking=accept-new -o ControlMaster=auto -o ControlPersist=600 \
    -o 'ControlPath=/tmp/r7-setup-%r@%h:%p' "rkayaith@$remote_host" \
    "$remote_root/round8/casefix/patches/start_full_ci_container.sh" "$@"
fi
env_root=$remote_root/round7/env
task_root=$remote_root/round8/$task_name
container=rkayaith-aiter-custom-hipblaslt-image-proto-fullci-$task_name
image=rkayaith-aiter-custom-hipblaslt-image-casefix-fullci-base:46930039836
mkdir -p "$env_root/containers" "$task_root/results" "$task_root/cache"
[[ ! -e $task_root/asmlab ]] && cp -a "$env_root/asmlab" "$task_root/asmlab"
[[ -e $task_root/sources || -L $task_root/sources ]] || ln -s /env/sources "$task_root/sources"
devices=(--device /dev/kfd)
visible=()
for gpu in "${@:2}"; do
  bdf=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))[sys.argv[2]]["bdf"])' "$env_root/gpu-map.json" "$gpu")
  uuid=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))[sys.argv[2]]["rocr_uuid"])' "$env_root/gpu-map.json" "$gpu")
  visible+=("$uuid")
  for node in /sys/bus/pci/devices/"$bdf"/drm/*; do
    case ${node##*/} in card*|renderD*) devices+=(--device "/dev/dri/${node##*/}");; esac
  done
done
rocr_visible=$(IFS=,; echo "${visible[*]}")
if docker container inspect "$container" >/dev/null 2>&1; then
  echo "Container already exists: $container. Review its recorded audit before reusing it." >&2
  exit 1
fi
docker create --name "$container" --label workspace=aiter-custom-hipblaslt-image \
  --label task="round8/$task_name" --label task_root="$task_root" \
  --tmpfs /opt/rocm:rw,exec,size=40g --tmpfs /venv:rw,exec,size=128g "${devices[@]}" --group-add video --group-add render --ipc=host --shm-size=32g \
  --security-opt seccomp=unconfined --security-opt label=disable \
  -e ROCR_VISIBLE_DEVICES="$rocr_visible" -e HIP_VISIBLE_DEVICES=0 \
  -e ROUND7_PRIMARY_GPU="$2" -e ROUND7_DEV_GPU="${3:-}" \
  -v "$task_root:/workspace" -v "$env_root:/env:ro" \
  -v "$remote_root/round5/rebase:/rebase:ro" \
  -v "$remote_root/round5/devchain:/devchain:ro" \
  -v "$remote_root:/prototypes:ro" -w /workspace "$image"
# Persist the tracking record and verify name, labels, mounts and device whitelist
# before the first start or exec. An existing unrelated container is never entered.
docker inspect "$container" > "$task_root/results/container-audit.json"
python3 - "$task_root/results/container-audit.json" "$container" "$task_root" "$env_root" "${@:2}" <<'PY'
import json,sys
c=json.load(open(sys.argv[1]))[0]
assert c['Name']=='/'+sys.argv[2]
assert c['Config']['Labels']['workspace']=='aiter-custom-hipblaslt-image'
assert c['Config']['Labels']['task_root']==sys.argv[3]
mounts={m['Destination']:m for m in c['Mounts']}
assert mounts['/workspace']['Source']==sys.argv[3] and mounts['/workspace']['RW']
assert mounts['/env']['Source']==sys.argv[4] and not mounts['/env']['RW']
assert not c['HostConfig']['Privileged']
mapping=json.load(open(sys.argv[4]+'/gpu-map.json'))
expected_devices={'/dev/kfd'}
for gpu in sys.argv[5:]:
    expected_devices.update(mapping[gpu]['devices'])
actual_devices={device['PathOnHost'] for device in c['HostConfig']['Devices']}
assert actual_devices==expected_devices, (actual_devices, expected_devices)
environment=dict(value.split('=',1) for value in c['Config']['Env'])
assert environment['ROCR_VISIBLE_DEVICES']==','.join(mapping[gpu]['rocr_uuid'] for gpu in sys.argv[5:])
assert environment['HIP_VISIBLE_DEVICES']=='0'
PY
docker start "$container"
docker exec "$container" python3 /workspace/patches/install_full_ci.py

docker inspect "$container" > "$task_root/results/container-audit.json"
echo "READY_CONTAINER=$container"
echo "Workspace: $task_root; primary physical GPU $2 = logical GPU 0"
echo "Enter: docker exec -it $container bash; source asmlab/scripts/env.sh"

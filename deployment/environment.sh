#!/usr/bin/env bash
export ATLAS_ROOT="${ATLAS_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)}"
atlas_paths=$(python3 "$ATLAS_ROOT/deployment/resolve_navigation.py" "$ATLAS_ROOT") || return 1
workspace=${atlas_paths%%$'\n'*}
export NAVIGATION_ROOT=${atlas_paths#*$'\n'}
# Use the same machine profile as the control-center launcher on profile-based installations.
atlas_profile=${ROBOT_PLATFORM_PROFILE:-${XDG_CONFIG_HOME:-$HOME/.config}/robot-platform/profile.yaml}
if [[ -r "$atlas_profile" ]]; then export ROBOT_PLATFORM_PROFILE="$atlas_profile"; fi
# Prefer the target workstation's registered installation. A renamed standalone
# installation is discoverable by its ROS setup file beneath common install roots.
atlas_find_root() {
    local marker=$1 override=$2 dir found=
    shift 2
    if [[ -n "$override" ]]; then
        [[ -f "$override/$marker" ]] || { echo "缺少 $override/$marker" >&2; return 1; }
        realpath "$override"; return
    fi
    for dir in "$@"; do
        if [[ -n "$dir" && -f "$dir/$marker" ]]; then realpath "$dir"; return; fi
    done
    for dir in "$HOME"/* /opt/autolife/* /opt/*; do
        [[ -f "$dir/$marker" ]] || continue
        dir=$(realpath "$dir")
        [[ -z "$found" || "$found" == "$dir" ]] || { echo "多个原厂安装含 $marker，请指定对应的 ATLAS_FACTORY 路径" >&2; return 1; }
        found=$dir
    done
    [[ -n "$found" ]] || { echo "目标机找不到 $marker" >&2; return 1; }
    printf '%s\n' "$found"
}
native_root=${AUTOLIFE_NATIVE_LIB_DIR%/lib}
# The vendor unit records its actual install path even when it is nested or renamed.
service_root=$(systemctl --user show autolife-v3-arm.service --property=WorkingDirectory --value 2>/dev/null) || service_root=
factory=$(atlas_find_root lib/ros/local_setup.bash "$ATLAS_FACTORY_ROOT" "${service_root#-}" "$native_root" "$HOME/autolife-v3") || return 1
factory_cfg=$(atlas_find_root robot.env "$ATLAS_FACTORY_CONFIG" "$factory/config" "$AUTOLIFE_CONFIG_DIR" "$HOME/autolife_config_v3") || return 1
unset ROBOT_ID ROS_DOMAIN_ID
set -a
source "$factory_cfg/robot.env"
set +a
[[ "$ROBOT_ID" =~ ^[0-9]+$ ]] || { echo "$factory_cfg/robot.env 缺少有效 ROBOT_ID" >&2; return 1; }
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-0}" ATLAS_HARDWARE_DOMAIN="${ROS_DOMAIN_ID:-0}"
[[ "$ROS_DOMAIN_ID" =~ ^[0-9]{1,3}$ && $((10#$ROS_DOMAIN_ID)) -le 232 ]] || { echo "$factory_cfg/robot.env 的 ROS_DOMAIN_ID 无效" >&2; return 1; }
if [[ -f "$factory/components/sdk/external-dependencies.json" || ( -f "$factory/release.py" && -d /opt/autolife/sdk-environment ) ]]; then
    sdk_env=$(python3 "$factory/release.py" environment-exports --path-only --root "$factory") || return 1
    [[ -r "$sdk_env" ]] || { echo "无法读取目标机原厂 SDK 环境：$sdk_env" >&2; return 1; }
    source "$sdk_env" || return 1
    [[ -f "$AUTOLIFE_SDK_ENVIRONMENT" ]] || { echo "原厂 SDK 清单不可用：$AUTOLIFE_SDK_ENVIRONMENT" >&2; return 1; }
elif [[ -n "$AUTOLIFE_SDK_ENVIRONMENT" && ! -f "$AUTOLIFE_SDK_ENVIRONMENT" ]]; then
    echo "目标机 SDK 清单不可用：$AUTOLIFE_SDK_ENVIRONMENT" >&2; return 1
fi
source "/opt/ros/${ROS_DISTRO:-jazzy}/setup.bash"
source "$factory/lib/ros/local_setup.bash"
if [[ -f "$workspace/install/local_setup.bash" ]]; then source "$workspace/install/local_setup.bash"; fi
# Capture the ROS overlay before adding the vision and IK runtimes.
export ATLAS_NAV_PYTHONPATH="$ATLAS_ROOT/deployment/navigation_compat:$ATLAS_ROOT:$workspace/src/autolife_robot_control_center:${PYTHONPATH:-}"
export ATLAS_NAV_LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}" ATLAS_NAV_PATH="$PATH"
export CYCLONEDDS_URI="file://$factory_cfg/cyclonedds.xml"
export AUTOLIFE_CONFIG_DIR="$factory_cfg" AUTOLIFE_CONFIG_ROOT="$factory_cfg" AUTOLIFE_SDK_CONFIG_DIR="$factory_cfg" AUTOLIFE_NATIVE_LIB_DIR="$factory/lib"
export ATLAS_VENDOR_PYTHON="${ATLAS_VENDOR_PYTHON:-$factory/env/lib/python3.12/site-packages}"
export PATH="$workspace/runtime/bin:$factory/env/bin:$PATH"
unset ATLAS_FOREIGN_RUNTIME
if [[ -f "$ATLAS_ROOT/data/machine/hardware.yaml" ]]; then
    template_id=$(python3 -c 'import sys,yaml; print(yaml.safe_load(open(sys.argv[1]))["robot_id"])' "$ATLAS_ROOT/data/machine/hardware.yaml") || return 1
    if [[ "$template_id" != "$ROBOT_ID" ]]; then export ATLAS_FOREIGN_RUNTIME="robot-$ROBOT_ID"; fi
fi
export V6_PLATFORM_ROOT="$workspace" V6_TOPIC_SUFFIX="${ROS_DOMAIN_ID}_$ROBOT_ID" AUTOLIFE_CAMERA_PROTOCOL=ALSHM001
export CMEEL_PREFIX="$workspace/venvs/openarmx_v4_placo/lib/python3.12/site-packages/cmeel.prefix"
export PYTHONPATH="$ATLAS_ROOT:$workspace:$workspace/src/autolife_robot_control_center:$workspace/deps/void-cog:$workspace/deps/autolife_s2_voice:$CMEEL_PREFIX/lib/python3.12/site-packages:$workspace/runtime/lib/python3.12/site-packages:${PYTHONPATH:-}"
export LD_LIBRARY_PATH="$workspace/native:$factory/lib:$CMEEL_PREFIX/lib:${LD_LIBRARY_PATH:-}"
export VR_NAVIGATION_ENTRY="$workspace/bin/vr_navigation_stack" AUTOLIFE_PERSISTENT_HANDOFF_UNITS=flow-service.service
export AUTOLIFE_TTS_CONFIG="$ATLAS_ROOT/assets/defaults/tts_matcha.yaml" ATLAS_TTS_MODELS="$ATLAS_ROOT/assets/models/task_tts/models"
export AUTOLIFE_ASR_MODELS_DIR="$workspace/deps/asr-models"
atlas_runtime="$ATLAS_ROOT/assets/runtime"
if [[ -d "$atlas_runtime/python" ]]; then
    export CMEEL_PREFIX="$atlas_runtime/cmeel.prefix"
    export PYTHONPATH="$atlas_runtime/python:$CMEEL_PREFIX/lib/python3.12/site-packages:$PYTHONPATH:$ATLAS_VENDOR_PYTHON:/usr/lib/python3/dist-packages"
    export LD_LIBRARY_PATH="$CMEEL_PREFIX/lib:$workspace/native:$factory/env/lib:$LD_LIBRARY_PATH"
    export AUTOLIFE_ASR_MODELS_DIR="$atlas_runtime/asr-models"
fi
if [[ ! -x "$VR_NAVIGATION_ENTRY" ]]; then
    export VR_NAVIGATION_ENTRY="$workspace/install/openarmx_teleop_vr_navigation_306/lib/openarmx_teleop_vr_navigation_306/start_vr_navigation_306.sh"
fi
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1

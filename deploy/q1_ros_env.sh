#!/usr/bin/env bash
# Source on Q1 before starting the Mutouren Runner or face/audio bridge.
# The robot's own processes may use a non-zero ROS_DOMAIN_ID, so inherit the
# value from an existing MC/agent process when possible.

if [ -z "${ROS_DOMAIN_ID:-}" ] && command -v pgrep >/dev/null 2>&1; then
  for q1_proc in mc_app_main aimrt_main task_engine; do
    q1_pid=$(pgrep -f "$q1_proc" 2>/dev/null | head -n 1 || true)
    if [ -n "$q1_pid" ] && [ -r "/proc/$q1_pid/environ" ]; then
      q1_domain=$(
        tr '\0' '\n' < "/proc/$q1_pid/environ" \
          | sed -n 's/^ROS_DOMAIN_ID=//p' \
          | head -n 1
      )
      if [ -n "$q1_domain" ]; then
        export ROS_DOMAIN_ID="$q1_domain"
        break
      fi
    fi
  done
fi

if [ -f /opt/ros/humble/setup.bash ]; then
  # shellcheck disable=SC1091
  source /opt/ros/humble/setup.bash
fi

for q1_ros_setup in \
  /robot/software/app_proxy/setup.bash \
  /robot/software/interface/setup.bash \
  /home/user/qyro_sdk/install/setup.bash; do
  if [ -f "$q1_ros_setup" ]; then
    # shellcheck disable=SC1090
    source "$q1_ros_setup"
    break
  fi
done

export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-0}"

if [ -z "${FASTRTPS_DEFAULT_PROFILES_FILE:-}" ] \
  && [ -f /robot/software/entry/cfg/standard/ros_dds_configuration.xml ]; then
  export FASTRTPS_DEFAULT_PROFILES_FILE=/robot/software/entry/cfg/standard/ros_dds_configuration.xml
fi

unset q1_ros_setup q1_proc q1_pid q1_domain

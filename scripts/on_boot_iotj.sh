#!/usr/bin/env bash
# IoTJ queue D (amendment 9): restart after a power cut or reboot. Run once at boot by cron (@reboot).
# Waits for the GPU driver and network, commits leftover results / docs (so the clean-tree check passes), then
# restarts the queue in a tmux session called iotjD. The queue skips finished runs; a run that was cut off starts
# again from scratch (same seed, same result). Does nothing once the queue's log says ALL DONE D.
# The lock stops a second copy from starting. Remove the cron line once queue D is finished.
sleep 150                                    # after on_boot.sh (120 s): GPU driver, network, its sync
cd /home/deepinder/Research_Projects/TrustMI-HAR || exit 1
if grep -q "ALL DONE D" logs/iotj_queue_d.log 2>/dev/null; then
  echo "$(date -Is) queue D already finished: nothing to restart"; exit 0
fi
bash scripts/sync_push.sh
tmux new -d -s iotjD "cd /home/deepinder/Research_Projects/TrustMI-HAR && flock -n /tmp/trustmi_iotj_d.lock bash scripts/run_iotj_queue_d.sh"
echo "$(date -Is) queue D restarted in tmux session iotjD"

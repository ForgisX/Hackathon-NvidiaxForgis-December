#!/bin/bash
# Stops every launch a stage script started (tools/prepare_jetson.py runs it after a Ctrl-C on the laptop).
# shellcheck source=lib.sh
source "$(dirname "${BASH_SOURCE[0]}")/lib.sh"
stop_launches

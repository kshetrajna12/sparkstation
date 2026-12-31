#!/usr/bin/env bash
source "$(dirname "$0")/common.sh"
"${ssh_cmd[@]}" "${nodes[0]}" "cd ~/$recipe && PORT=8019 ./stop.sh"
"$(dirname "$0")/vision.sh" stop

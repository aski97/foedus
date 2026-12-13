#!/bin/bash
# Starts the 9 clients (one per subject) in background, with the logs in client_logs/. Options: the ones of client.py

mkdir -p client_logs
for ((i=1; i<=9; i++)); do
    uv run python client.py $i "$@" > client_logs/client_$i.log 2>&1 &
done
echo "Started 9 clients: logs in client_logs/"

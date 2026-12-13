#!/bin/bash
# Opens the 6 clients (one per subject), each in its own xterm window. Options: the ones of client.py

for ((i=0; i<6; i++)); do
    xterm -e uv run python client.py $i "$@" &
done

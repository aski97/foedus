#!/bin/bash
# Opens every client in its own xterm window

if [ "$#" -lt 1 ]; then
    echo "Usage: $0 <number of clients> [options of client.py]"
    exit 1
fi

for ((i=0; i<$1; i++)); do
    xterm -e uv run python client.py $i --clients "$@" &
done

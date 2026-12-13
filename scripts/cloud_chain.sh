#!/usr/bin/env bash
# Cloud batch chain used for the first night (4 CPU cores).
set -u
cd "$(dirname "$0")/.."
python -m rnn01.sweep configs/cloud_structures.yaml
python -m rnn01.sweep configs/cloud_transfer.yaml
python -m rnn01.sweep configs/cloud_mix.yaml &
python -m rnn01.sweep configs/cloud_line_pressure.yaml &
wait

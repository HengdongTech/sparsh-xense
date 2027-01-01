set -eu
D=$(dirname "$0")
bash launch.sh "$D/more_frames.py"
bash launch.sh "$D/continuous.py" --fresh
bash launch.sh "$D/timeseries.py" --fresh
